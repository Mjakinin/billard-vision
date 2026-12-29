"""Local MP4 recording. The game loop never consumes frames on behalf of the recorder."""
import asyncio
import logging
import shutil
import time
from datetime import datetime
from uuid import uuid4

import cv2

from app import photo_sampling
from app.calibration import TableCalibrator
from app.video_source import VideoSourceManager
from scripts.auto_capture_yolo_frames import ShotSampler


def verify_video(path, expected):
    cap = cv2.VideoCapture(str(path))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != expected or not cap.read()[0]:
            return False
        if expected > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, expected - 1)
            return cap.read()[0] and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == expected
        return True
    finally:
        cap.release()


class Recording:
    def __init__(self, directory, fps, limit, photos):
        self.id = uuid4().hex
        self.path = directory / datetime.now().strftime("maxim_live_match_%Y%m%d_%H%M%S_%f.mp4")
        self.fps = fps
        self.limit = limit * 60
        self.photos = photos
        self.stop = asyncio.Event()
        self.pulse = time.monotonic()
        self.frames = self.photo_count = 0
        self.state = "starting"
        self.message = "Warte auf Kamerabild"
        self.photo_warning = ""
        self.interrupted = False
        self.task = None

    def status(self):
        return dict(type="recording", state=self.state, seconds=int(self.frames / self.fps),
                    frames=self.frames, photos=self.photo_count, filename=self.path.name,
                    message=self.message, warning=self.photo_warning)

    async def sample(self, pipe, raw, sampler, previous, save, auto_sample, calibration):
        try:
            if pipe.camera_enabled and calibration is pipe.calibrator and pipe.source.mode == "stream":
                result = await auto_sample(sampler)
            else:
                mode = pipe.locked_mode or pipe.tracker.game_mode
                warped = await asyncio.to_thread(calibration.warp, raw)
                health = await asyncio.to_thread(calibration.check_live_health, raw.shape, warped)
                if health.visible_pockets < 6 or health.obstructed:
                    self.photo_warning = "Fotos warten · Tisch prüfen"
                elif self.photo_warning.startswith("Fotos warten"):
                    self.photo_warning = ""
                preview = photo_sampling.sample_preview(warped)
                moving = bool(previous) and not photo_sampling.similar_sample(previous[0], preview)
                previous[:] = [preview]
                kind = sampler.choose(dict(mode="stream", health=health.model_dump(),
                                           tracker_state="SHOT_IN_PROGRESS" if moving else "IDLE"),
                                      time.monotonic())
                result = await save(warped, mode, False, kind, calibration.config.pockets) if kind else None
            if result and result.get("ok"):
                self.photo_count += 1
                self.photo_warning = ""
        except Exception:
            self.photo_warning = "Foto-Sampler prüfen"
            logging.exception("YOLO sample failed")

    async def run(self, pipe, url, notify, save, auto_sample, enqueue=None):
        writer = owned = pending = None
        sampler, previous = ShotSampler(), []
        start = last_good = time.monotonic()
        next_photo = next_update = 0
        stamp = None
        error = ""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            source = pipe.source
            calibration = pipe.calibrator
            if source.mode != "stream":
                # Manual startup has a simulator homography in RAM.
                calibration = TableCalibrator(pipe.calibrator.storage_path)
                owned = source = VideoSourceManager()
                await asyncio.to_thread(source.use_stream, url)
            next_frame = time.monotonic()
            while not self.stop.is_set():
                now = time.monotonic()
                if now - self.pulse > 15:
                    error = "Aufnahmefenster getrennt"
                    break
                if self.limit and now - start >= self.limit:
                    break
                received, raw = source.recording_frame()
                if raw is not None and received != stamp and now - received < 2:
                    if writer is None:
                        snapshot = calibration.config.model_copy(deep=True) if enqueue else None
                        height, width = raw.shape[:2]
                        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 self.fps, (width, height))
                        if not writer.isOpened():
                            raise RuntimeError("MP4 kann nicht angelegt werden")
                    if raw.shape[:2] != (height, width):
                        raise RuntimeError("Kameraauflösung geändert")
                    await asyncio.to_thread(writer.write, raw)
                    stamp = received
                    last_good = now
                    self.frames += 1
                    if self.state != "recording" and self.path.stat().st_size > 0:
                        self.state, self.message = "recording", ""
                        next_update = 0
                    if self.photos and now >= next_photo and (pending is None or pending.done()):
                        next_photo = now + .25
                        pending = asyncio.create_task(self.sample(pipe, raw, sampler, previous, save, auto_sample, calibration))
                elif now - last_good > 2:
                    if self.state != "missing":
                        next_update = 0
                    self.interrupted = True
                    self.state, self.message = "missing", "Kein Kamerabild · Aufnahme unterbrochen"
                    if now - last_good > 60:
                        error = "Eine Minute ohne Kamerabild"
                        break
                if now >= next_update:
                    if shutil.disk_usage(self.path.parent).free < 256 * 1024**2:
                        raise RuntimeError("Zu wenig Speicherplatz")
                    await notify(self.status())
                    next_update = now + 1
                next_frame = max(next_frame + 1/self.fps, time.monotonic())
                await asyncio.sleep(max(0, next_frame - time.monotonic()))
        except Exception as exc:
            logging.exception("Recording failed")
            error = str(exc) if isinstance(exc, RuntimeError) and "://" not in str(exc) else "Kamera oder Speicher nicht verfügbar"
        finally:
            self.state, self.message = "checking", "Prüfe Video"
            if writer is not None:
                await asyncio.to_thread(writer.release)
            if owned:
                await asyncio.to_thread(owned.close)
            if pending:
                await pending
            valid = self.frames > 0 and await asyncio.to_thread(verify_video, self.path, self.frames)
            if not valid:
                self.state, self.message = "error", error or ("Video nicht lesbar" if self.frames else "Kein Bild aufgenommen")
            elif error or self.interrupted:
                self.state, self.message = "warning", (error or "Bildausfall") + " · Teilvideo lesbar"
            else:
                self.state, self.message = "done", "Video geprüft"
            if valid and enqueue:
                try:
                    enqueue(self.path, pipe.locked_mode or pipe.tracker.game_mode, snapshot)
                    self.message += " · Spielanalyse vorgemerkt"
                except Exception:
                    logging.exception("Cannot queue replay")
                    self.message += " · Spielanalyse fehlgeschlagen"
            await notify(self.status())
