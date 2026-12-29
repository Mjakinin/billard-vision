from __future__ import annotations

import threading
import time
import urllib.request
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np

from app.simulator import SnookerSimulator

SourceMode = Literal["simulator", "file", "stream"]


class VideoSourceManager:
    """
    Unified frame provider supporting:
    - Built-in Snooker physics simulator (works immediately without hardware)
    - Local video files (.mp4, .avi, .mov) with automatic looping
    - Live IP camera / webcam streams (e.g. DroidCam / IP Webcam URL or webcam index "0")
      with automatic `/video` suffix normalization & zero-lag background frame grabber.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.mode: SourceMode = "simulator"
        self.simulator = SnookerSimulator()
        self.source_label: str = "Snooker Simulator"
        self.stream_url: Optional[str] = None
        self.file_path: Optional[str] = None
        self.last_error: Optional[str] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._last_frame: Optional[np.ndarray] = None
        self.just_looped: bool = False
        self._grab_stop = threading.Event()
        self._grab_thread: Optional[threading.Thread] = None
        self._latest_stream_frame: Optional[np.ndarray] = None
        self._previous_stream_frame = None
        self.frame_time = 0.0
        self.last_received = 0.0
        self._previous_jpeg = None

    def _publish_frame(self, frame: np.ndarray) -> None:
        self._latest_stream_frame = frame
        self.last_received = time.monotonic()
        self.last_error = None

    def _publish_jpeg(self, jpg: bytes) -> None:
        # Screen Stream repeats the last identical JPEG when the camera freezes.
        if jpg == self._previous_jpeg:
            return
        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is not None and frame.size:
            with self._lock:
                if threading.current_thread() is self._grab_thread:
                    self._previous_jpeg = jpg
                    self._publish_frame(frame)

    def recording_frame(self):
        """Read a published camera frame without advancing the tracking cursor."""
        with self._lock:
            return self.last_received, self._latest_stream_frame if self.mode == "stream" else None

    def fresh_frame(self) -> bool:
        """Consume a publication only once. The capture thread replaces whole arrays."""
        if self.mode != "stream":
            return True
        with self._lock:
            if time.monotonic() - self.last_received > 2.0:
                self.last_error = "Kein aktuelles Kamerabild – Wertung angehalten"
                return False
            return self._latest_stream_frame is not self._previous_stream_frame

    def _stop_grabber(self) -> None:
        self._grab_stop.set()
        t = self._grab_thread
        self._grab_thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        self._latest_stream_frame = None
        self._previous_stream_frame = None
        self._previous_jpeg = None
        self.just_looped = False

    def _release_cap_unlocked(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _http_mjpeg_grab_loop(self, url: str) -> None:
        """
        Native pure-Python HTTP MJPEG reader: decodes each JPEG frame independently via cv2.imdecode,
        so dynamic resolution transitions (e.g. 512x512 Screen Stream standby -> 540x1196 / 1080x2400
        live camera) NEVER get squashed into the initial standby dimensions, with automatic reconnect!
        """
        while threading.current_thread() is self._grab_thread and not self._grab_stop.is_set():
            resp = None
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "SnookerVision/1.0"})
                resp = urllib.request.urlopen(req, timeout=5.0)
                buf = bytearray()
                while threading.current_thread() is self._grab_thread and not self._grab_stop.is_set():
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    # Keep only the freshest complete JPEG frame in buffer (zero lag!)
                    last_end = buf.rfind(b"\xff\xd9")
                    if last_end != -1:
                        start = buf.rfind(b"\xff\xd8", 0, last_end)
                        if start != -1:
                            jpg = bytes(buf[start : last_end + 2])
                            self._publish_jpeg(jpg)
                        del buf[: last_end + 2]
                    elif len(buf) > 2_000_000:
                        buf.clear()
            except Exception:
                with self._lock:
                    self.last_error = "Kamera-Signal kurz weg – verbinde automatisch neu …"
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
            self._grab_stop.wait(0.8)

    def _probe_http_mjpeg(self, url: str) -> Optional[np.ndarray]:
        resp = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SnookerVision/1.0"})
            resp = urllib.request.urlopen(req, timeout=3.0)
            ct = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ct:
                return None
            buf = bytearray()
            for _ in range(96):
                chunk = resp.read1(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                end = buf.find(b"\xff\xd9")
                if end != -1:
                    start = buf.rfind(b"\xff\xd8", 0, end)
                    if start != -1:
                        arr = np.frombuffer(bytes(buf[start : end + 2]), dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None and frame.size > 0:
                            return frame
            return None
        except Exception:
            return None
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass

    def _stream_grab_loop(self, cap: cv2.VideoCapture, target: object) -> None:
        """
        Continuously drains the MJPEG/RTSP socket so we always process the freshest frame (zero lag),
        and automatically reconnects the socket if WiFi hiccups or the phone restarts streaming.
        """
        active_cap = cap
        fail_streak = 0
        while not self._grab_stop.is_set():
            ok, frame = active_cap.read()
            if self._grab_stop.is_set():
                break
            if ok and frame is not None:
                fail_streak = 0
                with self._lock:
                    self._publish_frame(frame)
            else:
                fail_streak += 1
                with self._lock:
                    self.last_error = "Kamera-Signal kurz weg – verbinde automatisch neu …"
                if fail_streak >= 15:
                    # Socket died (e.g. WiFi hiccup or Screen Stream restarted) -> reopen cleanly!
                    try:
                        active_cap.release()
                    except Exception:
                        pass
                    self._grab_stop.wait(0.8)
                    if self._grab_stop.is_set():
                        break
                    new_cap = cv2.VideoCapture(target)
                    if new_cap.isOpened():
                        try:
                            new_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        except Exception:
                            pass
                        active_cap = new_cap
                        with self._lock:
                            self._cap = new_cap
                        fail_streak = 0
                    else:
                        new_cap.release()
                        self._grab_stop.wait(0.8)
                else:
                    self._grab_stop.wait(0.08)

    def use_simulator(self) -> None:
        self._stop_grabber()
        with self._lock:
            self._release_cap_unlocked()
            self.mode = "simulator"
            self.source_label = "Snooker Simulator"
            self.last_error = None

    def use_file(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Videodatei nicht gefunden: {path}")
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"Videodatei konnte nicht geöffnet werden: {path}")
        self._stop_grabber()
        with self._lock:
            self._release_cap_unlocked()
            self._cap = cap
            self.mode = "file"
            self.file_path = str(p)
            self.source_label = f"Video: {p.name}"
            self.last_error = None

    def _candidate_stream_targets(self, url_or_index: str) -> list[object]:
        raw = url_or_index.strip()
        if raw.isdigit():
            return [int(raw)]
        candidates: list[object] = []
        base = raw.rstrip("/")
        # If user pasted bare IP Webcam / DroidCam root URL (e.g. http://192.168.0.83:8080),
        # try /video first because root serves HTML!
        if base.startswith(("http://", "https://")):
            parts = base.split("://", 1)[1]
            if "/" not in parts:
                candidates.extend(
                    [f"{base}/video", f"{base}/mjpeg", f"{base}/stream.mjpeg", f"{base}/videofeed", raw]
                )
            else:
                candidates.append(raw)
        else:
            candidates.append(raw)
        return candidates

    def use_stream(self, url_or_index: str) -> None:
        chosen_cap: Optional[cv2.VideoCapture] = None
        chosen_target: object = url_or_index
        first_frame: Optional[np.ndarray] = None
        use_native_mjpeg = False

        for cand in self._candidate_stream_targets(url_or_index):
            if isinstance(cand, str) and cand.startswith(("http://", "https://")):
                frame = self._probe_http_mjpeg(cand)
                if frame is not None:
                    chosen_target = cand
                    first_frame = frame
                    use_native_mjpeg = True
                    break
            cap = cv2.VideoCapture(cand)
            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                ok, frame = cap.read()
                if ok and frame is not None:
                    chosen_cap = cap
                    chosen_target = cand
                    first_frame = frame
                    break
            cap.release()

        if first_frame is None:
            raise RuntimeError(
                f"Kamera-Stream nicht erreichbar: {url_or_index} (Tipp: bei IP Webcam /video anhängen & WLAN prüfen)"
            )

        self._stop_grabber()
        with self._lock:
            self._release_cap_unlocked()
            self._cap = chosen_cap
            self.mode = "stream"
            self.stream_url = str(chosen_target)
            self.source_label = f"Kamera: {chosen_target}"
            self.last_error = None
            self._publish_frame(first_frame)
            self._last_frame = first_frame
            self._grab_stop.clear()
            if use_native_mjpeg:
                self._grab_thread = threading.Thread(
                    target=self._http_mjpeg_grab_loop,
                    args=(str(chosen_target),),
                    daemon=True,
                    name="mjpeg-grabber",
                )
            else:
                self._grab_thread = threading.Thread(
                    target=self._stream_grab_loop,
                    args=(chosen_cap, chosen_target),
                    daemon=True,
                    name="stream-grabber",
                )
            self._grab_thread.start()

    def read_frame(self) -> np.ndarray:
        with self._lock:
            if self.mode == "simulator":
                frame = self.simulator.render_frame()
                self._last_frame = frame
                return frame

            if self.mode == "stream":
                if self._latest_stream_frame is not None:
                    self._previous_stream_frame = self._latest_stream_frame
                    self.frame_time = self.last_received
                    frame = self._latest_stream_frame
                    self._last_frame = frame
                    return frame
                if self._last_frame is not None:
                    return self._last_frame.copy()

            if self._cap is not None:
                self.just_looped = False
                ok, frame = self._cap.read()
                if not ok and self.mode == "file":
                    # Loop video file smoothly and signal pipeline to reset baseline cleanly
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._cap.read()
                    self.just_looped = True
                if ok and frame is not None:
                    self.last_error = None
                    self._last_frame = frame
                    fps = self._cap.get(cv2.CAP_PROP_FPS) or 24.0
                    self.frame_time = self._cap.get(cv2.CAP_PROP_POS_FRAMES) / fps
                    return frame
                self.last_error = "Kein Kamerabild empfangen – versuche erneut …"

            if self._last_frame is not None:
                return self._last_frame.copy()
            # Graceful fallback frame
            fallback = np.zeros((720, 1280, 3), dtype=np.uint8)
            cv2.putText(
                fallback,
                "Kein Video-Signal",
                (440, 360),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (180, 190, 190),
                2,
                cv2.LINE_AA,
            )
            return fallback

    def close(self) -> None:
        self._stop_grabber()
        with self._lock:
            self._release_cap_unlocked()
