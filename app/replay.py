"""Persist analysis requests. Replay each video in an isolated process."""
import asyncio
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VISION_DATA_DIR", ROOT / "data")).resolve()
ARCHIVE = DATA / "replays"
router = APIRouter()


def write_status(folder, **status):
    tmp = folder / "state.tmp"
    tmp.write_text(json.dumps(status, ensure_ascii=False), encoding="utf8")
    tmp.replace(folder / "state.json")


def enqueue(path, mode, calibration):
    folder = ARCHIVE / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "calibration.json").write_text(calibration.model_dump_json(), encoding="utf8")
    write_status(folder, mode=mode, state="queued", progress=0)


def jobs():
    for path in sorted(ARCHIVE.glob("maxim_live_match_*/state.json"), reverse=True):
        try:
            yield dict(id=path.parent.name, **json.loads(path.read_bytes()))
        except (OSError, ValueError):
            logging.exception("Cannot read replay status")


async def worker():
    # An interrupted analysis is restarted on the next launch.
    while True:
        job = next((j for j in reversed(list(jobs())) if j["state"] in ("queued","running")), None)
        if not job:
            await asyncio.sleep(2)
            continue
        folder = ARCHIVE / job["id"]
        try:
            with (folder / "analysis.log").open("wb") as stream:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "app.replay", str(folder)], cwd=ROOT,
                    stdout=stream, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    while proc.poll() is None:
                        await asyncio.sleep(.5)
                    if proc.returncode == 0:
                        continue
                except asyncio.CancelledError:
                    if proc.returncode is None:
                        proc.terminate()
                        await asyncio.to_thread(proc.wait)
                    raise
        except OSError:
            logging.exception("Analysis process failed")
        write_status(folder, mode=job["mode"], state="error", progress=0)


@router.get("/analysen")
def archive():
    return FileResponse(ROOT / "app/static/replays.html")


@router.get("/api/analysen")
def index():
    return list(jobs())


@router.get("/analysen/{key}/{asset}")
def asset(key: str, asset: str):
    files = {"video": "table.mp4", "log": "frames.json", "analyse": "replay.html"}
    if asset not in files or not any(j["id"] == key and j["state"] == "done" for j in jobs()):
        raise HTTPException(404)
    base = ROOT / "app/static" if asset == "analyse" else ARCHIVE / key
    path = base / files[asset]
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


def process(folder):
    import cv2
    from types import SimpleNamespace
    from app.calibration import TableCalibrator
    from app.detector import CustomWarpedYOLODetector, MODELS_DIR
    from app.game.session import GameSession
    from app.models import BALL_LABELS_DE
    from app.tracker import ShotAndPocketTracker
    from app.recording import verify_video

    class MemoryStore:
        def __init__(self):
            self.state = dict(players=[dict(id=i, name=str(i), turnOrder=i) for i in (1, 2)],
                              activePlayerId=1, events=[], turnHistory=[], foulMode="easy",
                              pool8State=None, snookerState=None)

        def commit(self, state):
            self.state = state

    def label(c):
        if c in ("white","pyramid_white"):
            return "W"
        if c.startswith(("solid_", "stripe_", "eight_")):
            return c.split("_")[-1]
        return BALL_LABELS_DE.get(c,c).split(" ")[0]

    mode = json.loads((folder/"state.json").read_bytes())["mode"]
    write_status(folder, mode=mode, state="running", progress=0)
    cv2.setNumThreads(2)
    cal = TableCalibrator(folder/"calibration.json")
    pyramid = mode == "pyramid" and (MODELS_DIR/"yolo_pyramid.pt").is_file()
    det = CustomWarpedYOLODetector(MODELS_DIR / ("yolo_pyramid.pt" if pyramid else "yolo_maxim_snooker.pt"),
                                   use_colors=not pyramid)
    if not det.available:
        raise RuntimeError("Ball detector unavailable")
    tracker = ShotAndPocketTracker(game_mode=mode)
    tracker.require_cue = True
    pipe = SimpleNamespace(tracker=tracker, camera_enabled=True, paused=False,
                           source=SimpleNamespace(mode="stream"), game_mode_selection=mode, _stable_rack=0)
    pipe.set_paused = lambda value: setattr(pipe, "paused", value)
    store = MemoryStore()
    session = GameSession(pipe, store, lambda: None)

    def player():
        if mode == "8ball":
            return (store.state.get("pool8State") or {}).get("activeTeamIdx",0)+1
        return store.state["activePlayerId"]

    video = cv2.VideoCapture(str(folder.parents[1]/"uploads"/(folder.name+".mp4")))
    fps = video.get(5)
    total = int(video.get(7))
    if not fps or not total:
        raise ValueError("Video not readable")
    cfg = cal.config
    size = f"{cfg.warped_width}x{cfg.warped_height}"
    previous = current = None
    shots = []
    pockets = [[round(p.x),round(p.y),round(p.radius)] for p in cfg.pockets]
    target = folder/"building.mp4"
    cmd = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",size,
           "-r",str(fps),"-i","-","-c:v","libx264","-threads","2","-preset","veryfast",
           "-crf","18","-pix_fmt","yuv420p","-g",str(round(fps)),"-movflags","+faststart",str(target)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as encoder, (folder/"frames.tmp").open("w",encoding="utf8") as log:
        log.write("[[")
        for i in range(total):
            ok, raw = video.read()
            if not ok:
                raise ValueError(f"Frame {i} missing")
            w = cal.warp(raw)
            encoder.stdin.write(w.tobytes())
            lab = cv2.cvtColor(w, cv2.COLOR_BGR2LAB)
            mask, hand = cal.detect_hand_mask(raw.shape,w,lab)
            if hand and mode == "8ball":
                mask = cal.filter_pool_rails(mask)
                hand = bool(cv2.countNonZero(mask))
            health = cal.check_live_health(raw.shape,w,hand,lab)
            balls = [] if health.obstructed else det.detect_warped_with_appearances(
                w,cal,mask,game_mode=mode,lab_frame=lab)[0]
            _, events = tracker.update(w,balls,cfg,health,mask,i/fps)
            counts = tracker._current_stable_counts()
            clean = bool(counts and not pipe.paused and not health.obstructed and not health.hand_detected
                         and tracker.state=="IDLE" and all(t.speed<2 for t in tracker.tracks.values() if not t.missed_frames))
            pipe._stable_rack = pipe._stable_rack+1 if clean and counts==previous else 0
            previous = counts
            if not session.rack and pipe._stable_rack>=8:
                session.auto_lock(counts)
            shooter = player()
            if events:
                events = session.observe(events)
            session.check_visibility(counts,clean,i/fps)
            for e in events:
                if e.type == "shot_started":
                    current = dict(n=len(shots)+1,start=i,team=shooter)
                if e.type in ("shot_ended","shot_cancelled"):
                    current = current or dict(n=len(shots)+1,start=i,team=shooter)
                    current.update(end=i,msg=e.message,cancelled=e.type=="shot_cancelled",
                                   pots=[[label(x.ball),x.message] for x in events if x.type=="ball_potted"])
                    shots.append(current)
                    current = None
            contours = [] if not hand else [cv2.approxPolyDP(c,3,True).reshape(-1,2).tolist()
                for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]]
            detected = [[round(b.x),round(b.y),round(b.radius),label(b.color),round(b.confidence*100)] for b in balls]
            tracked = [[round(x),round(y),label(c)] for c,x,y in tracker._current_positions()]
            row = [tracker.state,tracked,detected,contours,player()-1,hand,list(tracker._pending_respots),
                   [(e.type,e.ball,e.message) for e in events]]
            log.write(("," if i else "")+json.dumps(row,ensure_ascii=False,separators=(",",":")))
            if i % 30 == 0:
                write_status(folder,mode=mode,state="running",progress=int(i*100/total))
        if current:
            shots.append(dict(current,end=total-1,msg="Aufnahme vor Wertung beendet",pots=[],cancelled=True))
        log.write("],"+json.dumps(shots,ensure_ascii=False)+","+json.dumps(pockets)+","+str(fps)+","+json.dumps(mode)+"]")
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")
    video.release()
    if not verify_video(target,total):
        raise ValueError("Analysis video incomplete")
    target.replace(folder/"table.mp4")
    (folder/"frames.tmp").replace(folder/"frames.json")
    write_status(folder,mode=mode,state="done",progress=100,shots=len(shots),frames=total)


if __name__ == "__main__":
    process(Path(sys.argv[1]))
