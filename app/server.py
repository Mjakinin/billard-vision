from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from app.recording import Recording
from app import replay
from collections import deque
from copy import deepcopy
from app.game.session import GameSession
from app.models import new_id
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Set

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from app.models import BallColor, DetectorBackend, GameMode, GameModeSelection, PocketId, Point2D, VisionEvent
from app.pipeline import VisionPipeline
from app import photo_sampling as sampling
from app import pool_colors

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("VISION_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
SOURCE_CONFIG_PATH = DATA_DIR / "source_config.json"
DEFAULT_CAMERA_URL = "http://127.0.0.1:8090/video"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def load_source_config() -> dict:
    cfg = {"stream_url": DEFAULT_CAMERA_URL, "default_mode": "stream"}
    if SOURCE_CONFIG_PATH.exists():
        try:
            raw = json.loads(SOURCE_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("stream_url"):
                    cfg["stream_url"] = str(raw["stream_url"]).strip()
                if raw.get("default_mode") in ("stream", "simulator"):
                    cfg["default_mode"] = raw["default_mode"]
        except Exception:
            pass
    return cfg


def save_source_config(stream_url: Optional[str] = None, default_mode: Optional[str] = None) -> dict:
    cfg = load_source_config()
    if stream_url:
        cfg["stream_url"] = stream_url.strip()
    if default_mode in ("stream", "simulator"):
        cfg["default_mode"] = default_mode
    try:
        SOURCE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        SOURCE_CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return cfg


class ConnectionManager:
    def __init__(self) -> None:
        self.clients: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast(self, event: VisionEvent) -> None:
        if not self.clients:
            return
        payload = event.model_dump_json()
        stale: List[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)

    async def broadcast_json(
        self, data: dict, exclude: Optional[WebSocket] = None
    ) -> None:
        if not self.clients:
            return
        payload = json.dumps(data)
        stale: List[WebSocket] = []
        for ws in list(self.clients):
            if exclude is not None and ws is exclude:
                continue
            try:
                await ws.send_text(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)


class MatchStateStore:
    """
    Central match state store (persisted to data/match_state.json) so phone, PC,
    and living-room TV stay 100% live in sync over WebSocket.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.version: int = 0
        self.state: dict = {
            "gameMode": "snooker",
            "players": [],
            "events": [],
            "turnHistory": [],
            "displayOrder": [],
            "nextPlayerId": 1,
            "nextTurnOrder": 1,
            "activePlayerId": None,
            "foulMode": "easy",
            "cameraEnabled": True,
            "snookerState": None,
            "pool8State": None,
        }
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("state"), dict):
                self.state.update(raw["state"])
                self.version = int(raw.get("version", 0))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Spielstand nicht lesbar: {self.path}") from exc

    def commit(self, state: dict) -> int:
        version = self.version + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": version, "state": state}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
        self.version, self.state = version, state
        return version

    def update(self, new_state: dict) -> int:
        allowed = (
            "gameMode",
            "players",
            "events",
            "turnHistory",
            "displayOrder",
            "nextPlayerId",
            "nextTurnOrder",
            "activePlayerId",
            "foulMode",
            "cameraEnabled",
            "snookerState",
            "pool8State",
        )
        state = self.state.copy()
        for k in allowed:
            if k in new_state:
                state[k] = new_state[k]
        return self.commit(state)


ws_manager = ConnectionManager()
viewer_ws_manager = ConnectionManager()
match_store = MatchStateStore(DATA_DIR / "match_state.json")
pipeline = VisionPipeline(storage_path=DATA_DIR / "calibration.json", target_fps=24.0)

_match_live: bool = False
_offline_grace_task: Optional[asyncio.Task] = None


def is_match_live() -> bool:
    return bool(_match_live or len(ws_manager.clients) > 0)


async def _send_live_snapshot_to_viewers() -> None:
    if not viewer_ws_manager.clients:
        return
    with pipeline.frame_lock:
        mode = pipeline.locked_mode or pipeline.tracker.game_mode
        snap = match_message(initial=True, read_only=True)
        snap["state"] = {**snap["state"], "gameMode": mode}
    if pipeline.camera_enabled:
        health_evt = VisionEvent(
            type="health",
            health=pipeline.latest_health,
            message=pipeline.latest_health.message,
        )
        await viewer_ws_manager.broadcast(health_evt)
    await viewer_ws_manager.broadcast_json(snap)
    gm_evt = VisionEvent(
        type="game_mode",
        game_mode=mode,
        message=pipeline.game_mode_report.reason,
    )
    await viewer_ws_manager.broadcast(gm_evt)


async def _on_admin_connected() -> None:
    global _match_live, _offline_grace_task
    if _offline_grace_task is not None and not _offline_grace_task.done():
        _offline_grace_task.cancel()
        _offline_grace_task = None
    was_live = _match_live
    _match_live = True
    if not was_live:
        await _send_live_snapshot_to_viewers()


async def _delayed_match_offline() -> None:
    global _match_live
    grace = float(os.environ.get("ADMIN_OFFLINE_GRACE_SEC", "6.0"))
    try:
        if grace > 0:
            await asyncio.sleep(grace)
    except asyncio.CancelledError:
        return
    if len(ws_manager.clients) == 0:
        _match_live = False
        await viewer_ws_manager.broadcast_json(
            {
                "type": "live_status",
                "match_live": False,
                "camera_enabled": False,
                "viewer_count": len(viewer_ws_manager.clients),
            }
        )


async def _on_admin_disconnected() -> None:
    global _offline_grace_task
    if len(ws_manager.clients) > 0:
        return
    if _offline_grace_task is not None and not _offline_grace_task.done():
        _offline_grace_task.cancel()
    _offline_grace_task = asyncio.create_task(_delayed_match_offline())


def match_message(**extra):
    state = match_store.state
    rack = state.get("rack")
    if rack and rack["mode"] == "snooker" and pipeline.camera_enabled and pipeline.source.mode == "stream":
        # Send a display-only copy. Keep the durable rules independent of visibility.
        pending = set(rack.get("pending", [])) | set(rack.get("offTable", []))
        if session._visibility_rack == rack.get("id"):
            pending.update(session.missing)
        pending = sorted(c for c in pending if rack["remaining"].get(c))
        state = {**state, "rack": {**rack, "pending": pending}}
    return dict(
        type="match_state",
        version=match_store.version,
        state=state,
        server_rules=True,
        review=session.review if "session" in globals() else "",
        game_mode_report=pipeline.game_mode_report.model_dump(),
        camera_enabled=pipeline.camera_enabled,
        match_live=is_match_live(),
        viewer_count=len(viewer_ws_manager.clients),
        **extra,
    )


async def broadcast_event_all(event: VisionEvent) -> None:
    await ws_manager.broadcast(event)
    if not is_match_live():
        return
    if not pipeline.camera_enabled and event.type in ("health", "shot_started", "shot_ended", "shot_cancelled", "ball_potted"):
        return
    await viewer_ws_manager.broadcast(event)


async def broadcast_json_all(data: dict, exclude: Optional[WebSocket] = None) -> None:
    await ws_manager.broadcast_json(data, exclude=exclude)
    if not is_match_live() and data.get("type") == "match_state":
        return
    viewer_data = {**data, "read_only": True} if data.get("type") == "match_state" else data
    await viewer_ws_manager.broadcast_json(viewer_data)


def notify_match():
    loop = pipeline._event_loop
    if loop and not loop.is_closed():
        asyncio.run_coroutine_threadsafe(broadcast_json_all(match_message()), loop)


session = GameSession(pipeline, match_store, notify_match)


def connect_camera(url):
    pipeline.source.use_stream(url)
    pipeline.live_replay = False
    pipeline.reset_yolo_pocket_calibration()
    pipeline.tracker.reset_baseline(reset_inventory=True)
    pipeline._stable_rack = 0
    pipeline._last_frame_shape = None
    if (DATA_DIR / "calibration.json").exists():
        pipeline.calibrator.load()
        pipeline._table_calibrated = True
        cfg = pipeline.calibrator.config
        saved_shape = getattr(cfg, "source_shape", None)
        if saved_shape:
            pipeline._last_frame_shape = tuple(saved_shape)
        pipeline.latest_auto_report = None
    else:
        pipeline._table_calibrated = False
    if session.rack:
        session.restore(reset=True)
    else:
        pipeline.start_auto_game_detection("Kamera verbunden – erkenne Spielmodus …")


def _auto_connect_saved_camera() -> None:
    """Verbindet beim Start mit der gespeicherten Kamera und versucht es bis zu 10 Min. alle 5 s erneut (BillardCam)."""
    import time as _time

    deadline = _time.monotonic() + 600
    while _time.monotonic() < deadline:
        cfg = load_source_config()
        if cfg["default_mode"] != "stream" or not pipeline.camera_enabled:
            return
        if pipeline.source.mode == "stream" and not pipeline.source.last_error:
            return
        candidates = [cfg["stream_url"]]
        for alt in ("http://127.0.0.1:8090/video", DEFAULT_CAMERA_URL):
            if alt not in candidates:
                candidates.append(alt)
        for url in candidates:
            if not url:
                continue
            try:
                with pipeline.frame_lock:
                    connect_camera(url)
                if url != cfg["stream_url"]:
                    save_source_config(stream_url=url, default_mode="stream")
                return
            except Exception as exc:
                pipeline.source.last_error = f"Kamera nicht verfügbar ({exc})"
        _time.sleep(5)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _match_live, _offline_grace_task
    loop = asyncio.get_running_loop()
    _match_live = False
    _offline_grace_task = None
    saved_cam = bool(match_store.state.get("cameraEnabled", True))
    pipeline.camera_enabled = saved_cam
    session.restore(reset=True)
    pipeline.start()
    pipeline.set_event_broadcaster(loop, broadcast_event_all)
    if saved_cam and os.environ.get("VISION_AUTOCONNECT", "1") == "1" and "PYTEST_CURRENT_TEST" not in os.environ:
        threading.Thread(
            target=_auto_connect_saved_camera,
            daemon=True,
            name="auto-connect-camera",
        ).start()
    replay_task = asyncio.create_task(replay.worker())
    yield
    replay_task.cancel()
    await asyncio.gather(replay_task, return_exceptions=True)
    if _recording and not _recording.task.done():
        _recording.stop.set()
        await _recording.task
    pipeline.stop()
    pipeline._event_loop = None


app = FastAPI(title="Snooker Vision Tracker", version="1.0.0", lifespan=lifespan)
app.include_router(replay.router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CornersRequest(BaseModel):
    corners: List[Point2D]


class SampleColorRequest(BaseModel):
    x: float
    y: float
    target: str
    view: str = "raw"


class DetectorRequest(BaseModel):
    backend: DetectorBackend


class GameModeRequest(BaseModel):
    mode: GameModeSelection


class SimResetRequest(BaseModel):
    rack_mode: Optional[GameMode] = None


class SourceRequest(BaseModel):
    mode: str  # simulator | stream | file
    target: Optional[str] = None


class SimShotRequest(BaseModel):
    action: str = "pot"  # pot | miss | foul | double_pot | obstruction
    color: BallColor = "red"
    pocket: PocketId = "top_left"


class OverlayRequest(BaseModel):
    enabled: bool


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


# ---------------- 1-Click Zoom Ball Labeling & RTX 4070 SUPER Training ----------------

CROPS_DIR = DATA_DIR / "dataset" / "crops"
_label_lock = threading.Lock()
_label_undo_stack: List[str] = []
_train_status: dict = {"running": False, "ok": False, "message": "Bereit zum Training."}


class LabelSaveRequest(BaseModel):
    id: str
    label: str


def _load_crop_manifest() -> dict:
    p = CROPS_DIR / "manifest.json"
    if not p.exists():
        return {"processed_frames": [], "items": []}
    return json.loads(p.read_text(encoding="utf-8"))


def _save_crop_manifest(data: dict) -> None:
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    (CROPS_DIR / "manifest.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )


@app.get("/label", response_class=HTMLResponse)
async def label_studio():
    html_path = STATIC_DIR / "label.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/label/extract")
async def label_extract():
    from scripts.extract_ball_crops import extract_crops

    try:
        with _label_lock:
            res = extract_crops()
        return res
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/label/next")
async def label_next():
    with _label_lock:
        data = _load_crop_manifest()
        items = data.get("items", [])
        counts: dict = {}
        labeled = 0
        next_item = None
        remaining = 0
        for it in items:
            lbl = it.get("label")
            if lbl:
                counts[lbl] = counts.get(lbl, 0) + 1
                if lbl != "skip":
                    labeled += 1
            else:
                remaining += 1
                if next_item is None:
                    next_item = it
        return {
            "item": next_item,
            "labeled": labeled,
            "remaining": remaining,
            "total": len(items),
            "class_counts": counts,
        }


@app.post("/api/label/save")
async def label_save(req: LabelSaveRequest):
    with _label_lock:
        data = _load_crop_manifest()
        found = False
        for it in data.get("items", []):
            if it.get("id") == req.id:
                it["label"] = req.label
                found = True
                break
        if not found:
            raise HTTPException(status_code=404, detail="Crop nicht gefunden.")
        _save_crop_manifest(data)
        _label_undo_stack.append(req.id)
        if len(_label_undo_stack) > 50:
            del _label_undo_stack[0]
        return {"ok": True, "id": req.id, "label": req.label}


@app.post("/api/label/undo")
async def label_undo():
    with _label_lock:
        if not _label_undo_stack:
            return {"ok": True, "undone": None}
        last_id = _label_undo_stack.pop()
        data = _load_crop_manifest()
        for it in data.get("items", []):
            if it.get("id") == last_id:
                it["label"] = None
                break
        _save_crop_manifest(data)
        return {"ok": True, "undone": last_id}


@app.get("/api/label/img/{kind}/{filename}")
async def label_img(kind: str, filename: str):
    if kind not in ("img", "ctx"):
        raise HTTPException(status_code=404, detail="Ungültiger Bildtyp.")
    safe = Path(filename).name
    path = CROPS_DIR / kind / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="Bild nicht gefunden.")
    return Response(content=path.read_bytes(), media_type="image/jpeg")


def _run_training_bg() -> None:
    global _train_status
    try:
        from scripts.train_ball_classifier import train_ball_classifier

        _train_status = {
            "running": True,
            "ok": False,
            "message": "Trainiere Custom Kugel-KI auf RTX 4070 SUPER (35 Epochen, 360° Augmentation) …",
        }
        res = train_ball_classifier(epochs=35)
        reloaded = pipeline.detector.ball_cls_nn.reload()
        pipeline.tracker.reset_baseline(reset_inventory=False)
        _train_status = {
            "running": False,
            "ok": True,
            "message": (
                f"✅ Fertig & LIVE aktiviert! Genauigkeit: {res['top1_accuracy']} % "
                f"({res['total_labeled']} gelabelte Kugeln in {len(res['classes'])} Klassen). "
                f"Hot-Reload: {'OK' if reloaded else 'Bitte Server neu starten'}"
            ),
            "result": res,
        }
    except Exception as exc:
        _train_status = {
            "running": False,
            "ok": False,
            "message": f"Training abgebrochen: {exc}",
        }


@app.post("/api/label/train")
async def label_train():
    global _train_status
    if _train_status.get("running"):
        raise HTTPException(status_code=409, detail="Training läuft bereits.")
    _train_status = {"running": True, "ok": False, "message": "Bereite Datensatz vor …"}
    threading.Thread(target=_run_training_bg, daemon=True, name="train-ball-cls").start()
    return {"ok": True, "message": "Training gestartet."}


@app.get("/api/label/train-status")
async def label_train_status():
    return _train_status


# ---------------- Full-Table Semi-Auto Custom YOLO Studio (Snooker RTX 4070 SUPER) ----------------

YOLO_SNOOKER_DIR = DATA_DIR / "yolo_snooker"
YOLO_SNOOKER_META = YOLO_SNOOKER_DIR / "meta.json"
YOLO_SNOOKER_STATUS = YOLO_SNOOKER_DIR / "train_status.json"
_yolo_label_lock = threading.Lock()
_yolo_train_running = False


class YoloBoxItem(BaseModel):
    cls: str
    x: float
    y: float
    r: float = 14.5


class YoloSaveRequest(BaseModel):
    id: str
    boxes: List[YoloBoxItem]
    verified: bool = True


def _frame_numbers(ids) -> dict[str, int]:
    """Append-only registry under _yolo_label_lock. Never reuse a deleted number."""
    path = YOLO_SNOOKER_DIR / "frame_numbers.json"
    numbers = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    new_ids = sorted(set(ids) - numbers.keys())
    if new_ids:
        for number, item_id in enumerate(new_ids, start=max(numbers.values(), default=0) + 1):
            numbers[item_id] = number
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(numbers, indent=2), encoding="utf-8")
        tmp.replace(path)
    return numbers


def _load_yolo_meta() -> dict:
    if not YOLO_SNOOKER_META.exists():
        return {}
    return json.loads(YOLO_SNOOKER_META.read_text(encoding="utf-8"))


def _save_yolo_meta(meta: dict) -> None:
    YOLO_SNOOKER_DIR.mkdir(parents=True, exist_ok=True)
    tmp = YOLO_SNOOKER_META.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(YOLO_SNOOKER_META)


def _read_yolo_train_status() -> dict:
    if YOLO_SNOOKER_STATUS.exists():
        try:
            return json.loads(YOLO_SNOOKER_STATUS.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"state": "idle", "message": "Bereit zum Custom-YOLO-Training.", "progress": 0.0}


@app.get("/yolo-label", response_class=HTMLResponse)
async def yolo_label_studio():
    html_path = STATIC_DIR / "yolo_label.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/yolo-label/img/{filename}")
async def yolo_label_img(filename: str):
    safe = Path(filename).name
    path = YOLO_SNOOKER_DIR / "images" / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="Bild nicht gefunden.")
    return Response(content=path.read_bytes(), media_type="image/jpeg")


@app.get("/api/yolo-label/items")
async def yolo_label_items():
    with _yolo_label_lock:
        meta = _load_yolo_meta()
        items = []
        numbers = _frame_numbers(meta)
        for item_id, item in sorted(meta.items()):
            img_file = YOLO_SNOOKER_DIR / "images" / f"{item_id}.jpg"
            if not img_file.exists():
                continue
            items.append(
                {
                    "id": item_id,
                    "frame_number": numbers[item_id],
                    "game_mode": item.get("game_mode", "snooker"),
                    "image_url": f"/api/yolo-label/img/{item_id}.jpg",
                    "width": item.get("width", 1000),
                    "height": item.get("height", 520),
                    "boxes": item.get("boxes", []),
                    "verified": bool(item.get("verified", False)),
                    "created_at": item.get("created_at", ""),
                }
            )
    return {
        "items": items,
        "custom_yolo_active": pipeline.detector.custom_yolo_snooker.available,
        "pool_colors_loaded": getattr(pipeline.detector.custom_yolo_snooker, "pool_model", None) is not None,
        "snooker_colors_loaded": pipeline.detector.custom_yolo_snooker.color_model is not None,
        "custom_yolo_has_pockets": getattr(pipeline.detector.custom_yolo_snooker, "has_pocket_class", False),
        "train_status": _read_yolo_train_status(),
    }


# Label inference has its own detector: live tracking and pocket history stay untouched.
_inference_lock = threading.Lock()
_relabel_lock = threading.Lock()
_label_model = None
_label_version = None


def _label_balls(frame, pockets=None, *, hard_only=False, game_mode="snooker"):
    from app.calibration import TableCalibrator, label_pockets
    from app.classifier import GlobalBallAssigner
    from app.detector import CustomWarpedYOLODetector

    global _label_model, _label_version
    weights = BASE_DIR / "models" / "yolo_maxim_snooker.pt"
    special = weights.with_name("yolo_pyramid.pt")
    if game_mode == "pyramid" and special.is_file():
        weights = special
    with _inference_lock:
        if not weights.exists():
            return []
        version = weights.stat().st_mtime_ns
        if weights == special:
            version = (game_mode, version)
        if _label_version != version:
            model = CustomWarpedYOLODetector(weights)
            if not model.available:
                raise HTTPException(503, "YOLO-Modell konnte nicht geladen werden.")
            _label_model, _label_version = model, version
        calibration = TableCalibrator(DATA_DIR / "calibration.json")
        if pockets is not None:
            calibration.config.pockets = label_pockets(calibration.config.pockets, pockets)
        if game_mode in ("pyramid", "8ball"):
            balls, _ = _label_model.detect_warped_with_appearances(frame, calibration, game_mode=game_mode)
            if hard_only and not any(b.confidence < .65 or b.radius < 15 for b in balls):
                return []
            if game_mode == "8ball":
                return pool_colors.proposals(balls)
            return [{"cls": b.color, "x": b.x, "y": b.y, "r": b.radius} for b in balls]
        balls, apps = _label_model.detect_warped_with_appearances(frame, calibration)
        # Independent full snooker rack, never the active game's remaining inventory.
        assignments = GlobalBallAssigner("snooker").assign(
            {i: b.class_probs for i, b in enumerate(balls)}, min_slot_prob=0.0
        )
        if hard_only:
            from app.classifier import score_snooker_probs

            # Spend extra work on disagreement checks only during selective capture.
            def uncertain(i, ball):
                if (ball.confidence < .65 or max(ball.class_probs.values(), default=0.) < .7
                        or i not in assignments or assignments[i][0] != ball.color):
                    return True
                classic = score_snooker_probs(apps[i], calibration.config)
                return max(classic, key=classic.get) != ball.color

            if not any(uncertain(i, ball) for i, ball in enumerate(balls)):
                return []
        return [{"cls": assignments[i][0], "x": b.x, "y": b.y, "r": b.radius}
                for i, b in enumerate(balls) if i in assignments]


@app.post("/api/yolo-label/redetect")
def redetect_open(ids: List[str]):
    import cv2
    from datetime import datetime

    if not _relabel_lock.acquire(blocking=False):
        raise HTTPException(409, "Neuerkennung läuft bereits.")
    try:
        if _yolo_train_running:
            raise HTTPException(409, "Bitte erst das Training abschließen.")
        with _yolo_label_lock:
            original = _load_yolo_meta()
        proposals = {}
        for key in dict.fromkeys(ids):
            item = original.get(key)
            if not item or item.get("verified") or Path(key).name != key:
                continue
            frame = cv2.imread(str(YOLO_SNOOKER_DIR / "images" / f"{key}.jpg"))
            if frame is None:
                continue
            pockets = [b for b in item["boxes"] if b["cls"] == "pocket"]
            balls = _label_balls(frame, pockets, game_mode=item.get("game_mode", "snooker"))
            if balls:
                proposals[key] = balls + pockets
        with _yolo_label_lock:
            current = _load_yolo_meta()
            updates = {k: boxes for k, boxes in proposals.items() if current.get(k) == original[k]}
            if updates:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                backup = YOLO_SNOOKER_DIR / "backups"
                backup.mkdir(exist_ok=True)
                (backup / f"before_redetect_{stamp}.json").write_bytes(YOLO_SNOOKER_META.read_bytes())
                for key, boxes in updates.items():
                    current[key]["boxes"] = boxes
                _save_yolo_meta(current)
        return {"updates": updates, "skipped": len(set(ids)) - len(updates)}
    finally:
        _relabel_lock.release()


_sample_history = deque(maxlen=32)


@app.get("/api/yolo-label/sample-state")
async def sample_state():
    with pipeline._lock:
        ended = next((e.event_id for e in pipeline.recent_events if e.type == "shot_ended"), None)
        return {
            "mode": pipeline.source.mode,
            "paused": pipeline.paused or not pipeline.camera_enabled,
            "health": pipeline.latest_health.model_dump(),
            "tracker_state": sampling.sample_phase(pipeline.tracker.state, pipeline.latest_balls),
            "last_shot": ended,
            "priority": sampling.priority_frame(
                pipeline.latest_balls, pipeline.calibrator.config.warped_width,
                pipeline.calibrator.config.warped_height),
        }


@app.post("/api/yolo-label/capture")
async def yolo_label_capture(hard_only: bool = False, sample: str = ''):
    with pipeline._lock:
        mode = pipeline.locked_mode or pipeline.tracker.game_mode
        if sample:
            health = pipeline.latest_health
            expected = {"motion": "SHOT_IN_PROGRESS", "rest": "IDLE"}.get(sample)
            if (pipeline.source.mode != "stream" or pipeline.paused or health.obstructed
                    or health.hand_detected or health.visible_pockets < 6
                    or sampling.sample_phase(pipeline.tracker.state, pipeline.latest_balls) != expected):
                return {"skipped": "Tisch oder Bewegung hat sich geändert"}
        warped = pipeline.latest_warped.copy() if pipeline.latest_warped is not None else None
    if warped is None:
        raise HTTPException(status_code=503, detail="Noch kein Live-Kamerabild verfügbar.")

    return await _save_label_frame(warped, mode, hard_only, sample)


async def _save_label_frame(warped, mode, hard_only, sample, pockets=None):
    import cv2
    import time as _time

    if sample:
        preview = sampling.sample_preview(warped)
        for previous, _ in reversed(_sample_history):
            if sampling.similar_sample(preview, previous):
                return {"skipped": "Gleiche Tischlage"}
    proposed = await asyncio.to_thread(_label_balls, warped, hard_only=hard_only, game_mode=mode)
    if sample and (not proposed or any(sampling.same_layout(proposed, boxes) for _, boxes in _sample_history)):
        return {"skipped": "Keine neue Tischlage"}
    if hard_only:
        if not proposed:
            return {"skipped": "Keine unsichere Kugel"}
        with _yolo_label_lock:
            meta = _load_yolo_meta()
            if meta and sampling.same_layout(proposed, meta[next(reversed(meta))]["boxes"]):
                return {"skipped": "Gleiche Tischlage"}
    wh, ww = warped.shape[:2]
    item_id = f"sn_{_time.time_ns() // 1_000_000}"
    img_dir = YOLO_SNOOKER_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(img_dir / f"{item_id}.jpg"), warped, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
        raise HTTPException(500, "Frame konnte nicht gespeichert werden.")
    for p in pockets if pockets is not None else pipeline.calibrator.config.pockets:
        proposed.append(
            {
                "cls": "pocket",
                "x": round(float(p.x), 1),
                "y": round(float(p.y), 1),
                "r": round(float(p.radius or 21.0), 1),
            }
        )

    entry = {
        "game_mode": mode,
        "width": ww,
        "height": wh,
        "boxes": proposed,
        "verified": False,
        "created_at": _time.strftime("%H:%M:%S"),
    }
    with _yolo_label_lock:
        meta = _load_yolo_meta()
        meta[item_id] = entry
        entry["frame_number"] = _frame_numbers(meta)[item_id]
        _save_yolo_meta(meta)

    if sample:
        _sample_history.append((preview, proposed))

    return {
        "ok": True,
        "item": {
            "id": item_id,
            "image_url": f"/api/yolo-label/img/{item_id}.jpg",
            **entry,
        },
    }


_recording = None


async def _auto_sample(sampler):
    kind = sampler.choose(await sample_state(), time.monotonic())
    if kind:
        return await yolo_label_capture(sample=kind)


@app.post("/api/recording/{action}")
async def recording_control(action: str, request: Request, token: str = "", fps: int = 10,
                            minutes: float = 0, photos: bool = True):
    global _recording
    if (not request.client or request.client.host not in ("127.0.0.1", "::1")
            or request.headers.get("origin") or request.headers.get("X-Billard-Recorder") != "1"):
        raise HTTPException(403, "Nur am Aufnahme-PC verfügbar")
    if action == "finish":
        # The launcher must let OpenCV close the MP4 before terminating the server.
        rec = _recording
        if not rec or rec.task.done():
            return {"state": "idle"}
        rec.stop.set()
        await asyncio.shield(rec.task)
        return rec.status()
    if action == "start":
        if _recording and not _recording.task.done():
            raise HTTPException(409, "Aufnahme läuft bereits. Im Aufnahmefenster mit Strg+C stoppen.")
        if not 1 <= fps <= 30 or not 0 <= minutes <= 1440:
            raise HTTPException(400, "Ungültige Aufnahmedauer oder Bildrate")
        _sample_history.clear()
        rec = _recording = Recording(UPLOAD_DIR, fps, minutes, photos)
        rec.task = asyncio.create_task(rec.run(pipeline, load_source_config()["stream_url"],
                                               ws_manager.broadcast_json, _save_label_frame, _auto_sample, replay.enqueue))
        return dict(token=rec.id, **rec.status())
    rec = _recording
    if not rec or rec.id != token:
        raise HTTPException(404, "Keine passende Aufnahme")
    if action == "stop":
        rec.stop.set()
    elif action != "pulse":
        raise HTTPException(404, "Unbekannte Aktion")
    rec.pulse = time.monotonic()
    return rec.status()


@app.post("/api/yolo-label/save")
async def yolo_label_save(req: YoloSaveRequest):
    with _yolo_label_lock:
        meta = _load_yolo_meta()
        if req.id not in meta:
            raise HTTPException(status_code=404, detail="Bild-ID nicht gefunden.")
        meta[req.id]["boxes"] = [b.model_dump() for b in req.boxes]
        meta[req.id]["verified"] = bool(req.verified)
        _save_yolo_meta(meta)
    return {"ok": True}


class YoloApplyPocketsRequest(BaseModel):
    id: str
    pockets: List[YoloBoxItem]
    window_ms: int = 300_000
    first: Optional[int] = None
    last: Optional[int] = None


def _camera_session(meta, source, window_ms):
    ids = sorted(meta.keys())
    # Group into contiguous camera sessions (gap > window_ms starts a new session)
    sessions: List[List[str]] = []
    prev_ms: Optional[int] = None
    for k in ids:
        try:
            ms = int(k.split("_")[-1])
        except ValueError:
            ms = 0
        if prev_ms is None or (ms - prev_ms) > window_ms:
            sessions.append([])
        sessions[-1].append(k)
        prev_ms = ms
    return next((s for s in sessions if source in s), [source])



@app.post("/api/yolo-label/apply-pockets-session")
async def yolo_label_apply_pockets_session(req: YoloApplyPocketsRequest):
    pockets_clean = [
        {"cls": "pocket", "x": round(float(b.x), 1), "y": round(float(b.y), 1), "r": round(float(b.r), 1)}
        for b in req.pockets
        if b.cls == "pocket"
    ]
    if len(pockets_clean) != 6:
        raise HTTPException(status_code=400, detail="Bitte genau sechs Löcher auswählen.")

    with _yolo_label_lock:
        meta = _load_yolo_meta()
        if req.id not in meta:
            raise HTTPException(status_code=404, detail="Bild-ID nicht gefunden.")
        if (req.first is None) != (req.last is None):
            raise HTTPException(400, "Bitte beide Frame-Nummern angeben.")
        if req.first is not None:
            numbers = _frame_numbers(meta)
            if req.first < 1 or req.last < req.first:
                raise HTTPException(400, "Ungültiger Frame-Bereich.")
            targets = [k for k in meta if req.first <= numbers[k] <= req.last]
            if not targets:
                raise HTTPException(400, "Keine Bilder im angegebenen Bereich.")
        else:
            targets = _camera_session(meta, req.id, req.window_ms)
        mode = meta[req.id].get("game_mode", "snooker")
        targets = [k for k in targets if meta[k].get("game_mode", "snooker") == mode]
        if not targets:
            raise HTTPException(400, "Keine Bilder dieser Spielart im Bereich.")

        from datetime import datetime
        backup = YOLO_SNOOKER_DIR / "backups"
        backup.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        (backup / f"before_pockets_{stamp}.json").write_bytes(YOLO_SNOOKER_META.read_bytes())
        for tid in targets:
            balls = [b for b in meta[tid]["boxes"] if b["cls"] != "pocket"]
            meta[tid]["boxes"] = balls + pockets_clean
        _save_yolo_meta(meta)
    return {"ok": True, "updated_count": len(targets), "updated_ids": targets, "pockets": pockets_clean}


def _run_pocket_autofill_bg() -> None:
    global _yolo_train_running
    import subprocess
    import sys

    try:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_maxim_yolo.py"
        proc = subprocess.run(
            [sys.executable, str(script_path), "--auto-fill-pockets"],
            cwd=str(script_path.parent.parent),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Unbekannter Fehler")[-400:]
            YOLO_SNOOKER_STATUS.write_text(
                json.dumps(
                    {
                        "state": "error",
                        "message": f"Loch-Auto-Fill fehlgeschlagen: {err_tail}",
                        "progress": 0.0,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
    except Exception as exc:
        YOLO_SNOOKER_STATUS.write_text(
            json.dumps(
                {"state": "error", "message": f"Fehler: {exc}", "progress": 0.0},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    finally:
        _yolo_train_running = False


@app.post("/api/yolo-label/auto-pockets")
async def yolo_label_auto_pockets():
    if _relabel_lock.locked():
        raise HTTPException(409, "Neuerkennung läuft noch.")
    global _yolo_train_running
    if _yolo_train_running:
        raise HTTPException(status_code=409, detail="Es läuft bereits ein Training / Auto-Fill.")
    with _yolo_label_lock:
        meta = _load_yolo_meta()
        with_pockets = sum(
            1
            for v in meta.values()
            if sum(1 for b in v.get("boxes", []) if str(b.get("cls", "")).lower() == "pocket") >= 6
        )
        missing_pockets = len(meta) - with_pockets
    if with_pockets < 6:
        raise HTTPException(
            status_code=400,
            detail=f"Bitte zuerst mindestens 6–15 Bilder mit 6 Löchern labeln (aktuell {with_pockets}).",
        )
    if missing_pockets <= 0:
        return {
            "ok": True,
            "status": {
                "state": "done",
                "message": "Alle Bilder haben bereits 6 Löcher – du kannst direkt trainieren!",
                "progress": 100.0,
            },
        }
    _yolo_train_running = True
    YOLO_SNOOKER_DIR.mkdir(parents=True, exist_ok=True)
    init_status = {
        "state": "preparing",
        "message": f"Lerne 6 Löcher aus {with_pockets} Bildern → fülle {missing_pockets} restliche Bilder …",
        "progress": 4.0,
    }
    YOLO_SNOOKER_STATUS.write_text(json.dumps(init_status, indent=2, ensure_ascii=False), encoding="utf-8")
    threading.Thread(target=_run_pocket_autofill_bg, daemon=True, name="autofill-pockets-yolo").start()
    return {"ok": True, "status": init_status}


@app.delete("/api/yolo-label/item/{item_id}")
async def yolo_label_delete(item_id: str):
    safe_id = Path(item_id).name
    with _yolo_label_lock:
        meta = _load_yolo_meta()
        meta.pop(safe_id, None)
        _save_yolo_meta(meta)
        img_path = YOLO_SNOOKER_DIR / "images" / f"{safe_id}.jpg"
        if img_path.exists():
            img_path.unlink()
    return {"ok": True}


def _activate_training(run, decision):
    import shutil
    from app.detector import CustomWarpedYOLODetector
    from app.snooker_colors import SnookerColors

    global _label_version
    messages = []
    errors = decision["errors"]
    for key, name, filename in (("yolo", "YOLO", "yolo_maxim_snooker.pt"),
                                ("colors", "Farb-KI", "snooker_colors.npz")):
        if not decision[key]:
            reason = "Fehler, bisheriges Modell bleibt" if name in errors else "unverändert"
            detail = decision.get("reasons", {}).get(key)
            messages.append(f"{name} {reason}" + (f" ({detail})" if detail else ""))
            continue
        target = BASE_DIR / "models" / filename
        source = run / (filename if key == "yolo" else "candidate.npz")
        try:
            if key == "yolo":
                replacement = CustomWarpedYOLODetector(source)
                if not replacement.available or not replacement.is_universal_ball_model:
                    raise ValueError("Ungültiges YOLO-Modell")
                replacement.weights_path = target
            else:
                if os.getenv("VISION_SNOOKER_COLORS") == "0":
                    raise ValueError("Farb-KI deaktiviert")
                replacement = SnookerColors(source)
            if target.exists():
                shutil.copy2(target, run / ("previous_" + filename))
            staged = target.with_suffix(target.suffix + ".next")
            shutil.copyfile(source, staged)
            with _inference_lock, pipeline.frame_lock:
                det = pipeline.detector.custom_yolo_snooker
                if key == "yolo":
                    replacement.color_model = det.color_model
                staged.replace(target)
                if key == "yolo":
                    pipeline.detector.custom_yolo_snooker = replacement
                else:
                    det.color_model = replacement
                _label_version = None
            messages.append(f"{name} neu aktiv")
        except Exception as exc:
            errors.append(name)
            messages.append(f"{name} unverändert ({exc})")
    return " · ".join(messages)


def _train_pool(run, meta):
    import shutil
    from scripts.train_pool_colors import train
    global _label_version

    models = BASE_DIR / "models"
    report = train(meta, YOLO_SNOOKER_DIR, models, run, DATA_DIR / "calibration.json")
    old, new = report["old"], report["new"]
    accepted = report["accepted"]
    if accepted:
        src = run / "pool_colors.npz"
        target = models / src.name
        model = pool_colors.PoolColors(src)
        if target.exists():
            shutil.copy2(target, run / "previous_pool_colors.npz")
        stage = target.with_suffix(".npz.next")
        shutil.copyfile(src, stage)
        with _inference_lock, pipeline.frame_lock:
            stage.replace(target)
            pipeline.detector.custom_yolo_snooker.pool_model = model
            _label_version = None
    action = "Neue Farb-KI aktiv" if accepted else "Bisherige Erkennung bleibt aktiv"
    message = (f"{action} · {len(report['test'])} Testbilder, {new['balls']} Kugeln · "
               f"Nummer richtig {old['exact']} → {new['exact']} · Gruppe richtig "
               f"{old['groups']} → {new['groups']}")
    if report["skipped"]:
        message += " · Doppelte oder fehlende Labels prüfen in " + ", ".join(map(str, report["skipped"][:10]))
    return dict(state="done", message=message, progress=100, run=run.name, mode="8ball",
                pool_colors_loaded=pipeline.detector.custom_yolo_snooker.pool_model is not None)


def _run_custom_yolo_train_bg(mode="snooker", pool_meta=None) -> None:
    global _yolo_train_running
    import subprocess
    import sys
    from datetime import datetime

    try:
        run = YOLO_SNOOKER_DIR / "training_runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run.mkdir(parents=True)
        if pool_meta is not None:
            status = _train_pool(run, pool_meta)
            return
        with (run / "training.log").open("wb") as log:
            if mode != "snooker":
                subprocess.run([sys.executable, "-u", "scripts/train_variant.py", str(run), mode],
                               cwd=BASE_DIR, stdout=log, stderr=subprocess.STDOUT, check=True,
                               env=dict(os.environ, PYTHONUTF8="1"))
                return
            subprocess.run([sys.executable, "-u", "scripts/train_pair.py", str(run)],
                           cwd=BASE_DIR, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, PYTHONUTF8="1"))
        decision = json.loads((run / "decision.json").read_text())
        message = _activate_training(run, decision)
        status = dict(state="error" if decision["errors"] else "done", message=message,
                      progress=100, run=run.name,
                      snooker_colors_loaded=pipeline.detector.custom_yolo_snooker.color_model is not None)
    except Exception as exc:
        status = dict(state="error", message=f"Training fehlgeschlagen ({exc})", progress=0, mode=mode)
    finally:
        try:
            if "status" in locals():
                YOLO_SNOOKER_STATUS.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
        finally:
            _yolo_train_running = False


@app.post("/api/yolo-label/train")
async def yolo_label_train(mode: str = "snooker", detector_only: bool = False):
    if mode not in ("snooker", "pyramid", "8ball"):
        raise HTTPException(400, "Unbekannte Spielart.")
    if _relabel_lock.locked():
        raise HTTPException(409, "Neuerkennung läuft noch.")
    global _yolo_train_running
    if _yolo_train_running:
        raise HTTPException(status_code=409, detail="Custom-YOLO-Training läuft bereits.")
    with _yolo_label_lock:
        meta = _load_yolo_meta()
        holdout = set(json.loads((BASE_DIR / "scripts" / "holdout.json").read_text()))
        verified_n = sum(1 for k, v in meta.items() if k not in holdout and v.get("game_mode", "snooker") == mode
                         and v.get("verified") and (mode == "snooker" or
                         sum(b["cls"] == "pocket" for b in v["boxes"]) == 6))
    pool_meta = None
    if mode == "8ball" and not detector_only:
        from scripts.train_pool_colors import eligible
        rows, skipped = eligible(meta)
        verified_n = len(rows)
        if verified_n < pool_colors.MIN_FRAMES:
            hint = f" Prüfe Frames {skipped[:8]}." if skipped else ""
            raise HTTPException(400, f"Mindestens {pool_colors.MIN_FRAMES} bestätigte 8-Pool-Bilder "
                                     f"mit eindeutigen Nummern nötig (aktuell {verified_n})." + hint)
        pool_meta = meta
    elif mode != "snooker" and verified_n < 20:
        raise HTTPException(400, f"Mindestens 20 bestätigte Bilder mit sechs Taschen nötig (aktuell {verified_n}).")
    if verified_n < 8:
        raise HTTPException(
            status_code=400,
            detail=f"Mindestens 8 bestätigte Bilder benötigt (aktuell {verified_n}). Empfohlen: 25–40!",
        )
    _yolo_train_running = True
    YOLO_SNOOKER_DIR.mkdir(parents=True, exist_ok=True)
    init_status = {
        "state": "preparing",
        "mode": mode,
        "message": (f"Teste 8-Pool-Farb-KI mit {verified_n} Bildern …" if pool_meta is not None else
                    f"Starte YOLO und Farb-KI ({verified_n} Bilder)…" if mode == "snooker"
                    else f"Trainiere und teste {mode} ({verified_n} Bilder)…"),
        "progress": 3.0,
    }
    YOLO_SNOOKER_STATUS.write_text(
        json.dumps(init_status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    threading.Thread(target=_run_custom_yolo_train_bg, args=(mode, pool_meta), daemon=True, name="train-maxim-yolo").start()
    return {"ok": True, "status": init_status}


@app.get("/api/yolo-label/train-status")
async def yolo_label_train_status():
    return _read_yolo_train_status()


@app.get("/api/state")
async def get_state():
    data = pipeline.get_state_dict()
    data["review"] = session.review
    data["connected_clients"] = len(ws_manager.clients)
    data["saved_stream_url"] = load_source_config().get("stream_url", DEFAULT_CAMERA_URL)
    return data


@app.get("/api/match-state")
async def get_match_state():
    return {"version": match_store.version, "state": match_store.state}


@app.post("/api/auto-detect")
async def auto_detect():
    with pipeline.frame_lock:
        if pipeline.tracker.state != "IDLE":
            raise HTTPException(409, "Erst den Stoß abschließen")
        report = pipeline.run_auto_detect()
    return report.model_dump()


@app.post("/api/calibration/corners")
async def update_corners(req: CornersRequest):
    try:
        with pipeline.frame_lock:
            cfg = pipeline.set_corners(req.corners)
        return {"ok": True, "calibration": cfg.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/calibration/sample-color")
async def sample_color(req: SampleColorRequest):
    try:
        with pipeline.frame_lock:
            cfg = pipeline.sample_color(req.x, req.y, req.target, view=req.view)
        return {"ok": True, "target": req.target, "calibration": cfg.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/detector")
async def switch_detector(req: DetectorRequest):
    try:
        with pipeline.frame_lock:
            info = pipeline.set_detector_backend(req.backend)
        return {"ok": True, "detector": info}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/game-mode")
async def switch_game_mode(req: GameModeRequest):
    rep = pipeline.set_game_mode(req.mode)
    return {"ok": True, "game_mode": rep.model_dump()}


@app.post("/api/rack/lock")
async def lock_rack():
    with pipeline.frame_lock:
        if pipeline.source.mode == "stream" and pipeline.source.last_error:
            raise HTTPException(409, "Kein gültiges Kamerabild")
        if pipeline._stable_rack < 8 or pipeline.source.mode == "file":
            raise HTTPException(409, "Bitte auf eine stabile, freie Tischansicht warten")
        try:
            session.lock(pipeline.tracker._current_stable_counts())
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
    return {"ok": True, "rack": session.rack}


@app.post("/api/calibration/reset")
async def reset_calibration():
    with pipeline.frame_lock:
        if session.rack:
            raise HTTPException(409, "Kalibrierung während eines Spiels nur gezielt anpassen")
        cfg = pipeline.calibrator.reset_defaults()
        pipeline._table_calibrated = False
        pipeline.tracker.reset_baseline()
    return {"ok": True, "calibration": cfg.model_dump()}


@app.post("/api/overlay")
async def toggle_overlay(req: OverlayRequest):
    pipeline.show_overlay = req.enabled
    return {"ok": True, "show_overlay": pipeline.show_overlay}


@app.post("/api/crop")
async def toggle_crop(req: OverlayRequest):
    pipeline.crop_to_table = req.enabled
    return {"ok": True, "crop_to_table": pipeline.crop_to_table}


@app.post("/api/pause")
async def toggle_pause(req: OverlayRequest):
    with pipeline.frame_lock:
        paused = pipeline.set_paused(req.enabled)
        if not paused:
            session.review = ""
    return {"ok": True, "paused": paused}


@app.get("/api/videos")
async def list_sample_videos():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p.name
        for p in UPLOAD_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm")
    )
    return {"videos": files}


@app.post("/api/source")
def switch_source(req: SourceRequest):
    with pipeline.frame_lock:
        return _switch_source(req)


def _switch_source(req):
    try:
        if req.mode == "simulator":
            pipeline.tracker.reset_baseline(reset_inventory=True)
            pipeline.live_replay = False
            pipeline.source.use_simulator()
            report = pipeline.run_auto_detect()
            return {"ok": True, "mode": "simulator", "auto_detect": report.model_dump()}
        if req.mode == "stream":
            target_url = (req.target or "").strip() or load_source_config().get("stream_url", "")
            if not target_url:
                raise ValueError("Bitte eine Kamera-URL (z. B. http://192.168.x.x:8080/mjpeg) oder '0' eingeben.")
            connect_camera(target_url)
            save_source_config(stream_url=target_url, default_mode="stream")
            return {"ok": True, "mode": "stream", "target": target_url}
        if req.mode == "file":
            if not req.target:
                raise ValueError("Bitte einen Dateipfad angeben.")
            candidate = Path(req.target.strip())
            if not candidate.exists():
                in_uploads = UPLOAD_DIR / candidate.name
                if in_uploads.exists():
                    candidate = in_uploads
            pipeline.source.use_file(str(candidate))
            pipeline.tracker.reset_baseline(reset_inventory=True)
            pipeline.live_replay = candidate.name.startswith("maxim_live_match_")
            if pipeline.live_replay:
                pipeline.calibrator.load()
                pipeline._last_frame_shape = None
                pipeline._table_calibrated = True
                return {"ok": True, "mode": "file", "target": candidate.name}
            pipeline.tracker.reset_baseline()
            report = pipeline.run_auto_detect()
            return {"ok": True, "mode": "file", "target": candidate.name, "auto_detect": report.model_dump()}
        raise ValueError(f"Unbekannter Modus: {req.mode}")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/upload-video")
async def upload_video(file: UploadFile = File(...)):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "test_video.mp4").name
    dest = UPLOAD_DIR / safe_name
    content = await file.read()
    dest.write_bytes(content)
    try:
        result = await asyncio.to_thread(switch_source, SourceRequest(mode="file", target=str(dest)))
        return {**result, "file": safe_name}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/simulator/shot")
async def simulator_shot(req: SimShotRequest):
    if pipeline.source.mode != "simulator":
        raise HTTPException(status_code=400, detail="Simulator ist aktuell nicht aktiv.")
    sim = pipeline.source.simulator
    if req.action == "pot":
        res = sim.shoot_pot(req.color, req.pocket)
    elif req.action == "miss":
        res = sim.shoot_miss()
    elif req.action == "foul":
        res = sim.shoot_foul_white(req.pocket)
    elif req.action == "double_pot":
        res = sim.shoot_double_pot()
    elif req.action == "obstruction":
        res = sim.trigger_obstruction(2.5)
    else:
        raise HTTPException(status_code=400, detail=f"Unbekannte Aktion: {req.action}")
    return {"ok": True, "result": res}


@app.post("/api/simulator/reset")
async def simulator_reset(req: Optional[SimResetRequest] = None):
    rack_mode = req.rack_mode if req else None
    pipeline.source.simulator.reset_rack(mode=rack_mode)
    if pipeline.can_detect_mode:
        pipeline._needs_game_mode_detect = True
    pipeline.reset_baseline("Simulator-Rack zurückgesetzt", reset_inventory=True)
    return {"ok": True, "rack_mode": pipeline.source.simulator.rack_mode}


@app.post("/api/baseline/reset")
async def reset_baseline():
    pipeline.reset_baseline("Tisch-Zustand neu eingelesen")
    return {"ok": True}


async def _mjpeg_generator(view: str):
    while True:
        jpg = await asyncio.to_thread(pipeline.get_jpeg, view)
        if jpg is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
        await asyncio.sleep(0.045)


@app.get("/api/snapshot/{view}")
async def snapshot_frame(view: str):
    """Returns a single clean JPEG snapshot (zero extra phone Wi-Fi load) for dataset recording & debugging."""
    if view not in ("raw_clean", "warped_clean"):
        raise HTTPException(404, "Ungültige Ansicht")
    if pipeline.source.mode == "stream" and (pipeline._stale or not pipeline.camera_enabled):
        raise HTTPException(503, "Kamerabild unterbrochen")
    data = await asyncio.to_thread(pipeline.get_jpeg, view)
    if not data:
        raise HTTPException(503, "Noch kein Bild verfügbar")
    return Response(content=data, media_type="image/jpeg")


@app.get("/stream/{view}")
async def video_stream(view: str):
    if view not in ("warped", "raw", "raw_full"):
        raise HTTPException(status_code=404, detail="View muss 'warped', 'raw' oder 'raw_full' sein.")
    return StreamingResponse(
        _mjpeg_generator(view),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    await _on_admin_connected()
    # Immediately send current table health & shared match state so every device joins live in sync
    try:
        initial = VisionEvent(
            type="health",
            health=pipeline.latest_health,
            message=pipeline.latest_health.message,
        )
        await ws.send_text(initial.model_dump_json())
        # Snapshot mode and rack together, including during camera reconnects.
        with pipeline.frame_lock:
            mode = pipeline.locked_mode or pipeline.tracker.game_mode
            snapshot = match_message(initial=True)
            snapshot["state"] = {**snapshot["state"], "gameMode": mode}
        await ws.send_json(snapshot)
        if _recording and not _recording.task.done():
            await ws.send_json(_recording.status())
        gm_evt = VisionEvent(
            type="game_mode",
            game_mode=mode,
            message=pipeline.game_mode_report.reason,
        )
        await ws.send_text(gm_evt.model_dump_json())
        if pipeline.paused:
            pause_evt = VisionEvent(
                type="pause_state",
                game_mode=pipeline.tracker.game_mode,
                is_foul=True,
                message="Kamera pausiert (Hand / Ball-in-Hand)",
            )
            await ws.send_text(pause_evt.model_dump_json())

        while True:
            raw_msg = await ws.receive_text()
            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue
            action = msg.get("action")
            if action == "reset_baseline":
                pipeline.reset_baseline("Baseline nach Undo neu eingelesen")
            elif action == "set_camera_enabled":
                want_cam = bool(msg.get("enabled", True))
                with pipeline.frame_lock:
                    pipeline.set_camera_enabled(want_cam)
                    state = deepcopy(match_store.state)
                    state["cameraEnabled"] = want_cam
                    if not want_cam:
                        session.review = ""
                        if state.get("rack") and not state.get("events"):
                            state.pop("rack", None)
                        pipeline.tracker.reset_baseline(reset_inventory=True)
                    match_store.commit(state)
                    if want_cam:
                        if (
                            pipeline.source.mode != "stream"
                            and os.environ.get("VISION_AUTOCONNECT", "1") == "1"
                            and "PYTEST_CURRENT_TEST" not in os.environ
                        ):
                            threading.Thread(
                                target=_auto_connect_saved_camera,
                                daemon=True,
                                name="auto-connect-camera",
                            ).start()
                        if not session.rack:
                            pipeline.start_auto_game_detection("Kamera aktiviert – erkenne Spielmodus …")
                await broadcast_json_all(match_message())
            elif action == "set_game_mode":
                req_mode = msg.get("mode")
                if req_mode in ("auto", "snooker", "8ball", "pyramid"):
                    with pipeline.frame_lock:
                        if not pipeline.camera_enabled and session.rack and not match_store.state.get("events"):
                            state = deepcopy(match_store.state)
                            state.pop("rack", None)
                            match_store.commit(state)
                        if not session.rack:
                            pipeline.tracker.reset_baseline(reset_inventory=True)
                        rep = pipeline.set_game_mode(req_mode)
                        if not session.rack and req_mode != "auto":
                            match_store.update({"gameMode": rep.active})
                    if not session.rack and not pipeline.camera_enabled:
                        await broadcast_json_all(match_message())
            elif action == "set_paused":
                had_review = False
                with pipeline.frame_lock:
                    pipeline.set_paused(bool(msg.get("paused", False)))
                    if not pipeline.paused and session.review:
                        session.review = ""
                        had_review = True
                if had_review:
                    await broadcast_json_all(match_message())
            elif action == "lock_rack":
                try:
                    await lock_rack()
                except HTTPException as exc:
                    await ws.send_json(match_message(error=exc.detail))
            elif action in ("manual_shot", "undo_turn", "sync_match", "respot_confirm"):
                error = None
                reset_rack = bool(msg.get("reset_rack", False))
                try:
                    with pipeline.frame_lock:
                        if session.rack and "version" not in msg and not reset_rack:
                            raise ValueError("Bitte Scoreboard neu laden")
                        if msg.get("version", match_store.version) != match_store.version:
                            raise ValueError("Spielstand wurde geändert. Bitte erneut versuchen.")
                        if action == "undo_turn":
                            session.undo()
                        elif action == "manual_shot":
                            ball = msg.get("ball")
                            session.score(new_id("manual"), [{"ball": ball}] if ball else [],
                                          shooter=msg.get("shooter"))
                        elif action == "respot_confirm" and session.rack:
                            state = deepcopy(match_store.state)
                            state["rack"]["pending"] = []
                            if state.get("snookerState"):
                                state["snookerState"]["pendingRespots"] = []
                            session.commit(state, reset=True)
                        elif action == "sync_match":
                            incoming = msg.get("state")
                            if not isinstance(incoming, dict) or msg.get("shot_id"):
                                raise ValueError("Kamerastöße werden am Server gewertet")
                            if reset_rack:
                                if "version" not in msg and session.rack:
                                    raise ValueError("Bitte Scoreboard neu laden")
                                state = match_store.state.copy()
                                state.pop("rack", None)
                                state.update({k: incoming[k] for k in state if k in incoming})
                                match_store.commit(state)
                                session.review = ""
                                if pipeline.paused:
                                    pipeline.set_paused(False)
                                if pipeline.camera_enabled:
                                    pipeline.start_auto_game_detection("Neues Spiel – erkenne Spielmodus …")
                                else:
                                    pipeline.tracker.reset_baseline(reset_inventory=True)
                                    cur_mode = state.get("gameMode", "snooker")
                                    if cur_mode in ("snooker", "8ball", "pyramid"):
                                        pipeline.set_game_mode(cur_mode)
                            else:
                                if session.rack and pipeline.camera_enabled and not session.rack.get("manual"):
                                    if session.rack["mode"] == "8ball" and isinstance(incoming.get("pool8State"), dict):
                                        pool = deepcopy(match_store.state["pool8State"])
                                        change = incoming["pool8State"]
                                        for a, b in zip(pool["teams"], change.get("teams", [])):
                                            a["name"] = str(b.get("name", a["name"]))[:60]
                                        if change.get("activeTeamIdx") in (0, 1):
                                            pool["activeTeamIdx"] = change["activeTeamIdx"]
                                        incoming["pool8State"] = pool
                                    else:
                                        incoming.pop("pool8State", None)
                                    for key in ("events", "turnHistory", "snookerState", "gameMode"):
                                        incoming.pop(key, None)
                                match_store.update(incoming)
                except (ValueError, KeyError) as exc:
                    error = str(exc)
                if error:
                    await ws.send_json(match_message(error=error))
                elif action == "sync_match":
                    await broadcast_json_all(match_message(sender_id=msg.get("sender_id"),
                        reset_rack=reset_rack), exclude=ws if "version" not in msg else None)
            elif action == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
        await _on_admin_disconnected()
    except Exception:
        ws_manager.disconnect(ws)
        await _on_admin_disconnected()
