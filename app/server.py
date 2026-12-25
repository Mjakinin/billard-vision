from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Set

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from app.models import BallColor, DetectorBackend, GameMode, GameModeSelection, PocketId, Point2D, VisionEvent
from app.pipeline import VisionPipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
SOURCE_CONFIG_PATH = DATA_DIR / "source_config.json"
DEFAULT_CAMERA_URL = "http://192.168.0.83:8080/mjpeg"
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
            "snookerState": None,
            "pool8State": None,
        }
        self._synced_shot_ids: Set[str] = set()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("state"), dict):
                self.state.update(raw["state"])
                self.version = int(raw.get("version", 0))
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"version": self.version, "state": self.state}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def update(self, new_state: dict, shot_id: Optional[str] = None) -> Optional[int]:
        if not isinstance(new_state, dict):
            return None
        if shot_id:
            if shot_id in self._synced_shot_ids:
                return None
            self._synced_shot_ids.add(shot_id)
            if len(self._synced_shot_ids) > 200:
                self._synced_shot_ids = set(list(self._synced_shot_ids)[-100:])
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
            "snookerState",
            "pool8State",
        )
        for k in allowed:
            if k in new_state:
                self.state[k] = new_state[k]
        self.version += 1
        self._save()
        return self.version


ws_manager = ConnectionManager()
match_store = MatchStateStore(DATA_DIR / "match_state.json")
pipeline = VisionPipeline(storage_path=DATA_DIR / "calibration.json", target_fps=24.0)


def _auto_connect_saved_camera() -> None:
    cfg = load_source_config()
    url = cfg.get("stream_url", "").strip()
    if cfg.get("default_mode", "stream") != "stream" or not url:
        return
    try:
        has_saved_cal = (DATA_DIR / "calibration.json").exists()
        pipeline.source.use_stream(url)
        pipeline.tracker.reset_baseline()
        # Reload saved real-table calibration right after switching off boot-time simulator
        # so simulator 1280x720 corners never clobber the user's saved corners/pockets!
        if has_saved_cal:
            pipeline.calibrator.load()
            pipeline._table_calibrated = True
            import time as _t

            for _ in range(15):
                if pipeline.latest_raw is not None and pipeline.latest_raw.shape != (720, 1280, 3):
                    break
                _t.sleep(0.1)
            if pipeline.latest_raw is not None:
                warped = pipeline.calibrator.warp(pipeline.latest_raw)
                vis, _ = pipeline.calibrator._inspect_pockets(pipeline.latest_raw.shape, warped)
                if vis == 6:
                    return
        res = pipeline.run_auto_detect()
        # If auto-detect failed (e.g. room light currently off during server restart), restore
        # saved real-table calibration so it snaps back to 6/6 immediately when light turns on!
        if has_saved_cal and (not res or not res.get("ok")):
            pipeline.calibrator.load()
            pipeline._table_calibrated = True
    except Exception:
        # Keep simulator fallback active cleanly when phone camera is currently turned off
        pipeline.source.last_error = f"Kamera ({url}) offline – Simulator aktiv"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop = asyncio.get_running_loop()
    pipeline.set_event_broadcaster(loop, ws_manager.broadcast)
    pipeline.start()
    if "PYTEST_CURRENT_TEST" not in os.environ:
        threading.Thread(
            target=_auto_connect_saved_camera,
            daemon=True,
            name="auto-connect-camera",
        ).start()
    yield
    pipeline.stop()


app = FastAPI(title="Snooker Vision Tracker", version="1.0.0", lifespan=lifespan)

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


def _load_yolo_meta() -> dict:
    if not YOLO_SNOOKER_META.exists():
        return {}
    return json.loads(YOLO_SNOOKER_META.read_text(encoding="utf-8"))


def _save_yolo_meta(meta: dict) -> None:
    YOLO_SNOOKER_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_SNOOKER_META.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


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
        for item_id, item in sorted(meta.items()):
            img_file = YOLO_SNOOKER_DIR / "images" / f"{item_id}.jpg"
            if not img_file.exists():
                continue
            items.append(
                {
                    "id": item_id,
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
        "train_status": _read_yolo_train_status(),
    }


@app.post("/api/yolo-label/capture")
async def yolo_label_capture():
    import cv2
    import time as _time

    with pipeline._lock:
        warped = pipeline.latest_warped.copy() if pipeline.latest_warped is not None else None
        balls = list(pipeline.latest_balls)
    if warped is None:
        raise HTTPException(status_code=503, detail="Noch kein Live-Kamerabild verfügbar.")

    valid_classes = {"white", "red", "yellow", "green", "brown", "blue", "pink", "black"}
    item_id = f"sn_{int(_time.time() * 1000)}"
    img_dir = YOLO_SNOOKER_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_dir / f"{item_id}.jpg"), warped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    wh, ww = warped.shape[:2]
    proposed = []
    for b in balls:
        cls_id = b.color if b.color in valid_classes else "red"
        proposed.append(
            {
                "cls": cls_id,
                "x": round(float(b.x), 1),
                "y": round(float(b.y), 1),
                "r": round(float(b.radius or 14.5), 1),
            }
        )

    entry = {
        "width": ww,
        "height": wh,
        "boxes": proposed,
        "verified": False,
        "created_at": _time.strftime("%H:%M:%S"),
    }
    with _yolo_label_lock:
        meta = _load_yolo_meta()
        meta[item_id] = entry
        _save_yolo_meta(meta)

    return {
        "ok": True,
        "item": {
            "id": item_id,
            "image_url": f"/api/yolo-label/img/{item_id}.jpg",
            **entry,
        },
    }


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


def _run_custom_yolo_train_bg() -> None:
    global _yolo_train_running
    import subprocess
    import sys

    try:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_maxim_yolo.py"
        proc = subprocess.run(
            [sys.executable, str(script_path), "--epochs", "80"],
            cwd=str(script_path.parent.parent),
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            reloaded = pipeline.detector.custom_yolo_snooker.reload()
            pipeline.tracker.reset_baseline(reset_inventory=False)
            st = _read_yolo_train_status()
            if reloaded:
                st["message"] = st.get("message", "Fertig!") + " (Hot-Reload OK ✅)"
                YOLO_SNOOKER_STATUS.write_text(
                    json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8"
                )
        else:
            err_tail = (proc.stderr or proc.stdout or "Unbekannter Fehler")[-400:]
            YOLO_SNOOKER_STATUS.write_text(
                json.dumps(
                    {
                        "state": "error",
                        "message": f"Training fehlgeschlagen: {err_tail}",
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


@app.post("/api/yolo-label/train")
async def yolo_label_train():
    global _yolo_train_running
    if _yolo_train_running:
        raise HTTPException(status_code=409, detail="Custom-YOLO-Training läuft bereits.")
    with _yolo_label_lock:
        meta = _load_yolo_meta()
        verified_n = sum(1 for v in meta.values() if v.get("verified"))
    if verified_n < 8:
        raise HTTPException(
            status_code=400,
            detail=f"Mindestens 8 bestätigte Bilder benötigt (aktuell {verified_n}). Empfohlen: 25–40!",
        )
    _yolo_train_running = True
    YOLO_SNOOKER_DIR.mkdir(parents=True, exist_ok=True)
    init_status = {
        "state": "preparing",
        "message": f"Starte Custom-YOLO-Training auf RTX 4070 SUPER ({verified_n} Bilder)…",
        "progress": 3.0,
    }
    YOLO_SNOOKER_STATUS.write_text(
        json.dumps(init_status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    threading.Thread(target=_run_custom_yolo_train_bg, daemon=True, name="train-maxim-yolo").start()
    return {"ok": True, "status": init_status}


@app.get("/api/yolo-label/train-status")
async def yolo_label_train_status():
    return _read_yolo_train_status()


@app.get("/api/state")
async def get_state():
    data = pipeline.get_state_dict()
    data["connected_clients"] = len(ws_manager.clients)
    data["saved_stream_url"] = load_source_config().get("stream_url", DEFAULT_CAMERA_URL)
    return data


@app.get("/api/match-state")
async def get_match_state():
    return {"version": match_store.version, "state": match_store.state}


@app.post("/api/auto-detect")
async def auto_detect():
    report = pipeline.run_auto_detect()
    return report.model_dump()


@app.post("/api/calibration/corners")
async def update_corners(req: CornersRequest):
    try:
        cfg = pipeline.set_corners(req.corners)
        return {"ok": True, "calibration": cfg.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/calibration/sample-color")
async def sample_color(req: SampleColorRequest):
    try:
        cfg = pipeline.sample_color(req.x, req.y, req.target, view=req.view)
        return {"ok": True, "target": req.target, "calibration": cfg.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/detector")
async def switch_detector(req: DetectorRequest):
    try:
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
    pipeline.reset_baseline("Rack eingeloggt (Ausschlussprinzip zurückgesetzt)", reset_inventory=True)
    return {"ok": True, "game_mode": pipeline.game_mode_report.model_dump()}


@app.post("/api/calibration/reset")
async def reset_calibration():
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
    paused = pipeline.set_paused(req.enabled)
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
async def switch_source(req: SourceRequest):
    try:
        if req.mode == "simulator":
            pipeline.source.use_simulator()
            pipeline.tracker.reset_baseline()
            report = pipeline.run_auto_detect()
            return {"ok": True, "mode": "simulator", "auto_detect": report.model_dump()}
        if req.mode == "stream":
            target_url = (req.target or "").strip() or load_source_config().get("stream_url", "")
            if not target_url:
                raise ValueError("Bitte eine Kamera-URL (z. B. http://192.168.x.x:8080/mjpeg) oder '0' eingeben.")
            pipeline.source.use_stream(target_url)
            save_source_config(stream_url=target_url, default_mode="stream")
            pipeline.tracker.reset_baseline()
            report = pipeline.run_auto_detect()
            return {"ok": True, "mode": "stream", "target": target_url, "auto_detect": report.model_dump()}
        if req.mode == "file":
            if not req.target:
                raise ValueError("Bitte einen Dateipfad angeben.")
            candidate = Path(req.target.strip())
            if not candidate.exists():
                in_uploads = UPLOAD_DIR / candidate.name
                if in_uploads.exists():
                    candidate = in_uploads
            pipeline.source.use_file(str(candidate))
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
        pipeline.source.use_file(str(dest))
        pipeline.tracker.reset_baseline()
        report = pipeline.run_auto_detect()
        return {"ok": True, "file": safe_name, "auto_detect": report.model_dump()}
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
    if pipeline.game_mode_selection == "auto":
        pipeline._needs_game_mode_detect = True
    pipeline.reset_baseline("Simulator-Rack zurückgesetzt", reset_inventory=True)
    return {"ok": True, "rack_mode": pipeline.source.simulator.rack_mode}


@app.post("/api/baseline/reset")
async def reset_baseline():
    pipeline.reset_baseline("Tisch-Zustand neu eingelesen")
    return {"ok": True}


async def _mjpeg_generator(view: str):
    while True:
        jpg = pipeline.get_jpeg(view)
        if jpg is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
        await asyncio.sleep(0.045)


@app.get("/api/snapshot/{view}")
async def snapshot_frame(view: str):
    """Returns a single clean JPEG snapshot (zero extra phone Wi-Fi load) for dataset recording & debugging."""
    import cv2

    with pipeline._lock:
        if view == "raw_clean":
            frame = pipeline.latest_raw
        elif view == "warped_clean":
            frame = pipeline.latest_warped
        else:
            raise HTTPException(status_code=404, detail="View muss 'raw_clean' oder 'warped_clean' sein.")
        if frame is None:
            raise HTTPException(status_code=503, detail="Noch kein Frame verfügbar.")
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise HTTPException(status_code=500, detail="JPEG-Encoding fehlgeschlagen.")
        return Response(content=buf.tobytes(), media_type="image/jpeg")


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
    # Immediately send current table health & shared match state so every device joins live in sync
    try:
        initial = VisionEvent(
            type="health",
            health=pipeline.latest_health,
            message=pipeline.latest_health.message,
        )
        await ws.send_text(initial.model_dump_json())
        # Keep stored match state's gameMode aligned with live vision tracker before syncing newly joined devices!
        synced_state = dict(match_store.state)
        synced_state["gameMode"] = pipeline.tracker.game_mode
        await ws.send_text(
            json.dumps(
                {
                    "type": "match_state",
                    "version": match_store.version,
                    "state": synced_state,
                    "initial": True,
                }
            )
        )
        gm_evt = VisionEvent(
            type="game_mode",
            game_mode=pipeline.tracker.game_mode,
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
            elif action == "set_game_mode":
                req_mode = msg.get("mode")
                if req_mode in ("auto", "snooker", "8ball", "pyramid"):
                    pipeline.set_game_mode(req_mode)
            elif action == "set_paused":
                pipeline.set_paused(bool(msg.get("paused", False)))
            elif action == "sync_match":
                reset_rack = bool(msg.get("reset_rack", False))
                shot_id = msg.get("shot_id")
                sender_id = msg.get("sender_id")
                if reset_rack:
                    if pipeline.game_mode_selection == "auto":
                        pipeline._needs_game_mode_detect = True
                    pipeline.reset_baseline(
                        "Neues Spiel gestartet – Rack & Inventar zurückgesetzt",
                        reset_inventory=True,
                    )
                ver = match_store.update(msg.get("state"), shot_id=shot_id)
                if ver is not None:
                    await ws_manager.broadcast_json(
                        {
                            "type": "match_state",
                            "version": ver,
                            "state": match_store.state,
                            "sender_id": sender_id,
                            "reset_rack": reset_rack,
                        },
                        exclude=ws,
                    )
            elif action == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)
