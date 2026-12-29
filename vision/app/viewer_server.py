"""
Dedicated strictly Read-Only Public Spectator Server (default port 8766).

Security & privacy guarantee:
- Exposes ONLY read-only spectator endpoints (/health, /api/viewer/state, /stream/viewer, /ws/viewer).
- Zero write/admin endpoints exist on this FastAPI app (no calibration, no YOLO Studio, no POST/DELETE).
- Any non-ping message received on /ws/viewer is rejected and can NEVER mutate match_store or pipeline.
- Privacy gate: when NO local match is active (is_match_live() is False), no scores/players or camera frames
  are served; when local mode is switched to "Manuell (ohne Kamera)" (pipeline.camera_enabled is False),
  /stream/viewer returns HTTP 403 and drops any active stream immediately while live scores keep syncing.
- Safe to expose via Cloudflare Quick Tunnel for https://billard.maxim.tk/scoreboard.
"""

from __future__ import annotations

import asyncio
import json

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.models import VisionEvent
from app.server import (
    broadcast_json_all,
    is_match_live,
    match_message,
    pipeline,
    viewer_ws_manager,
)

MAX_VIEWERS = 30

viewer_app = FastAPI(title="Snooker Live Viewer (Read-Only)", version="1.1.0")

viewer_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["*"],
)


def _camera_stream_allowed() -> bool:
    return is_match_live() and bool(pipeline.camera_enabled)


async def _viewer_mjpeg_generator(view: str):
    """Broadcast camera stream throttled to ~10 FPS; stops immediately if match ends or camera is disabled."""
    while _camera_stream_allowed():
        jpg = await asyncio.to_thread(pipeline.get_jpeg, view)
        if jpg is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
        await asyncio.sleep(0.10)


@viewer_app.get("/health")
async def viewer_health():
    live = is_match_live()
    return {
        "ok": True,
        "live": live,
        "match_live": live,
        "camera_enabled": bool(pipeline.camera_enabled) if live else False,
        "read_only": True,
        "viewers": len(viewer_ws_manager.clients),
        "fps": pipeline.fps_measured if (live and pipeline.camera_enabled) else 0.0,
    }


@viewer_app.get("/api/viewer/state")
async def viewer_state():
    live = is_match_live()
    if not live:
        return {
            "live": False,
            "match_live": False,
            "camera_enabled": False,
            "read_only": True,
            "viewers": len(viewer_ws_manager.clients),
        }
    with pipeline.frame_lock:
        mode = pipeline.locked_mode or pipeline.tracker.game_mode
        snap = match_message(initial=True, read_only=True)
        snap["state"] = {**snap["state"], "gameMode": mode}
    return {
        "live": True,
        "match_live": True,
        "camera_enabled": bool(pipeline.camera_enabled),
        "read_only": True,
        "viewers": len(viewer_ws_manager.clients),
        "fps": pipeline.fps_measured if pipeline.camera_enabled else 0.0,
        "paused": pipeline.paused,
        "ball_count": len(pipeline.latest_balls) if pipeline.camera_enabled else 0,
        "health": pipeline.latest_health.model_dump() if pipeline.camera_enabled else None,
        "game_mode": pipeline.game_mode_report.model_dump(),
        "match": snap,
    }


@viewer_app.get("/stream/viewer")
async def viewer_stream(view: str = "raw"):
    if view not in ("raw", "warped"):
        raise HTTPException(404, "View muss 'raw' oder 'warped' sein.")
    if not _camera_stream_allowed():
        raise HTTPException(403, "Kamera-Stream aktuell nicht freigegeben (kein Spiel oder manueller Modus).")
    return StreamingResponse(
        _viewer_mjpeg_generator(view),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


async def _broadcast_viewer_count() -> None:
    await broadcast_json_all(
        {"type": "viewer_count", "count": len(viewer_ws_manager.clients)}
    )


@viewer_app.websocket("/ws/viewer")
async def viewer_websocket(ws: WebSocket):
    if len(viewer_ws_manager.clients) >= MAX_VIEWERS:
        await ws.close(code=1013)
        return
    await viewer_ws_manager.connect(ws)
    try:
        if is_match_live():
            if pipeline.camera_enabled:
                initial = VisionEvent(
                    type="health",
                    health=pipeline.latest_health,
                    message=pipeline.latest_health.message,
                )
                await ws.send_text(initial.model_dump_json())
            with pipeline.frame_lock:
                mode = pipeline.locked_mode or pipeline.tracker.game_mode
                snapshot = match_message(initial=True, read_only=True)
                snapshot["state"] = {**snapshot["state"], "gameMode": mode}
            await ws.send_json(snapshot)
            gm_evt = VisionEvent(
                type="game_mode",
                game_mode=mode,
                message=pipeline.game_mode_report.reason,
            )
            await ws.send_text(gm_evt.model_dump_json())
            if pipeline.paused and pipeline.camera_enabled:
                pause_evt = VisionEvent(
                    type="pause_state",
                    game_mode=mode,
                    is_foul=True,
                    message="Kamera kurz pausiert",
                )
                await ws.send_text(pause_evt.model_dump_json())
        else:
            await ws.send_json(
                {
                    "type": "live_status",
                    "match_live": False,
                    "camera_enabled": False,
                    "viewer_count": len(viewer_ws_manager.clients),
                }
            )
        await _broadcast_viewer_count()

        while True:
            raw_msg = await ws.receive_text()
            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue
            if msg.get("action") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
            else:
                # Strictly read-only: reject every mutation attempt silently/politely!
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "viewer_rejected",
                            "message": "Zuschauer-Modus: nur Ansicht erlaubt",
                        }
                    )
                )
    except WebSocketDisconnect:
        viewer_ws_manager.disconnect(ws)
        await _broadcast_viewer_count()
    except Exception:
        viewer_ws_manager.disconnect(ws)
        await _broadcast_viewer_count()
