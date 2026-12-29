import asyncio
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.auto_capture_yolo_frames import ShotSampler


def test_sampler_motion_settle_and_missed_short_shot():
    sampler = ShotSampler()
    state = dict(mode="stream", tracker_state="IDLE", health=dict(visible_pockets=6))
    assert sampler.choose(state, 0) is None
    assert sampler.choose(state, .5) == "rest"
    state["tracker_state"] = "SHOT_IN_PROGRESS"
    assert sampler.choose(state, 1) is None
    assert sampler.choose(state, 1.8) == "motion"
    assert sampler.choose(state, 2) is None
    state["tracker_state"] = "SETTLING"
    assert sampler.choose(state, 2.2) is None
    state["tracker_state"] = "IDLE"
    state["health"]["hand_detected"] = True
    assert sampler.choose(state, 3) is None
    state["health"]["hand_detected"] = False
    assert sampler.choose(state, 3.5) is None
    assert sampler.choose(state, 4) == "rest"
    state["last_shot"] = "short"
    assert sampler.choose(state, 4.1) is None
    assert sampler.choose(state, 4.6) == "rest"
    assert sampler.choose(state, 5) is None


def test_sampler_deduplicates_and_preserves_manual_capture(tmp_path, monkeypatch):
    from app import server
    from app.models import DetectedBall, TableHealth
    pipe = server.pipeline
    monkeypatch.setattr(server, "YOLO_SNOOKER_DIR", tmp_path)
    monkeypatch.setattr(server, "YOLO_SNOOKER_META", tmp_path / "meta.json")
    monkeypatch.setattr(server, "_sample_history", deque(maxlen=32))
    monkeypatch.setattr(pipe, "latest_health", TableHealth())
    monkeypatch.setattr(pipe, "paused", False)
    monkeypatch.setattr(pipe, "source", SimpleNamespace(mode="stream"))
    monkeypatch.setattr(pipe.tracker, "state", "IDLE")
    frame = np.full((520, 1000, 3), 60, np.uint8)
    monkeypatch.setattr(pipe, "latest_warped", frame)
    monkeypatch.setattr(server, "_label_balls", lambda *a, **k: [dict(cls="blue", x=x, y=90, r=14)])
    for x, expected in [(75, True), (75, False), (107, True), (75, False)]:
        frame.fill(60)
        cv2.circle(frame, (x, 90), 14, (65, 24, 16), -1)
        result = asyncio.run(server.yolo_label_capture(sample="rest"))
        assert bool(result.get("ok")) == expected
    assert asyncio.run(server.yolo_label_capture(sample="motion"))["skipped"]
    monkeypatch.setattr(pipe, "latest_balls", [DetectedBall(x=75, y=90, radius=14, color="blue", confidence=.9, vx=4, vy=0)])
    assert asyncio.run(server.sample_state())["tracker_state"] == "SHOT_IN_PROGRESS"
    assert asyncio.run(server.yolo_label_capture(sample="rest"))["skipped"]
    assert asyncio.run(server.yolo_label_capture())["ok"]
