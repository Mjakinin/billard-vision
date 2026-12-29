import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from app.calibration import TableCalibrator
from app.detector import CustomWarpedYOLODetector
from app.models import DetectedBall
from app.snooker_colors import COLORS, SnookerColors, crop


def test_color_head_batch_and_shape(tmp_path):
    path = tmp_path / "snooker_colors.npz"
    params = dict(colors=COLORS, mix=.8, w1=np.zeros((15, 32)), b1=np.zeros(32),
                  w2=np.zeros((32, 8)), b2=np.arange(8))
    np.savez(path, **params)
    patch = crop(np.full((64, 64, 3), 120, np.uint8), 1, 1, 14)
    scores = SnookerColors(path).predict([patch, patch])
    assert scores.shape == (2, 8)
    np.testing.assert_allclose(scores.sum(axis=1), 1)
    assert scores[0].argmax() == 7
    params["colors"] = COLORS[::-1]
    np.savez(path, **params)
    with pytest.raises(ValueError):
        SnookerColors(path)


def test_optional_head_and_mode_isolation(tmp_path, monkeypatch):
    import ultralytics
    from ultralytics.engine.results import Boxes
    import torch

    weights = tmp_path / "detector.pt"
    weights.touch()
    boxes = torch.tensor([[180, 190, 210, 220, .95, 0]])
    result = Boxes(boxes, (520, 1000))
    fake = SimpleNamespace(names={0: "ball", 1: "pocket"}, predict=lambda *a, **k: [SimpleNamespace(boxes=result)])
    monkeypatch.setattr(ultralytics, "YOLO", lambda _: fake)
    monkeypatch.delenv("VISION_SNOOKER_COLORS", raising=False)
    det = CustomWarpedYOLODetector(weights)
    assert det.available and det.color_model is None
    (tmp_path / "snooker_colors.npz").write_bytes(b"broken")
    assert det.reload() and det.color_model is None

    frame = np.full((520, 1000, 3), 100, np.uint8)
    cal = TableCalibrator(None)

    def detect(mode):
        balls, _ = det.detect_warped_with_appearances(frame, cal, game_mode=mode)
        return balls[0]

    baseline = {mode: detect(mode) for mode in ("8ball", "pyramid")}
    det.color_model = SimpleNamespace(mix=1., predict=lambda _: np.eye(8)[[COLORS.index("blue")]])
    assert detect("snooker").color == "blue"
    assert all(detect(mode) == ball for mode, ball in baseline.items())

    # Beyond the nominal edge, only a strong, full ball on the table side can survive.
    cal.config.pockets = [cal.config.pockets[0].model_copy(update=dict(x=514, y=499, radius=20))]
    def near_pocket(x, y, confidence=.9, mode="snooker"):
        boxes[0, :5] = torch.tensor([x-15, y-15, x+15, y+15, confidence])
        return det.detect_warped_with_appearances(frame, cal, game_mode=mode)[0]

    assert near_pocket(498, 485)
    assert not near_pocket(498, 485, .6)
    assert not near_pocket(514, 495)
    assert not near_pocket(540, 506)
    assert not near_pocket(498, 485, mode="8ball")
    assert not near_pocket(498, 485, mode="pyramid")


def test_selective_capture_respects_manual_and_skips_duplicates(tmp_path, monkeypatch):
    from app import server

    monkeypatch.setattr(server, "YOLO_SNOOKER_DIR", tmp_path)
    monkeypatch.setattr(server, "YOLO_SNOOKER_META", tmp_path / "meta.json")
    monkeypatch.setattr(server.pipeline, "latest_warped", np.zeros((520, 1000, 3), np.uint8))
    weights = tmp_path / "models" / "yolo_maxim_snooker.pt"
    weights.parent.mkdir()
    weights.touch()
    monkeypatch.setattr(server, "BASE_DIR", tmp_path)
    ball = DetectedBall(x=120, y=130, radius=14, confidence=.99, color="red", class_probs={"red": 1.})
    detector = SimpleNamespace(detect_warped_with_appearances=lambda *_: ([ball], [None]))
    monkeypatch.setattr(server, "_label_model", detector)
    monkeypatch.setattr(server, "_label_version", weights.stat().st_mtime_ns)
    monkeypatch.setattr("app.classifier.score_snooker_probs", lambda *_: {"red": .99})
    assert asyncio.run(server.yolo_label_capture(hard_only=True))["skipped"]
    assert asyncio.run(server.yolo_label_capture())["ok"]
    ball.confidence = .5
    assert asyncio.run(server.yolo_label_capture(hard_only=True))["skipped"]
    ball.x += 20
    assert asyncio.run(server.yolo_label_capture(hard_only=True))["ok"]
    assert len(server._load_yolo_meta()) == 2


def test_snooker_cue_recovery_needs_a_second_stable_color():
    from app.tracker import BallTrack, ShotAndPocketTracker

    tracker = ShotAndPocketTracker()
    cue = BallTrack(1, 130, 457, 15, is_locked=True, assigned_color="pink",
                    belief={"pink": .99, "white": .01},
                    last_obs_probs={"white": .88, "pink": .07, "red": .05})
    tracker.tracks[1] = cue
    for _ in range(6):
        tracker._run_global_exclusion_assignment()
    assert cue.stable_color == "pink"

    pink = BallTrack(2, 334, 132, 15, is_locked=True, assigned_color="red",
                     belief={"red": .98, "pink": .02},
                     last_obs_probs={"pink": .98, "red": .02})
    tracker.tracks[2] = pink
    for _ in range(5):
        tracker._run_global_exclusion_assignment(shot_active=True)
    for _ in range(2):
        tracker._run_global_exclusion_assignment()
    assert cue.stable_color == "pink"
    tracker._run_global_exclusion_assignment()
    assert (cue.stable_color, pink.stable_color) == ("white", "pink")
