from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.models import DetectedBall
from app.photo_sampling import priority_frame
from app.snooker_edges import dark_edge_example
from scripts.auto_capture_yolo_frames import ShotSampler
from scripts.edge_replay import score_clip


def test_edge_priority_respects_hands_and_rate_limit():
    black = DetectedBall(x=65, y=79, color="black", radius=14, confidence=.98)
    white = black.model_copy(update={"color": "white", "x": 85})
    assert priority_frame([black, white], 1000, 520)
    assert not priority_frame([black], 1000, 520)
    assert priority_frame([black.model_copy(update={"confidence": .2})], 1000, 520)
    sampler = ShotSampler()
    state = dict(mode="stream", tracker_state="IDLE", health=dict(visible_pockets=6))
    assert sampler.choose(state, 0) is None
    assert sampler.choose(state, .5) == "rest"
    assert sampler.choose(state, 2) is None
    state["priority"] = True
    assert sampler.choose(state, 2) == "rest"
    assert sampler.choose(state, 2.5) is None
    state["health"]["hand_detected"] = True
    assert sampler.choose(state, 4) is None


def test_edge_export_only_augments_selected_training_data(tmp_path, monkeypatch):
    from scripts import train_maxim_yolo as train
    import json
    data = tmp_path / "input"
    images = data / "images"
    images.mkdir(parents=True)
    export = tmp_path / "export"
    monkeypatch.setattr(train, "META_PATH", data / "meta.json")
    monkeypatch.setattr(train, "EXPORT_DIR", export)
    monkeypatch.setattr(train, "DATA_DIR", data)
    boxes = [dict(cls="black", x=75, y=80, r=14), dict(cls="white", x=103, y=80, r=14)]
    assert dark_edge_example(boxes, 1000, 520)
    assert not dark_edge_example([boxes[0]], 1000, 520)
    meta = {}
    for i in range(12):
        key = f"sn_{i:03}"
        meta[key] = dict(width=1000, height=520, boxes=boxes, verified=True)
        assert cv2.imwrite(str(images / (key + ".jpg")), np.full((520, 1000, 3), 60, np.uint8))
    train.META_PATH.write_text(json.dumps(meta))
    (data / "frame_numbers.json").write_text(json.dumps({k: i+211 for i,k in enumerate(meta)}))
    with pytest.raises(RuntimeError):
        train.build_yolo_dataset()
    (data / "frame_numbers.json").write_text(json.dumps({k: i+201 for i,k in enumerate(meta)}))
    _, count, val, _ = train.build_yolo_dataset()
    assert count == 18 and val == 2
    assert not list((export / "images/val").glob("*_edge.jpg"))
    assert not list(export.rglob("sn_011*"))
    assert not list(images.glob("*_edge.jpg"))
    for label in (export / "labels/train").glob("*_edge.txt"):
        assert label.read_bytes() == label.with_name(label.name.replace("_edge", "")).read_bytes()


def test_replay_counts_gaps_and_phantoms():
    black = SimpleNamespace(color="black", x=65, y=79)
    frames = [[black], [], [], [black], []]
    result = score_clip(frames, (65, 79), None)
    assert result == dict(black=2, blue=0, false_black=0, longest_gap=2)
    assert score_clip(frames, None, None)["false_black"] == 2


def test_strict_approval_by_camera_and_video(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_pair import select
    base = dict(images={"cam": dict(balls=5, assigned=4, raw=4, pockets=6,
                                    false_balls=0, false_pockets=0, cue_errors=0)},
                video={"left": dict(black=3, blue=4, false_black=0, longest_gap=2)})
    trial = deepcopy(base)
    results = dict(installed=base, yolo=trial)
    assert select(results) == (False, False)
    trial["video"]["left"]["black"] += 1
    assert select(results) == (True, False)
    trial["images"]["cam"]["false_pockets"] += 1
    assert select(results) == (False, False)
    results["colors"] = deepcopy(base)
    results["colors"]["images"]["cam"]["raw"] += 1
    assert select(results) == (False, True)
    trial["images"]["cam"]["false_pockets"] = 0
    results["combined"] = deepcopy(trial)
    results["combined"]["images"]["cam"]["raw"] += 1
    assert select(results) == (True, True)
    results["combined"]["video"]["left"]["false_black"] += 1
    assert select(results) == (True, False)


def test_saved_decision_explains_rejection_and_tie(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_pair
    from app import server
    base = dict(images={"cam": dict(balls=5, assigned=4, raw=4, pockets=6,
                                    false_balls=0, false_pockets=0, cue_errors=0)},
                video={"left": dict(black=3, blue=4, false_black=0, longest_gap=2)})
    worse = deepcopy(base)
    worse["images"]["cam"]["false_balls"] += 1
    outputs = iter([base, worse, base, worse])
    monkeypatch.setattr(train_pair.colors, "dataset", lambda: {})
    monkeypatch.setattr(train_pair, "measure", lambda *args: next(outputs))
    decision = train_pair.validate(tmp_path, "detector", "head", [])
    assert not decision["yolo"] and not decision["colors"]
    message = server._activate_training(tmp_path, decision)
    assert "Videotest" in message and "Gleichstand" in message
