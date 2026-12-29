from types import SimpleNamespace

import numpy as np

from app.calibration import TableCalibrator
from app.game.session import GameSession
from app.models import DetectedBall, TableHealth
from app.tracker import ShotAndPocketTracker
from scripts.false_ball_check import _MemoryStore


def make_session():
    tracker = ShotAndPocketTracker(game_mode="pyramid")
    tracker.require_cue = True
    pipe = SimpleNamespace(tracker=tracker, camera_enabled=True, paused=False,
                           source=SimpleNamespace(mode="stream"),
                           game_mode_selection="pyramid", _stable_rack=32)
    return GameSession(pipe, _MemoryStore(), lambda: None)


def test_partial_triangle_waits_but_spread_game_can_start():
    session = make_session()
    counts = dict(pyramid_white=13, pyramid_cue=1)
    pts = [("pyramid_white", 215+20*(i%4), 210+20*(i//4)) for i in range(13)]
    session.tracker._current_positions = lambda: pts
    session.auto_lock(counts)
    assert not session.rack
    assert "13/15" in session.play_signal(TableHealth(), counts)[1]
    pts[0] = ("pyramid_white", 560, 220)
    session.auto_lock(counts)
    assert session.rack["remaining"]["pyramid_white"] == 13


def test_foul_requires_stable_extra_white_and_does_not_score_insertion(tmp_path):
    session = make_session()
    tr = session.tracker
    cfg = TableCalibrator(tmp_path / "table.json").config
    image = np.zeros((cfg.warped_height, cfg.warped_width, 3), dtype=np.uint8)
    session.lock(dict(pyramid_white=3, pyramid_cue=0))
    def frame(xs, hand=False):
        balls = [DetectedBall(color="pyramid_white", confidence=.98, radius=18, x=x, y=250,
                              class_probs={"pyramid_white": .99, "pyramid_cue": .01}) for x in xs]
        health = TableHealth(hand_detected=hand)
        events = tr.update(image, balls, cfg, health)[1]
        return session.observe(events) if events else []

    for _ in range(12):
        frame([250, 450])
    session.score("direct", [{"ball": "pyramid_white", "is_foul": True}], "camera")
    for x in [450]*10 + [480, 530, 570, 610] + [610]*12:
        assert not frame([250, x])
    assert session.play_signal(TableHealth(), tr._current_stable_counts())[0] == "stop"
    for _ in range(3):
        assert not frame([250, 610, 780])
    for _ in range(8):
        assert not frame([250, 610, 780], hand=True)
    assert session.rack["pending"] == ["pyramid_white"]
    events = [ev.type for _ in range(18) for ev in frame([250, 610, 780])]
    assert events == ["ball_respotted"]
    assert session.rack["pending"] == []
    assert len(session.rack["positions"]) == 3
    assert tr._baseline_counts == {"pyramid_white": 3}
    assert len(session.store.state["turnHistory"]) == 1
