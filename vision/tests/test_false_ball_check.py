"""Game-facing regression tests for the Snooker model comparison."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from app.calibration import TableCalibrator
from app.models import DetectedBall, TableHealth
from scripts.false_ball_check import affects_game, check_extras


def _ball(colour, x, confidence=.99):
    return DetectedBall(color=colour, x=x, y=250, radius=14,
                        confidence=confidence, class_probs={colour: confidence})


def test_setup_and_midgame_noise_are_checked_separately():
    cfg = TableCalibrator().config
    image = np.zeros((520, 1000, 3), dtype=np.uint8)
    rack = {"white": 1, "red": 2, "brown": 1}
    clean = [_ball(c, x) for c, x in zip(("white", "red", "red", "brown"), (90, 200, 320, 570))]
    extra = (image, clean + [_ball("pink", 760)], None, TableHealth(), {4})
    plain = (image, clean, None, TableHealth(), set())
    assert affects_game([extra] * 36, cfg, rack)
    # Even a one-frame delay at initial rack lock is treated conservatively.
    assert affects_game([extra] + [plain] * 48, cfg, rack)
    assert not affects_game([plain] * 36 + [extra] + [plain] * 12, cfg, rack)
    # A missing real ball or multiple unexplained positions must never be waived.
    assert check_extras(None, None, image, clean, {0: "white", 1: "red"}, [{}]*2) == 2
    assert check_extras(None, None, image, clean, {0: "white", 1: "red", 2: "red"}, [{}]*4) == 1


def test_replacement_warning_is_counted_even_if_endpoints_match():
    cfg = TableCalibrator().config
    image = np.zeros((520, 1000, 3), dtype=np.uint8)
    rack = {"white": 1, "red": 2, "brown": 1, "pink": 1}
    balls = [_ball("white", 110), _ball("red", 310), _ball("red", 450), _ball("brown", 680)]
    plain = (image, balls, None, TableHealth(), set())
    ghost = (image, balls + [_ball("pink", 840)], None, TableHealth(), {4})
    assert affects_game([plain]*35 + [ghost]*15 + [plain]*35, cfg, rack, pending="pink")


def test_only_replayed_false_positives_can_be_discounted(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_pair import select
    current = dict(images={"cam": dict(balls=10, assigned=10, raw=9, pockets=5,
                                       false_balls=0, live_false_balls=0, false_pockets=0, cue_errors=0)},
                   video={"left": dict(black=3, blue=4, false_black=0, longest_gap=2)})
    trial = deepcopy(current)
    trial["images"]["cam"]["false_balls"] = 1
    assert select(dict(installed=current, yolo=trial)) == (False, False)
    trial["video"]["left"]["black"] += 1
    assert select(dict(installed=current, yolo=trial)) == (True, False)
    trial["images"]["cam"]["live_false_balls"] = 1
    assert select(dict(installed=current, yolo=trial)) == (False, False)
    del trial["images"]["cam"]["live_false_balls"]
    assert select(dict(installed=current, yolo=trial)) == (False, False)
