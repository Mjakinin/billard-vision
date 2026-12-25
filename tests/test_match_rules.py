from copy import deepcopy
from pathlib import Path
import threading

import cv2

import numpy as np
import pytest

from app.game.rules import COLOURS, apply_shot, points, start_rack, undo
from app.classifier import GlobalBallAssigner
from app.models import GAME_INVENTORIES


def game(mode="snooker", **overrides):
    state = dict(players=[dict(id=i, name=str(i), turnOrder=i) for i in (1, 2)],
                 activePlayerId=1, events=[], turnHistory=[], foulMode="easy",
                 pool8State=None, snookerState=None)
    start_rack(state, mode, dict(GAME_INVENTORIES[mode], **overrides))
    return state


def play(state, *balls):
    return apply_shot(state, str(len(state["turnHistory"])), [dict(ball=b) for b in balls])


def respot(s):
    s["rack"]["pending"] = []
    s["snookerState"]["pendingRespots"] = []


def test_maximum_break_and_last_colour():
    state = game()
    for remaining in reversed(range(15)):
        state, _ = play(state, "red")
        assert state["rack"]["remaining"]["red"] == remaining
        state, d = play(state, "black")
        assert not d.foul and state["rack"]["pending"] == ["black"]
        assert state["rack"]["remaining"]["black"] == 1
        respot(state)
    for c in COLOURS:
        state, d = play(state, c)
        assert not d.foul and state["rack"]["remaining"][c] == 0
    assert points(state, 1) == 147 and len(state["turnHistory"]) == 36
    with pytest.raises(ValueError):
        play(state)


def test_partial_rack_and_undo():
    s = game(red=11)
    t, _ = play(s, "red", "red")
    assert t["rack"]["remaining"]["red"] == 9
    assert t["snookerState"]["expected"] == "color"
    assert undo(t) == s
    with pytest.raises(ValueError):
        apply_shot(t, "0", [])


def test_snooker_foul_and_tied_black():
    s = game(red=1)
    t, d = play(s, "red", "white", "pink")
    assert d.foul and t["activePlayerId"] == 2
    assert set(t["rack"]["pending"]) == {"white", "pink"}
    assert points(t, 1) == -1
    t["foulMode"] = "hard"
    assert points(t, 1) == -4
    respot(t)
    t, d = play(t, "green")
    assert d.foul and t["rack"]["pending"] == ["green"]
    q = game(red=0, **{c: 0 for c in COLOURS[:-1]})
    q["events"].append(dict(type="pot", playerId=2, ball="black", gameMode="snooker"))
    t, d = play(q, "black")
    assert t["rack"]["pending"] == ["black"] and t["snookerState"]["endgameIdx"] == 5


def test_pool_house_rules():
    s, d = play(game("8ball"), "solid_2")
    assert s["pool8State"]["teams"][0]["group"] == "solid"
    t, d = play(s, "solid_3", "stripe_9")
    assert d.foul and t["pool8State"]["activeTeamIdx"] == 1
    assert undo(t) == s
    t, d = play(t, "eight_8")
    assert d.foul and t["pool8State"]["winnerTeamIdx"] == 0
    for i in (1, 3, 4, 5, 6, 7):
        s, _ = play(s, "solid_" + str(i))
    assert play(s, "eight_8")[0]["pool8State"]["winnerTeamIdx"] == 0
    assert play(s, "eight_8", "white")[0]["pool8State"]["winnerTeamIdx"] == 1


def test_pyramid_inventory():
    s = game("pyramid")
    t, d = play(s, "pyramid_cue", "pyramid_white")
    assert not d.foul and not d.switch
    assert sum(t["rack"]["remaining"].values()) == 14
    assert undo(t) == s


def test_no_overflow_or_potted_revival():
    a = GlobalBallAssigner()
    a.lock({"red": 2, "black": 1})
    a.mark_potted("red")
    b = a.assign({1: {"red": .99}, 2: {"black": .98}, 3: {"black": .91}, 4: {"red": .9}})
    assert set(b) == {1, 2}
    assert not a.assign({1: {"pink": .99}})
    assert not a.assign({1: {"black": .99}}, temporarily_excluded={"black": 1})


def test_api_is_isolated():
    from app.server import DATA_DIR
    assert DATA_DIR.resolve() != Path("data").resolve()


def test_blank_screen_and_menu_do_not_recalibrate():
    from app.pipeline import VisionPipeline
    pipe = VisionPipeline()
    pipe.source.mode = "stream"
    pipe._table_calibrated = True
    pipe.tracker.assigner.lock({"red": 11, "white": 1})
    pipe._last_frame_shape = (720, 1280)
    cfg = deepcopy(pipe.calibrator.config)
    pipe.calibrator.auto_detect_table = lambda *a, **k: pytest.fail("live geometry changed")
    for shape in [(720, 1280), (512, 512), (1080, 1920)]:
        pipe.source._publish_frame(np.full((*shape, 3), 60, np.uint8))
        assert pipe.source.fresh_frame()
        assert pipe.step_once() == []
        assert not pipe.source.fresh_frame()
        assert pipe.latest_health.obstructed
        assert pipe.tracker.assigner.remaining["red"] == 11
        assert pipe.calibrator.config == cfg

def test_live_cue_ends_next_to_previous_red_position():
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker
    tr = ShotAndPocketTracker()
    tr.require_cue = True
    tr.assigner.lock({"white": 1, "red": 2})
    cfg = TableCalibrator().config
    image = np.zeros((520, 1000, 3), np.uint8)
    def ball(col, x, y):
        return DetectedBall(color=col, x=x, y=y, radius=11, confidence=.99,
                            class_probs={col: .995}, white_ratio=.9 if col == "white" else .01)
    path = [(772, 428)] * 12 + [(778,428), (784,428), (789,427), (822,426),
        (844,425), (864,425), (885,424), (901,423), (910,418)] + [(912,417)] * 20
    events = []
    for i, (x, y) in enumerate(path):
        balls = [ball("white", x, y), ball("red", 809, 444),
                 ball("red", 919, 426) if x < 901 else ball("red", 921, 437)]
        events.extend(tr.update(image, balls, cfg, TableHealth(), frame_time=i / 20)[1])
    assert [e.type for e in events] == ["shot_started", "shot_ended"]
    assert events[-1].switch_turn


def test_duplicate_phone_jpegs_never_confirm_a_rack(monkeypatch):
    from app.pipeline import VisionPipeline
    pipe = VisionPipeline()
    src = pipe.source
    src.mode = "stream"
    src._grab_thread = threading.current_thread()
    now = [10.0]
    monkeypatch.setattr("app.video_source.time.monotonic", lambda: now[0])
    image = np.zeros((128, 128, 3), np.uint8)
    jpg = cv2.imencode(".jpg", image)[1].tobytes()
    src._publish_jpeg(jpg)
    assert src.fresh_frame()
    src.read_frame()
    pipe.tracker.assigner.lock({"red": 10, "white": 1})
    pipe._stable_rack = 9
    for _ in range(3):
        now[0] += 1.0
        src._publish_jpeg(jpg)
        assert not src.fresh_frame()
    pipe._mark_stale()
    assert pipe._stable_rack == 0 and pipe.latest_health.obstructed
    assert pipe.tracker.assigner.remaining["red"] == 10
    src._publish_jpeg(cv2.imencode(".jpg", 255 - image)[1].tobytes())
    assert src.fresh_frame() and not src.last_error


def test_camera_requires_confirmed_inventory_and_recovers_after_restart(tmp_path):
    from app.game.session import GameSession
    from app.pipeline import VisionPipeline
    from app.server import MatchStateStore
    path = tmp_path / "test.json"
    pipe = VisionPipeline()
    pipe.source.mode = "stream"
    session = GameSession(pipe, MatchStateStore(path), lambda: None)
    with pytest.raises(ValueError):
        session.score("early", [{"ball": "red"}])
    session.lock(dict(GAME_INVENTORIES["snooker"], red=10))
    session.score("first", [{"ball": "red"}])
    second = VisionPipeline()
    session = GameSession(second, MatchStateStore(path), lambda: None)
    session.restore()
    assert second.tracker.assigner.remaining["red"] == 9
    assert session.store.state["snookerState"]["expected"] == "color"
    session.undo()
    assert second.tracker.assigner.remaining["red"] == 10
    assert not session.store.state["events"]


@pytest.mark.parametrize("scenario", ["stroke", "arm", "cue_in_hand", "camera_shift", "respot", "missing"])
def test_hidden_stroke_after_yellow(scenario):
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker
    tr = ShotAndPocketTracker()
    tr.require_cue = True
    tr.external_rules = True
    tr.assigner.lock(dict(GAME_INVENTORIES["snooker"], red=10))
    cfg = TableCalibrator().config
    image = np.zeros((520, 1000, 3), np.uint8)
    before = [("white", 159, 66), ("yellow", 724, 329), ("green", 559, 254),
              ("black", 429, 146), ("brown", 728, 182), ("blue", 478, 359), ("pink", 272, 176)]
    before += [("red", x, y) for x, y in [(747, 234), (738, 151), (797, 451), (436, 189),
               (253, 270), (229, 297), (264, 303), (236, 280), (265, 284), (249, 294)]]
    after = before.copy()
    if scenario in ("stroke", "cue_in_hand"):
        after[0] = ("white", 232, 266)
    if scenario == "stroke":
        after[-6:] = [("red", x, y) for x, y in [(266, 266), (209, 415), (269, 307),
                                                  (239, 284), (263, 284), (249, 300)]]
    if scenario == "missing":
        after.pop()
    if scenario == "camera_shift":
        after = [(c, x + 51, y) for c, x, y in before]
    if scenario == "respot":
        tr._pending_respots.add("yellow")
        before.pop(1)
    events = []
    for i in range(108):
        blocked = 15 <= i < 69
        positions = [] if blocked else before if i < 15 else after
        balls = [DetectedBall(color=c, x=x, y=y, radius=11, confidence=.99,
                              class_probs={c: .99}, white_ratio=.48 if c == "white" else .01)
                 for c, x, y in positions]
        health = TableHealth(obstructed=blocked, hand_detected=blocked)
        events.extend(tr.update(image, balls, cfg, health, frame_time=i / 18)[1])
    if scenario == "stroke":
        assert [e.type for e in events] == ["shot_started", "shot_ended"]
        assert events[-1].switch_turn and not events[-1].potted_count
        assert next(x for c, x, _ in tr._shot_start_positions if c == "white") == pytest.approx(159)
    elif scenario == "missing":
        assert len(events) == 1 and events[0].requires_review
    else:
        assert all(e.type == "ball_respotted" for e in events)
    assert tr.assigner.remaining["red"] == 10
