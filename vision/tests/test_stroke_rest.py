"""Regression cases for short strokes and stationary endpoint identity."""
import numpy as np
import pytest

from app.calibration import TableCalibrator
from app.models import DetectedBall, TableHealth
from app.tracker import BallTrack, ShotAndPocketTracker


@pytest.mark.parametrize("respot", [False, True])
@pytest.mark.parametrize("missing", [0, 2])
@pytest.mark.parametrize("hand", [False, True])
def test_fast_stroke_with_bridge_hand_or_recent_colour_return(respot, missing, hand):
    cfg = TableCalibrator().config
    image = np.zeros((520, 1000, 3), np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    if hand:
        mask[210:270, 840:900] = 255
    t = ShotAndPocketTracker()
    t.require_cue = True
    t.assigner.lock(dict(white=1, red=1, yellow=int(respot)))
    if respot:
        t._pending_respots.add("yellow")
    events = []
    for i in range(-14, 28):
        balls = [DetectedBall(color=c, x=x, y=240, radius=14, confidence=.99, class_probs={c: .99})
                 for c, x in [("red", 100), ("white", 780 if i < 0 else 250)]
                 if c == "red" or not 0 <= i < missing]
        if respot and i >= -5:
            balls.append(DetectedBall(color="yellow", x=490, y=240, radius=14, confidence=.99,
                                      class_probs={"yellow": .99}))
        covered = hand and i <= 3
        _, ev = t.update(image, balls, cfg, TableHealth(hand_detected=covered),
                         mask if covered else np.zeros_like(mask), (i + 14) / 10)
        events.extend(e.type for e in ev)
    assert events == (["ball_respotted"] if respot else []) + ["shot_started", "shot_ended"]


def test_restore_swapped_endpoints_without_spawning_or_losing_inventory():
    t = ShotAndPocketTracker()
    t._baseline_counts = {"white": 1, "blue": 1}
    t.assigner.lock(t._baseline_counts)
    t.tracks = {1: BallTrack(1, 150, 100, 14, assigned_color="blue"),
                2: BallTrack(2, 550, 100, 14, assigned_color="white")}
    for _ in range(3):
        t._rest_views.append({1: {"white": .98}, 2: {"blue": .97}})
    t._reconcile_rest()
    assert t.tracks[1].stable_color == "blue"
    t._rest_views.append({1: {"white": .97}, 2: {"blue": .96}})
    t._reconcile_rest()
    assert [b.stable_color for b in t.tracks.values()] == ["white", "blue"]
    assert t.assigner.remaining["blue"] == 1
    assert t.assigner.remaining["red"] == 0


def test_white_cap_is_not_a_second_cue():
    t = ShotAndPocketTracker(game_mode="8ball")
    t._baseline_counts = {"white": 1, "stripe_9": 1}
    t.assigner.lock(t._baseline_counts)
    t.tracks = {1: BallTrack(1, 150, 100, 14, assigned_color="stripe_9", white_ratio=.93,
                             belief={"stripe_9": .97}),
                2: BallTrack(2, 550, 100, 14, assigned_color="white", white_ratio=.91)}
    for _ in range(4):
        t._rest_views.append({1: {"white": .99}, 2: {"white": .8, "stripe_9": .2}})
    t._reconcile_rest()
    assert [b.stable_color for b in t.tracks.values()] == ["stripe_9", "white"]


@pytest.mark.parametrize("case", ["scratch", "brief", "removed", "flash", "existing", "returned", "carried"])
def test_direct_scratch_needs_new_persistent_pocket_evidence(case):
    t = ShotAndPocketTracker()
    t.require_cue = True
    t.assigner.lock({"white": 1, "red": 1})
    cfg = TableCalibrator().config
    pocket = cfg.pockets[1]
    x, y = round(pocket.x), round(pocket.y)
    pots = []
    for i in range(-16, 44):
        frame = np.zeros((520, 1000, 3), np.uint8)
        if (case == "existing" or (case == "flash" and i == 1)
                or (case == "brief" and i in (1, 2))
                or (case in ("scratch", "returned") and i >= 1)):
            frame[y-7:y+7, x-7:x+7] = 220
        if case == "carried" and 0 <= i < 6:
            frame[215:265, 475:525] = (85, 125, 165)
        balls = [DetectedBall(color="red", x=200, y=210, radius=14, confidence=.99, class_probs={"red": .99})]
        if i < 0 or (case == "returned" and i >= 15) or (case == "carried" and i >= 8):
            balls.append(DetectedBall(color="white", x=780 if case == "carried" and i >= 8 else 500,
                                      y=240, radius=14, confidence=.99, class_probs={"white": .99}, white_ratio=.9))
        _, events = t.update(frame, balls, cfg, TableHealth(), frame_time=(i+16)/10)
        pots.extend((e.ball, e.is_foul) for e in events if e.type == "ball_potted")
        if case == "removed":
            assert not any(e.type == "shot_started" for e in events)
        if case == "carried":
            assert not any(e.type == "shot_ended" for e in events)
    assert pots == ([("white", True)] if case in ("scratch", "brief") else [])


@pytest.mark.parametrize("pink_views", [1, 4])
def test_red_pot_with_surviving_pink_on_a_red_track(pink_views):
    t = ShotAndPocketTracker()
    t._baseline_counts = {"white": 1, "red": 1, "pink": 1}
    t.assigner.lock(t._baseline_counts)
    t.tracks = {1: BallTrack(1, 300, 240, 14, assigned_color="red"),
                2: BallTrack(2, 200, 300, 14, assigned_color="white")}
    for i in range(4):
        t._rest_views.append({1: {"pink" if i < pink_views else "red": .98}, 2: {"white": .93}})
    t._reconcile_rest()
    assert t.tracks[1].stable_color == ("pink" if pink_views == 4 else "red")


def test_two_dark_balls_require_a_real_contrast_and_available_blue():
    t = ShotAndPocketTracker()
    cfg = TableCalibrator().config
    x, y = round(cfg.pockets[0].x)+24, round(cfg.pockets[0].y)+20
    balls = [DetectedBall(color="black", x=bx, y=y, radius=14, confidence=.99,
                          class_probs={"black": .99, "blue": .01}) for bx in (x, x+180)]
    frame = np.full((520, 1000, 3), 12, np.uint8)
    t.assigner.lock({"black": 1, "blue": 1})
    t._separate_dark_pair(frame, balls, cfg.pockets)
    assert balls[0].class_probs["blue"] < .1
    frame[y-9:y+9, x-9:x+9] = (38, 34, 33)
    t.assigner.lock({"black": 1})
    t._separate_dark_pair(frame, balls, cfg.pockets)
    assert balls[0].class_probs["blue"] < .1
    t.assigner.lock({"black": 1, "blue": 1})
    t._separate_dark_pair(frame, balls, cfg.pockets)
    assert balls[0].class_probs["blue"] > .7
    assert balls[1].class_probs["black"] > .9

def test_rail_cluster_clears_only_ball_sized_mask():
    balls = [DetectedBall(color=c, x=x, y=y, radius=15, confidence=.92)
             for c, x, y in (("red", 900, 372), ("pink", 923, 374), ("yellow", 926, 396))]
    mask = np.zeros((520, 1000), np.uint8)
    import cv2
    for b in balls:
        cv2.circle(mask, (int(b.x), int(b.y)), 26, 255, -1)
    assert ShotAndPocketTracker._rail_cluster(mask, balls)
    assert not ShotAndPocketTracker._rail_cluster(mask, balls[:2])
    mask[355:390, 860:898] = 255
    assert not ShotAndPocketTracker._rail_cluster(mask, balls)


@pytest.mark.parametrize("color,radius,distance,fragment", [
    ("red", 12.6, 1, True), ("red", 15.5, 1, False), ("red", 12.6, 1.3, False),
    ("blue", 12.6, 1, False), ("black", 12.6, 1, False)])
def test_pocket_fragment_preserves_full_ball_and_dark_colours(color, radius, distance, fragment):
    pockets = TableCalibrator().config.pockets
    p = pockets[0]
    b = DetectedBall(color=color, x=p.x+p.radius*distance, y=p.y, radius=radius, confidence=.94)
    assert ShotAndPocketTracker._pocket_fragment(b, pockets) is fragment


def test_play_signal_waits_for_confirmed_layout_and_cooldown():
    from types import SimpleNamespace
    from app.game.session import GameSession

    t = ShotAndPocketTracker()
    counts = dict(white=1, red=1, blue=1, pink=1)
    t.assigner.lock(counts)
    t._baseline_ready = True
    pipe = SimpleNamespace(tracker=t, paused=False, _stable_rack=8)
    store = SimpleNamespace(state=dict(rack=dict(mode="snooker", remaining=counts),
                                       snookerState=dict(endgameIdx=0)))
    session = GameSession(pipe, store, lambda: None)
    health = TableHealth()
    t._last_frame_time = 1.
    assert session.play_signal(health, counts)[0] == "go"
    t._last_frame_time = 1.2
    assert session.play_signal(TableHealth(hand_detected=True), counts)[0] == "go"
    assert session.play_signal(TableHealth(obstructed=True), counts)[0] == "stop"
    assert session.play_signal(health, counts)[0] == "go"
    t._last_frame_time = 1.7
    assert session.play_signal(TableHealth(hand_detected=True), counts)[0] == "stop"
    assert session.play_signal(health, dict(counts, white=0)) == ("wait", "Weiße prüfen")
    t.state = "SHOT_IN_PROGRESS"
    assert session.play_signal(health, counts)[0] == "stop"
    t.state = "SETTLING"
    assert session.play_signal(health, counts)[0] == "wait"
    t.state = "IDLE"
    t._post_shot_cooldown = 1
    assert session.play_signal(health, counts)[0] == "wait"
    t._pending_respots.add("white")
    assert session.play_signal(health, counts) == ("hold", "Weiß zurücklegen")
    session.review = "Fehlt 1× Blau"
    assert session.play_signal(health, counts) == ("hold", "Stoß prüfen")


def test_aiming_hand_only_blocks_when_a_ball_is_hidden():
    tracker = ShotAndPocketTracker()
    tracker.require_cue = True
    tracker.assigner.lock(dict(white=1, red=1))
    frame = np.zeros((520, 1000, 3), np.uint8)
    cfg = TableCalibrator().config
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[200:250, :100] = 255
    for i in range(60):
        health = TableHealth(hand_detected=i >= 12)
        balls = [DetectedBall(color=c, x=x, y=225, radius=15, confidence=.99,
                              class_probs={c: .99}, white_ratio=.9 if c == "white" else .01)
                 for c, x in (("red", 450), ("white", 180)) if c == "white" or i < 30]
        _, events = tracker.update(frame, balls, cfg, health, mask if i >= 12 else None, i/10)
        assert not events
        if i >= 12:
            assert health.hand_detected == (i >= 30)
    assert tracker._baseline_counts == dict(white=1, red=1)

@pytest.mark.parametrize("fps", [5, 10, 20, 24])
def test_cooldown_in_seconds(fps):
    t = ShotAndPocketTracker()
    t._last_frame_time = 0.
    t._post_shot_cooldown = .5
    cfg = TableCalibrator().config
    frame = np.zeros((520, 1000, 3), np.uint8)
    for i in range(1, fps+1):
        t.update(frame, [], cfg, TableHealth(), frame_time=i/fps)
        if not t._post_shot_cooldown:
            break
    assert .5 <= i/fps < .5 + 1/fps
