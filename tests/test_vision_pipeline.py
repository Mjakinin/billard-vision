from __future__ import annotations

import time
from typing import List

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.calibration import TableCalibrator
from app.detector import SnookerBallDetector
from app.models import VisionEvent
from app.server import app
from app.simulator import SnookerSimulator
from app.tracker import ShotAndPocketTracker


def _run_sim_frames(
    sim: SnookerSimulator,
    cal: TableCalibrator,
    det: SnookerBallDetector,
    tracker: ShotAndPocketTracker,
    n_frames: int,
    dt: float = 0.04,
) -> List[VisionEvent]:
    all_events: List[VisionEvent] = []
    for _ in range(n_frames):
        raw = sim.render_frame(step_dt=dt)
        warped = cal.warp(raw)
        health = cal.check_live_health(raw.shape, warped)
        hand_mask, _ = cal.detect_hand_mask(raw.shape, warped)
        balls = det.detect(warped, cal.config)
        _, evts = tracker.update(warped, balls, cal.config, health, hand_mask=hand_mask)
        all_events.extend(evts)
    return all_events


def _bootstrap_idle_sim():
    sim = SnookerSimulator()
    cal = TableCalibrator(storage_path=None)
    det = SnookerBallDetector()
    tracker = ShotAndPocketTracker(settle_frames=8)

    first = sim.render_frame(step_dt=0.02)
    report = cal.auto_detect_table(first, persist=False)
    assert report.success and report.status == "ok"
    assert report.pockets_visible == 6

    # Stabilize idle baseline
    _run_sim_frames(sim, cal, det, tracker, n_frames=6)
    return sim, cal, det, tracker


def test_auto_detect_full_and_cropped_table():
    sim = SnookerSimulator()
    cal = TableCalibrator(storage_path=None)

    raw = sim.render_frame(step_dt=0.02)
    report = cal.auto_detect_table(raw, persist=False)
    assert report.success is True
    assert report.status == "ok"
    assert report.pockets_visible == 6
    assert report.missing_pockets == []

    # Simulate camera mounted too close (right side of table cut off)
    cropped = raw.copy()
    cropped[:, 980:] = 0
    cal2 = TableCalibrator(storage_path=None)
    report2 = cal2.auto_detect_table(cropped, persist=False)
    assert report2.status in ("warning", "error")
    assert report2.pockets_visible < 6 or report2.corners_found < 4


def test_detects_all_eight_snooker_ball_colors():
    sim, cal, det, _ = _bootstrap_idle_sim()
    raw = sim.render_frame(step_dt=0.02)
    warped = cal.warp(raw)
    balls = det.detect(warped, cal.config)

    found_colors = {b.color for b in balls}
    expected_colors = {"white", "red", "yellow", "green", "brown", "blue", "pink", "black"}
    assert expected_colors.issubset(found_colors), f"Missing colors: {expected_colors - found_colors}"
    # 12 reds + 6 colors + 1 white = 19 balls total in simulator rack
    assert len(balls) >= 18


@pytest.mark.parametrize(
    "color,pocket,expected_points",
    [
        ("red", "top_left", 1),
        ("yellow", "bottom_left", 2),
        ("green", "top_middle", 3),
        ("brown", "bottom_middle", 4),
        ("blue", "top_middle", 5),
        ("pink", "top_right", 6),
        ("black", "bottom_right", 7),
    ],
)
def test_pot_detection_color_and_pocket(color, pocket, expected_points):
    sim, cal, det, tracker = _bootstrap_idle_sim()
    sim.shoot_pot(color, pocket)
    events = _run_sim_frames(sim, cal, det, tracker, n_frames=95)

    pots = [e for e in events if e.type == "ball_potted"]
    ended = [e for e in events if e.type == "shot_ended"]

    assert len(pots) >= 1, f"Expected pot for {color} into {pocket}, got events={events}"
    assert any(
        p.ball == color and p.points == expected_points and p.pocket == pocket
        for p in pots
    ), f"Expected ({color}, {expected_points}, {pocket}), got {[(p.ball, p.points, p.pocket) for p in pots]}"
    assert len(ended) >= 1
    assert ended[-1].switch_turn is False


def test_white_foul_and_clean_respot():
    sim, cal, det, tracker = _bootstrap_idle_sim()
    sim.shoot_foul_white("bottom_left")
    events = _run_sim_frames(sim, cal, det, tracker, n_frames=95)

    fouls = [e for e in events if e.type == "ball_potted" and e.is_foul]
    ended = [e for e in events if e.type == "shot_ended"]
    assert len(fouls) == 1
    assert fouls[0].ball == "white"
    assert fouls[0].pocket == "bottom_left"
    assert len(ended) == 1
    assert ended[0].foul_occurred is True
    assert ended[0].switch_turn is True

    # Simulate waiting until white respots; respot should NOT trigger a fake pot
    sim._pending_respot_white_at = time.perf_counter() - 1.0
    after_events = _run_sim_frames(sim, cal, det, tracker, n_frames=25)
    assert not any(e.type == "ball_potted" for e in after_events)


def test_miss_switches_turn():
    sim, cal, det, tracker = _bootstrap_idle_sim()
    sim.shoot_miss()
    events = _run_sim_frames(sim, cal, det, tracker, n_frames=95)

    pots = [e for e in events if e.type == "ball_potted"]
    ended = [e for e in events if e.type == "shot_ended"]
    assert len(pots) == 0
    assert len(ended) == 1
    assert ended[0].switch_turn is True


def test_arm_obstruction_causes_no_fake_events():
    sim, cal, det, tracker = _bootstrap_idle_sim()
    sim.trigger_obstruction(duration_sec=0.25)
    events = _run_sim_frames(sim, cal, det, tracker, n_frames=12)
    # Wait past obstruction duration
    sim._obstruction_until = 0.0
    events.extend(_run_sim_frames(sim, cal, det, tracker, n_frames=20))

    assert not any(e.type == "ball_potted" for e in events)
    assert not any(e.type == "shot_ended" for e in events)


def test_double_pot_single_shot():
    sim, cal, det, tracker = _bootstrap_idle_sim()
    sim.shoot_double_pot()
    events = _run_sim_frames(sim, cal, det, tracker, n_frames=110)

    pots = [e for e in events if e.type == "ball_potted"]
    potted_colors = {p.ball for p in pots}
    assert {"red", "yellow"}.issubset(potted_colors), f"Got {potted_colors}"


def test_fastapi_endpoints_and_websocket():
    from app.server import match_store, pipeline as srv_pipeline

    with TestClient(app) as client:
        res = client.get("/api/state")
        assert res.status_code == 200
        body = res.json()
        assert body["mode"] == "simulator"

        det_res = client.post("/api/auto-detect")
        assert det_res.status_code == 200
        assert det_res.json()["status"] == "ok"

        with client.websocket_connect("/ws") as ws_phone, client.websocket_connect("/ws") as ws_tv:
            assert ws_phone.receive_json()["type"] == "health"
            assert ws_phone.receive_json()["type"] == "match_state"
            assert ws_phone.receive_json()["type"] == "game_mode"
            assert ws_tv.receive_json()["type"] == "health"
            assert ws_tv.receive_json()["type"] == "match_state"
            assert ws_tv.receive_json()["type"] == "game_mode"

            ws_phone.send_json({"action": "ping"})
            assert ws_phone.receive_json()["type"] == "pong"

            # Pause toggle syncs across devices
            ws_phone.send_json({"action": "set_paused", "paused": True})
            p_tv = ws_tv.receive_json()
            assert p_tv["type"] == "pause_state" and p_tv["is_foul"] is True
            _ = ws_phone.receive_json()
            ws_phone.send_json({"action": "set_paused", "paused": False})
            p_tv2 = ws_tv.receive_json()
            assert p_tv2["type"] == "pause_state" and p_tv2["is_foul"] is False
            _ = ws_phone.receive_json()

            # Switching game_mode from scoreboard syncs tracker + broadcasts to living-room TV!
            ws_phone.send_json({"action": "set_game_mode", "mode": "8ball"})
            gm_tv = ws_tv.receive_json()
            assert gm_tv["type"] == "game_mode" and gm_tv["game_mode"] == "8ball"
            _ = ws_phone.receive_json()
            ws_phone.send_json({"action": "set_game_mode", "mode": "snooker"})
            assert ws_tv.receive_json()["game_mode"] == "snooker"
            _ = ws_phone.receive_json()

            # Multi-device sync: Phone adds players -> Living-room TV receives instantly!
            ws_phone.send_json(
                {
                    "action": "sync_match",
                    "sender_id": "phone_1",
                    "state": {
                        "players": [{"id": 1, "name": "Maxim", "turnOrder": 1}],
                        "events": [],
                        "turnHistory": [],
                        "displayOrder": [1],
                        "nextPlayerId": 2,
                        "nextTurnOrder": 2,
                        "activePlayerId": 1,
                        "foulMode": "easy",
                    },
                }
            )
            tv_update = ws_tv.receive_json()
            assert tv_update["type"] == "match_state"
            assert tv_update["state"]["players"][0]["name"] == "Maxim"

            # Coupled 1-click "Neues Spiel" reset clears camera potted inventory + broadcasts to TV!
            srv_pipeline.tracker.assigner.mark_potted("red")
            assert len(srv_pipeline.tracker.assigner.potted) == 1
            ws_phone.send_json(
                {
                    "action": "sync_match",
                    "sender_id": "phone_1",
                    "reset_rack": True,
                    "state": {
                        "players": [{"id": 1, "name": "Maxim", "turnOrder": 1}],
                        "events": [],
                        "turnHistory": [],
                        "displayOrder": [1],
                        "nextPlayerId": 2,
                        "nextTurnOrder": 2,
                        "activePlayerId": 1,
                        "foulMode": "easy",
                    },
                }
            )
            # Drain any baseline_reset broadcast until match_state arrives on TV
            got_reset = None
            for _ in range(4):
                m = ws_tv.receive_json()
                if m.get("type") == "match_state":
                    got_reset = m
                    break
            assert got_reset is not None and got_reset.get("reset_rack") is True
            assert srv_pipeline.tracker.assigner.potted == []

        # Restore empty match_state so test doesn't pollute user's real match_state.json
        match_store.update(
            {
                "players": [],
                "events": [],
                "turnHistory": [],
                "displayOrder": [],
                "nextPlayerId": 1,
                "nextTurnOrder": 1,
                "activePlayerId": None,
                "foulMode": "easy",
            }
        )


def test_real_wsc_overhead_snooker_footage():
    from pathlib import Path
    import cv2

    clip = Path("data/uploads/wsc_snooker_overhead_clean.mp4")
    if not clip.exists():
        pytest.skip("Real WSC clip not present")

    cap = cv2.VideoCapture(str(clip))
    ok, first = cap.read()
    cap.release()
    assert ok

    cal = TableCalibrator(storage_path=None)
    rep = cal.auto_detect_table(first, persist=False)
    assert rep.success is True
    assert rep.status == "ok"
    assert rep.pockets_visible == 6
    assert cal.config.rotate_portrait is True

    det = SnookerBallDetector()
    raw_balls = det.detect_raw(first, cal)
    found_raw = {b.color for b in raw_balls}
    expected = {"white", "red", "yellow", "green", "brown", "blue", "pink", "black"}
    assert expected == found_raw, f"Missing on real WSC footage (Raw-OpenCV): {expected - found_raw}"

    from app.detector import DetectorManager
    dm = DetectorManager()
    if dm.yolo_pool.available:
        dm.set_backend("yolo")
        yolo_balls = dm.detect_raw(first, cal)
        found_yolo = {b.color for b in yolo_balls}
        assert expected == found_yolo, f"Missing on real WSC footage (Raw-YOLO): {expected - found_yolo}"
        assert len(yolo_balls) == 14


def test_real_8ball_auto_mode_voll_halb_and_exclusion():
    from pathlib import Path
    import cv2
    from app.classifier import auto_detect_game_mode
    from app.detector import DetectorManager

    clip = Path("data/uploads/game2_clip1.mp4")
    if not clip.exists():
        pytest.skip("Real 8-ball clip not present")

    dm = DetectorManager()
    if not dm.yolo_pool.available:
        pytest.skip("YOLO weights not installed")
    dm.set_backend("yolo")

    cap = cv2.VideoCapture(str(clip))
    ok, first = cap.read()
    cap.release()
    assert ok

    cal = TableCalibrator(storage_path=None)
    cal.auto_detect_table(first, persist=False)
    warped = cal.warp(first)
    health = cal.check_live_health(first.shape, warped)

    _, apps = dm.detect_raw_with_appearances(first, cal, game_mode="snooker")
    gm = auto_detect_game_mode(apps, cal.config)
    assert gm.active == "8ball", f"Expected 8ball auto-detect, got {gm}"

    tr = ShotAndPocketTracker(settle_frames=8, game_mode="8ball")
    for _ in range(3):
        balls = dm.detect_raw(first, cal, game_mode="8ball")
        tracked, _ = tr.update(warped, balls, cal.config, health)

    ids = [b.color for b in tracked]
    # Exact 12 real balls, zero middle-pocket liner clips, zero duplicate unique IDs
    assert len(ids) == 12, f"Expected 12 balls, got {len(ids)}: {ids}"
    assert len(set(ids)) == len(ids), f"Duplicate 8-ball identities assigned: {ids}"
    for must_have in ("white", "eight_8", "solid_1", "solid_6", "stripe_9", "stripe_15"):
        assert must_have in ids, f"Expected {must_have} in {ids}"


def test_global_exclusion_principle_and_potted_inventory():
    from app.classifier import GlobalBallAssigner

    assigner = GlobalBallAssigner(game_mode="8ball")
    # Two tracks both lean slightly toward solid_1, but track 1 is much more confident -> exclusion gives track 2 stripe_9
    assigned = assigner.assign(
        {
            1: {"solid_1": 0.90, "stripe_9": 0.08, "white": 0.02},
            2: {"solid_1": 0.52, "stripe_9": 0.45, "white": 0.03},
        }
    )
    assert assigned[1][0] == "solid_1"
    assert assigned[2][0] == "stripe_9"

    # Once solid_1 is potted, even a single ambiguous ball leaning 55% solid_1 / 45% stripe_9 resolves to stripe_9!
    assigner.mark_potted("solid_1")
    after_pot = assigner.assign({3: {"solid_1": 0.55, "stripe_9": 0.45}})
    assert after_pot[3][0] == "stripe_9"


def test_simulated_pyramid_auto_mode():
    from app.classifier import auto_detect_game_mode

    sim = SnookerSimulator()
    sim.reset_rack("pyramid")
    raw = sim.render_frame(0.02)
    cal = TableCalibrator(storage_path=None)
    cal.auto_detect_table(raw, persist=False)

    det = SnookerBallDetector()
    _, apps = det.detect_raw_with_appearances(raw, cal, game_mode="snooker")
    gm = auto_detect_game_mode(apps, cal.config)
    assert gm.active == "pyramid", f"Expected pyramid auto-detect, got {gm}"

    balls = det.detect_raw(raw, cal, game_mode="pyramid")
    whites = sum(1 for b in balls if b.color == "pyramid_white")
    cues = sum(1 for b in balls if b.color == "pyramid_cue")
    assert whites == 15 and cues == 1, f"Got whites={whites}, cues={cues}"


def test_real_8ball_temporal_stability_and_pot_accuracy():
    from pathlib import Path
    import cv2
    from app.detector import DetectorManager

    clip = Path("data/uploads/game2_clip1.mp4")
    if not clip.exists():
        pytest.skip("Real 8-ball clip not present")

    dm = DetectorManager()
    if not dm.yolo_pool.available:
        pytest.skip("YOLO weights not installed")
    dm.set_backend("yolo")

    cap = cv2.VideoCapture(str(clip))
    ok, first = cap.read()
    assert ok
    cal = TableCalibrator(storage_path=None)
    cal.auto_detect_table(first, persist=False)

    tr = ShotAndPocketTracker(settle_frames=8, game_mode="8ball")
    last_label = {}
    flips_idle = 0
    flips_move = 0
    pots = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        w = cal.warp(frame)
        h = cal.check_live_health(frame.shape, w)
        hm, _ = cal.detect_hand_mask(frame.shape, w)
        balls = dm.detect_raw(frame, cal, game_mode="8ball")
        tracked, evts = tr.update(w, balls, cal.config, h, hand_mask=hm)
        pots.extend([e for e in evts if e.type == "ball_potted"])
        for b in tracked:
            prev = last_label.get(b.track_id)
            if prev and prev != b.color:
                spd = (b.vx**2 + b.vy**2) ** 0.5
                if spd > 2.0:
                    flips_move += 1
                else:
                    flips_idle += 1
            last_label[b.track_id] = b.color
    cap.release()

    assert flips_idle <= 1, f"Too many idle label flips: {flips_idle}"
    assert flips_move == 0, f"Rolling label flips detected: {flips_move}"
    assert len(pots) == 1, f"Expected exact 1 potted ball, got {[(p.ball_label, p.pocket_label) for p in pots]}"
    assert pots[0].ball == "stripe_10" and pots[0].pocket == "top_right"


def test_real_8ball_clip2_no_collision_swap_and_relative_size_filter():
    from pathlib import Path
    import cv2
    from app.detector import DetectorManager

    clip = Path("data/uploads/game2_clip2.mp4")
    if not clip.exists():
        pytest.skip("Real 8-ball clip2 not present")

    dm = DetectorManager()
    if not dm.yolo_pool.available:
        pytest.skip("YOLO weights not installed")
    dm.set_backend("yolo")

    cap = cv2.VideoCapture(str(clip))
    ok, first = cap.read()
    assert ok
    cal = TableCalibrator(storage_path=None)
    cal.auto_detect_table(first, persist=False)

    tr = ShotAndPocketTracker(settle_frames=8, game_mode="8ball")
    swaps = 0
    max_balls = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        w = cal.warp(frame)
        h = cal.check_live_health(frame.shape, w)
        balls = dm.detect_raw(frame, cal, game_mode="8ball")
        tracked, _ = tr.update(w, balls, cal.config, h)
        max_balls = max(max_balls, len(tracked))
        for b in tracked:
            if b.color == "white" and b.white_ratio < 0.45:
                swaps += 1
            if b.color == "solid_6" and b.white_ratio > 0.65:
                swaps += 1
    cap.release()

    # Relative size + cue-tip filter removes tiny pocket/ferrule ghosts (16 -> <=14)
    assert max_balls <= 14, f"Too many detections (fake cue/pocket ghosts): {max_balls}"
    # White cue ball & green 6-ball must NEVER swap identities on collision
    assert swaps == 0, f"Detected {swaps} white<->green collision identity swaps!"


def test_snooker_colored_respot_stays_in_inventory():
    from app.classifier import GlobalBallAssigner

    assigner = GlobalBallAssigner(game_mode="snooker")
    # While reds remain, potting blue keeps blue available in inventory (respotted now or later!)
    assigner.mark_potted("blue", reds_on_table=10)
    assert assigner.remaining["blue"] == 1
    assert "blue" not in assigner.potted

    # Potting red decreases red inventory normally
    assigner.mark_potted("red", reds_on_table=9)
    assert assigner.remaining["red"] == 14

    # In endgame (0 reds on table), potting blue permanently removes it from inventory
    assigner.mark_potted("blue", reds_on_table=0)
    assert assigner.remaining["blue"] == 0
    assert "blue" in assigner.potted


def test_single_arm_covering_ball_triggers_no_shot_and_no_foul():
    import cv2

    sim, cal, det, tracker = _bootstrap_idle_sim()
    white = next(b for b in sim.balls if b.color == "white")

    all_events: List[VisionEvent] = []
    for i in range(45):
        raw = sim.render_frame(step_dt=0.04)
        warped = cal.warp(raw)
        # Frames 5..24: a realistic single arm (~7% of table, below old 24% threshold!)
        # reaches in from the bottom rail and completely covers the white cue ball.
        if 5 <= i < 25:
            wx, wy = int(round(white.x)), int(round(white.y))
            cv2.rectangle(warped, (wx - 34, wy - 28), (wx + 34, cal.config.warped_height), (175, 160, 155), -1)
        health = cal.check_live_health(raw.shape, warped)
        hand_mask, hand_found = cal.detect_hand_mask(raw.shape, warped)
        if 5 <= i < 25:
            assert hand_found is True, "Single arm reaching over ball must be detected!"
        balls = det.detect(warped, cal.config)
        _, evts = tracker.update(warped, balls, cal.config, health, hand_mask=hand_mask)
        all_events.extend(evts)

    assert not any(e.type == "shot_started" for e in all_events), f"Arm should not trigger shot: {all_events}"
    assert not any(e.type == "ball_potted" for e in all_events), f"Arm caused fake pot: {all_events}"
    assert not any(e.type == "shot_ended" for e in all_events), f"Arm caused fake turn switch: {all_events}"


def test_ball_in_hand_relocation_triggers_no_fake_miss_or_turn_switch():
    import cv2

    sim, cal, det, tracker = _bootstrap_idle_sim()
    white = next(b for b in sim.balls if b.color == "white")
    orig_x, orig_y = white.x, white.y
    new_x, new_y = 480.0, 165.0

    all_events: List[VisionEvent] = []
    for i in range(60):
        # Frames 8..22: player picks up White by hand (ball vanishes under hand mid-table)
        # Frame 23: player places White 250+ px away at new spot and withdraws arm by frame 28
        if i == 10:
            white.active = False
        elif i == 23:
            white.x, white.y = new_x, new_y
            white.vx, white.vy = 0.0, 0.0
            white.active = True

        raw = sim.render_frame(step_dt=0.04)
        warped = cal.warp(raw)
        if 8 <= i < 16:
            cv2.rectangle(warped, (int(orig_x) - 36, int(orig_y) - 28), (int(orig_x) + 36, cal.config.warped_height), (170, 155, 148), -1)
        elif 16 <= i < 28:
            cv2.rectangle(warped, (int(new_x) - 36, 0), (int(new_x) + 36, int(new_y) + 32), (170, 155, 148), -1)

        health = cal.check_live_health(raw.shape, warped)
        hand_mask, _ = cal.detect_hand_mask(raw.shape, warped)
        balls = det.detect(warped, cal.config)
        _, evts = tracker.update(warped, balls, cal.config, health, hand_mask=hand_mask)
        all_events.extend(evts)

    assert not any(e.type == "ball_potted" for e in all_events), f"Ball-in-hand caused fake pot: {all_events}"
    assert not any(e.type == "shot_ended" for e in all_events), f"Ball-in-hand stole turn with fake miss: {all_events}"


def test_manual_corners_resamples_matte_baize_and_sets_orientation():
    import cv2
    from app.models import Point2D
    from app.pipeline import VisionPipeline

    # Synthetic matte sage-green living-room table (HSV S~28, BGR~(125, 145, 118)) surrounded by warm wood rails
    frame = np.full((720, 1280, 3), (45, 85, 150), dtype=np.uint8)
    cv2.rectangle(frame, (140, 100), (1140, 620), (126, 148, 118), -1)

    pipe = VisionPipeline(storage_path=None)
    pipe.latest_raw = frame
    # Manually click the 4 corners (simulating user clicking corners on matte living-room table)
    pipe.set_corners(
        [
            Point2D(x=140, y=100),
            Point2D(x=1140, y=100),
            Point2D(x=1140, y=620),
            Point2D(x=140, y=620),
        ]
    )
    warped = pipe.calibrator.warp(frame)
    health = pipe.calibrator.check_live_health(frame.shape, warped)
    assert pipe.calibrator.config.rotate_portrait is False
    assert health.obstructed is False, f"Matte cloth should NOT look obstructed after manual corners: {health}"
    assert health.baize_coverage >= 0.90


def test_empty_table_auto_detect_switches_once_balls_racked():
    from app.pipeline import VisionPipeline

    pipe = VisionPipeline(storage_path=None)
    # 1. Start with an empty table (0 balls) -> auto-detect calibrates table but keeps watching for balls!
    pipe.source.simulator.balls.clear()
    rep = pipe.run_auto_detect()
    assert rep.success is True
    assert pipe._needs_game_mode_detect is True

    # 2. Now rack 8-Ball balls on the table -> next step_once auto-switches to 8ball and emits game_mode!
    pipe.source.simulator.reset_rack("8ball")
    pipe.step_once()
    assert pipe.tracker.game_mode == "8ball"
    assert pipe._needs_game_mode_detect is False
    assert any(e.type == "game_mode" and e.game_mode == "8ball" for e in pipe.recent_events)


def test_resolution_change_auto_recovers_calibration():
    import cv2
    from app.pipeline import VisionPipeline

    pipe = VisionPipeline(storage_path=None)
    pipe.run_auto_detect()
    assert pipe._last_frame_shape == (720, 1280)

    # Simulate phone switching resolution mid-stream (e.g. Screen Stream 100% -> 50%)
    orig_read = pipe.source.read_frame
    small_frame = cv2.resize(orig_read(), (640, 360))
    pipe.source.read_frame = lambda: small_frame  # type: ignore[assignment]
    pipe.step_once()
    assert pipe._last_frame_shape == (360, 640)
    assert pipe._table_calibrated is True
    assert pipe.latest_health.visible_pockets == 6


def test_no_duplicate_white_and_locked_stripe_survives_polar_cap():
    from app.classifier import GlobalBallAssigner
    from app.tracker import BallTrack

    # 1. Even with 18 tracks (overflowing 16 8-ball slots) where 4 look 98% white,
    #    GlobalBallAssigner must NEVER assign more than 1 'white' or more than 1 'eight_8'!
    assigner = GlobalBallAssigner("8ball")
    beliefs = {}
    for tid in range(1, 19):
        if tid in (1, 2, 3, 4):
            beliefs[tid] = {"white": 0.96, "stripe_9": 0.02, "stripe_10": 0.01, "stripe_14": 0.01}
        elif tid in (5, 6):
            beliefs[tid] = {"eight_8": 0.95, "solid_7": 0.03, "solid_4": 0.02}
        else:
            beliefs[tid] = {"solid_1": 0.5, "solid_2": 0.3, "stripe_11": 0.2}
    assigned = assigner.assign(beliefs)
    whites = [tid for tid, (bid, _) in assigned.items() if bid == "white"]
    eights = [tid for tid, (bid, _) in assigned.items() if bid == "eight_8"]
    assert len(whites) == 1, f"Duplicate white assigned on overflow: {whites}"
    assert len(eights) == 1, f"Duplicate 8-ball assigned on overflow: {eights}"

    # 2. A calmly locked stripe (10 Blau (H)) that stops with its white polar cap facing straight UP
    #    must KEEP its locked stripe_10 identity instead of unlocking into 'white'!
    tr = BallTrack(track_id=1, x=300.0, y=220.0, radius=15.0)
    for _ in range(10):
        tr.update_belief(
            {"stripe_10": 0.90, "solid_2": 0.06, "white": 0.01},
            fallback_color="stripe_10",
            speed=0.0,
            white_ratio=0.45,
            shot_active=False,
        )
    assert tr.is_locked is True
    assert tr.stable_color == "stripe_10"

    # Now ball sits calmly white-cap-up for 20 consecutive frames looking 96% pure white!
    for _ in range(20):
        tr.update_belief(
            {"white": 0.96, "stripe_10": 0.005, "stripe_9": 0.02},
            fallback_color="white",
            speed=0.0,
            white_ratio=0.92,
            shot_active=False,
        )
    assert tr.is_locked is True
    assert tr.stable_color == "stripe_10", f"Locked stripe forgot identity when resting white-cap-up: {tr.stable_color}"

    # 3. In Snooker, when 'white' is potted (slot becomes empty), a locked 'pink' sitting under
    #    a bright lamp (obs white=0.80, pink=0.12) must NEVER steal the empty 'white' slot!
    sn_assigner = GlobalBallAssigner("snooker")
    pink_belief = {"white": 0.80, "pink": 0.12, "yellow": 0.05, "red": 0.03}
    sn_res = sn_assigner.assign(
        {10: pink_belief},
        previous_assignments={10: ("pink", 6.0)},
    )
    assert sn_res[10][0] == "pink", f"Locked Pink stole empty white slot after foul: {sn_res}"


def test_snooker_pink_rolling_under_lamp_and_hand_phantom_pots():
    import cv2
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator().config
    tracker = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (60, 120, 60), dtype=np.uint8)
    health_ok = TableHealth(
        level="ok", message="OK", visible_pockets=6, missing_pockets=[], obstructed=False, hand_detected=False, baize_coverage=0.95
    )

    def _ball(x: float, y: float, color: str, probs: dict, wr: float = 0.1) -> DetectedBall:
        return DetectedBall(
            color=color,
            label=color,
            category="snooker",
            confidence=0.9,
            x=x,
            y=y,
            radius=13.0,
            raw_x=x,
            raw_y=y,
            raw_radius=13.0,
            class_probs=probs,
            white_ratio=wr,
        )

    # 1. Establish calm IDLE baseline with White (near top_left) + Pink + Red
    for _ in range(8):
        dets = [
            _ball(180.0, 130.0, "white", {"white": 0.96, "pink": 0.02, "yellow": 0.02}, wr=0.95),
            _ball(450.0, 260.0, "pink", {"pink": 0.90, "white": 0.06, "red": 0.04}, wr=0.15),
            _ball(320.0, 300.0, "red", {"red": 0.95, "pink": 0.03, "brown": 0.02}, wr=0.05),
        ]
        tracker.update(warped, dets, cfg, health_ok, hand_mask=None)

    # 2. Player rests hand over top_right pocket (creating 2 fake skin-colored 'red' blobs inside hand_mask)
    hand_mask = np.zeros((cfg.warped_height, cfg.warped_width), dtype=np.uint8)
    cv2.circle(hand_mask, (945, 75), 65, 255, -1)
    for _ in range(4):
        dets = [
            _ball(180.0, 130.0, "white", {"white": 0.96, "pink": 0.02, "yellow": 0.02}, wr=0.95),
            _ball(450.0, 260.0, "pink", {"pink": 0.90, "white": 0.06, "red": 0.04}, wr=0.15),
            _ball(320.0, 300.0, "red", {"red": 0.95, "pink": 0.03, "brown": 0.02}, wr=0.05),
            _ball(935.0, 82.0, "red", {"red": 0.85, "brown": 0.15}, wr=0.08),
            _ball(950.0, 96.0, "red", {"red": 0.82, "brown": 0.18}, wr=0.08),
        ]
        tracker.update(warped, dets, cfg, health_ok, hand_mask=hand_mask)
    assert tracker._baseline_counts.get("red", 0) == 1, f"Hand blobs inflated baseline reds: {tracker._baseline_counts}"

    # 3. Shot: White rolls into top_left pocket AND hand withdraws (fake blobs vanish) AND Pink rolls > 15px/frame
    #    under bright ceiling lamp where it looks 85% white!
    all_events = []
    white_path = [(150.0, 105.0), (115.0, 80.0), (80.0, 58.0), (58.0, 48.0)]
    pink_x = 450.0
    for step in range(18):
        dets = [_ball(320.0, 300.0, "red", {"red": 0.95, "pink": 0.03, "brown": 0.02}, wr=0.05)]
        if step < len(white_path):
            wx, wy = white_path[step]
            dets.append(_ball(wx, wy, "white", {"white": 0.96, "pink": 0.02, "yellow": 0.02}, wr=0.95))
        if step < 4:
            pink_x += 18.0
        # Overexposed Pink looking 82% white under ceiling lamp while rolling and after stopping!
        dets.append(_ball(pink_x, 260.0, "white", {"white": 0.82, "pink": 0.14, "yellow": 0.04}, wr=0.88))
        tracked, evs = tracker.update(warped, dets, cfg, health_ok, hand_mask=None)
        all_events.extend(evs)

    potted = [e for e in all_events if e.type == "ball_potted"]
    assert any(e.ball == "white" and e.is_foul for e in potted), f"White foul missed: {potted}"
    assert not any(e.ball == "red" for e in potted), f"Hand phantom red falsely potted: {potted}"
    pink_tracks = [tr for tr in tracker.tracks.values() if tr.missed_frames == 0 and tr.x > 460]
    assert len(pink_tracks) == 1 and pink_tracks[0].stable_color == "pink", (
        f"Pink lost its locked identity or turned into white: {[(t.stable_color, t.x) for t in pink_tracks]}"
    )


def test_snooker_break_no_phantom_16th_red_pot():
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator().config
    tracker = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (60, 120, 60), dtype=np.uint8)
    health_ok = TableHealth(
        level="ok", message="OK", visible_pockets=6, missing_pockets=[], obstructed=False, hand_detected=False, baize_coverage=0.98
    )

    def _ball(x: float, y: float, color: str) -> DetectedBall:
        probs = {color: 0.96, "brown": 0.02, "pink": 0.02} if color != "brown" else {"brown": 0.96, "red": 0.04}
        return DetectedBall(
            color=color, label=color, category="snooker", confidence=0.95,
            x=x, y=y, radius=14.0, raw_x=x, raw_y=y, raw_radius=14.0,
            class_probs=probs, white_ratio=0.95 if color == "white" else 0.02,
        )

    # 15 real reds + white + 1 phantom 16th red blob near top_right during aiming (even without hand_mask!)
    reds_15 = [(180.0 + (i % 5) * 24.0, 200.0 + (i // 5) * 24.0) for i in range(15)]
    for _ in range(8):
        dets = [_ball(x, y, "red") for x, y in reds_15] + [
            _ball(790.0, 220.0, "white"),
            _ball(935.0, 68.0, "red"),  # 16th phantom red near top_right pocket!
        ]
        tracker.update(warped, dets, cfg, health_ok, hand_mask=None)

    # Break shot: white rolls left across table, phantom blob disappears, ALL 15 reds remain on table!
    all_events = []
    wx = 790.0
    for step in range(16):
        if step < 6:
            wx -= 35.0
        dets = [_ball(x, y, "red") for x, y in reds_15] + [_ball(wx, 220.0, "white")]
        _, evs = tracker.update(warped, dets, cfg, health_ok, hand_mask=None)
        all_events.extend(evs)

    potted = [e for e in all_events if e.type == "ball_potted"]
    assert potted == [], f"Impossible 16th-red phantom pot emitted when all 15 reds remain: {potted}"
    ended = [e for e in all_events if e.type == "shot_ended"]
    assert len(ended) == 1 and ended[0].switch_turn is True, f"Expected clean miss + turn switch: {ended}"


def test_low_fps_fast_cue_ball_shot_with_moving_bridge_hand():
    import cv2
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator().config
    tracker = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (60, 120, 60), dtype=np.uint8)
    health_ok = TableHealth(
        level="ok", message="OK", visible_pockets=6, missing_pockets=[], obstructed=False, hand_detected=True, baize_coverage=0.94
    )

    def _white(x: float, y: float) -> DetectedBall:
        return DetectedBall(
            color="white", label="Weiß", category="snooker", confidence=0.98,
            x=x, y=y, radius=15.0, raw_x=x, raw_y=y, raw_radius=15.0,
            class_probs={"white": 0.98, "yellow": 0.02}, white_ratio=0.95,
        )

    # Calm baseline with bridge hand resting on right end
    hm1 = np.zeros((cfg.warped_height, cfg.warped_width), dtype=np.uint8)
    cv2.circle(hm1, (890, 220), 45, 255, -1)
    for _ in range(6):
        tracker.update(warped, [_white(780.0, 220.0)], cfg, health_ok, hand_mask=hm1)

    # Fast 6-FPS shot: bridge hand pulls back (>1500px change!) AND cue ball jumps 290px in 1 frame!
    hm2 = np.zeros((cfg.warped_height, cfg.warped_width), dtype=np.uint8)
    all_events = []
    for step, wx in enumerate([490.0, 270.0] + [250.0] * 14):
        _, evs = tracker.update(warped, [_white(wx, 220.0)], cfg, health_ok, hand_mask=hm2)
        all_events.extend(evs)

    assert any(e.type == "shot_started" for e in all_events), f"Fast 6-FPS shot with bridge hand missed: {all_events}"
    assert any(e.type == "shot_ended" and e.switch_turn for e in all_events), f"Shot did not complete cleanly: {all_events}"


def test_cue_over_table_zero_ball_movement_no_fake_pot():
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator().config
    tracker = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (60, 120, 60), dtype=np.uint8)
    health_ok = TableHealth(
        level="ok", message="OK", visible_pockets=6, missing_pockets=[], obstructed=False, hand_detected=False, baize_coverage=0.95
    )

    def _ball(x: float, y: float, color: str) -> DetectedBall:
        probs = {color: 0.96, "brown": 0.04} if color != "brown" else {"brown": 0.96, "red": 0.04}
        return DetectedBall(
            color=color, label=color, category="snooker", confidence=0.92,
            x=x, y=y, radius=14.0, raw_x=x, raw_y=y, raw_radius=14.0,
            class_probs=probs, white_ratio=0.95 if color == "white" else 0.02,
        )

    real_balls = [_ball(250.0, 220.0, "white"), _ball(400.0, 260.0, "red"), _ball(500.0, 260.0, "blue")]
    for _ in range(8):
        tracker.update(warped, list(real_balls), cfg, health_ok, hand_mask=None)

    # Cue stick enters near top_left pocket creating a transient unlocked 'red' blob that moves & vanishes
    # while ALL real balls (White, Red, Blue) stay completely still at exact same positions!
    all_events = []
    cue_path = [(140.0, 95.0), (115.0, 80.0), (90.0, 65.0), (68.0, 52.0)]
    for step in range(18):
        dets = list(real_balls)
        if step < len(cue_path):
            cx, cy = cue_path[step]
            dets.append(_ball(cx, cy, "red"))
        _, evs = tracker.update(warped, dets, cfg, health_ok, hand_mask=None)
        all_events.extend(evs)

    potted = [e for e in all_events if e.type == "ball_potted"]
    assert potted == [], f"Cue stick over still table caused fake pot: {potted}"
    ended = [e for e in all_events if e.type == "shot_ended"]
    assert ended == [], f"Cue stick over still table caused fake turn switch: {ended}"


def test_snooker_manual_respot_roll_triggers_no_fake_miss():
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator().config
    tracker = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (60, 120, 60), dtype=np.uint8)
    health_ok = TableHealth(
        level="ok", message="OK", visible_pockets=6, missing_pockets=[], obstructed=False, hand_detected=False, baize_coverage=0.95
    )

    def _ball(x: float, y: float, color: str) -> DetectedBall:
        probs = {color: 0.96, "brown": 0.04} if color != "brown" else {"brown": 0.96, "red": 0.04}
        return DetectedBall(
            color=color, label=color, category="snooker", confidence=0.95,
            x=x, y=y, radius=14.0, raw_x=x, raw_y=y, raw_radius=14.0,
            class_probs=probs, white_ratio=0.95 if color == "white" else 0.02,
        )

    # 1. Start with White + Red on table, and Yellow pending respot
    tracker._pending_respots.add("yellow")
    base_balls = [_ball(300.0, 220.0, "white"), _ball(450.0, 260.0, "red")]
    for _ in range(8):
        tracker.update(warped, list(base_balls), cfg, health_ok, hand_mask=None)

    # 2. Player manually places Yellow back on its spot AND Yellow rolls 50px after release
    #    while White stays completely untouched!
    all_events = []
    yx = 680.0
    for step in range(20):
        if step < 4:
            yx += 14.0
        dets = list(base_balls) + [_ball(yx, 180.0, "yellow")]
        _, evs = tracker.update(warped, dets, cfg, health_ok, hand_mask=None)
        all_events.extend(evs)

    assert any(e.type == "ball_respotted" and e.ball == "yellow" for e in all_events), f"Expected yellow respot event: {all_events}"
    assert not any(e.type == "shot_ended" for e in all_events), f"Manual respot roll falsely triggered miss/turn switch: {all_events}"


def test_snooker_white_squatting_on_pink_auto_heals_in_idle():
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator().config
    tracker = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (60, 120, 60), dtype=np.uint8)
    health_ok = TableHealth(
        level="ok", message="OK", visible_pockets=6, missing_pockets=[], obstructed=False, hand_detected=False, baize_coverage=0.95
    )

    def _ball(x: float, y: float, color: str, probs: dict, wr: float = 0.05) -> DetectedBall:
        return DetectedBall(
            color=color, label=color, category="snooker", confidence=0.95,
            x=x, y=y, radius=14.0, raw_x=x, raw_y=y, raw_radius=14.0,
            class_probs=probs, white_ratio=wr,
        )

    # 1. White accidentally locks onto the 'pink' slot during a brief warm-shadow reset while real Pink is occluded
    for _ in range(7):
        dets = [
            _ball(230.0, 95.0, "pink", {"pink": 0.72, "white": 0.25, "red": 0.03}, wr=0.45),
            _ball(325.0, 154.0, "red", {"red": 0.99, "brown": 0.01}, wr=0.0),
        ]
        tracker.update(warped, dets, cfg, health_ok, hand_mask=None)
    assert any(t.stable_color == "pink" and t.is_locked for t in tracker.tracks.values())

    # 2. Lighting stabilizes & real Pink appears: White now clearly reads 98.5% white (1.4% pink)
    #    and real Pink reads 99.1% pink! Both MUST auto-heal within a few calm frames.
    tracked = []
    for _ in range(6):
        dets = [
            _ball(230.0, 95.0, "white", {"white": 0.985, "pink": 0.014, "yellow": 0.001}, wr=0.60),
            _ball(268.0, 179.0, "pink", {"pink": 0.991, "brown": 0.008, "red": 0.001}, wr=0.01),
            _ball(325.0, 154.0, "red", {"red": 0.99, "brown": 0.01}, wr=0.0),
        ]
        tracked, _ = tracker.update(warped, dets, cfg, health_ok, hand_mask=None)

    by_pos = {(round(b.x), round(b.y)): b.color for b in tracked}
    assert by_pos.get((230, 95)) == "white", f"White remained trapped in pink slot: {by_pos}"
    assert by_pos.get((268, 179)) == "pink", f"Real Pink remained displaced into red: {by_pos}"
    assert by_pos.get((325, 154)) == "red", f"Red changed unexpectedly: {by_pos}"


def test_dark_cloth_beats_partial_saturated_patch():
    frame = np.full((720, 1280, 3), (45, 85, 150), dtype=np.uint8)
    frame[110:640, 75:1100] = (45, 51, 49)
    frame[170:590, 110:350] = (30, 75, 35)
    report = TableCalibrator(None).auto_detect_table(frame, persist=False)
    assert report.success
    assert max(p.x for p in report.corners) > 1050


def test_repeated_reds_outweigh_two_glare_patches():
    from app.classifier import BallAppearance, auto_detect_game_mode
    red = BallAppearance(.01, 0, .8, 1, 150, 200, 120, 180, 155, 1, 150, 200, 120, 180, 155)
    glare = BallAppearance(.45, 0, .32, 20, 125, 210, 170, 140, 160, 20, 120, 190, 160, 140, 160)
    cfg = TableCalibrator(None).config
    assert auto_detect_game_mode([red]*7 + [glare]*2, cfg).active == "snooker"
    assert auto_detect_game_mode([red]*2 + [glare]*2, cfg).active == "8ball"


def test_idle_blue_hold_expires_and_never_confirms_missing_ball():
    from app.models import DetectedBall
    from app.tracker import ShotAndPocketTracker

    tracker = ShotAndPocketTracker()
    cfg = TableCalibrator(None).config
    for _ in range(12):
        ball = DetectedBall(color="blue", x=77, y=85, radius=14,
                            confidence=.93, class_probs={"blue": .98})
        tracker._update_tracks([ball], cfg, False)
    assert tracker._current_stable_counts() == {"blue": 1}
    for _ in range(12):
        shown = tracker._update_tracks([], cfg, False)
        assert [b.color for b in shown] == ["blue"]
        assert not tracker._current_stable_counts()
    assert not tracker._update_tracks([], cfg, False)
