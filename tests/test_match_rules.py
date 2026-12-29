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
    # Easy: +1 Red - 1 White - 1 Pink = -1; Hard (official): Pink involved -> -6!
    assert points(t, 1) == -1
    t["foulMode"] = "hard"
    assert points(t, 1) == -6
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
        session.score("early", [{"ball": "red"}], source="camera")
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


def test_snooker_forgotten_respot_does_not_pause_and_recovers_later(tmp_path):
    from app.game.session import GameSession
    from app.pipeline import VisionPipeline
    from app.server import MatchStateStore

    pipe = VisionPipeline()
    pipe.source.mode = "stream"
    pipe.tracker.require_cue = True
    session = GameSession(pipe, MatchStateStore(tmp_path / "respot.json"), lambda: None)
    session.lock(dict(GAME_INVENTORIES["snooker"], red=10))

    def set_visible(counts):
        pts = []
        x = 100.0
        for col, n in counts.items():
            for _ in range(n):
                pts.append((col, x, 200.0))
                x += 25.0
        pipe.tracker._current_positions = lambda: list(pts)

    # 1. Pot yellow (foul while red expected) -> yellow is marked pending respot
    after1 = dict(GAME_INVENTORIES["snooker"], red=10, yellow=0)
    set_visible(after1)
    session.score("s1", [{"ball": "yellow"}], source="camera")
    assert session.rack["pending"] == ["yellow"]
    assert not pipe.paused

    # 2. Players FORGET to put yellow back and pot a red anyway -> MUST NOT pause or fail!
    after2 = dict(GAME_INVENTORIES["snooker"], red=9, yellow=0)
    set_visible(after2)
    session.score("s2", [{"ball": "red"}], source="camera")
    assert not pipe.paused
    assert session.rack["remaining"]["red"] == 9
    assert session.rack["offTable"] == ["yellow"]
    assert session.store.state["snookerState"]["pendingRespots"] == []

    # 3. Two shots later players remember and put yellow back -> next camera shot welcomes it cleanly!
    after3 = dict(GAME_INVENTORIES["snooker"], red=9, yellow=1)
    set_visible(after3)
    session.score("s3", [], source="camera")
    assert not pipe.paused
    assert session.rack["offTable"] == []


def test_new_game_resets_to_auto_detect_and_auto_locks_partial_rack(tmp_path):
    from app.classifier import auto_detect_game_mode
    from app.game.session import GameSession
    from app.models import GameModeReport
    from app.pipeline import VisionPipeline
    from app.server import MatchStateStore

    pipe = VisionPipeline()
    pipe.source.mode = "stream"
    session = GameSession(pipe, MatchStateStore(tmp_path / "auto.json"), lambda: None)
    session.lock(dict(GAME_INVENTORIES["snooker"], red=12))
    assert pipe.locked_mode == "snooker"

    # Simulate "Neues Spiel" reset -> unlocks rack and re-enables Auto-Detect
    state = deepcopy(session.store.state)
    state.pop("rack", None)
    session.store.commit(state)
    pipe.start_auto_game_detection()
    assert pipe.locked_mode is None
    assert pipe.can_detect_mode is True
    assert not pipe.game_mode_report.auto_detected
    assert "Kein Spiel erkannt" in auto_detect_game_mode([], pipe.calibrator.config).reason

    # Once camera detects a playable partial Snooker rack (10 reds), auto_lock engages automatically!
    pipe.game_mode_report = GameModeReport(selected="auto", active="snooker", auto_detected=True, confidence=0.95, reason="Snooker erkannt")
    pipe._stable_rack = 30
    session.auto_lock(dict(GAME_INVENTORIES["snooker"], red=10))
    assert session.rack is not None
    assert session.rack["mode"] == "snooker"
    assert session.rack["remaining"]["red"] == 10


def test_manual_correction_unpauses_after_unclear_inventory(tmp_path):
    from app.game.session import GameSession
    from app.pipeline import VisionPipeline
    from app.server import MatchStateStore

    pipe = VisionPipeline()
    pipe.source.mode = "stream"
    pipe.tracker.require_cue = True
    session = GameSession(pipe, MatchStateStore(tmp_path / "manual.json"), lambda: None)
    session.lock(dict(GAME_INVENTORIES["snooker"], red=10))
    pipe.tracker._current_positions = lambda: [("white", 100.0, 200.0)]  # Missing balls -> unclear!
    with pytest.raises(ValueError, match="Fehlt|Zu viel"):
        session.score("bad", [], source="camera")
    pipe.set_paused(True)
    session.review = "Bestand unklar"

    # Manual correction books the shot cleanly AND unpauses camera tracking automatically!
    session.score("manual_fix", [{"ball": "red"}], source="manual")
    assert not pipe.paused
    assert session.review == ""
    assert session.rack["remaining"]["red"] == 9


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


def test_pool_mode_survives_missing_stripes_and_tracker_reset(tmp_path, monkeypatch):
    from app.game.session import GameSession
    from app.pipeline import VisionPipeline
    from app.server import MatchStateStore

    pipe = VisionPipeline()
    session = GameSession(pipe, MatchStateStore(tmp_path / "pool.json"), lambda: None)
    pipe.set_game_mode("8ball")
    session.lock(GAME_INVENTORIES["8ball"])
    for n in range(9, 16):
        session.score(f"pot-{n}", [{"ball": f"stripe_{n}"}])
    assert sum(session.rack["remaining"].values()) == 9  # seven solids, black and white
    board = deepcopy(session.store.state["pool8State"])

    def unexpected_detection(*args):
        pytest.fail("A started rack must never reclassify the game from visible balls")

    monkeypatch.setattr("app.pipeline.auto_detect_game_mode", unexpected_detection)
    # Even during a source reset the durable rack has priority over the classifier.
    pipe.tracker.reset_baseline(reset_inventory=True)
    pipe.game_mode_selection = "auto"
    pipe._needs_game_mode_detect = True
    assert pipe.run_auto_detect().success
    pipe.step_once()
    for choice in ("auto", "snooker", "pyramid"):
        assert pipe.set_game_mode(choice).active == "8ball"
    session.restore()
    assert pipe.tracker.game_mode == "8ball"
    assert pipe.tracker.assigner.remaining == session.rack["remaining"]
    assert session.store.state["pool8State"] == board


def test_saved_pool_mode_on_first_connection_and_new_game(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import server
    from app.game.session import GameSession
    from app.pipeline import VisionPipeline

    store = server.MatchStateStore(tmp_path / "match.json")
    state = deepcopy(store.state)
    start_rack(state, "8ball", {k: v for k, v in GAME_INVENTORIES["8ball"].items()
                                if not k.startswith("stripe_")})
    state["rack"]["live"] = True
    store.commit(state)
    pipe = VisionPipeline()  # simulator defaults to Snooker on startup
    session = GameSession(pipe, store, server.notify_match)
    monkeypatch.setattr(server, "match_store", store)
    monkeypatch.setattr(server, "pipeline", pipe)
    monkeypatch.setattr(server, "session", session)

    with TestClient(server.app) as client, client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "health"
        first = ws.receive_json()
        assert first["state"]["gameMode"] == first["state"]["rack"]["mode"] == "8ball"
        assert ws.receive_json()["game_mode"] == "8ball"
        assert client.post("/api/game-mode", json={"mode": "auto"}).json()["game_mode"]["active"] == "8ball"
        ws.send_json({"action": "set_game_mode", "mode": "snooker"})
        ws.send_json({"action": "sync_match", "version": first["version"], "state": {"gameMode": "snooker"}})
        update = ws.receive_json()
        assert update["state"]["gameMode"] == "8ball"
        assert pipe.tracker.game_mode == "8ball"
        ws.send_json({"action": "sync_match", "reset_rack": True, "version": update["version"],
                      "state": {"gameMode": "8ball"}})
        for _ in range(4):
            if ws.receive_json().get("reset_rack"):
                break
        assert pipe.locked_mode is None
        assert client.post("/api/game-mode", json={"mode": "snooker"}).json()["game_mode"]["active"] == "snooker"


def test_viewer_server_is_strictly_read_only(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import server, viewer_server
    from app.game.session import GameSession
    from app.pipeline import VisionPipeline

    store = server.MatchStateStore(tmp_path / "viewer_match.json")
    state = deepcopy(store.state)
    state["players"] = [dict(id=1, name="Maxim", turnOrder=1), dict(id=2, name="Alex", turnOrder=2)]
    state["displayOrder"] = [1, 2]
    state["activePlayerId"] = 1
    start_rack(state, "snooker", dict(GAME_INVENTORIES["snooker"], red=10))
    store.commit(state)
    pipe = VisionPipeline()
    session = GameSession(pipe, store, server.notify_match)
    monkeypatch.setattr(server, "match_store", store)
    monkeypatch.setattr(server, "pipeline", pipe)
    monkeypatch.setattr(server, "session", session)
    monkeypatch.setattr(viewer_server, "pipeline", pipe)
    monkeypatch.setattr(server, "_match_live", False)

    with TestClient(viewer_server.viewer_app) as client:
        # 1. Privacy gate when NO local scoreboard is active: zero scores or camera stream leaked!
        idle_st = client.get("/api/viewer/state").json()
        assert idle_st["live"] is False and idle_st["match_live"] is False
        assert "match" not in idle_st
        assert client.get("/stream/viewer").status_code == 403
        with client.websocket_connect("/ws/viewer") as ws_idle:
            status_msg = ws_idle.receive_json()
            assert status_msg["type"] == "live_status" and status_msg["match_live"] is False

        # 2. Local match becomes active -> read-only state visible, all mutations still blocked!
        monkeypatch.setattr(server, "_match_live", True)
        assert client.get("/health").json()["read_only"] is True
        st = client.get("/api/viewer/state").json()
        assert st["live"] is True and st["read_only"] is True
        assert st["match"]["state"]["players"][0]["name"] == "Maxim"

        # Every admin / mutation route MUST NOT exist on the public viewer server!
        assert client.get("/yolo-label").status_code == 404
        assert client.post("/api/auto-detect").status_code == 404
        assert client.post("/api/game-mode", json={"mode": "8ball"}).status_code == 404
        assert client.post("/api/calibration/reset").status_code == 404

        ver_before = store.version
        with client.websocket_connect("/ws/viewer") as ws:
            assert ws.receive_json()["type"] == "health"
            first = ws.receive_json()
            assert first["type"] == "match_state" and first["read_only"] is True
            assert ws.receive_json()["type"] == "game_mode"
            vc = ws.receive_json()
            assert vc["type"] == "viewer_count" and vc["count"] >= 1

            ws.send_json({"action": "ping"})
            assert ws.receive_json()["type"] == "pong"

            # Attempt every write action over viewer WebSocket -> strictly rejected & zero mutation!
            for bad in (
                {"action": "manual_shot", "shooter": 1, "ball": "red"},
                {"action": "undo_turn"},
                {"action": "sync_match", "reset_rack": True, "state": {"players": []}},
                {"action": "set_game_mode", "mode": "8ball"},
                {"action": "set_paused", "paused": True},
                {"action": "set_camera_enabled", "enabled": False},
            ):
                ws.send_json(bad)
                reply = ws.receive_json()
                assert reply["type"] == "viewer_rejected"

        assert store.version == ver_before
        assert store.state["rack"]["remaining"]["red"] == 10
        assert not pipe.paused


def test_camera_manual_toggle_sync_and_privacy(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import app.server as server
    import app.viewer_server as viewer_server
    from app.game.session import GameSession
    from app.pipeline import VisionPipeline

    store = server.MatchStateStore(tmp_path / "manual_mode_match.json")
    state = deepcopy(store.state)
    state["players"] = [dict(id=1, name="Maxim", turnOrder=1), dict(id=2, name="Alex", turnOrder=2)]
    state["displayOrder"] = [1, 2]
    state["activePlayerId"] = 1
    store.commit(state)
    pipe = VisionPipeline()
    session = GameSession(pipe, store, server.notify_match)
    monkeypatch.setattr(server, "match_store", store)
    monkeypatch.setattr(server, "pipeline", pipe)
    monkeypatch.setattr(server, "session", session)
    monkeypatch.setattr(viewer_server, "pipeline", pipe)
    monkeypatch.setenv("ADMIN_OFFLINE_GRACE_SEC", "0.02")

    with TestClient(server.app) as admin_client, TestClient(viewer_server.viewer_app) as viewer_client:
        with admin_client.websocket_connect("/ws") as admin_ws:
            assert admin_ws.receive_json()["type"] == "health"
            init_msg = admin_ws.receive_json()
            assert init_msg["type"] == "match_state" and init_msg["camera_enabled"] is True
            assert admin_ws.receive_json()["type"] == "game_mode"

            # Toggle to "Ohne Kamera (Manuell)"
            admin_ws.send_json({"action": "set_camera_enabled", "enabled": False})
            # Drain health + match_state
            seen_manual = None
            for _ in range(4):
                m = admin_ws.receive_json()
                if m.get("type") == "match_state":
                    seen_manual = m
                    break
            assert seen_manual is not None and seen_manual["camera_enabled"] is False
            assert pipe.camera_enabled is False

            # Privacy: camera stream MUST be blocked (403) in Manual Mode while scores stay LIVE!
            assert viewer_client.get("/stream/viewer").status_code == 403
            vst = viewer_client.get("/api/viewer/state").json()
            assert vst["live"] is True and vst["camera_enabled"] is False

            # Switching game mode freely in Manual Mode before shots -> works cleanly!
            admin_ws.send_json({"action": "set_game_mode", "mode": "pyramid"})
            seen_mode = None
            for _ in range(4):
                m = admin_ws.receive_json()
                if m.get("type") == "match_state":
                    seen_mode = m
                    break
            assert seen_mode is not None and seen_mode["state"]["gameMode"] == "pyramid"

            # Manual shot in Manual Mode -> books point & syncs to viewer!
            admin_ws.send_json(
                {
                    "action": "manual_shot",
                    "version": seen_mode["version"],
                    "shooter": 1,
                    "ball": "pyramid_white",
                }
            )
            scored = None
            for _ in range(4):
                m = admin_ws.receive_json()
                if m.get("type") == "match_state":
                    scored = m
                    break
            assert scored is not None
            assert len(scored["state"]["events"]) == 1
            assert scored["state"]["rack"]["manual"] is True
            assert viewer_client.get("/api/viewer/state").json()["match"]["state"]["events"][0]["ball"] == "pyramid_white"

            # Toggle back to "Mit Kamera"
            admin_ws.send_json({"action": "set_camera_enabled", "enabled": True})
            back_cam = None
            for _ in range(4):
                m = admin_ws.receive_json()
                if m.get("type") == "match_state":
                    back_cam = m
                    break
            assert back_cam is not None and back_cam["camera_enabled"] is True
            assert pipe.camera_enabled is True


def test_double_pot_lip_hanging_reds_in_one_frame(tmp_path):
    """Two reds resting right on a pocket jaw tapped in simultaneously in 1 frame must both score (+2), never 'Bestand unklar'."""
    import numpy as np
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cal = TableCalibrator(tmp_path / "cal.json")
    cfg = cal.config
    br = next(p for p in cfg.pockets if p.id == "bottom_right")
    tr = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    tr.require_cue = True
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (45, 95, 50), dtype=np.uint8)
    health = TableHealth(level="ok", visible_pockets=6, obstructed=False)

    def mk(color, x, y):
        return DetectedBall(
            color=color,
            confidence=0.95,
            x=x,
            y=y,
            radius=14.0,
            white_ratio=0.95 if color == "white" else 0.05,
            is_yolo_cueball=(color == "white"),
            class_probs={color: 0.99},
        )

    r1_pos = (br.x - 24.0, br.y - 10.0)
    r2_pos = (br.x - 8.0, br.y - 26.0)
    static_balls = [
        mk("red", 300.0, 260.0),
        mk("yellow", 700.0, 320.0),
        mk("black", 200.0, 200.0),
    ]

    # Establish calm baseline with white + 2 reds right on bottom_right jaw
    for _ in range(10):
        tr.update(
            warped,
            static_balls + [mk("white", 660.0, 430.0), mk("red", *r1_pos), mk("red", *r2_pos)],
            cfg,
            health,
        )
    tr.assigner.lock(tr._current_stable_counts())
    assert tr._baseline_counts["red"] == 3

    # Cue ball rolls quickly into bottom_right -> BOTH lip reds vanish in 1 frame with ~0 pre-drop travel!
    all_events = []
    cue_path = [(710.0, 435.0), (770.0, 440.0), (835.0, 442.0), (885.0, 435.0), (840.0, 380.0), (780.0, 330.0)]
    for idx, (wx, wy) in enumerate(cue_path):
        frame_balls = list(static_balls) + [mk("white", wx, wy)]
        if idx < 3:
            frame_balls.extend([mk("red", *r1_pos), mk("red", *r2_pos)])
        _, evs = tr.update(warped, frame_balls, cfg, health)
        all_events.extend(evs)

    # Settle cleanly with both bottom_right reds gone
    for _ in range(15):
        _, evs = tr.update(warped, list(static_balls) + [mk("white", 780.0, 330.0)], cfg, health)
        all_events.extend(evs)

    pots = [e for e in all_events if e.type == "ball_potted"]
    ends = [e for e in all_events if e.type == "shot_ended"]
    assert len(pots) == 2, f"Expected 2 potted reds, got {pots} (all={all_events})"
    assert all(p.ball == "red" and p.pocket == "bottom_right" for p in pots)
    assert len(ends) == 1 and ends[0].potted_count == 2 and not ends[0].foul_occurred


def test_two_reds_plus_white_scratch_scores_net_one_and_white_respot():
    s = game(red=6)
    t, d = play(s, "red", "red", "white")
    assert d.foul == "Weiße gelocht"
    assert d.switch is True
    assert t["activePlayerId"] == 2
    assert t["rack"]["remaining"]["red"] == 4
    # Easy mode: 2 valid reds (+2) + white foul (-1) = +1 net!
    assert points(t, 1) == 1
    assert "2× Rot (+2)" in t["events"][0]["noteEasy"]
    assert "white" in t["rack"]["pending"]
    assert "white" in t["snookerState"]["pendingRespots"]
    # Hard mode (WPBSA official): 0 for reds, -4 penalty for white foul!
    t_hard = deepcopy(t)
    t_hard["foulMode"] = "hard"
    assert points(t_hard, 1) == -4
    # Undo cleanly restores previous state
    assert undo(t) == s


def test_snooker_easy_vs_hard_multi_ball_and_endgame_rules():
    # Case 2 (Red phase): Red + Pink -> Easy 0, Hard -6
    s = game(red=6)
    t1, d1 = play(s, "red", "pink")
    assert d1.foul and d1.switch and t1["rack"]["remaining"]["red"] == 5
    assert t1["rack"]["pending"] == ["pink"]
    assert points(t1, 1) == 0
    assert "1× Rot (+1), 1× Pink (-1)" in t1["events"][0]["noteEasy"]
    t1_hard = deepcopy(t1)
    t1_hard["foulMode"] = "hard"
    assert points(t1_hard, 1) == -6
    assert "Pink" in t1["events"][0]["noteHard"]

    # Case 2b (Red phase): Red + Red + Pink -> Easy +1, Hard -6
    t2, d2 = play(s, "red", "red", "pink")
    assert points(t2, 1) == 1
    t2_hard = deepcopy(t2)
    t2_hard["foulMode"] = "hard"
    assert points(t2_hard, 1) == -6

    # Case 2c (Red phase): Red + Black -> Easy 0, Hard -7
    t3, _ = play(s, "red", "black")
    assert points(t3, 1) == 0
    t3_hard = deepcopy(t3)
    t3_hard["foulMode"] = "hard"
    assert points(t3_hard, 1) == -7

    # Case 3 (Color phase): first pot a clean Red, then Yellow + Pink + Red -> Easy -3, Hard -6
    c_state, _ = play(s, "red")
    assert c_state["snookerState"]["expected"] == "color"
    t4, d4 = play(c_state, "yellow", "pink", "red")
    assert d4.foul and d4.switch
    assert set(t4["rack"]["pending"]) == {"yellow", "pink"}
    assert t4["rack"]["remaining"]["red"] == 4  # Red stays potted!
    assert points(t4, 1) == 1 - 3  # +1 from prior clean red, -3 from 3 invalid balls!
    assert "1× Gelb (-1), 1× Pink (-1), 1× Rot (-1)" in t4["events"][0]["noteEasy"]
    t4_hard = deepcopy(t4)
    t4_hard["foulMode"] = "hard"
    assert points(t4_hard, 1) == 1 - 6  # +1 prior red, -6 hard foul (Pink)!

    # Color phase: Pink + White -> Easy +6 - 1 = +5, Hard -6
    t5, d5 = play(c_state, "pink", "white")
    assert d5.foul and d5.switch
    assert set(t5["rack"]["pending"]) == {"white", "pink"}
    assert points(t5, 1) == 1 + 5
    t5_hard = deepcopy(t5)
    t5_hard["foulMode"] = "hard"
    assert points(t5_hard, 1) == 1 - 6

    # Endgame: wrong color potted (Blue when Yellow is due) -> respotted, Yellow stays due!
    eg = game(red=0)
    assert eg["snookerState"]["expected"] == "endgame" and eg["snookerState"]["endgameIdx"] == 0
    e1, de1 = play(eg, "blue")
    assert de1.foul and de1.switch
    assert e1["rack"]["pending"] == ["blue"]
    assert e1["rack"]["remaining"]["blue"] == 1
    assert e1["snookerState"]["endgameIdx"] == 0  # Yellow is still due!
    assert points(e1, 1) == -1
    e1_hard = deepcopy(e1)
    e1_hard["foulMode"] = "hard"
    assert points(e1_hard, 1) == -5

    # Endgame: Yellow + Blue -> both respotted, Easy -2, Hard -5, Yellow still due!
    e2, _ = play(eg, "yellow", "blue")
    assert set(e2["rack"]["pending"]) == {"yellow", "blue"}
    assert e2["snookerState"]["endgameIdx"] == 0
    assert points(e2, 1) == -2
    e2_hard = deepcopy(e2)
    e2_hard["foulMode"] = "hard"
    assert points(e2_hard, 1) == -5

    # Endgame: expected Yellow + White -> Easy (+2 - 1 = +1, Yellow stays potted, advances to Green);
    # Hard (0 + -4 = -4, BOTH Yellow and White respotted, Yellow stays due!)
    e3_easy, _ = play(eg, "yellow", "white")
    assert points(e3_easy, 1) == 1
    assert e3_easy["rack"]["remaining"]["yellow"] == 0
    assert e3_easy["snookerState"]["endgameIdx"] == 1
    assert e3_easy["rack"]["pending"] == ["white"]

    eg_hard = deepcopy(eg)
    eg_hard["foulMode"] = "hard"
    e3_hard, _ = play(eg_hard, "yellow", "white")
    assert points(e3_hard, 1) == -4
    assert e3_hard["rack"]["remaining"]["yellow"] == 1
    assert e3_hard["snookerState"]["endgameIdx"] == 0
    assert set(e3_hard["rack"]["pending"]) == {"white", "yellow"}


def test_tracker_stop_shot_and_bridge_hand_black_pot_never_unclear(tmp_path):
    """Bridge hand during stroke + stop-shot (White stopping on potted Red's old spot) must score cleanly."""
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator(tmp_path / "cal.json").config
    tr = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    tr.require_cue = True
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (45, 95, 50), dtype=np.uint8)
    health_ok = TableHealth(level="ok", visible_pockets=6, obstructed=False, hand_detected=False)
    health_hand = TableHealth(level="ok", visible_pockets=6, obstructed=False, hand_detected=True)

    def mk(color, x, y):
        return DetectedBall(
            color=color, confidence=0.95, x=x, y=y, radius=13.0,
            white_ratio=0.95 if color == "white" else 0.04,
            class_probs={color: 0.99},
        )

    # Establish calm baseline with White, Black, Red
    base = [mk("white", 300.0, 260.0), mk("red", 420.0, 260.0), mk("black", 800.0, 260.0)]
    for i in range(10):
        tr.update(warped, list(base), cfg, health_ok, frame_time=i / 20)
    tr.assigner.lock(tr._current_stable_counts())

    # Bridge hand in frame when White hits a crisp stop-shot onto Red's EXACT old spot (420, 260)
    # while Red vanishes fast! Hand withdraws as balls stop.
    hm_bridge = np.zeros((cfg.warped_height, cfg.warped_width), dtype=np.uint8)
    cv2.circle(hm_bridge, (220, 260), 40, 255, -1)
    evs = []
    white_path = [(330.0, 260.0), (370.0, 260.0), (410.0, 260.0), (419.0, 260.0)]
    for step in range(24):
        t = (10 + step) / 20
        wx, wy = white_path[min(step, len(white_path) - 1)]
        frame_balls = [mk("white", wx, wy), mk("black", 800.0, 260.0)]
        if step == 0:
            frame_balls.append(mk("red", 420.0, 260.0))
        hm = hm_bridge if step < 3 else None
        h = health_hand if step < 3 else health_ok
        _, e = tr.update(warped, frame_balls, cfg, h, hand_mask=hm, frame_time=t)
        evs.extend(e)

    pots = [e for e in evs if e.type == "ball_potted"]
    assert len(pots) == 1 and pots[0].ball == "red", f"Expected stop-shot red pot, got {pots} (all={evs})"
    assert any(e.type == "shot_ended" and e.potted_count == 1 for e in evs)


def test_tracker_white_brief_blink_in_settling_no_false_white_foul(tmp_path):
    """If White blinks out for 4 frames at the start of SETTLING and reappears, NEVER fire a fake White foul!"""
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator(tmp_path / "cal.json").config
    tr = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    tr.require_cue = True
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (45, 95, 50), dtype=np.uint8)
    health_ok = TableHealth(level="ok", visible_pockets=6, obstructed=False, hand_detected=False)

    def mk(color, x, y):
        return DetectedBall(
            color=color, confidence=0.95, x=x, y=y, radius=13.0,
            white_ratio=0.95 if color == "white" else 0.04,
            class_probs={color: 0.99},
        )

    for i in range(10):
        tr.update(warped, [mk("white", 300.0, 260.0), mk("red", 600.0, 260.0)], cfg, health_ok, frame_time=i / 20)
    tr.assigner.lock(tr._current_stable_counts())

    evs = []
    # White rolls 120px and stops; then blinks out for 4 frames right as SETTLING starts, then reappears!
    path = [(330.0, 260.0), (365.0, 260.0), (400.0, 260.0), (420.0, 260.0)]
    for step in range(30):
        t = (10 + step) / 20
        wx, wy = path[min(step, len(path) - 1)]
        frame_balls = [mk("red", 600.0, 260.0)]
        if not (5 <= step <= 8):  # 4-frame detector blink on White!
            frame_balls.append(mk("white", wx, wy))
        _, e = tr.update(warped, frame_balls, cfg, health_ok, frame_time=t)
        evs.extend(e)

    pots = [e for e in evs if e.type == "ball_potted"]
    assert not any(p.ball == "white" for p in pots), f"False White foul on 4-frame blink: {pots}"
    assert any(e.type == "shot_ended" and not e.foul_occurred for e in evs)


def test_tracker_forgotten_color_respot_does_not_freeze_next_shot(tmp_path):
    """A forgotten Snooker color in _pending_respots (without White) must NEVER freeze shot detection."""
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator(tmp_path / "cal.json").config
    tr = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    tr.require_cue = True
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (45, 95, 50), dtype=np.uint8)
    health_ok = TableHealth(level="ok", visible_pockets=6, obstructed=False, hand_detected=False)

    def mk(color, x, y):
        return DetectedBall(
            color=color, confidence=0.95, x=x, y=y, radius=13.0,
            white_ratio=0.95 if color == "white" else 0.04,
            class_probs={color: 0.99},
        )

    # Black was forgotten off table (still in remaining=1 and _pending_respots={'black'})
    tr.assigner.lock({"white": 1, "red": 2, "black": 1})
    tr._pending_respots = {"black"}
    for i in range(10):
        tr.update(warped, [mk("white", 300.0, 260.0), mk("red", 500.0, 260.0), mk("red", 700.0, 200.0)], cfg, health_ok, frame_time=i / 20)

    evs = []
    # Next normal shot while Black is still off table: White moves and misses
    for step, wx in enumerate([335.0, 380.0, 425.0, 455.0] + [455.0] * 16):
        _, e = tr.update(
            warped,
            [mk("white", wx, 260.0), mk("red", 500.0, 260.0), mk("red", 700.0, 200.0)],
            cfg, health_ok, frame_time=(10 + step) / 20,
        )
        evs.extend(e)

    assert any(e.type == "shot_started" for e in evs), f"Forgotten black froze shot detection: {evs}"
    assert any(e.type == "shot_ended" for e in evs), f"Shot never ended with forgotten black: {evs}"


def test_tracker_respot_cooldown_never_loops_forever_when_another_ball_is_off_table(tmp_path):
    """If Black returns to table while Green is still missing, _respot_cooldown must fire ONCE, never lock IDLE forever."""
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator(tmp_path / "cal.json").config
    tr = ShotAndPocketTracker(settle_frames=4, game_mode="snooker")
    tr.require_cue = True
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (45, 95, 50), dtype=np.uint8)
    health_ok = TableHealth(level="ok", visible_pockets=6, obstructed=False, hand_detected=False)

    def mk(color, x, y):
        return DetectedBall(
            color=color, confidence=0.95, x=x, y=y, radius=13.0,
            white_ratio=0.95 if color == "white" else 0.04,
            class_probs={color: 0.99},
        )

    # Lock rack with White + Red + Black + Green; baseline captured while Black was off table
    tr.assigner.lock({"white": 1, "red": 1, "black": 1, "green": 1})
    tr._baseline_counts = {"white": 1, "red": 1, "green": 1}
    tr._baseline_positions = [("white", 200.0, 260.0), ("red", 500.0, 260.0), ("green", 700.0, 200.0)]
    tr._baseline_ready = True

    # Black is back on table, but Green is missing -> covered_missing keeps _baseline_counts unchanged.
    for i in range(15):
        tr.update(warped, [mk("white", 200.0, 260.0), mk("red", 500.0, 260.0), mk("black", 850.0, 260.0)], cfg, health_ok, frame_time=i / 10)
    assert tr._respot_cooldown == 0, f"_respot_cooldown stuck in infinite loop: {tr._respot_cooldown}"

    # Fast cue shot MUST trigger immediately!
    evs = []
    for step, wx in enumerate([270.0, 350.0, 430.0, 480.0] + [480.0] * 12):
        _, e = tr.update(
            warped,
            [mk("white", wx, 260.0), mk("red", 500.0, 260.0), mk("black", 850.0, 260.0)],
            cfg, health_ok, frame_time=(15 + step) / 10,
        )
        evs.extend(e)
    assert any(e.type == "shot_started" for e in evs), f"Shot blocked by stuck _respot_cooldown: {evs}"


@pytest.mark.parametrize("case", ["slow", "lip", "jitter", "covered", "bridge"])
def test_short_strokes_and_occlusions(tmp_path, case):
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator(tmp_path / "table.json").config
    pocket = next(p for p in cfg.pockets if p.id == "bottom_left")
    tr = ShotAndPocketTracker()
    tr.require_cue = True
    tr.external_rules = True
    tr.assigner.lock({"white": 1, "red": 1, "black": 1})
    table = np.zeros((520, 1000, 3), np.uint8)
    mask = np.zeros(table.shape[:2], np.uint8)
    mask[0:100, 650:750] = 255
    events = []
    tick = 0

    def step(shift, red_shift=0, hand=False):
        nonlocal tick
        def ball(color, x, y):
            return DetectedBall(color=color, x=x, y=y, radius=14, confidence=.98,
                                white_ratio=.93 if color == "white" else .02, class_probs={color: .99})
        balls = [ball("white", pocket.x + 56 - shift, pocket.y - 12), ball("black", 450, 160)]
        if red_shift is not None:
            balls.append(ball("red", pocket.x + 27 - red_shift, pocket.y - 12))
        health = TableHealth(hand_detected=hand)
        events.extend(tr.update(table, balls, cfg, health, hand_mask=mask if hand else None,
                                frame_time=tick / 20)[1])
        tick += 1

    for _ in range(14):
        step(0)
    if case == "covered":
        for dx in (12, 24, 45, 70):
            step(-dx)
        for _ in range(42):
            step(-70, None, hand=True)
        assert not any(e.type in ("shot_ended", "ball_potted") for e in events)
        for _ in range(22):
            step(-70)
    elif case == "jitter":
        for dx in [1, -2, 2, -1, 0] * 10:
            step(dx)
        assert not events
        return
    elif case == "bridge":
        for _ in range(6):
            step(0, hand=True)
        for _ in range(30):
            step(16, 13)
    else:
        for dx in (2, 4, 6, 8, 9):
            step(dx)
        for _ in range(28):
            step(9, None if case == "lip" else 0)
    assert [e.ball for e in events if e.type == "ball_potted"] == (["red"] if case == "lip" else [])
    assert [e.switch_turn for e in events if e.type == "shot_ended"] == [case != "lip"]


def test_pyramid_warm_led_autodetect_and_white_ball_cue_shot(tmp_path):
    """Warm-LED ivory Pyramid balls auto-detect as Pyramid, and Freie Pyramide scores pots even without touching Yellow."""
    from app.calibration import TableCalibrator
    from app.classifier import BallAppearance, auto_detect_game_mode
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator(tmp_path / "pyr.json").config
    # 14 warm-ivory white balls (wr=0.69..0.76, cr=0.24..0.33, body_l=224, body_s=88, col_s=143) + 1 yellow cue ball
    apps = [
        BallAppearance(
            white_ratio=0.69, black_ratio=0.01, color_ratio=0.30,
            color_h=16.0, color_s=143.0, color_v=210.0, color_l=205.0, color_a=135.0, color_b=158.0,
            body_h=16.0, body_s=88.0, body_v=225.0, body_l=224.0, body_a=135.0, body_b=157.0,
        )
        for _ in range(14)
    ] + [
        BallAppearance(
            white_ratio=0.0, black_ratio=0.01, color_ratio=0.99,
            color_h=23.5, color_s=250.0, color_v=220.0, color_l=212.0, color_a=133.0, color_b=212.0,
            body_h=23.5, body_s=249.0, body_v=220.0, body_l=212.0, body_a=133.0, body_b=212.0,
        )
    ]
    rep = auto_detect_game_mode(apps, cfg)
    assert rep.active == "pyramid" and rep.auto_detected

    # Freie Pyramide: Yellow was ALREADY potted (0 yellow left), player shoots one white into another -> scores +1!
    tr = ShotAndPocketTracker(settle_frames=4, game_mode="pyramid")
    tr.require_cue = True
    tr.assigner.lock({"pyramid_white": 3, "pyramid_cue": 0})
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (45, 95, 50), dtype=np.uint8)
    health_ok = TableHealth(level="ok", visible_pockets=6, obstructed=False, hand_detected=False)

    def pw(x, y):
        return DetectedBall(
            color="pyramid_white", confidence=0.96, x=x, y=y, radius=16.0,
            white_ratio=0.92, class_probs={"pyramid_white": 0.99, "pyramid_cue": 0.01},
        )

    for i in range(10):
        tr.update(warped, [pw(300, 260), pw(450, 260), pw(700, 200)], cfg, health_ok, frame_time=i / 20)

    evs = []
    # White ball 1 shoots across and pots white ball 2 (no yellow ball on table!)
    path = [(340, 260), (390, 260), (440, 260), (480, 260)]
    for step in range(24):
        wx, wy = path[min(step, len(path) - 1)]
        frame_balls = [pw(wx, wy), pw(700, 200)]
        if step < 2:
            frame_balls.append(pw(450, 260))
        _, e = tr.update(warped, frame_balls, cfg, health_ok, frame_time=(10 + step) / 20)
        evs.extend(e)

    pots = [e for e in evs if e.type == "ball_potted"]
    assert len(pots) == 1 and pots[0].ball == "pyramid_white", f"Expected Freie-Pyramide white pot: {pots} (all={evs})"
    assert any(e.type == "shot_ended" and not e.switch_turn for e in evs)


def test_pyramid_glancing_contact_requires_nearby_confirmed_pot_and_outward_shift():
    from types import SimpleNamespace
    from app.tracker import ShotAndPocketTracker

    tracker = ShotAndPocketTracker(game_mode="pyramid")
    tracker._baseline_positions = [("pyramid_white", 918, 470)]
    lost = SimpleNamespace(track_id=21, last_x=944, last_y=469)
    tracker._shot_disappearances = [lost]

    def contact(x, y, track_id=21):
        return tracker._pyramid_glancing_contact([("pyramid_white", x, y)], {track_id})

    assert contact(915, 470)
    assert not contact(917, 470)  # detector jitter
    assert not contact(921, 470)  # toward the pocket
    assert not contact(918, 474)  # sideways
    assert not contact(915, 470, 8)
    lost.last_x = 970
    assert not contact(915, 470)


def test_pyramid_no_contact_foul_vs_valid_stop_shot(tmp_path):
    """Direct pot with zero other ball movement = Foul (0 pts, respot 1 ball, switch); stop-shot = valid +1!"""
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    cfg = TableCalibrator(tmp_path / "pyr_nc.json").config
    tl = next(p for p in cfg.pockets if p.id == "top_left")
    warped = np.full((cfg.warped_height, cfg.warped_width, 3), (45, 95, 50), dtype=np.uint8)
    health_ok = TableHealth(level="ok", visible_pockets=6, obstructed=False, hand_detected=False)

    def pw(x, y):
        return DetectedBall(
            color="pyramid_white", confidence=0.96, x=x, y=y, radius=16.0,
            white_ratio=0.92, class_probs={"pyramid_white": 0.99, "pyramid_cue": 0.01},
        )

    # 1. Direct no-contact pot: Ball 1 rolls straight into top_left pocket; Balls 2 & 3 NEVER move!
    tr1 = ShotAndPocketTracker(settle_frames=4, game_mode="pyramid")
    tr1.require_cue = True
    tr1.assigner.lock({"pyramid_white": 3, "pyramid_cue": 0})
    for i in range(10):
        tr1.update(warped, [pw(180, 140), pw(500, 260), pw(700, 200)], cfg, health_ok, frame_time=i / 20)
    evs1 = []
    for step, pos in enumerate([(145, 112), (110, 86), (80, 64), None] + [None] * 18):
        balls = [pw(500, 260), pw(700, 200)] + ([pw(*pos)] if pos else [])
        _, e = tr1.update(warped, balls, cfg, health_ok, frame_time=(10 + step) / 20)
        evs1.extend(e)
    pots1 = [e for e in evs1 if e.type == "ball_potted"]
    ends1 = [e for e in evs1 if e.type == "shot_ended"]
    assert len(pots1) == 1 and pots1[0].is_foul is True and pots1[0].needs_respot is True
    assert len(ends1) == 1 and ends1[0].foul_occurred is True and ends1[0].switch_turn is True

    # Apply to rules engine -> 0 points, remaining stays 15, ball goes to rack["pending"], turn switches!
    st = game("pyramid")
    st2, dec = apply_shot(st, "nc1", [pots1[0].model_dump()])
    assert dec.foul and dec.switch is True
    assert st2["activePlayerId"] == 2
    assert st2["rack"]["remaining"]["pyramid_white"] == 15
    assert st2["rack"]["pending"] == ["pyramid_white"]
    assert st2["events"][0]["type"] == "foul"

    # 2. Dead stop-shot: Ball 1 rolls 150px onto Ball 2's exact old spot (450, 260) while Ball 2 drops -> VALID +1!
    tr2 = ShotAndPocketTracker(settle_frames=4, game_mode="pyramid")
    tr2.require_cue = True
    tr2.assigner.lock({"pyramid_white": 3, "pyramid_cue": 0})
    for i in range(10):
        tr2.update(warped, [pw(300, 260), pw(450, 260), pw(700, 200)], cfg, health_ok, frame_time=i / 20)
    evs2 = []
    path2 = [(340, 260), (390, 260), (440, 260), (450, 260)]
    for step in range(24):
        wx, wy = path2[min(step, len(path2) - 1)]
        balls = [pw(wx, wy), pw(700, 200)] + ([pw(450, 260)] if step < 2 else [])
        _, e = tr2.update(warped, balls, cfg, health_ok, frame_time=(10 + step) / 20)
        evs2.extend(e)
    pots2 = [e for e in evs2 if e.type == "ball_potted"]
    ends2 = [e for e in evs2 if e.type == "shot_ended"]
    assert len(pots2) == 1 and pots2[0].is_foul is False
    assert len(ends2) == 1 and ends2[0].foul_occurred is False and ends2[0].switch_turn is False

    # 3. Blazing-fast 1-frame direct no-contact pot (0 intermediate rolling frames -> fast_idle_rescue!)
    tr3 = ShotAndPocketTracker(settle_frames=4, game_mode="pyramid")
    tr3.require_cue = True
    tr3.assigner.lock({"pyramid_white": 3, "pyramid_cue": 0})
    for i in range(10):
        tr3.update(warped, [pw(493, 101), pw(300, 320), pw(700, 200)], cfg, health_ok, frame_time=i / 10)
    evs3 = []
    for step in range(20):
        # Ball at (493, 101) drops straight into top_middle in <1 frame while other 2 balls stay completely still!
        _, e = tr3.update(warped, [pw(300, 320), pw(700, 200)], cfg, health_ok, frame_time=(10 + step) / 10)
        evs3.extend(e)
    pots3 = [e for e in evs3 if e.type == "ball_potted"]
    ends3 = [e for e in evs3 if e.type == "shot_ended"]
    assert len(pots3) == 1 and pots3[0].is_foul is True and pots3[0].needs_respot is True, f"Fast direct pot missed: {evs3}"
    assert len(ends3) == 1 and ends3[0].foul_occurred is True and ends3[0].switch_turn is True


def test_pyramid_forgotten_respot_does_not_trigger_unclear_inventory(tmp_path):
    """After a no-contact foul leaves pyramid_white pending, forgetting to respot it before potting another white stays in sync."""
    from types import SimpleNamespace
    from app.game.session import GameSession
    from app.server import MatchStateStore
    from app.tracker import ShotAndPocketTracker

    store = MatchStateStore(tmp_path / "m.json")
    tr = ShotAndPocketTracker(game_mode="pyramid")
    tr.require_cue = True
    pipe = SimpleNamespace(
        tracker=tr,
        source=SimpleNamespace(mode="stream"),
        camera_enabled=True,
        paused=False,
        game_mode_selection="pyramid",
        game_mode_report=SimpleNamespace(auto_detected=True),
        _stable_rack=30,
        _needs_game_mode_detect=False,
        set_game_mode=lambda m: None,
        set_paused=lambda p: None,
    )
    sess = GameSession(pipe, store, lambda: None)
    # Start with 14 whites (Yellow already off)
    sess.lock({"pyramid_white": 14, "pyramid_cue": 0})
    # Shot 1: direct no-contact foul -> 13 whites visible on table, remaining stays 14, pending=["pyramid_white"]
    tr._current_positions = lambda: [("pyramid_white", 200 + i * 40, 260) for i in range(13)]
    dec1 = sess.score("pyr-foul-1", [{"ball": "pyramid_white", "is_foul": True}], "camera")
    assert dec1.foul and dec1.switch is True
    assert store.state["rack"]["remaining"]["pyramid_white"] == 14
    assert store.state["rack"]["pending"] == ["pyramid_white"]

    # Shot 2: players FORGOT to put the penalty ball back (still 13 on table) and legally pot another white -> 12 visible!
    tr._current_positions = lambda: [("pyramid_white", 200 + i * 40, 260) for i in range(12)]
    dec2 = sess.score("pyr-pot-2", [{"ball": "pyramid_white", "is_foul": False}], "camera")
    assert not dec2.foul and dec2.switch is False
    assert store.state["rack"]["remaining"]["pyramid_white"] == 13
    assert store.state["rack"]["offTable"] == ["pyramid_white"]

    # Shot 3: a SECOND no-contact foul leaves 11 visible (2 forgotten penalty balls off-table), followed by a miss -> STILL in sync!
    tr._current_positions = lambda: [("pyramid_white", 200 + i * 40, 260) for i in range(11)]
    dec3 = sess.score("pyr-foul-3", [{"ball": "pyramid_white", "is_foul": True}], "camera")
    assert dec3.foul and dec3.switch is True
    assert store.state["rack"]["pending"] == ["pyramid_white"]
    assert store.state["rack"]["offTable"] == ["pyramid_white"]

    dec4 = sess.score("pyr-miss-4", [], "camera")
    assert not dec4.foul and dec4.switch is True
    assert store.state["rack"]["offTable"] == ["pyramid_white", "pyramid_white"]




@pytest.mark.parametrize("returns", [True, False])
def test_slow_trailing_white_after_red(returns):
    from app.calibration import TableCalibrator
    from app.models import DetectedBall, TableHealth
    from app.tracker import ShotAndPocketTracker

    tr = ShotAndPocketTracker()
    tr.require_cue = True
    tr.assigner.lock({"white": 1, "red": 2})
    cfg = TableCalibrator().config
    image = np.zeros((520, 1000, 3), np.uint8)

    def ball(col, x, y):
        return DetectedBall(color=col, x=x, y=y, radius=14, confidence=.99,
                            class_probs={col: .99}, white_ratio=.95 if col == "white" else .01)

    events = []
    for i in range(110):
        balls = [ball("red", 720, 280)]
        if i < 19:
            balls.append(ball("red", 500, max(59, 120 - max(0, i-14)*16)))
        if i < 60:
            y = max(105, 240 - max(0, i-11)*24) - max(0, i-17)
            balls.append(ball("white", 500, y))
        elif returns and i >= 67:
            balls.append(ball("white", 500, 64))
        _, emitted = tr.update(image, balls, cfg, TableHealth(), frame_time=i / 20)
        if i < 67:
            assert not any(e.type in ("ball_potted", "shot_ended") for e in emitted)
        events.extend(emitted)
    ends = [e for e in events if e.type == "shot_ended"]
    assert len(ends) == 1
    assert ends[0].foul_occurred == (not returns)
    assert sorted(e.ball for e in events if e.type == "ball_potted") == (
        ["red"] if returns else ["red", "white"]
    )


def test_final_table_cancels_spurious_scratch(tmp_path):
    from app.game.session import GameSession
    from app.models import VisionEvent
    from app.pipeline import VisionPipeline
    from app.server import MatchStateStore

    pipe = VisionPipeline()
    pipe.source.mode = "stream"
    pipe.tracker.require_cue = True
    session = GameSession(pipe, MatchStateStore(tmp_path / "scratch.json"), lambda: None)
    session.lock({"white": 1, "red": 2, "black": 1})
    table = [("white", 120, 200), ("black", 300, 240), ("red", 480, 200)]
    pipe.tracker._shot_start_positions = table + [("red", 490, 90)]
    pipe.tracker._current_positions = lambda: table
    events = session.observe([
        VisionEvent(type="ball_potted", shot_id="s", ball="red"),
        VisionEvent(type="ball_potted", shot_id="s", ball="white", is_foul=True),
        VisionEvent(type="shot_ended", shot_id="s", potted_count=2, foul_occurred=True),
    ])
    assert [e.ball for e in events if e.type == "ball_potted"] == ["red"]
    assert events[-1].potted_count == 1 and not events[-1].foul_occurred
    assert session.rack["remaining"]["red"] == 1 and not pipe.paused


@pytest.mark.parametrize("mode", ["snooker", "8ball", "pyramid"])
@pytest.mark.parametrize("full", [False, True])
def test_clear_view_required_after_interruption(mode, full, monkeypatch):
    from app.calibration import TableCalibrator
    from app.models import TableHealth
    from app.tracker import ShotAndPocketTracker

    tr = ShotAndPocketTracker(game_mode=mode)
    tr.require_cue = True
    tr.state = "SETTLING"
    cfg = TableCalibrator().config
    image = np.zeros((520, 1000, 3), np.uint8)
    calls = []
    monkeypatch.setattr(tr, "_evaluate_settled_shot",
                        lambda config, post_table_clear: calls.append(post_table_clear) or [])

    def tick(i, blocked):
        health = TableHealth(level="ok", visible_pockets=6, hand_detected=blocked,
                             obstructed=full and blocked)
        return tr.update(image, [], cfg, health, frame_time=i / 10)[1]

    for i in range(40):
        tick(i, i < 35 or i == 38)
    assert not calls
    for i in range(40, 46):
        tick(i, False)
    assert calls == [True]

    tr.state = "SHOT_IN_PROGRESS"
    events = [e for i in range(46, 167) for e in tick(i, True)]
    assert not events
    assert tr.state == "SHOT_IN_PROGRESS" and calls == [True]
    for i in range(167, 195):
        tick(i, False)
    assert calls == [True, True]


def test_missing_colour_repeats_without_altering_inventory():
    from types import SimpleNamespace
    from app.game.session import GameSession

    rack = dict(id="r1", mode="snooker", remaining=dict(blue=1, white=1, red=5, yellow=0))
    store = SimpleNamespace(state=dict(rack=rack, snookerState=dict(endgameIdx=0)))
    pipe = SimpleNamespace(tracker=SimpleNamespace(), camera_enabled=True, source=SimpleNamespace(mode="stream"))
    notes = []
    session = GameSession(pipe, store, lambda: notes.append(session.missing.copy()))
    original = deepcopy(store.state)
    for t in (0, 1, 2, 3):
        session.check_visibility({"white": 1}, t != 1, t)
    assert not notes
    session.check_visibility({"white": 1}, True, 4)
    session.check_visibility({"white": 1, "blue": 1}, True, 5)
    session.check_visibility({"white": 1, "blue": 1}, True, 5.5)
    session.check_visibility({"red": 5}, True, 6)
    session.check_visibility({"red": 5}, True, 8)
    assert notes == [{"blue"}, set(), {"blue"}]
    assert store.state == original
    rack["remaining"]["blue"] = 0
    session.check_visibility({"red": 5}, True, 9)
    assert notes[-1] == set()
