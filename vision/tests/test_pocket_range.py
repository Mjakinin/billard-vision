import asyncio
import json

import pytest
from fastapi import HTTPException


def test_pockets_inclusive_range_keeps_progress(tmp_path, monkeypatch):
    from app import server
    monkeypatch.setattr(server, "YOLO_SNOOKER_DIR", tmp_path)
    monkeypatch.setattr(server, "YOLO_SNOOKER_META", tmp_path / "meta.json")
    keys = ["sn_100", "sn_200", "sn_300", "sn_900000"]
    numbers = dict(zip(keys, [400, 402, 405, 406]))
    (tmp_path / "frame_numbers.json").write_text(json.dumps(numbers))
    original = {key: dict(boxes=[dict(cls="yellow", x=i, y=60, r=14)], verified=bool(i%2))
                for i, key in enumerate(keys)}
    server._save_yolo_meta(original)
    pockets = [dict(cls="pocket", x=x, y=y, r=20) for x in (50,500,950) for y in (50,470)]

    def apply(**kwargs):
        req = server.YoloApplyPocketsRequest(id=keys[0], pockets=pockets, **kwargs)
        return asyncio.run(server.yolo_label_apply_pockets_session(req))

    for bounds in [dict(first=405), dict(first=405,last=402), dict(first=403,last=404)]:
        with pytest.raises(HTTPException):
            apply(**bounds)
    assert apply(first=402, last=405)["updated_ids"] == keys[1:3]
    saved = server._load_yolo_meta()
    for key in keys:
        assert saved[key]["verified"] == original[key]["verified"]
        assert saved[key]["boxes"] == original[key]["boxes"] + (pockets if key in keys[1:3] else [])
    assert json.loads(next((tmp_path/"backups").glob("*.json")).read_text()) == original
    assert apply()["updated_ids"] == keys[:3]


def test_removed_yellow_with_stationary_white_cannot_score():
    from app.calibration import TableCalibrator
    from app.tracker import BallTrack, DisappearedTrack, ShotAndPocketTracker
    cfg = TableCalibrator().config
    tracker = ShotAndPocketTracker()
    tracker.require_cue = True
    tracker._baseline_counts = {"white": 1, "yellow": 1}
    tracker._baseline_positions = [("white", 300, 220), ("yellow", 85, 70)]
    tracker.tracks[1] = BallTrack(1, 300, 220, 14, assigned_color="white", seen_frames=20)
    tracker._shot_disappearances = [
        DisappearedTrack(2, "yellow", 62, 58, -5, -4, cfg.pockets[0], 10, True, 25)]
    events = tracker._evaluate_settled_shot(cfg)
    assert [e.type for e in events] == ["shot_cancelled"]
    assert tracker._baseline_counts["yellow"] == 1
    assert not tracker.assigner.potted
