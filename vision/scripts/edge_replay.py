"""Fixed Snooker replay, evaluated with the live detector and a fresh tracker per clip."""
from pathlib import Path
from math import dist

import cv2

from app.calibration import TableCalibrator
from app.tracker import ShotAndPocketTracker

FIXTURES = Path(__file__).resolve().parents[1] / "data/edge_check"
# Start early for tracking. Inclusive scoring intervals, positions in warped pixels.
# The final interval continues the lower-left clip after black fell.
CASES = (
    ("top_left", 3880, 3995, 4105, (58, 79), (104, 450)),
    ("bottom_left", 4410, 4495, 4550, (76, 448), (118, 450)),
    ("after_pot", None, 4556, 4679, None, None),
)


def score_clip(frames, black, blue):
    hits = blue_hits = extras = gap = longest = 0
    for seen in frames:
        dark = [b for b in seen if b.color == "black"]
        found = black is not None and any(dist((b.x, b.y), black) <= 14 for b in dark)
        hits += found
        extras += len(dark) - int(found)
        if blue and any(b.color == "blue" and dist((b.x, b.y), blue) <= 14 for b in seen):
            blue_hits += 1
        gap = gap + 1 if black and not found else 0
        longest = max(gap, longest)
    return dict(black=hits, blue=blue_hits, false_black=extras, longest_gap=longest)


def replay(detector):
    path = FIXTURES / "calibration.json"
    if not path.exists():
        raise FileNotFoundError(path)
    cal = TableCalibrator(path)
    video = cv2.VideoCapture(str(FIXTURES / "edge_reference.mp4"))
    scores = {}
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - 10) > .01:
            raise ValueError("Fehlendes oder ungültiges Referenzvideo")
        for name, start, first, last, black, blue in CASES:
            if start is not None:
                video.set(cv2.CAP_PROP_POS_FRAMES, start)
                tracker = ShotAndPocketTracker()
                tracker.require_cue = True
                index = start
            if int(video.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                raise ValueError(f"Falsche Videoposition vor {name}")
            scored = []
            while index <= last:
                ok, raw = video.read()
                if not ok:
                    raise ValueError(f"Referenzbild {index} fehlt")
                warped = cal.warp(raw)
                lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
                mask, hand = cal.detect_hand_mask(raw.shape, warped, lab)
                health = cal.check_live_health(raw.shape, warped, hand, lab)
                balls = [] if health.obstructed else detector.detect_warped_with_appearances(
                    warped, cal, hand_mask=mask, lab_frame=lab)[0]
                seen, _ = tracker.update(warped, balls, cal.config, health,
                                         hand_mask=mask, frame_time=index / 10)
                if index >= first:
                    scored.append(seen)
                index += 1
            scores[name] = score_clip(scored, black, blue)
        return scores
    finally:
        video.release()
