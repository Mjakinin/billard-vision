"""Check whether an unmatched prediction can change the live Snooker state.

A clip can establish the actual duration of an occlusion. For unrecorded
examples, hold the image past the automatic rack lock as a stress test.
"""
from collections import Counter
from math import dist
from types import SimpleNamespace

import cv2
import numpy as np

from app.game.session import GameSession
from app.game.rules import points
from app.models import TableHealth
from app.tracker import ShotAndPocketTracker


class _MemoryStore:
    """Isolate all scoring from the user's saved game."""
    def __init__(self):
        self.state = dict(players=[dict(id=i, name=str(i), turnOrder=i) for i in (1, 2)],
                          activePlayerId=1, events=[], turnHistory=[], foulMode="easy",
                          pool8State=None, snookerState=None)

    def commit(self, state):
        self.state = state


def _trace(samples, config, rack, remove, pending=None):
    tracker = ShotAndPocketTracker()
    tracker.require_cue = True
    pipe = SimpleNamespace(tracker=tracker, camera_enabled=True, paused=False,
                           source=SimpleNamespace(mode="stream"), game_mode_selection="snooker",
                           _stable_rack=0)
    pipe.set_paused = lambda value: setattr(pipe, "paused", value)
    store = _MemoryStore()
    session = GameSession(pipe, store, lambda: None)
    if rack:
        session.lock(dict(rack))
        if pending:
            session.rack["pending"] = [pending]
            session.restore()
    previous = {}
    trace = []
    for index, (image, proposals, mask, health, extra) in enumerate(samples):
        balls = [b.model_copy() for j, b in enumerate(proposals) if not remove or j not in extra]
        seen, events = tracker.update(image, balls, config, health, hand_mask=mask, frame_time=index / 10)
        counts = tracker._current_stable_counts()
        clean = bool(counts and not health.obstructed and not health.hand_detected
                     and tracker.state == "IDLE" and all(t.speed < 2 for t in tracker.tracks.values()
                                                          if not t.missed_frames))
        if not session.rack:
            setup = Counter(b.color for b in seen)
            pipe._stable_rack = pipe._stable_rack + 1 if clean and setup == previous else 0
            previous = setup
            if setup == counts:
                session.auto_lock(counts)
        if events:
            events = session.observe(events)
        session.check_visibility(counts, clean, index / 10)
        if session.rack:
            # Compare actual game effects, including prompts and manual-review stops.
            trace.append((index, dict(session.rack["remaining"]), tuple(session.rack["pending"]),
                          sorted(session.missing), session.review, store.state["activePlayerId"],
                          points(store.state, 1), points(store.state, 2),
                          [(e.type, e.ball, e.is_foul, e.requires_review) for e in events]))
        if pipe.paused:
            break
    # Persistent ghosts still block promotion, even without a scoring event.
    return trace, counts, sorted((b.color, b.x, b.y) for b in seen)


def affects_game(samples, config, inventory, pending=None):
    for rack in ((inventory,) if pending else (inventory, None)):
        if _trace(samples, config, rack, False, pending) != _trace(samples, config, rack, True, pending):
            return True
    return False


def _hand_clip(detector, cal, fixture, original):
    video = cv2.VideoCapture(str(fixture["path"]))
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - 10) > .01:
            raise ValueError("Missing or invalid hand reference")
        video.set(cv2.CAP_PROP_POS_FRAMES, fixture["start"])
        if int(video.get(cv2.CAP_PROP_POS_FRAMES)) != fixture["start"]:
            raise ValueError("Hand reference seek failed")
        transform = np.array(fixture["transform"])
        for i in range(fixture["start"], fixture["end"] + 1):
            ok, raw = video.read()
            if not ok:
                raise ValueError("Truncated hand reference")
            w = cv2.warpPerspective(raw, transform, (1000, 520))
            if i == fixture["image"]:
                w = original
            lab = cv2.cvtColor(w, cv2.COLOR_BGR2LAB)
            mask, hand = cal.detect_hand_mask(raw.shape, w, lab)
            health = cal.check_live_health(raw.shape, w, hand, lab)
            balls = [] if health.obstructed else detector.detect_warped_with_appearances(
                w, cal, hand_mask=mask, lab_frame=lab)[0]
            extra = set()
            if fixture["first"] <= i <= fixture["last"]:
                extra = {j for j, b in enumerate(balls)
                         if dist((b.x, b.y), fixture["center"]) <= fixture["radius"]}
            yield w, balls, mask, health, extra
    finally:
        video.release()


def check_extras(detector, cal, frame, balls, matched, gt, fixture=None):
    extra = set(range(len(balls))) - matched.keys()
    if not extra:
        return 0
    # A missing real ball can hide a swap. Never discount ambiguous matches.
    if len(matched) != len(gt) or len(extra) > 1:
        return len(extra)
    inventory = Counter(b["cls"] for b in gt)
    candidate = balls[next(iter(extra))]
    if fixture and dist((candidate.x, candidate.y), fixture["center"]) <= fixture["radius"]:
        samples = list(_hand_clip(detector, cal, fixture, frame))
        if not samples[fixture["image"] - fixture["start"]][-1]:
            return 1
        # A player may be retrieving a colour due to be respotted.
        colour = fixture["colour"]
        with_colour = dict(inventory)
        with_colour[colour] = 1
        return int(affects_game(samples, cal.config, inventory)
                   or affects_game(samples, cal.config, with_colour)
                   or affects_game(samples, cal.config, with_colour, pending=colour))
    sample = (frame, balls, None, TableHealth(), extra)
    return int(affects_game([sample] * 36, cal.config, inventory))
