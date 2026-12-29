"""Training-frame selection. This module never changes the game state."""
from math import hypot

import cv2

from app.snooker_edges import near_rail


def priority_frame(balls, width, height):
    """Catch uncertainty, contact and motion at the rail without polling the camera."""
    for b in balls:
        if b.confidence < .65 or (b.class_probs and b.class_probs.get(b.color, 0) < .7):
            return True
        if not near_rail(b.x, b.y, width, height):
            continue
        if b.vx*b.vx + b.vy*b.vy > 4:
            return True
        if b.color in ("black", "blue", "white") and any(
            other is not b and hypot(b.x-other.x, b.y-other.y) < 3*b.radius
            for other in balls
        ):
            return True
    return False


def same_layout(proposed, boxes):
    previous = [b for b in boxes if b["cls"] != "pocket"]
    return len(previous) == len(proposed) and all(
        any((a["x"] - b["x"])**2 + (a["y"] - b["y"])**2 <= 6**2 for b in previous)
        for a in proposed
    )


def sample_phase(state, balls):
    # Practice shots can move balls before a game is locked.
    if state == "IDLE" and any(b.vx*b.vx + b.vy*b.vy > 9 for b in balls):
        return "SHOT_IN_PROGRESS"
    return state


def sample_preview(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (250, 130),
                      interpolation=cv2.INTER_AREA)


def similar_sample(preview, previous):
    # Require a local change roughly the size of part of a ball.
    # Ignore scattered compression noise and small exposure fluctuations.
    delta = cv2.absdiff(preview, previous)
    changed = cv2.threshold(delta, 13, 1, cv2.THRESH_BINARY)[1]
    return cv2.boxFilter(changed, cv2.CV_16U, (9, 9), normalize=False).max() < 12
