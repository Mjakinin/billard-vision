"""Small 8-ball exemplar classifier shared by label proposals and live detection."""
from pathlib import Path

import cv2
import numpy as np

from app.models import EIGHTBALL_INVENTORY

CLASSES = tuple(EIGHTBALL_INVENTORY)
MIN_FRAMES = 8
_GRID = np.hypot(*np.mgrid[-7:8, -7:8])
_DISK = _GRID <= 7
_CORE = _GRID <= 4


def features(frame, x, y, radius):
    # The warped camera image flattens balls vertically. Avoid the cloth and
    # keep the cap and stripe statistics independent of the ball's rotation.
    r = max(6, min(22, round(radius)))
    patch = cv2.getRectSubPix(frame, (round(1.75*r), round(1.35*r)), (float(x), float(y)))
    patch = cv2.resize(patch, (15, 15), interpolation=cv2.INTER_AREA).astype(np.float32)
    pixels = patch[_DISK]
    b, g, red = pixels.T
    channels = np.column_stack((pixels / 80, (red-g)/32, (b-g)/32))
    q = np.partition(channels, (8, 37, 74, 111, 140), axis=0)[[8, 37, 74, 111, 140]]
    bright = (patch.min(2) > 145) & (np.ptp(patch, axis=2) < 52)
    return np.r_[q.ravel(), bright[_DISK].mean()*4, bright[_CORE].mean()*2,
                 (pixels.max(1) < 65).mean()*2].astype(np.float32)


class PoolColors:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["classes"]) != CLASSES:
                raise ValueError("Incompatible pool model")
            self.samples = data["features"]
            self.labels = data["labels"]
            self.training = set(data["training"].tolist())
            self.testing = set(data["testing"].tolist())
        if (self.samples.shape != (len(self.labels), 28) or not np.isfinite(self.samples).all()
                or not len(self.labels) or self.labels.min() < 0 or self.labels.max() >= len(CLASSES)):
            raise ValueError("Invalid pool model")
        self.indices = [np.flatnonzero(self.labels == i) for i in range(len(CLASSES))]
        self.norms = np.sum(self.samples**2, axis=1)

    def predict(self, samples):
        # Average up to three nearest examples per class, so common balls
        # cannot outvote rare ones just because they stayed on the table.
        x = np.asarray(samples, dtype=np.float32)
        distances = np.maximum(0, np.sum(x*x, axis=1)[:, None] + self.norms - 2*x@self.samples.T)
        scores = np.full((len(x), len(CLASSES)), 1.e-4)
        for i, ids in enumerate(self.indices):
            if len(ids):
                k = min(3, len(ids))
                near = np.partition(distances[:, ids], k-1, axis=1)[:, :k]
                scores[:, i] = np.mean(np.exp(-near/1.35), axis=1)
        return scores / scores.sum(axis=1, keepdims=True)

    @staticmethod
    def blend(classic, learned):
        weight = min(.96, .55 + float(max(learned)))
        return {name: (1-weight)*classic.get(name, 0.) + weight*float(score)
                for name, score in zip(CLASSES, learned)}


def pocket_debris(frame, x, y, r, pockets):
    # A small protruding crescent includes the brown pocket liner. Distance
    # alone also removes the playable dark eight hanging over the lip.
    if r >= 14 or not any(np.hypot(x-p.x, y-p.y) < 1.36*p.radius for p in pockets):
        return False
    b,g,red = np.median(cv2.getRectSubPix(frame, (17,17), (float(x), float(y))), axis=(0,1))
    return 32 < red < 105 and red-g > 14 and g >= b-2


def proposals(balls):
    from app.classifier import GlobalBallAssigner
    # Always use a fresh, full set here. Never use the active game's inventory.
    result = GlobalBallAssigner("8ball").assign({i:b.class_probs for i,b in enumerate(balls)},
                                                min_slot_prob=0.)
    return [{"cls":result[i][0], "x":b.x, "y":b.y, "r":b.radius}
            for i,b in enumerate(balls) if i in result]
