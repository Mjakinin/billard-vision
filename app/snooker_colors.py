"""Small Snooker-only colour head. Training and inference share the crop transform."""
from pathlib import Path

import cv2
import numpy as np

from app.models import SNOOKER_INVENTORY

COLORS = tuple(SNOOKER_INVENTORY)


def crop(frame, x, y, radius):
    # Stay inside the sphere even near the rail. The position itself is not a feature.
    size = max(5, round(1.25 * radius))
    patch = cv2.getRectSubPix(frame, (size, size), (float(x), float(y)))
    return cv2.resize(patch, (8, 8), interpolation=cv2.INTER_AREA)


def features(patches):
    # Trim glare and edges; preserve chroma differences in the dark end of the table.
    values = np.asarray(patches).reshape(-1, 64, 3)
    q = np.partition(values, (12, 31, 51), axis=1)[:, [12, 31, 51]].astype(np.float32)
    chroma = q[:, :, [0, 2]] - q[:, :, 1:2]
    return np.concatenate(((q - 100) / 80, chroma / 40), axis=2).reshape(-1, 15)


class SnookerColors:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["colors"]) != COLORS:
                raise ValueError("Unexpected Snooker colour order")
            self.mix = float(data["mix"])
            self.weights = [data[k] for k in ("w1", "b1", "w2", "b2")]
        if not 0 <= self.mix <= 1 or any(not np.isfinite(w).all() for w in self.weights):
            raise ValueError("Invalid Snooker weights")
        if [w.shape for w in self.weights] != [(15, 32), (32,), (32, 8), (8,)]:
            raise ValueError("Invalid Snooker network shape")

    def predict(self, patches):
        w1, b1, w2, b2 = self.weights
        logits = np.maximum(0, features(patches) @ w1 + b1) @ w2 + b2
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)
