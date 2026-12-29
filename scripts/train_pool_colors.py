"""Train only from reviewed pool frames. Compare both heads on the same YOLO detections."""
import json
from collections import Counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.calibration import TableCalibrator, label_pockets
from app.detector import CustomWarpedYOLODetector
from app.pool_colors import CLASSES, MIN_FRAMES, PoolColors, features, proposals


def eligible(meta):
    rows = []
    skipped = []
    for key, row in meta.items():
        if row.get("game_mode") != "8ball" or not row.get("verified"):
            continue
        labels = [b["cls"] for b in row["boxes"] if b["cls"] != "pocket"]
        if not labels or len(set(labels)) != len(labels) or not set(labels).issubset(CLASSES):
            skipped.append(row["frame_number"])
        else:
            rows.append((key, row))
    return sorted(rows, key=lambda pair: pair[1]["frame_number"]), skipped


def split(rows, active):
    # Hold out complete frames, never individual balls. Keep the same test
    # images for later rounds and never test on the active model's training set.
    test = set(active.testing if active else ())
    fresh = [k for k, _ in rows if not active or k not in active.training | test]
    target = max(2, len(rows)//5)
    need = max(0, target - sum(k in test for k,_ in rows))
    if need:
        test.update(fresh[int((i+.5)*len(fresh)/need)] for i in range(need) if fresh)
    return [[pair for pair in rows if (pair[0] in test) == flag] for flag in (False, True)]


def score(boxes, predictions):
    total = Counter(frames=1, balls=len(boxes), exact=0, groups=0, white=0, eight=0, perfect=0)
    if boxes and predictions:
        costs = np.array([[(b["x"]-p["x"])**2+(b["y"]-p["y"])**2 for p in predictions] for b in boxes])
        for i,j in zip(*linear_sum_assignment(np.minimum(costs, 17**2))):
            if costs[i,j] > 16**2:
                continue
            c, guess = boxes[i]["cls"], predictions[j]["cls"]
            total["groups"] += int(c.split("_")[0] == guess.split("_")[0])
            if c == guess:
                total["exact"] += 1
                if c in ("white","eight_8"):
                    total[c.split("_")[0]] += 1
    total["perfect"] = int(total["exact"] == len(boxes) == len(predictions))
    return total


def improved(old, new):
    # Avoid replacing a head for a single lucky ball on a small test set.
    return (new["exact"] >= old["exact"] + max(2, int(.01*old["balls"]))
            and all(new[k] >= old[k] for k in ("groups","white","eight","perfect")))


def train(meta, directory, models, run, calibration_path):
    rows, skipped = eligible(meta)
    if len(rows) < MIN_FRAMES:
        raise ValueError(f"{MIN_FRAMES} eindeutige 8-Pool-Bilder nötig, bisher {len(rows)}")
    active_path = models / "pool_colors.npz"
    active = PoolColors(active_path) if active_path.is_file() else None
    train_rows, test_rows = split(rows, active)
    if len(test_rows) < 2 or len(train_rows) < 6:
        raise ValueError("Weitere unabhängige Bilder für den Vergleich nötig")

    def read(key, row):
        image = cv2.imread(str(directory / "images" / f"{key}.jpg"))
        if image is None:
            raise ValueError(f"Frame {row['frame_number']} fehlt")
        return image, [b for b in row["boxes"] if b["cls"] != "pocket"]

    samples, labels = [], []
    for key,row in train_rows:
        image, boxes = read(key,row)
        for b in boxes:
            samples.append(features(image, b["x"], b["y"], b["r"]))
            labels.append(CLASSES.index(b["cls"]))
    if len(set(labels)) < 6:
        raise ValueError("Bitte mehr verschiedene Kugeln aus der Anfangsphase bestätigen")
    path = run / "pool_colors.npz"
    np.savez_compressed(path, features=samples, labels=labels, classes=CLASSES,
                        training=[k for k,_ in train_rows], testing=[k for k,_ in test_rows])
    candidate = PoolColors(path)
    det = CustomWarpedYOLODetector(models / "yolo_maxim_snooker.pt", use_colors=False)
    if not det.available:
        raise RuntimeError("YOLO nicht verfügbar")
    results = [Counter(), Counter()]
    cal = TableCalibrator(calibration_path)
    default = cal.config.pockets
    for key,row in test_rows:
        image, boxes = read(key,row)
        pockets = [b for b in row["boxes"] if b["cls"] == "pocket"]
        cal.config.pockets = label_pockets(default, pockets) if len(pockets)==6 else default
        balls,_ = det.detect_warped_with_appearances(image, cal, game_mode="8ball")
        inputs = [features(image,b.x,b.y,b.radius) for b in balls]
        for stats,head in zip(results, (active,candidate)):
            guesses = balls
            if head and balls:
                guesses = [b.model_copy(update={"class_probs":head.blend(b.class_probs, pred)})
                           for b,pred in zip(balls, head.predict(inputs))]
            stats.update(score(boxes, proposals(guesses)))
    old,new = results
    accepted = improved(old,new)
    report = dict(accepted=accepted, old=old, new=new, skipped=skipped,
                  train=[r["frame_number"] for _,r in train_rows],
                  test=[r["frame_number"] for _,r in test_rows])
    (run/"comparison.json").write_text(json.dumps(report,indent=2))
    return report
