"""Train candidate weights only. Frozen session splits for Maxim's two cameras."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.calibration import TableCalibrator, label_pockets
from app.classifier import GlobalBallAssigner
from app.detector import CustomWarpedYOLODetector
from app.snooker_colors import COLORS, SnookerColors, crop, features
from app.models import SNOOKER_INVENTORY
from app.snooker_edges import near_rail

DATA = ROOT / "data" / "yolo_snooker"
WEIGHTS = ROOT / "models" / "yolo_maxim_snooker.pt"
OUT = DATA / "color_runs" / time.strftime("%Y%m%d-%H%M%S")


def dataset():
    numbers = json.loads((DATA / "frame_numbers.json").read_text())
    meta = json.loads((DATA / "meta.json").read_text())
    holdout = set(json.loads((ROOT / "scripts" / "holdout.json").read_text()))
    splits = {name: [] for name in ("train", "val_old", "val_new", "test_old", "test_new", "excluded")}
    for key, row in sorted(meta.items()):
        if row.get("game_mode", "snooker") != "snooker" or not row.get("verified"):
            continue
        i = numbers[key]
        balls = [b for b in row["boxes"] if b["cls"] != "pocket"]
        counts = Counter(b["cls"] for b in balls)
        if not balls or not (DATA / "images" / (key + ".jpg")).exists():
            continue
        if any(v > SNOOKER_INVENTORY.get(c, 0) for c, v in counts.items()):
            group = "excluded"
        elif key in holdout or 59 <= i <= 69:
            group = "test_old"
        elif 212 <= i <= 251:
            group = "test_new"
        elif 86 <= i <= 94:
            group = "val_old"
        elif 293 <= i <= 318:
            group = "val_new"
        else:
            group = "train"
        splits[group].append((i, key, balls))
    return splits


def read(key):
    frame = cv2.imread(str(DATA / "images" / (key + ".jpg")))
    if frame is None:
        raise ValueError(key)
    return frame


def examples(rows):
    patches, labels, old, edge = [], [], [], []
    for i, key, balls in rows:
        frame = read(key)
        for b in balls:
            patches.append(crop(frame, b["x"], b["y"], b["r"]))
            labels.append(COLORS.index(b["cls"]))
            old.append(i < 188)
            edge.append(b["cls"] in ("black", "blue") and
                        near_rail(b["x"], b["y"], frame.shape[1], frame.shape[0]))
    return np.array(patches), np.array(labels), np.array(old), np.array(edge)


def train(rows, augmented, emphasize_edges=False):
    x, y, old, edge = rows
    rng = np.random.default_rng(42)
    if augmented:
        # Learn a conservative contrast/colour transfer from training sessions only.
        center = np.median(x, axis=(1, 2))
        def palette(mask):
            return np.array([np.median(center[mask & (y == i)], axis=0) for i in range(len(COLORS))])
        a, b = palette(old), palette(~old)
        slope = np.clip(((a-a.mean(0))*(b-b.mean(0))).sum(0) / ((a-a.mean(0))**2).sum(0), .55, 1.4)
        offset = b.mean(0) - slope * a.mean(0)
        extra = []
        for _ in range(3):
            shape = (len(x), 1, 1, 1)
            blend = rng.uniform(0, 1, shape) * old.reshape(shape)
            z = x + blend * (x * slope + offset - x)
            z = z * rng.uniform(.83, 1.17, shape) + rng.normal(0, 2, (len(x), 1, 1, 3))
            z += rng.normal(0, 3, z.shape)
            extra.append(z.clip(0, 255).astype(np.uint8))
        x = np.concatenate([x] + extra)
        y = np.tile(y, 4)
        if emphasize_edges:
            selected = np.tile(edge, 4)
            x = np.concatenate((x, x[selected]))
            y = np.concatenate((y, y[selected]))
    torch.manual_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = nn.Sequential(nn.Linear(15, 32), nn.ReLU(), nn.Linear(32, 8)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=.012)
    X = torch.tensor(features(x), device=dev)
    Y = torch.tensor(y, device=dev, dtype=torch.long)
    loss = nn.CrossEntropyLoss(weight=torch.bincount(Y).float().rsqrt())
    for _ in range(60):
        for chunk in torch.randperm(len(Y), device=dev).split(512):
            opt.zero_grad(set_to_none=True)
            loss(net(X[chunk]), Y[chunk]).backward()
            opt.step()
    return dict(colors=COLORS, w1=net[0].weight.detach().cpu().numpy().T,
                b1=net[0].bias.detach().cpu().numpy(), w2=net[2].weight.detach().cpu().numpy().T,
                b2=net[2].bias.detach().cpu().numpy())


def detect(rows, detector, cal, stats=None, check_extra=None):
    meta = json.loads((DATA / "meta.json").read_text())
    default = cal.config.pockets
    for _, key, gt in rows:
        frame = read(key)
        pockets = [b for b in meta[key]["boxes"] if b["cls"] == "pocket"]
        cal.config.pockets = label_pockets(default, pockets) if len(pockets) == 6 else default
        balls, _ = detector.detect_warped_with_appearances(frame, cal)
        dist = np.array([[np.hypot(b.x-g["x"], b.y-g["y"]) for g in gt] for b in balls]).reshape(len(balls), len(gt))
        r, c = linear_sum_assignment(np.where(dist <= 14, dist, 1e5))
        matched = {j: gt[k]["cls"] for j, k in zip(r, c) if dist[j, k] <= 14}
        if stats is not None:
            detected_pockets = detector.latest_yolo_pockets
            stats.update(balls=len(matched), false_balls=len(balls)-len(matched))
            if check_extra is not None:
                stats["live_false_balls"] += (check_extra(key, frame, balls, matched, gt)
                                               if len(balls) > len(matched) else 0)
            if len(pockets) == 6:
                found = detected_pockets
                distances = np.array([[np.hypot(x-p["x"], y-p["y"]) for p in pockets]
                                      for x, y, *_ in found]).reshape(-1, 6)
                a, b = linear_sum_assignment(np.where(distances <= 14, distances, 1e5))
                hits = int((distances[a, b] <= 14).sum())
                stats.update(pockets=hits, false_pockets=len(found)-hits)
        patches = [crop(frame, b.x, b.y, b.radius) for b in balls]
        base = np.array([[b.class_probs.get(name, 0.) for name in COLORS] for b in balls]).reshape(-1, 8)
        yield len(gt), patches, base, matched
    cal.config.pockets = default


def evaluate(frames, model, mix):
    stats = Counter()
    mistakes = Counter()
    for total, patches, base, matched in frames:
        scores = base if not mix or not patches else (1-mix)*base + mix*model.predict(patches)
        probs = {j: dict(zip(COLORS, row)) for j, row in enumerate(scores)}
        assigned = GlobalBallAssigner().assign(probs, min_slot_prob=0.)
        stats.update(frames=1, labels=total, matched=len(matched), predictions=len(base))
        for j, expected in matched.items():
            raw = COLORS[scores[j].argmax()]
            final = assigned.get(j, ("unknown",))[0]
            stats["raw"] += int(raw == expected)
            stats["assigned"] += int(final == expected)
            stats["cue_errors"] += int((expected == "white") != (final == "white"))
            if final != expected:
                mistakes[expected + "->" + final] += 1
    return dict(stats, mistakes=dict(mistakes))


def main(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    split = dataset()
    report = {"frames": {k: [r[0] for r in v] for k, v in split.items()},
              "yolo_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()}
    for group, rows in split.items():
        if not rows and group != "excluded":
            raise ValueError(f"No verified examples for {group}")
    data = examples(split["train"])
    for camera in (data[2], ~data[2]):
        if len(np.unique(data[1][camera])) != len(COLORS):
            raise ValueError("Both cameras need examples of every Snooker colour")
    print(out, len(data[0]), "training crops", flush=True)
    report["training_crops"] = len(data[0])
    detector = CustomWarpedYOLODetector(WEIGHTS, use_colors=False)
    assert detector.available, detector.error
    cal = TableCalibrator(ROOT / "data" / "calibration.json")
    def collect(stage):
        return {k: list(detect(rows, detector, cal)) for k, rows in split.items() if k.startswith(stage)}
    val = collect("val")
    candidates = {}
    report["validation"] = {}
    for variant in ("plain", "aug", "edge"):
        weights = train(data, variant != "plain", variant == "edge")
        path = out / f"{variant}.npz"
        np.savez(path, **weights, mix=1.)
        model = SnookerColors(path)
        for mix in (0., .5, .8, 1.):
            name = "classic" if not mix else f"{path.stem}-{mix}"
            if name in candidates:
                continue
            metrics = {k: evaluate(f, model, mix) for k, f in val.items()}
            if any(not v["matched"] for v in metrics.values()):
                raise ValueError("No matching detections for one camera")
            report["validation"][name] = metrics
            # Both camera generations count equally. Prefer the global assignment.
            score = sum((2*v["assigned"] + v["raw"] - 2*v["cue_errors"]) / v["matched"] for v in metrics.values())
            candidates[name] = (score, weights, mix)
    winner = max(candidates, key=lambda k: candidates[k][0])
    _, weights, mix = candidates[winner]
    report["choice"] = winner
    np.savez(out / "candidate.npz", **weights, mix=mix)
    model = SnookerColors(out / "candidate.npz")
    test = collect("test")
    report["test"] = {name: {k: evaluate(f, model, w) for k, f in test.items()}
                      for name, w in [("classic", 0.), ("candidate", mix)]}
    installed = WEIGHTS.with_name("snooker_colors.npz")
    if installed.exists():
        current = SnookerColors(installed)
        report["test"]["installed"] = {k: evaluate(f, current, current.mix) for k, f in test.items()}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("Selected:", winner)
    for stage in ("validation", "test"):
        for name, groups in report[stage].items():
            print(name, [(k,v["raw"],v["assigned"],v["matched"],v["cue_errors"]) for k,v in groups.items()])
    return report["test"]


if __name__ == "__main__":
    main()
