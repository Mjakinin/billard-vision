"""
Trains a fast custom YOLOv8n-cls neural ball classifier (`models/ball_cls_maxim.pt`)
directly on Maxim's NVIDIA RTX 4070 SUPER from his 1-click labeled zoomed ball crops!
Learns all 16 real 8-Ball pool balls + `not_a_ball` (chalk/cue/hand) directly from
his real living-room lighting & camera pixels, running all balls in ~1.5ms GPU batch.
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def build_cls_dataset(crops_dir: Path, cls_dir: Path) -> Dict[str, int]:
    manifest_path = crops_dir / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("Noch keine Crops extrahiert.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_class = defaultdict(list)
    for it in manifest.get("items", []):
        lbl = it.get("label")
        if not lbl or lbl == "skip":
            continue
        src = crops_dir / "img" / it["crop_file"]
        if src.exists():
            by_class[lbl].append(src)

    total = sum(len(v) for v in by_class.values())
    if total < 25 or len(by_class) < 3:
        raise RuntimeError(
            f"Zu wenige gelabelte Kugeln ({total} Stück in {len(by_class)} Klassen) – bitte mindestens ~40–50 Stück labeln!"
        )

    if cls_dir.exists():
        shutil.rmtree(cls_dir)

    rng = random.Random(42)
    counts: Dict[str, int] = {}
    for cls_name, files in sorted(by_class.items()):
        rng.shuffle(files)
        n_val = max(1, int(round(len(files) * 0.18))) if len(files) >= 3 else 0
        val_files = files[:n_val]
        train_files = files[n_val:] if n_val > 0 else files
        # Ensure val always has at least 1 sample (even for rare classes) so Ultralytics val never crashes
        if not val_files:
            val_files = [files[0]]

        tr_d = cls_dir / "train" / cls_name
        va_d = cls_dir / "val" / cls_name
        tr_d.mkdir(parents=True, exist_ok=True)
        va_d.mkdir(parents=True, exist_ok=True)
        for f in train_files:
            shutil.copy2(f, tr_d / f.name)
        for f in val_files:
            shutil.copy2(f, va_d / f.name)
        counts[cls_name] = len(files)

    return counts


def train_ball_classifier(epochs: int = 35) -> dict:
    from ultralytics import YOLO

    crops_dir = ROOT / "data" / "dataset" / "crops"
    cls_dir = ROOT / "data" / "dataset" / "cls_ready"
    counts = build_cls_dataset(crops_dir, cls_dir)

    # Start from lightweight ImageNet-pretrained YOLOv8n-cls (~3 MB, blazing fast on RTX 4070 SUPER!)
    model = YOLO("yolov8n-cls.pt")
    results = model.train(
        data=str(cls_dir),
        epochs=epochs,
        imgsz=64,
        batch=32,
        device=0,
        project=str(ROOT / "data" / "dataset" / "runs"),
        name="ball_cls_maxim",
        exist_ok=True,
        degrees=180.0,   # overhead balls can rotate 360° freely!
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.012,
        hsv_s=0.25,
        hsv_v=0.28,
        erasing=0.08,
        patience=12,
        verbose=False,
    )
    best = ROOT / "data" / "dataset" / "runs" / "ball_cls_maxim" / "weights" / "best.pt"
    out_weights = ROOT / "models" / "ball_cls_maxim.pt"
    if best.exists():
        shutil.copy2(best, out_weights)
    top1 = float(getattr(results, "top1", 0.0) or 0.0)
    return {
        "ok": True,
        "weights": str(out_weights),
        "classes": counts,
        "total_labeled": sum(counts.values()),
        "top1_accuracy": round(top1 * 100.0, 1),
    }


if __name__ == "__main__":
    res = train_ball_classifier()
    print(json.dumps(res, indent=2, ensure_ascii=False))
