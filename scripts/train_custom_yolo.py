"""
Prepares a cropped horizontal-table YOLO dataset from recorded live gameplay frames
in `data/dataset/raw_frames/` (auto-pre-labeling balls + cueball with our Hybrid detector
so Maxim only has to review/correct edge cases!) and optionally fine-tunes `yolo_pool.pt`
directly on his NVIDIA RTX 4070 SUPER into `models/yolo_maxim_table.pt`.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.calibration import TableCalibrator
from app.detector import DetectorManager


def crop_table_roi(frame: np.ndarray, cal: TableCalibrator):
    h, w = frame.shape[:2]
    xs = [c.x for c in cal.config.corners]
    ys = [c.y for c in cal.config.corners]
    bx1 = max(0, int(min(xs) - 24))
    by1 = max(0, int(min(ys) - 24))
    bx2 = min(w, int(max(xs) + 24))
    by2 = min(h, int(max(ys) + 24))
    crop = frame[by1:by2, bx1:bx2]
    ch, cw = crop.shape[:2]
    rot = bool(cal.config.rotate_portrait and ch > cw * 1.1)
    if rot:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop, (bx1, by1, cw, ch, rot)


def raw_pt_to_crop(rx: float, ry: float, meta):
    bx1, by1, cw, ch, rot = meta
    lx, ly = rx - bx1, ry - by1
    if rot:
        return ly, (cw - 1) - lx
    return lx, ly


def build_prelabeled_dataset(raw_dir: Path, out_dir: Path) -> int:
    frames = sorted(raw_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError(f"Keine Frames in {raw_dir} gefunden!")

    img_train = out_dir / "images" / "train"
    lbl_train = out_dir / "labels" / "train"
    img_val = out_dir / "images" / "val"
    lbl_val = out_dir / "labels" / "val"
    preview_dir = out_dir / "previews"
    for d in (img_train, lbl_train, img_val, lbl_val, preview_dir):
        d.mkdir(parents=True, exist_ok=True)

    cal = TableCalibrator(storage_path=ROOT / "data" / "calibration.json")
    dm = DetectorManager()
    count = 0

    for idx, fpath in enumerate(frames):
        frame = cv2.imread(str(fpath))
        if frame is None:
            continue
        if idx == 0:
            cal.auto_detect_table(frame, persist=False)
        warped = cal.warp(frame)
        hm, _ = cal.detect_hand_mask(frame.shape, warped)
        health = cal.check_live_health(frame.shape, warped, hand_detected=bool(np.any(hm > 0)))
        if health.obstructed:
            continue

        balls = dm.yolo_pool.detect_raw(
            frame, cal, "8ball", warped_frame=warped, hand_mask=hm, obstructed=False
        )
        crop, meta = crop_table_roi(frame, cal)
        ch, cw = crop.shape[:2]

        is_val = (idx % 6 == 0) and idx > 0
        img_dest = (img_val if is_val else img_train) / fpath.name
        lbl_dest = (lbl_val if is_val else lbl_train) / f"{fpath.stem}.txt"
        cv2.imwrite(str(img_dest), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        lines = []
        prev = crop.copy()
        for b in balls:
            cx, cy = raw_pt_to_crop(b.raw_x, b.raw_y, meta)
            r = max(5.5, b.raw_radius * 1.10)
            if not (2 <= cx < cw - 2 and 2 <= cy < ch - 2):
                continue
            cls_id = 2 if b.color == "white" else 0
            nw = min(1.0, (2.0 * r) / cw)
            nh = min(1.0, (2.0 * r) / ch)
            nx = float(np.clip(cx / cw, 0.0, 1.0))
            ny = float(np.clip(cy / ch, 0.0, 1.0))
            lines.append(f"{cls_id} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}")
            col = (255, 255, 255) if cls_id == 2 else (60, 235, 130)
            cv2.rectangle(prev, (int(cx - r), int(cy - r)), (int(cx + r), int(cy + r)), col, 1)

        lbl_dest.write_text("\n".join(lines), encoding="utf-8")
        if idx % 5 == 0:
            cv2.imwrite(str(preview_dir / fpath.name), prev)
        count += 1

    yaml_text = (
        f"path: {out_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: ball\n"
        f"  1: cue\n"
        f"  2: cueball\n"
    )
    (out_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Pre-labeled {count} cropped table frames into {out_dir}")
    return count


def train_model(dataset_dir: Path, epochs: int = 40) -> Path:
    from ultralytics import YOLO

    base_weights = ROOT / "models" / "yolo_pool.pt"
    model = YOLO(str(base_weights))
    model.train(
        data=str(dataset_dir / "dataset.yaml"),
        epochs=epochs,
        imgsz=960,
        batch=8,
        device=0,
        project=str(ROOT / "data" / "dataset" / "runs"),
        name="maxim_table_v1",
        exist_ok=True,
        hsv_h=0.012,
        hsv_s=0.35,
        hsv_v=0.30,
        fliplr=0.5,
        flipud=0.5,
        mosaic=0.6,
        patience=15,
    )
    best = ROOT / "data" / "dataset" / "runs" / "maxim_table_v1" / "weights" / "best.pt"
    target = ROOT / "models" / "yolo_maxim_table.pt"
    if best.exists():
        shutil.copy2(best, target)
        print(f"Saved custom trained model to {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/dataset/raw_frames")
    parser.add_argument("--out-dir", default="data/dataset/yolo_ready")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    build_prelabeled_dataset(ROOT / args.raw_dir, ROOT / args.out_dir)
    if args.train:
        train_model(ROOT / args.out_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()
