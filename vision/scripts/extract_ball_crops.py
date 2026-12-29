"""
Extracts unique, deduplicated zoomed ball crops + table-context previews from
recorded gameplay frames (`data/dataset/raw_frames/`) into `data/dataset/crops/`
for ultra-fast 1-click labeling in the browser (`/label`) and GPU classifier training.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.calibration import TableCalibrator
from app.detector import DetectorManager


def extract_crops(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    max_new_crops: int = 450,
) -> Dict[str, int]:
    raw_dir = raw_dir or (ROOT / "data" / "dataset" / "raw_frames")
    out_dir = out_dir or (ROOT / "data" / "dataset" / "crops")
    img_dir = out_dir / "img"
    ctx_dir = out_dir / "ctx"
    img_dir.mkdir(parents=True, exist_ok=True)
    ctx_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        manifest: Dict[str, dict] = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"processed_frames": [], "items": []}

    processed_set = set(manifest.get("processed_frames", []))
    items: List[dict] = manifest.get("items", [])

    # Track recently added ball patches per spatial grid cell to avoid duplicate stationary balls!
    # Map (gx, gy) -> list of 16x16 Lab thumbnails already queued
    seen_patches: Dict[tuple[int, int], List[np.ndarray]] = {}
    for it in items:
        p = img_dir / it["crop_file"]
        if p.exists():
            im = cv2.imread(str(p))
            if im is not None:
                thumb = cv2.resize(im, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
                key = (int(it["wx"] // 18), int(it["wy"] // 18))
                seen_patches.setdefault(key, []).append(thumb)

    frames = sorted(raw_dir.glob("frame_*.jpg"))
    cal = TableCalibrator(storage_path=ROOT / "data" / "calibration.json")
    dm = DetectorManager()

    new_frames = 0
    new_crops = 0
    next_id = len(items) + 1
    calibrated_once = False

    for fpath in frames:
        if fpath.name in processed_set:
            continue
        if new_crops >= max_new_crops:
            break
        frame = cv2.imread(str(fpath))
        if frame is None:
            continue
        if not calibrated_once:
            cal.auto_detect_table(frame, persist=False)
            calibrated_once = True

        warped = cal.warp(frame)
        wh, ww = warped.shape[:2]
        hm, hd = cal.detect_hand_mask(frame.shape, warped)
        health = cal.check_live_health(frame.shape, warped, hand_detected=hd)
        if health.obstructed:
            processed_set.add(fpath.name)
            continue

        balls = dm.yolo_pool.detect_raw(
            frame, cal, "8ball", warped_frame=warped, hand_mask=hm, obstructed=False
        )

        # Save clean cropped ball patches (36x36 warped -> 64x64) + 220x140 table context
        for b in balls:
            if new_crops >= max_new_crops:
                break
            ix, iy = int(round(b.x)), int(round(b.y))
            r_box = 18  # 36x36 warped pixels (~20px ball + 8px local baize rim for lighting context)
            x1, x2 = max(0, ix - r_box), min(ww, ix + r_box)
            y1, y2 = max(0, iy - r_box), min(wh, iy + r_box)
            patch = warped[y1:y2, x1:x2]
            if patch.shape[0] < 20 or patch.shape[1] < 20:
                continue
            crop64 = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_CUBIC)
            thumb = cv2.resize(crop64, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)

            # Deduplicate identical stationary balls across frames
            gx, gy = int(b.x // 18), int(b.y // 18)
            is_dup = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for prev_t in seen_patches.get((gx + dx, gy + dy), []):
                        if float(np.mean(np.abs(thumb - prev_t))) < 11.5:
                            is_dup = True
                            break
                    if is_dup:
                        break
                if is_dup:
                    break
            if is_dup:
                continue

            seen_patches.setdefault((gx, gy), []).append(thumb)
            cid = f"crop_{next_id:05d}"
            crop_name = f"{cid}.jpg"
            ctx_name = f"{cid}_ctx.jpg"
            cv2.imwrite(str(img_dir / crop_name), crop64, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            # Context window (260x160 around ball on warped table with crisp ring marking target ball)
            cx1, cx2 = max(0, ix - 130), min(ww, ix + 130)
            cy1, cy2 = max(0, iy - 80), min(wh, iy + 80)
            ctx = warped[cy1:cy2, cx1:cx2].copy()
            cv2.circle(ctx, (ix - cx1, iy - cy1), 15, (60, 245, 130), 2, cv2.LINE_AA)
            cv2.imwrite(str(ctx_dir / ctx_name), ctx, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            items.append(
                {
                    "id": cid,
                    "frame": fpath.name,
                    "crop_file": crop_name,
                    "ctx_file": ctx_name,
                    "wx": round(float(b.x), 1),
                    "wy": round(float(b.y), 1),
                    "raw_x": round(float(b.raw_x), 1),
                    "raw_y": round(float(b.raw_y), 1),
                    "raw_r": round(float(b.raw_radius), 1),
                    "pred_class": b.color,
                    "pred_label": b.label,
                    "pred_conf": round(float(b.confidence), 3),
                    "label": None,  # set by user: white | solid_1..7 | eight_8 | stripe_9..15 | not_a_ball | skip
                }
            )
            next_id += 1
            new_crops += 1

        processed_set.add(fpath.name)
        new_frames += 1

    manifest["processed_frames"] = sorted(processed_set)
    manifest["items"] = items
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    labeled_n = sum(1 for it in items if it.get("label") and it["label"] != "skip")
    return {
        "total_frames_available": len(frames),
        "new_frames_processed": new_frames,
        "new_crops_added": new_crops,
        "total_crops": len(items),
        "labeled_crops": labeled_n,
    }


if __name__ == "__main__":
    res = extract_crops()
    print(json.dumps(res, ensure_ascii=False))
