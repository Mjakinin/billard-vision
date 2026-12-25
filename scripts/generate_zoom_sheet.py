"""
Grabs the current live warped table + generates a crisp 5x zoomed contact sheet
of every detected ball (numbered 1..N with the current predicted label) into
data/dataset/zoom_sheets/ so Maxim can quickly confirm/correct tricky balls!
"""
from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.calibration import TableCalibrator
from app.detector import DetectorManager


def main() -> None:
    out_dir = ROOT / "data" / "dataset" / "zoom_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_url = "http://127.0.0.1:8765/api/snapshot/raw_clean"
    with urllib.request.urlopen(snap_url, timeout=6) as resp:
        frame = cv2.imdecode(np.frombuffer(resp.read(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Kein Bild vom Server erhalten")

    cal = TableCalibrator(storage_path=ROOT / "data" / "calibration.json")
    cal.auto_detect_table(frame, persist=False)
    warped = cal.warp(frame)
    hm, _ = cal.detect_hand_mask(frame.shape, warped)
    dm = DetectorManager()
    balls, apps = dm.yolo_pool.detect_raw_with_appearances(
        frame, cal, "8ball", warped_frame=warped, hand_mask=hm
    )

    ts = datetime.now().strftime("%H%M%S")
    vis = warped.copy()
    for i, b in enumerate(balls):
        cv2.circle(vis, (int(b.x), int(b.y)), 13, (0, 255, 0), 2)
        cv2.putText(vis, f"{i+1}:{b.label}", (int(b.x) - 24, max(16, int(b.y) - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(vis, f"{i+1}:{b.label}", (int(b.x) - 24, max(16, int(b.y) - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    table_path = out_dir / f"table_{ts}.jpg"
    cv2.imwrite(str(table_path), vis)

    if balls:
        cols = min(6, len(balls))
        rows = (len(balls) + cols - 1) // cols
        cell = 136
        grid = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
        for i, b in enumerate(balls):
            ix, iy = int(round(b.x)), int(round(b.y))
            patch = warped[max(0, iy - 16) : min(warped.shape[0], iy + 17), max(0, ix - 16) : min(warped.shape[1], ix + 17)]
            if patch.size == 0:
                continue
            up = cv2.resize(patch, (108, 108), interpolation=cv2.INTER_NEAREST)
            r_i, c_i = divmod(i, cols)
            y0, x0 = r_i * cell, c_i * cell
            grid[y0 + 24 : y0 + 132, x0 + 14 : x0 + 122] = up
            cv2.putText(grid, f"{i+1}: {b.label}", (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        sheet_path = out_dir / f"zooms_{ts}.jpg"
        cv2.imwrite(str(sheet_path), grid)
        print(json.dumps({"table": str(table_path), "sheet": str(sheet_path), "count": len(balls)}))
    else:
        print(json.dumps({"table": str(table_path), "sheet": None, "count": 0}))


if __name__ == "__main__":
    main()
