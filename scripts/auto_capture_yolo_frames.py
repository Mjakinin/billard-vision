"""
Smart background dataset capturer for `/yolo-label`:
- Polls the local Vision Server RAM snapshot (`0` extra Wi-Fi connections to the phone!).
- Only calls `POST /api/yolo-label/capture` when the table layout has genuinely changed
  since the last saved frame (avoids saving duplicate still images while idle).
- Stops automatically once `max_frames` diverse frames are collected.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--interval", type=float, default=4.0)
    parser.add_argument("--min-diff", type=float, default=0.0045)
    args = parser.parse_args()

    prev_gray = None
    captured = 0
    print(f"Smart YOLO Auto-Capture active (up to {args.max_frames} diverse frames)...", flush=True)

    while captured < args.max_frames:
        try:
            st = json.loads(urllib.request.urlopen(f"{args.url}/api/state", timeout=4).read())
            if st.get("mode") != "stream":
                time.sleep(args.interval)
                continue

            # Skip mid-blur fast frames and dark/obstructed table frames (<6 pockets)
            t_state = st.get("tracker_state", "IDLE")
            visible_pockets = (st.get("health") or {}).get("visible_pockets", 0)
            if t_state == "SHOT_IN_PROGRESS" or visible_pockets < 6:
                time.sleep(1.5)
                continue

            raw_bytes = urllib.request.urlopen(
                f"{args.url}/api/snapshot/warped_clean", timeout=4
            ).read()
            img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                time.sleep(args.interval)
                continue

            gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 0)
            if prev_gray is not None and prev_gray.shape == gray.shape:
                diff_ratio = float(np.mean(cv2.absdiff(gray, prev_gray) > 18))
                if diff_ratio < args.min_diff:
                    time.sleep(args.interval)
                    continue

            req = urllib.request.Request(f"{args.url}/api/yolo-label/capture", method="POST")
            res = json.loads(urllib.request.urlopen(req, timeout=5).read())
            if res.get("ok"):
                prev_gray = gray
                captured += 1
                item = res.get("item", {})
                print(
                    f"  Captured {captured}/{args.max_frames}: {item.get('id')} "
                    f"({len(item.get('boxes', []))} balls pre-labeled)",
                    flush=True,
                )
        except Exception as exc:
            print(f"  [warn] {exc}", flush=True)

        time.sleep(args.interval)

    print(f"Done! Captured {captured} diverse frames into /yolo-label.", flush=True)


if __name__ == "__main__":
    main()
