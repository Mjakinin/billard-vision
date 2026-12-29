"""
Silently captures diverse raw frames from the mounted overhead phone camera while playing,
skipping duplicate static frames so we build a high-signal local training dataset for
fine-tuning YOLOv8 directly on Maxim's RTX 4070 SUPER!
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np


def grab_single_frame(url: str, timeout: float = 5.0) -> np.ndarray | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if "image/jpeg" in ctype:
                arr = np.frombuffer(resp.read(), dtype=np.uint8)
                return cv2.imdecode(arr, cv2.IMREAD_COLOR)
            buf = b""
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                chunk = resp.read(16384)
                if not chunk:
                    break
                buf += chunk
                s = buf.find(b"\xff\xd8")
                e = buf.find(b"\xff\xd9", s + 2) if s != -1 else -1
                if s != -1 and e != -1:
                    arr = np.frombuffer(buf[s : e + 2], dtype=np.uint8)
                    return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765/api/snapshot/raw_clean")
    parser.add_argument("--out", default="data/dataset/raw_frames")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--interval", type=float, default=3.5)
    parser.add_argument("--min-diff", type=float, default=1.8)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("frame_*.jpg"))
    next_idx = len(existing) + 1
    saved = 0
    prev_small: np.ndarray | None = None

    print(f"Recording up to {args.max_frames} diverse frames into {out_dir} (every {args.interval}s)...")
    while saved < args.max_frames:
        t0 = time.monotonic()
        frame = grab_single_frame(args.url)
        if frame is not None and frame.shape[0] > 200 and frame.shape[1] > 200:
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 160))
            if prev_small is None or float(np.mean(cv2.absdiff(small, prev_small))) >= args.min_diff:
                path = out_dir / f"frame_{next_idx:04d}.jpg"
                cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                prev_small = small
                saved += 1
                next_idx += 1
                if saved % 10 == 0 or saved == 1:
                    print(f"  Saved {saved}/{args.max_frames} ({path.name}, shape={frame.shape})")
        wait_s = args.interval - (time.monotonic() - t0)
        if wait_s > 0:
            time.sleep(wait_s)
    print(f"Done! Captured {saved} diverse frames in {out_dir}")


if __name__ == "__main__":
    main()
