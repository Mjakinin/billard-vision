"""
Records a clean raw live-match MP4 directly from the local Vision Server RAM snapshot
(`/api/snapshot/raw_clean`) at ~10 FPS with ZERO extra load on the phone Wi-Fi!
The resulting MP4 in `data/uploads/` can be replayed offline inside Vision Studio to
reproduce & verify full games (shots, pots, fouls, respots, turn switches).
"""

from __future__ import annotations

import argparse
import signal
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

_stop = False


def _handle_sig(_sig, _frame) -> None:
    global _stop
    _stop = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://192.168.0.125:8765")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-minutes", type=float, default=12.0)
    parser.add_argument("--out", default="")
    parser.add_argument("--photos", action="store_true", help="Run the YOLO photo sampler alongside the recording")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    out_dir = Path("data/uploads")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        Path(args.out)
        if args.out
        else out_dir / f"maxim_live_match_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    )

    writer = None
    frames = 0
    max_frames = int(args.fps * 60.0 * args.max_minutes)
    period = 1.0 / max(1.0, args.fps)
    t_start = time.perf_counter()

    print(f"Recording clean live match MP4 -> {out_path} ({args.fps:.0f} FPS, max {args.max_minutes:.0f} min)...", flush=True)
    sampler = None
    stop = threading.Event()
    if args.photos:
        from auto_capture_yolo_frames import sample_frames
        sampler = threading.Thread(target=sample_frames, args=(args.url, args.max_minutes, stop), daemon=True)
        sampler.start()
    try:
        while not _stop and frames < max_frames and time.perf_counter() - t_start < 60 * args.max_minutes:
            t0 = time.perf_counter()
            try:
                data = urllib.request.urlopen(
                    f"{args.url}/api/snapshot/raw_clean", timeout=3
                ).read()
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    if writer is None:
                        h, w = img.shape[:2]
                        writer = cv2.VideoWriter(
                            str(out_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            args.fps,
                            (w, h),
                        )
                        print(f"  Stream locked: {w}x{h}", flush=True)
                    writer.write(img)
                    frames += 1
                    if frames % 100 == 0:
                        elapsed = time.perf_counter() - t_start
                        print(f"  Recorded {frames} frames ({elapsed:.0f}s) -> {out_path.name}", flush=True)
            except Exception as exc:
                print(f"  [warn] {exc}", flush=True)
                time.sleep(0.5)
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)
    finally:
        stop.set()
        if writer is not None:
            writer.release()
        if sampler:
            sampler.join(timeout=6)
        print(f"Finished recording {frames} frames to {out_path}", flush=True)


if __name__ == "__main__":
    main()
