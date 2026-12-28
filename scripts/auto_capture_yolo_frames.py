"""Collect distinct training frames from the local tracker, without a second phone stream."""
import argparse
import json
import random
import time
import urllib.request


class ShotSampler:
    def __init__(self):
        self.last_event = None
        self.moving = False
        self.next_motion = 0
        self.next_rest = 0
        self.last_capture = -float("inf")
        self.clear_since = None

    def choose(self, state, now):
        if state.get("mode") != "stream" or state.get("paused"):
            self.clear_since = None
            return
        health = state.get("health") or {}
        phase = state.get("tracker_state")
        moving = phase in ("SHOT_IN_PROGRESS", "SETTLING")
        # A short shot can start and finish between two polls.
        event = state.get("last_shot")
        if moving and not self.moving:
            self.next_motion = now + random.uniform(.25, .75)
        if (self.moving and not moving) or (event and event != self.last_event):
            self.next_rest = 0
            self.clear_since = None
        self.last_event = event
        self.moving = moving
        if (health.get("obstructed") or health.get("hand_detected")
                or health.get("visible_pockets", 0) < 6):
            self.clear_since = None
            return
        priority = state.get("priority", False)
        if moving:
            self.clear_since = None
            if phase == "SHOT_IN_PROGRESS" and (
                now >= self.next_motion or (priority and now - self.last_capture >= 1)
            ):
                self.last_capture = now
                self.next_motion = now + random.uniform(2, 4)
                return "motion"
        elif phase == "IDLE":
            if self.clear_since is None:
                self.clear_since = now
            if now - self.clear_since >= .35 and (
                now >= self.next_rest or (priority and now - self.last_capture >= 1.5)
            ):
                self.last_capture = now
                self.next_rest = now + 5  # also catch manual repositioning
                return "rest"


def sample_frames(url, max_minutes, stop):
    sampler = ShotSampler()
    deadline = time.monotonic() + 60 * max_minutes
    count = 0
    print("Foto-Sampler aktiv: Tischlagen und Bewegung", flush=True)
    while not stop.is_set() and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/yolo-label/sample-state", timeout=4) as response:
                kind = sampler.choose(json.load(response), time.monotonic())
            if kind:
                req = urllib.request.Request(
                    f"{url}/api/yolo-label/capture?sample={kind}", method="POST")
                with urllib.request.urlopen(req, timeout=5) as response:
                    result = json.load(response)
                if result.get("ok"):
                    count += 1
                    print(f"  Foto {count}: Frame {result['item']['frame_number']} ({kind})", flush=True)
        except Exception as exc:
            print(f"  [warn] {exc}", flush=True)
            stop.wait(1)
        stop.wait(.25)
    print(f"Fertig: {count} Fotos in /yolo-label.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--max-minutes", type=float, default=15)
    args = parser.parse_args()
    from threading import Event
    sample_frames(args.url, args.max_minutes, Event())


if __name__ == "__main__":
    main()
