"""Start a local server recording. Ctrl+C finalizes and verifies the video."""
import argparse
import json
import signal
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--max-minutes", type=float, default=0, help="0 = ohne Zeitlimit")
    parser.add_argument("--photos", action="store_true")
    parser.add_argument("--finish", action="store_true", help="Laufende Aufnahme vor dem Beenden sichern")
    args = parser.parse_args()
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def call(path):
        req = Request(args.url + "/api/recording/" + path, method="POST",
                      headers={"X-Billard-Recorder": "1"})
        with urlopen(req, timeout=30 if args.finish else 5) as response:
            return json.load(response)

    try:
        if args.finish:
            info = call("finish")
            if info["state"] != "idle":
                print(info["message"], info["filename"], flush=True)
            return int(info["state"] == "error")
        info = call(f"start?fps={args.fps}&minutes={args.max_minutes}&photos={int(args.photos)}")
        token = info["token"]
        print("Strg+C zum Stoppen und Prüfen |", info["filename"], flush=True)
        while True:
            status = info["message"] or "REC"
            print(f"{status} | {info['seconds']} s | {info['frames']} Bilder | {info['photos']} Fotos {info['warning']}", flush=True)
            if info["state"] in ("done", "error", "warning"):
                return 0 if info["state"] == "done" else 1
            time.sleep(.5 if stopping else 1)
            info = call(("stop" if stopping else "pulse") + "?token=" + token)
    except HTTPError as exc:
        print("Aufnahme nicht gestartet oder getrennt:", exc.read().decode("utf8", "replace"))
    except OSError as exc:
        if args.finish and isinstance(getattr(exc, "reason", None), ConnectionRefusedError):
            return 0
        print("Vision-Server nicht erreichbar:", exc)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
