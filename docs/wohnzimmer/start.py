"""Windows living-room deployment. Keep user data outside both Git checkouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import webbrowser

TRACKER = Path(__file__).resolve().parents[2]
BOARD = TRACKER.parent / "snooker-app"
HOME = TRACKER.parent / "Spielbetrieb"
ACTIVE = HOME / "aktiv.json"
URL = "http://127.0.0.1:4321/scoreboard/"


def run(folder, *cmd, timeout=600):
    subprocess.run(cmd, cwd=folder, check=True, timeout=timeout)


def revision(repo):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def prepare(old, offline):
    if offline and old:
        return old
    if not offline:
        for repo in (TRACKER, BOARD):
            run(repo, "git", "pull", "--ff-only", "origin", "main", timeout=12)
    version = [revision(repo) for repo in (TRACKER, BOARD)]
    if old and old["version"] == version:
        return old

    requirements = TRACKER / "docs/wohnzimmer/requirements.txt"
    env = HOME / ("python-" + hashlib.sha256(requirements.read_bytes()).hexdigest()[:12])
    python = env / "Scripts/python.exe"
    if not (env / "installed").exists():
        run(HOME, sys.executable, "-m", "venv", env)
        run(HOME, python, "-m", "pip", "install", "-r", requirements)
        (env / "installed").touch()

    release = Path(tempfile.mkdtemp(prefix="spiel-", dir=HOME))
    for folder in ("app", "spielmodelle"):
        shutil.copytree(TRACKER / folder, release / folder, ignore=shutil.ignore_patterns("__pycache__"))
    if old and old["version"][1] == version[1]:
        dist = Path(old["dist"])
    else:
        run(BOARD, "npm.cmd", "ci", "--no-audit", "--no-fund")
        run(BOARD, "npm.cmd", "run", "build")
        dist = release / "dist"
        shutil.copytree(BOARD / "dist", dist)
    if not (dist / "scoreboard/index.html").exists():
        raise RuntimeError("Scoreboard fehlt")
    return dict(version=version, python=str(python), release=str(release), dist=str(dist))


def ready(url):
    try:
        with urllib.request.urlopen(url, timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def start(config):
    python = config["python"]
    tracker = subprocess.Popen([python, "-m", "uvicorn", "app.server:app", "--host", "127.0.0.1",
                                "--port", "8765"], cwd=config["release"])
    board = None
    try:
        board = subprocess.Popen([python, "-m", "http.server", "4321", "--bind", "127.0.0.1"],
                                 cwd=config["dist"])
        for _ in range(90):
            if tracker.poll() is not None or board.poll() is not None:
                break
            if ready("http://127.0.0.1:8765/api/state") and ready(URL):
                return tracker, board
            time.sleep(.5)
        raise RuntimeError("Server nicht bereit")
    except BaseException:
        for proc in (tracker, board):
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Lokale Version ohne Update starten")
    parser.add_argument("--check", action="store_true", help="Start testen und wieder beenden")
    args = parser.parse_args()
    for port in (4321, 8765):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                if ready(URL) and ready("http://127.0.0.1:8765/api/state"):
                    if not args.check:
                        webbrowser.open(URL)
                    return
                raise RuntimeError(f"Port {port} bereits belegt. Bitte zuerst die andere Anwendung schliessen.")
    data = HOME / "data"
    data.mkdir(parents=True, exist_ok=True)
    os.environ.update(VISION_DATA_DIR=str(data), GIT_TERMINAL_PROMPT="0",
                      OPENVINO_TELEMETRY_DISABLED="1", OPENBLAS_NUM_THREADS="1")
    os.environ.setdefault("BILLARD_CPU_WIDTH", "768")
    if args.check:
        os.environ["VISION_AUTOCONNECT"] = "0"
    old = json.loads(ACTIVE.read_text()) if ACTIVE.exists() else None
    try:
        config = prepare(old, args.offline)
        servers = start(config)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        if not old:
            raise
        print("Update fehlgeschlagen, starte letzte Version.", error)
        config = old
        servers = start(old)
    try:
        if config != old:
            tmp = ACTIVE.with_suffix(".tmp")
            tmp.write_text(json.dumps(config))
            tmp.replace(ACTIVE)
        if args.check:
            print("Tracker und Scoreboard bereit.")
            return
        webbrowser.open(URL)
        print("Billard laeuft. Zum Beenden hier Strg+C druecken.")
        while all(proc.poll() is None for proc in servers):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in servers:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


if __name__ == "__main__":
    main()
