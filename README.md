# Billard Vision · Snooker, 8-Ball Pool & Russian Pyramid

Real-time computer vision pipeline and live match adjudicator for **Snooker**, **8-Ball Pool**, and **Russian Pyramid**. A single overhead smartphone camera (or the built-in physics simulator) is rectified via homography, analyzed with a custom-trained **YOLO + CIE Lab** perception stack, tracked across shots and player occlusions, and synchronized in real time to the companion scoreboard web app ([`snooker-app`](https://github.com/Mjakinin/snooker-app)).

<p align="center">
  <img src="docs/images/snooker-warped-debug.jpg" alt="Rectified overhead Snooker table with YOLO ball detection, Lab color classification, and calibrated pocket targets" width="100%" />
</p>

---

## Key Capabilities

- **Multi-Discipline Support & Auto-Detection**
  Automatically distinguishes **Snooker**, **8-Ball Pool**, and **Russian Pyramid** from the racked balls on the table, or locks to a manually chosen game mode once a match starts.
- **Automatic Table Calibration & Homography Rectification**
  Detects the 4 table corners and all 6 pockets from a phone mounted above the table (including automatic portrait-to-landscape rotation), warps the playing surface onto a normalized `1000 × 520` top-down plane, and monitors live view health (cloth visibility, missing pockets, camera drift, or stale streams).
- **Hybrid Perception (Custom YOLO + CIE Lab Color Classification)**
  Runs a custom fine-tuned YOLO detector (`models/yolo_maxim_snooker.pt`, GPU-accelerated via CUDA when available, with OpenCV fallback paths) on the rectified top-down view and classifies ball colors in CIE Lab color space with an optional eyedropper color calibration tool for challenging basement/warm lighting.
- **Occlusion-Safe Shot & Inventory Tracking**
  Tracks ball identities, velocities, and pocket drops through a shot state machine (`IDLE → SHOT_IN_PROGRESS → SETTLING → ADJUDICATED`). When a player's arm or body occludes the overhead camera mid-shot, the tracker preserves the last unobstructed pre-shot layout, waits for a clear table, reconciles against the persistent ball inventory, and checks the result against the visible balls. Review ambiguous outcomes on the scoreboard.
- **Server-Side Match Rules & Undo**
  Handles multi-ball pots, fouls, color-sequence rules, respot checks (Cue ball & Snooker colors), house rules (Snooker Easy −1 / Hard −4), simplified 8-Ball & Russian Pyramid scoring, full shot history with pre/post positions, and snapshot-based **Undo**.
- **Built-in Vision Studio & YOLO Label Studio**
  Includes browser-based tools for live calibration, raw vs. warped debug overlays, video replay, built-in physics simulation (no camera required), and an integrated `/yolo-label` annotator + one-click fine-tuning workflow.
- **Isolated Read-Only Online Spectator Stream**
  Runs a strictly read-only viewer server on port `8766` (zero write/admin endpoints, automatic privacy gate when no match is live or camera mode is off) that can be published via Cloudflare Quick Tunnel for live viewing on `snooker.maxim.tk/scoreboard`.

---

## Pipeline & Debug Views

### 1. Table Calibration & Perspective Homography

The pipeline estimates the 4 table corners and 6 pocket locations directly on the raw camera frame (left), then rectifies the surface into a metric-consistent top-down plane where YOLO detection, pocket-proximity filtering, and Lab color classification operate (right).

![Raw camera calibration vs rectified top-down homography debug view](docs/images/pipeline-homography-comparison.jpg)

### 2. Active Shot Tracking & Multi-Discipline Recognition

Left: mid-shot tracking (`STOSS LAEUFT`) with live motion state detection and per-ball velocity vectors. Right: automatic mode classification switching to **Russian Pyramid** (`15 white object balls + yellow cue ball`).

![Active shot velocity tracking and Russian Pyramid multi-discipline detection](docs/images/multi-mode-tracking.jpg)

### 3. Vision Studio Web Interface (with Built-in Simulator)

Open `http://127.0.0.1:8765` to inspect raw or warped debug views, switch between **Live Phone MJPEG**, **Recorded MP4 Replay**, and the **Built-in Physics Simulator**, calibrate corners/colors, or launch the **YOLO Label Studio** (`/yolo-label`).

![Snooker Vision Studio web interface running in simulator mode](docs/images/vision-studio-ui.jpg)

---

## Architecture Overview

```text
Phone MJPEG / MP4 Video / Physics Simulator (app/video_source.py, app/simulator.py)
        │
        ▼
Homography Warp & Live View Health Check (app/calibration.py)
  • 4-corner quad + 6-pocket refinement, cloth chroma & hand/occlusion mask
        │
        ▼
Ball Detection & Lab Color Classification (app/detector.py, app/classifier.py)
  • Custom YOLO on rectified top-down frame (CUDA/CPU) + OpenCV fallback
        │
        ▼
Occlusion-Aware Shot & Pocket Tracker (app/tracker.py)
  • Persistent ball inventory, velocity tracking, pre/post occlusion diffing
        │
        ▼
Match Rules & Game Session (app/game/session.py, app/game/rules.py)
  • Snooker, 8-Ball & Pyramid adjudication, respot verification, Undo
        │
        ├──► Admin Vision Studio & WebSocket :8765 (app/server.py) ◄──► snooker-app Scoreboard
        └──► Read-Only Spectator Server :8766 (app/viewer_server.py) ──► Cloudflare Tunnel (app/live_tunnel.py)
```

---

## Quickstart

### Prerequisites

- **Python 3.11+** (tested on Python 3.13, Windows & Linux)
- Optional: **NVIDIA GPU + CUDA** for fast YOLO inference (falls back to CPU / OpenCV automatically)
- Optional: Companion scoreboard repo [`snooker-app`](https://github.com/Mjakinin/snooker-app) cloned next to this repository

### 1. Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On Linux/macOS, activate with `source .venv/bin/activate`.)*

### 2. Start the Vision Server (Works Immediately via Built-in Simulator)

```powershell
.\.venv\Scripts\python.exe -m app.run_server
```

Then open **Vision Studio** at **http://127.0.0.1:8765**.

- Without a camera connected, click **Simulator** in the right-hand panel to test table auto-detection, ball tracking, and shot adjudication immediately.
- To run with a real table, mount a smartphone overhead (0.6× ultra-wide lens recommended), start an MJPEG stream app (e.g. *Screen Stream* / *IP Webcam*), paste the stream URL in Vision Studio, and run **Auto-Detect Tisch & Löcher** once.

### 3. Windows One-Click Launchers (Table Setup)

| Script | Purpose |
| --- | --- |
| `Start_Billard.bat` | Opens Vision Studio, Scoreboard and YOLO Label. Press A for video and photos (Ctrl+C in the recording window stops both), H for Mi A3 controls, Y for labels, V for the viewer, S for a stream link or Q to quit. |
| `Start_Online_Stream.bat` | Opens a read-only Cloudflare Quick Tunnel for port `8766` so remote viewers can follow live scores & camera stream without admin access. |
| `start_scrcpy_handy.bat` | Optional wireless ADB/`scrcpy` helper for monitoring the mounted phone screen. |

---

## Live Match Workflow

1. **Calibrate once:** Click **Auto-Detect Tisch & Löcher** (or place the 4 table corners manually). Saved geometry reloads automatically on reconnect; resolution changes or camera obstruction lock scoring safely until the view recovers.
2. **Start match & confirm rack:** Choose players and game mode. A complete rack locks automatically after stable frames, or confirm a partial starting inventory via **Startbestand bestätigen**. Once confirmed, the game mode stays locked until **Neues Spiel** — even across reconnects or restarts.
3. **Play & respot:** Wait briefly after each shot for adjudication. Re-spotted colors or cue ball are verified automatically once stable (with a manual **Wieder aufgesetzt** button as fallback).
4. **Review decisions:** Wait for the ready signal. If the table is blocked, let the camera see the balls again. Use Undo and manual scoring to correct a wrong call.

## Recording & automatic replay

- In the Windows launcher, press **A** to record video at a target of **10 fps** and sample training frames. Stop with **Ctrl+C** in the recording window. The scoreboard displays recording status. Inspect the final status if the camera disconnects.
- Once the server verifies a readable recording (including usable partial recordings), it queues an analysis. Keep the tracker running and install FFmpeg with libx264 on PATH. An interrupted analysis restarts on the next launch.
- Open **Vision Studio → Spielanalysen** at [localhost:8765/analysen](http://127.0.0.1:8765/analysen). Select a shot, step through frames with the arrow keys, or pause at each decision. Toggle detector boxes, tracked balls, masks and pockets separately.
- Replay uses the saved starting calibration, the game mode when recording ends and the models available at analysis time. It reconstructs a fresh two-player game with easy foul settings. Manual corrections and prior match history are absent. Start before the break and record one game mode per video for meaningful scores.
- Original videos live under `data/uploads/`. Each analysis adds a rectified MP4, frame log and status under `data/replays/<recording>/`. Check `analysis.log` there if processing fails. Recording starts on request. There is no retroactive buffer.

---

## Training by game mode

Choose the game in YOLO Label Studio before editing or training. Review proposals and confirm labels. For 8-Ball, label the individual numbers, including stripes. The detector finds the balls, the pool classifier (`models/pool_colors.npz`) estimates their identity and the tracker checks consistency over time. Pyramid can use `models/yolo_pyramid.pt`. Keep a separate recording for evaluation before adding its frames to training.

### Snooker detector training

Large recordings (`data/`) and trained model weights (`models/`) are intentionally gitignored to keep the repository lightweight. To train or adapt the detector to your own table and lighting:

1. Capture frames from the live table via `/yolo-label` or `scripts/auto_capture_yolo_frames.py`.
2. Annotate balls and pockets in **YOLO Label Studio** (`http://127.0.0.1:8765/yolo-label`).
3. Export & train directly from the UI or via CLI:
   ```powershell
   .\.venv\Scripts\python.exe scripts\train_maxim_yolo.py
   ```
   The exporter reserves the benchmark images before splitting by session. For a single session it reserves the last fifth for validation. A dark ball next to a pocket or the cue ball at the rail gets an extra exposure and contrast variant in the training split only. The recorder samples uncertain classifications and movement along the rail more frequently, while filtering repeats and obstructed views.

---

### Optional Snooker color model

The universal ball detector can combine its usual color estimates with `models/snooker_colors.npz` for Snooker streams, replays and label proposals. 8-Ball and Pyramid use their own classifiers. Set `VISION_SNOOKER_COLORS=0` before starting the tracker to disable this model. Missing or invalid weights also fall back to classic colors.

Use **YOLO + Farb-KI trainieren** in Label Studio. The server compares the installed pair, each candidate separately and the combined pair on local frames 59–69, 212–251 and the IDs in `scripts/holdout.json`. Color scoring checks both raw and inventory-constrained predictions. The Snooker video check uses the detector and tracker on two clips, including the disappearance of black. These clips test tracking only. They do not verify scoring or foul decisions.

Keep `data/edge_check/edge_reference.mp4` (a copy of `maxim_live_match_20261228_003134.mp4`) and its matching `calibration.json` together. Both files are local and excluded from Git. The reference video must be 10 fps. The annotated intervals in `scripts/edge_replay.py` start after the last training capture. Reserve them for evaluation. Missing reference data prevents automatic promotion.

Extra detections are reported separately from those affecting play. For a single extra with every labelled ball matched, the check compares Snooker sessions with and without that detection. It checks startup, scoring, turn, prompts and persistent tracks. Keep the local data/edge_check/hand_case.json together with hand_reference.mp4 (a copy of maxim_live_match_20261227_184608.mp4) for the recorded hand test. Other single extras are held for 36 frames as a synthetic stress test. Ambiguous extras still count in full.

A candidate must improve at least one metric without worsening another on either camera or in any scored interval. Ties keep the current weights. If both candidates qualify separately, their combination must also preserve the improvements. When the combination fails, only the separately validated YOLO replacement is eligible.

The server switches approved models between frames and invalidates the label cache. Each run stores its decisions, logs and previous weights for changed models under `data/yolo_snooker/training_runs/`. Standalone training scripts only produce candidates.

The optional **Nur schwierige Frames** filter in Label Studio saves uncertain auto-captures or conflicting color predictions and skips repeated layouts. Use manual captures for missed detections and regular samples of ordinary play.

---

## Project Structure

```text
snooker-vision-tracker/
├── app/
│   ├── calibration.py       # Table corner & pocket detection, homography warp, health/hand mask
│   ├── classifier.py        # CIE Lab ball color classification & game-mode auto-detection
│   ├── detector.py          # Custom YOLO + OpenCV hybrid detector manager
│   ├── tracker.py           # Multi-frame ball tracking, shot state machine, occlusion handling
│   ├── pipeline.py          # Real-time threaded loop, broadcast/debug rendering, JPEG caching
│   ├── simulator.py         # Built-in 2D billiard physics simulator for offline dev & testing
│   ├── video_source.py      # MJPEG stream, MP4 video replay, and simulator source wrapper
│   ├── server.py            # FastAPI admin API, MJPEG streams, WebSocket (/ws), Label Studio
│   ├── viewer_server.py     # Strictly read-only spectator FastAPI app (port 8766)
│   ├── live_tunnel.py       # Automated Cloudflare Quick Tunnel + heartbeat publisher
│   ├── run_server.py        # Dual-stack IPv4/IPv6 launcher for admin + viewer servers
│   ├── game/
│   │   ├── rules.py         # Snooker, 8-Ball & Russian Pyramid scoring, fouls, Undo
│   │   └── session.py       # Persistent ball inventory reconciliation & match state
│   └── static/              # Vision Studio UI, Color Labeler & YOLO Label Studio
├── scripts/                 # Recording, crop extraction, holdout split & YOLO training scripts
├── tests/                   # 72 automated tests for vision pipeline & match adjudication rules
└── docs/images/             # Pipeline, tracking & Vision Studio debug visuals
```

---

## Running Tests

The test suite runs offline using isolated temporary data directories (never touching `data/match_state.json`):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The unit and integration tests cover homography health checks, occlusion preservation, pocket filtering, subtle shot detection, multi-ball pots, fouls, respot verification, mode locking, and Undo.

---

## Known Limitations

- **First ball hit:** In Snooker and 8-Ball, verify first contact yourself. Pocketed balls and final positions cannot reliably establish collision order. In Free Pyramid, the tracker checks certain single pots for evidence of a second ball moving. This is a heuristic and does not verify every contact.

- **First-contact / Free Ball / Foul & Miss:** Complex referee judgment calls in Snooker (such as subtle non-contact fouls or Free Ball nominations) remain under human confirmation.
- **Exact spot accuracy:** Respot verification confirms a ball returned stably to the table, while exact millimeter spot placement is checked by the players.
- **Identical reds under full occlusion:** Red balls share a collective inventory count; individual IDs of indistinguishable reds are not preserved across complete body occlusion.
