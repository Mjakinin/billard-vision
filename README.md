# Snooker Vision Tracker

Lokaler OpenCV + FastAPI Vision-Service fuer automatische Snooker-Kugel-, Farb-, Stoss- und Taschen-Erkennung mit Live-WebSocket-Sync fuer `snooker-app`.

## Features

- **Auto-Detect fuer Tisch & 6 Taschen:** Erkennt gruenes Tuch, 4 Tischecken (Homographie-Draufsicht) und prueft, ob alle 6 Taschen sichtbar sind (mit Live-Health-Meldungen bei Verdeckung oder fehlenden Taschen).
- **Rohbild-Erkennung + Homographie-Projektion:** Kugeln werden direkt im scharfen, unverzerrten Kamerabild erkannt (keine verzerrten Ovale an der hinteren Bande), und nur ihre Mittelpunkte `(x, y)` werden per Homographie auf den `1000x520`-Tisch & die 6 Taschen projiziert.
- **2 umschaltbare Detektoren (direkt im Vision Studio vergleichbar):**
  - **YOLO (GPU/CPU):** Vortrainierte YOLOv8-Billard/Snooker-Gewichte (`models/yolo_pool.pt` & `models/yolo_snooker.pt`), laeuft automatisch auf NVIDIA CUDA (z. B. RTX 4070 SUPER in wenigen ms) oder auf jeder Laptop-CPU.
  - **OpenCV Raw (Laptop):** Ultraleichte klassische Erkennung ohne ML-Modell mit Tuch-Schattenfilter fuer jeden Laptop.
- **8-Farben-Erkennung (Lab + HSV):** Unterscheidet Weiss (Foul), Rot (+1), Gelb (+2), Gruen (+3), Braun (+4), Blau (+5), Pink (+6) und Schwarz (+7) inklusive optionaler 1-Klick-Farbpipette fuer echtes Kellerlicht.
- **Eingebauter Snooker-Simulator:** Vollstaendiger Ende-zu-Ende-Test ganz ohne echte Kamera.
- **Kamera- & Video-ready:** Unterstuetzt `.mp4`-Clips sowie WLAN-IP-Kamera-Streams (z. B. *IP Webcam* / *DroidCam* vom Smartphone oder Tablet).
- **Live-WebSocket (`ws://localhost:8765/ws`):** Pusht `shot_started`, `ball_potted`, `shot_ended` und `health` direkt ins Snooker-Leaderboard.

## Lokal starten

Am schnellsten starten beide Apps (Vision Studio + Scoreboard) zusammen mit:

```powershell
.\start_demo.ps1
```

Oder einzeln:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 0.0.0.0 --port 8765
```

Danach im Browser oeffnen:
- **Vision Studio:** `http://localhost:8765`
- **Scoreboard (separat in `snooker-app` gestartet):** `http://localhost:4321/scoreboard`

## Tests ausfuehren

```powershell
.\.venv\Scripts\pytest.exe -v
```
