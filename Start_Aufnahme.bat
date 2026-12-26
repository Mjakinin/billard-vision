@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
title Billard Match-Video + Foto-Sampler Aufnahme

set "VISION_DIR=C:\Users\maxim\.gemini\antigravity\scratch\snooker-vision-tracker"
if not exist "%VISION_DIR%\.venv\Scripts\python.exe" (
    if exist "%~dp0.venv\Scripts\python.exe" set "VISION_DIR=%~dp0"
)

set "RUNNING="
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /R /C:":8765 .*LISTENING"') do (
    if not defined RUNNING set "RUNNING=%%a"
)

if not defined RUNNING (
    echo [HINWEIS] Vision-Server auf Port 8765 laeuft nicht!
    echo Bitte zuerst Start_Billard.bat starten, dann nochmal versuchen.
    pause
    exit /b 1
)

echo ============================================================
echo   BILLARD AUFNAHME (MATCH-VIDEO MP4 + YOLO FOTO-SAMPLER)
echo ============================================================
echo   - Video (10 FPS, max 15 Min): data\uploads\maxim_live_match_*.mp4
echo   - Fotos (bis 40 Stellungen):  /yolo-label (nur bei 6/6 Taschen)
echo   - Stoppen jederzeit mit Strg+C im jeweiligen Fenster!
echo ============================================================
echo.

start "Billard Foto-Sampler" cmd /k "cd /d ""%VISION_DIR%"" && .venv\Scripts\python.exe scripts\auto_capture_yolo_frames.py --url http://localhost:8765 --max-frames 40 --interval 5.0 --min-diff 0.0018"
cd /d "%VISION_DIR%"
.venv\Scripts\python.exe scripts\record_match_video.py --url http://localhost:8765 --fps 10 --max-minutes 15

echo.
echo Video-Aufnahme beendet!
pause
endlocal
