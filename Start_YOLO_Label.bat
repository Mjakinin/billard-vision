@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
title YOLO Label Studio Starter

set "VISION_DIR=C:\Users\maxim\.gemini\antigravity\scratch\snooker-vision-tracker"
if not exist "%VISION_DIR%\.venv\Scripts\python.exe" (
    if exist "%~dp0.venv\Scripts\python.exe" set "VISION_DIR=%~dp0"
)

set "RUNNING="
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /R /C:":8765 .*LISTENING"') do (
    if not defined RUNNING set "RUNNING=%%a"
)

if not defined RUNNING (
    echo Vision-Server laeuft noch nicht - starte ihn im Hintergrund...
    start "Billard Vision Tracker (Port 8765)" /min cmd /k "cd /d ""%VISION_DIR%"" && .venv\Scripts\python.exe -m app.run_server"
    timeout /t 3 /nobreak >nul
) else (
    echo Vision-Server laeuft bereits - PID !RUNNING!.
)

echo Oeffne YOLO Label Studio im Browser...
start "" "http://localhost:8765/yolo-label"
timeout /t 1 /nobreak >nul
endlocal
