@echo off
chcp 65001 >nul
title Billard Vision + Scoreboard Starter

set "VISION_DIR=C:\Users\maxim\.gemini\antigravity\scratch\snooker-vision-tracker"
set "APP_DIR=C:\Users\maxim\.gemini\antigravity\scratch\snooker-app"

if not exist "%VISION_DIR%\.venv\Scripts\python.exe" (
    if exist "%~dp0.venv\Scripts\python.exe" set "VISION_DIR=%~dp0"
)

echo ============================================================
echo   BILLARD VISION TRACKER (GPU) + LIVE SCOREBOARD
echo ============================================================
echo.

if not exist "%VISION_DIR%\.venv\Scripts\python.exe" (
    echo [FEHLER] Python-Umgebung nicht gefunden in: %VISION_DIR%
    pause
    exit /b 1
)

echo [1/2] Starte Vision-Server (YOLO GPU auf Port 8765, IPv4+IPv6) ...
start "Billard Vision Tracker (Port 8765)" /min cmd /k "cd /d ""%VISION_DIR%"" && .venv\Scripts\python.exe -m app.run_server"

echo [2/2] Starte Scoreboard-Server (Port 4321) ...
if exist "%APP_DIR%\dist\index.html" (
    start "Billard Scoreboard (Port 4321)" /min cmd /k "cd /d ""%APP_DIR%"" && npx astro preview --host --port 4321"
) else (
    start "Billard Scoreboard (Port 4321)" /min cmd /k "cd /d ""%APP_DIR%"" && npm run build && npx astro preview --host --port 4321"
)

echo.
echo Warte 3 Sekunden bis beide Server bereit sind ...
timeout /t 3 /nobreak >nul

set "LAN_IP="
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /R /C:"IPv4.*192\.168\."') do (
    if not defined LAN_IP set "LAN_IP=%%a"
)
if defined LAN_IP set "LAN_IP=%LAN_IP: =%"

echo.
echo ============================================================
echo   ALLES LAEUFT!
echo ============================================================
echo   Hier am PC (Vision-Steuerung):  http://127.0.0.1:8765
echo   Hier am PC (Scoreboard):        http://127.0.0.1:4321/scoreboard
echo.
echo   IM WOHNZIMMER (TV / PC / Handy im selben WLAN):
echo     --^>  http://%COMPUTERNAME%:4321/scoreboard
echo     --^>  http://%COMPUTERNAME%.local:4321/scoreboard
if defined LAN_IP echo     --^>  http://%LAN_IP%:4321/scoreboard
echo ============================================================
echo.

start "" "http://127.0.0.1:8765"
start "" "http://127.0.0.1:4321/scoreboard"

echo Druecke eine beliebige Taste, um BEIDE Server wieder sauber zu beenden ...
pause >nul

echo.
echo Beende Vision-Tracker und Scoreboard ...
taskkill /FI "WINDOWTITLE eq Billard Vision Tracker (Port 8765)*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Billard Scoreboard (Port 4321)*" /T /F >nul 2>&1
echo Fertig beendet!
timeout /t 2 /nobreak >nul
