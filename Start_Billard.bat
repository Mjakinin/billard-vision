@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
title Billard Vision + Scoreboard Starter

set "VISION_DIR=%~dp0vision"
set "APP_DIR=%~dp0scoreboard"
set "BILLARD_CAMERA_CONFIG=%VISION_DIR%\data\source_config.json"
if not exist "%VISION_DIR%\data" mkdir "%VISION_DIR%\data"
if not exist "%BILLARD_CAMERA_CONFIG%" echo {}>"%BILLARD_CAMERA_CONFIG%"

echo ============================================================
echo   BILLARD VISION TRACKER + TV SCOREBOARD + ONLINE LIVE-SYNC
echo ============================================================
echo.

if not exist "%VISION_DIR%\.venv\Scripts\python.exe" (
    echo [FEHLER] Python-Umgebung nicht gefunden in: %VISION_DIR%
    pause
    exit /b 1
)

REM Do not terminate unrelated processes or a match in progress.
powershell -NoProfile -Command "if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port | Where-Object { $_ -in 8765,8766,4321 }) { exit 1 }"
if errorlevel 1 (
    echo Port 8765, 8766 oder 4321 belegt. Bitte die laufende Instanz zuerst mit Q beenden.
    pause
    exit /b 1
)
if not exist "%APP_DIR%\node_modules\.bin\astro.cmd" (
    echo Bitte zuerst Setup_Billard.bat ausfuehren.
    pause
    exit /b 1
)
if exist "%USERPROFILE%\CameraProbe\Start_BillardCam.cmd" call "%USERPROFILE%\CameraProbe\Start_BillardCam.cmd"
echo [1/2] Starte Vision-Server (8765) + Read-Only Online-Sync (8766) ...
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
echo   ALLES LAEUFT (LOKAL + ONLINE AUTOMATISCH SYNCHRON)!
echo ============================================================
echo   Hier am PC (Scoreboard):          http://localhost:4321/scoreboard
echo   Hier am PC (Vision-Studio):       http://localhost:8765
echo   Hier am PC (YOLO Label Studio):   http://localhost:8765/yolo-label
echo.
echo   IM WOHNZIMMER (TV / PC / Handy im selben WLAN):
echo     --^>  http://%COMPUTERNAME%:4321/scoreboard
if defined LAN_IP echo     --^>  http://%LAN_IP%:4321/scoreboard
echo.
echo   ONLINE FUER ZUSCHAUER (IMMER SYNCHRON, NUR ANSICHT):
echo     --^>  https://snooker.maxim.tk/scoreboard
echo ============================================================
echo.

start "" "http://localhost:8765"
start "" "http://localhost:4321/scoreboard"

start "" "http://localhost:8765/yolo-label"

:MENU
echo.
echo   [A] Aufnahme + Fotos     [H] Handy-Steuerung    [Y] YOLO Label
echo   [V] Online-Ansicht       [S] Stream-Link        [Q] Beenden
choice /c AHYVSQ /n /m "Taste druecken: "
if errorlevel 255 goto MENU
if errorlevel 6 goto EXIT
if errorlevel 5 goto STREAM
if errorlevel 4 goto VIEW
if errorlevel 3 goto LABEL
if errorlevel 2 goto PHONE
if errorlevel 1 goto RECORD
goto MENU

:RECORD
start "Billard Aufnahme + Fotos - Strg+C zum Stoppen" /D "%VISION_DIR%" cmd /d /c ".venv\Scripts\python.exe scripts\record_match_video.py --url http://127.0.0.1:8765 --fps 10 --photos & pause"
goto MENU

:PHONE
if not exist "%USERPROFILE%\CameraProbe\MiA3-Steuerung.ps1" (
    echo Optionale Mi-A3-Steuerung fehlt.
    goto MENU
)
start "Mi A3 - BillardCam" powershell.exe -NoProfile -File "%USERPROFILE%\CameraProbe\MiA3-Steuerung.ps1"
goto MENU

:LABEL
start "" "http://localhost:8765/yolo-label"
goto MENU

:VIEW
start "" "https://snooker.maxim.tk/scoreboard"
goto MENU

:STREAM
start "Billard Stream" "%VISION_DIR%\Start_Online_Stream.bat"
goto MENU

:EXIT
echo.
"%VISION_DIR%\.venv\Scripts\python.exe" "%VISION_DIR%\scripts\record_match_video.py" --finish
if errorlevel 1 (
    echo Aufnahme konnte nicht sicher abgeschlossen werden. Bitte Aufnahmefenster pruefen.
    goto MENU
)
echo Beende Server und melde Online-Status sauber ab ...
taskkill /FI "WINDOWTITLE eq Billard Vision Tracker (Port 8765)*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Billard Scoreboard (Port 4321)*" /T /F >nul 2>&1
pushd "%VISION_DIR%" >nul 2>&1
"%VISION_DIR%\.venv\Scripts\python.exe" -m app.live_tunnel --offline >nul 2>&1
popd >nul 2>&1
echo Fertig beendet!
timeout /t 2 /nobreak >nul
endlocal
