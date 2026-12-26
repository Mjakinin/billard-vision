@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
title Billard Vision + Scoreboard Starter

set "VISION_DIR=C:\Users\maxim\.gemini\antigravity\scratch\snooker-vision-tracker"
set "APP_DIR=C:\Users\maxim\.gemini\antigravity\scratch\snooker-app"

if not exist "%VISION_DIR%\.venv\Scripts\python.exe" (
    if exist "%~dp0.venv\Scripts\python.exe" set "VISION_DIR=%~dp0"
)

echo ============================================================
echo   BILLARD VISION TRACKER + TV SCOREBOARD + ONLINE LIVE-SYNC
echo ============================================================
echo.

if not exist "%VISION_DIR%\.venv\Scripts\python.exe" (
    echo [FEHLER] Python-Umgebung nicht gefunden in: %VISION_DIR%
    pause
    exit /b 1
)

REM --- Port-Check: alte blockierende Prozesse auf 8765 / 8766 / 4321 sauber erkennen ---
for %%P in (8765 8766 4321) do (
    set "BUSY_PID="
    for /f "tokens=5" %%a in ('netstat -ano ^| findstr /R /C:":%%P .*LISTENING"') do (
        if not defined BUSY_PID set "BUSY_PID=%%a"
    )
    if defined BUSY_PID (
        echo [HINWEIS] Port %%P ist noch von PID !BUSY_PID! belegt - beende alten Prozess...
        taskkill /PID !BUSY_PID! /T /F >nul 2>&1
        timeout /t 1 /nobreak >nul
        set "STILL_PID="
        for /f "tokens=5" %%a in ('netstat -ano ^| findstr /R /C:":%%P .*LISTENING"') do (
            if not defined STILL_PID set "STILL_PID=%%a"
        )
        if defined STILL_PID (
            echo.
            echo [WARNUNG] Port %%P wird noch von PID !STILL_PID! ^(Admin-Prozess^) blockiert!
            echo   Bitte kurz im Task-Manager ^(Strg+Shift+Esc -^> Details -^> PID !STILL_PID!^)
            echo   beenden und Start_Billard.bat danach erneut starten.
            echo.
            pause
            exit /b 1
        )
    )
)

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

:MENU
echo Optionen: [a] = Aufnahme starten  ^|  [v] = Online-Ansicht  ^|  [y] = YOLO Label  ^|  [ENTER] = Beenden
set "CHOICE="
set /p "CHOICE=Auswahl: "
if /i "!CHOICE!"=="a" (
    start "" "%VISION_DIR%\Start_Aufnahme.bat"
    goto MENU
)
if /i "!CHOICE!"=="v" (
    start "" "https://snooker.maxim.tk/scoreboard"
    goto MENU
)
if /i "!CHOICE!"=="y" (
    start "" "http://localhost:8765/yolo-label"
    goto MENU
)

echo.
echo Beende Server und melde Online-Status sauber ab ...
taskkill /FI "WINDOWTITLE eq Billard Vision Tracker (Port 8765)*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Billard Scoreboard (Port 4321)*" /T /F >nul 2>&1
taskkill /IM cloudflared.exe /F >nul 2>&1
pushd "%VISION_DIR%" >nul 2>&1
"%VISION_DIR%\.venv\Scripts\python.exe" -m app.live_tunnel --offline >nul 2>&1
popd >nul 2>&1
echo Fertig beendet!
timeout /t 2 /nobreak >nul
endlocal
