@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
title Snooker Online-Zuschauer-Stream (Read-Only Port 8766 -> snooker.maxim.tk)

echo ============================================================
echo   SNOOKER ONLINE ZUSCHAUER-STREAM (NUR ANSICHT / READ-ONLY)
echo ============================================================
echo   Oeffnet NUR den geschuetzten Read-Only Port 8766 fuer
echo   https://snooker.maxim.tk/scoreboard (keine Bedienung moeglich!)
echo ============================================================
echo.

REM Pruefen, ob Read-Only Viewer-Port 8766 laeuft
set "VIEWER_PID="
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /R /C:":8766 .*LISTENING"') do (
    if not defined VIEWER_PID set "VIEWER_PID=%%a"
)
if not defined VIEWER_PID (
    echo [HINWEIS] Read-Only Zuschauer-Port 8766 laeuft noch nicht!
    echo Bitte zuerst Start_Billard.bat starten, dann nochmal probieren.
    echo.
    pause
    exit /b 1
)

where cloudflared >nul 2>&1
if errorlevel 1 (
    echo [HINWEIS] cloudflared ist noch nicht installiert.
    echo Installiere Cloudflare Tunnel kostenlos via winget...
    winget install --id Cloudflare.cloudflared --accept-package-agreements --accept-source-agreements
    if errorlevel 1 (
        echo [FEHLER] Konnte cloudflared nicht automatisch installieren.
        echo Bitte manuell ausfuehren: winget install Cloudflare.cloudflared
        pause
        exit /b 1
    )
    echo Bitte Start_Online_Stream.bat nach der Installation einmal neu starten!
    pause
    exit /b 0
)

echo Starte kostenlosen HTTPS-Tunnel fuer Port 8766 (nur Zuschauer-Ansicht)...
echo Sobald der Link erscheint, wird der fertige snooker.maxim.tk-Link
echo direkt angezeigt UND in deine Zwischenablage kopiert!
echo.
powershell -NoProfile -ExecutionPolicy Bypass -Command "& { $copied = $false; cloudflared tunnel --url http://localhost:8766 --no-autoupdate 2>&1 | ForEach-Object { $line = $_.ToString(); Write-Host $line; if (-not $copied -and $line -match 'https://[a-z0-9-]+\.trycloudflare\.com') { $t = $Matches[0]; $share = 'https://snooker.maxim.tk/scoreboard?live=' + $t; $share | Set-Clipboard; $copied = $true; Write-Host ''; Write-Host '============================================================' -ForegroundColor Green; Write-Host '  ONLINE ZUSCHAUER-LINK (IN ZWISCHENABLAGE KOPIERT!):' -ForegroundColor Green; Write-Host ('  ' + $share) -ForegroundColor Yellow; Write-Host '  Einfach mit Strg+V in WhatsApp/Discord einfuegen!' -ForegroundColor Cyan; Write-Host '  (Nur Ansicht + Vollbild-Kamera - niemand kann was aendern)' -ForegroundColor Gray; Write-Host '============================================================' -ForegroundColor Green; Write-Host '' } } }"
pause
endlocal
