@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
title Nothing Phone (3a) - Billard-Cam Fernsteuerung

set "SCRCPY_DIR=%LOCALAPPDATA%\Microsoft\WinGet\Packages\Genymobile.scrcpy_Microsoft.Winget.Source_8wekyb3d8bbwe\scrcpy-win64-v5.1"
set "DEFAULT_IP=192.168.0.83"

if exist "%SCRCPY_DIR%\scrcpy.exe" (
    set "PATH=%SCRCPY_DIR%;%PATH%"
)

echo ============================================================
echo   NOTHING PHONE (3a) - WLAN-DEBUGGING FERNSTEUERUNG
echo ============================================================
echo.

adb start-server >nul 2>&1

:SCAN
set "TARGET="

REM 1) Pruefen, ob schon ein Geraet per ADB verbunden ist
for /f "skip=1 tokens=1,2" %%a in ('adb devices') do (
    if "%%b"=="device" if not defined TARGET set "TARGET=%%a"
)
if defined TARGET (
    echo [OK] Bereits verbunden: !TARGET!
    goto LAUNCH
)

REM 2) Automatische Suche ueber mDNS (findet aktuellen WLAN-Debugging-Port von selbst!)
echo Suche Handy automatisch im WLAN (mDNS)...
timeout /t 2 /nobreak >nul
for /f "tokens=1,2,3" %%a in ('adb mdns services 2^>nul ^| findstr /C:"_adb-tls-connect._tcp"') do (
    if not defined TARGET set "TARGET=%%c"
)

if defined TARGET (
    echo [OK] Handy gefunden: !TARGET!
    echo Verbinde...
    adb connect !TARGET!
    timeout /t 1 /nobreak >nul
    goto LAUNCH
)

echo.
echo [HINWEIS] Kein Handy ueber WLAN-Debugging gefunden.
echo   1. Am Handy: Schnelleinstellungen / Entwickleroptionen -^> "WLAN-Debugging" AN machen.
echo      (Tipp: In den Schnelleinstellungen die Kachel "WLAN-Debugging" nach oben legen = 1 Tap!)
echo   2. Handy muss im selben WLAN sein.
echo.
echo Optionen:
echo   [ENTER]   = Nochmal automatisch suchen (mDNS)
echo   [Port]    = Port manuell eingeben (z. B. 44295 fuer %DEFAULT_IP%)
echo   [IP:Port] = Komplette Adresse eingeben (z. B. 192.168.0.83:44295)
echo   [pair]    = Neu koppeln (nur noetig, falls Handy Kopplung vergessen hat)
echo   [q]       = Beenden
echo.
set "USER_IN="
set /p "USER_IN=Auswahl (ENTER zum Suchen): "

if "!USER_IN!"=="" goto SCAN
if /i "!USER_IN!"=="q" goto END

if /i "!USER_IN!"=="pair" (
    echo.
    echo Am Handy unter WLAN-Debugging auf "Geraet ueber Kopplungscode koppeln" tippen:
    set /p "PAIR_ADDR=IP:Port (z. B. 192.168.0.83:37347): "
    set /p "PAIR_CODE=6-stelliger Kopplungscode: "
    adb pair !PAIR_ADDR! !PAIR_CODE!
    echo.
    goto SCAN
)

echo !USER_IN! | findstr /C:":" >nul
if errorlevel 1 (
    set "TARGET=%DEFAULT_IP%:!USER_IN!"
) else (
    set "TARGET=!USER_IN!"
)

echo Verbinde mit !TARGET! ...
adb connect !TARGET!
timeout /t 1 /nobreak >nul

:LAUNCH
echo.
echo Starte Fernsteuerung (scrcpy 5.1) fuer !TARGET! ...
scrcpy -s !TARGET! --stay-awake --window-title "Nothing Phone (3a) - Billard-Cam" --max-size 1080 --no-audio
if errorlevel 1 (
    echo.
    echo [FEHLER] Verbindung zu !TARGET! fehlgeschlagen (evtl. neuer Port oder WLAN-Debugging aus).
    adb disconnect !TARGET! >nul 2>&1
    echo.
    goto SCAN
)

:END
endlocal
