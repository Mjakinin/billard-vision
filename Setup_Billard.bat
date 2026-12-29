@echo off
setlocal
cd /d "%~dp0"
if not exist "vision\.venv\Scripts\python.exe" (
    py -3 -m venv vision\.venv || goto failed
)
vision\.venv\Scripts\python.exe -m pip install -r vision\requirements.txt || goto failed
call npm.cmd --prefix scoreboard ci || goto failed
call npm.cmd --prefix scoreboard run build || goto failed
if not exist "vision\models\yolo_maxim_snooker.pt" echo Modelle vom Release nach vision\models entpacken.
where ffmpeg >nul 2>&1 || echo FFmpeg fehlt fuer die automatische Spielanalyse.
echo Start mit Start_Billard.bat
pause
exit /b 0
:failed
echo Setup fehlgeschlagen. Bitte die letzte Fehlermeldung pruefen.
pause
exit /b 1
