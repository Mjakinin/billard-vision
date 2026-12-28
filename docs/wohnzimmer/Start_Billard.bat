@echo off
setlocal
set "BILLARD_CPU_WIDTH=768"
py -3.13 "%LOCALAPPDATA%\Billard\snooker-vision-tracker\docs\wohnzimmer\start.py" %*
if errorlevel 1 pause
