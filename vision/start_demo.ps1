# Startet Snooker Vision Tracker (Port 8765) und snooker-app (Port 4321) gleichzeitig
$visionDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$appDir = Join-Path (Split-Path -Parent $visionDir) "snooker-app"

Write-Host "Starte Snooker Vision Tracker auf http://localhost:8765 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$visionDir'; .\.venv\Scripts\python.exe -m uvicorn app.server:app --host 0.0.0.0 --port 8765"

if (Test-Path $appDir) {
    Write-Host "Starte snooker-app Scoreboard auf http://localhost:4321/scoreboard ..." -ForegroundColor Cyan
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$appDir'; npm run dev"
}

Start-Sleep -Seconds 2
Write-Host ""
Write-Host "Fertig! Oeffne im Browser:" -ForegroundColor Yellow
Write-Host "  1) Vision Studio:  http://localhost:8765"
Write-Host "  2) Scoreboard:     http://localhost:4321/scoreboard"
