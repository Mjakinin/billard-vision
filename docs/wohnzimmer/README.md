# Billard am Wohnzimmer-PC

**Auftrag für den Agenten auf dem HP**

Bitte richte den lokalen Spielbetrieb vollständig ein und teste ihn. Auf dem Desktop soll am Ende genau eine neue Datei namens **Start_Billard.bat** liegen. Sie öffnet das Scoreboard, startet die Erkennung und sucht beim nächsten Start selbst nach Updates. Der Trainings-PC darf ausgeschaltet sein. Vorhandene Programme, Dateien und Spielstände erhalten.

## Für die Spieler

1. BillardCam auf dem Mi A3 starten. Nach dem Handy-Neustart ggf. die Benachrichtigung antippen.
2. **Start_Billard.bat** auf dem Desktop doppelklicken. Das Startfenster offen lassen.
3. Im Browser Spieler anlegen, Spiel wählen und auf Grün warten. Ein Klick im Browser erlaubt zunächst die Tonausgabe.
4. Zum Beenden im Startfenster **Strg+C** drücken. Nur den Browser zu schließen beendet den Tracker nicht.

Das Handy und der PC müssen sich im Heimnetz erreichen können. LAN am PC und WLAN am Handy sind in Ordnung. Nach der Einrichtung reicht zum Spielen das lokale Netzwerk.

## Einmalige Einrichtung durch den Agenten

Zielgerät ist ein HP EliteDesk mit Windows 10 x64, i3-6100 und 8 GB RAM. Benutze das normale Windows-Konto der Spieler und Windows PowerShell. Kein WSL, VS Code, ADB, CUDA oder Training erforderlich. Installiere fehlende Werkzeuge aus offiziellen Quellen, bevorzugt mit winget. Prüfe danach in einer frischen Shell:

- `git --version` für Git for Windows
- `py -3.13 --version` für Python 3.13 x64 mit Python Launcher
- `node --version` und `npm.cmd --version` für Node.js 22 ab 22.12 mit npm

Plane für die Erstinstallation Internetzugang und einige GB freien Platz ein. Falls Windows eine fehlende MSVCP140.dll meldet, nutze das [Microsoft Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe).

### 1. Beide Projekte nebeneinander ablegen

```powershell
$base = Join-Path $env:LOCALAPPDATA 'Billard'
New-Item -ItemType Directory -Force -Path $base | Out-Null
Set-Location $base
foreach ($repo in @('snooker-vision-tracker', 'snooker-app')) {
    if (!(Test-Path $repo)) {
        git clone --branch main "https://github.com/Mjakinin/$repo.git" $repo
        if ($LASTEXITCODE) { throw "Download fehlgeschlagen: $repo" }
    }
    git -C $repo status -sb
    git -C $repo remote get-url origin
}
Set-Location "$base\snooker-vision-tracker"
```

Prüfe bei bestehenden Ordnern zuerst Herkunft, Branch und lokale Änderungen. Nichts zurücksetzen. Beide Repos sollen auf dem jeweiligen `main` von Mjakinin stehen. Verwende für den HP **nur den Starter aus diesem Unterordner**. Die gleichnamige Datei im Projektstamm ist für den Trainings-PC.

### 2. Kamera einmalig eintragen

Lies in der Handy-App den **Tracker-Link** ab. Er hat die Form `http://HANDY-IP:8090/video`. Der private Einstellungslink bleibt auf dem Handy. Den folgenden Block mit der echten Adresse ausführen. Bei vorhandener Konfiguration zuerst prüfen, ob sie noch stimmt.

```powershell
$data = Join-Path $base 'Spielbetrieb\data'
New-Item -ItemType Directory -Force -Path $data | Out-Null
$config = Join-Path $data 'source_config.json'
if (!(Test-Path $config)) {
    $stream = Read-Host 'Tracker-Link von BillardCam'
    if ($stream -notmatch '^http://[0-9.]+:8090/video$') { throw 'Tracker-Link prüfen' }
    $json = @{default_mode='stream'; stream_url=$stream} | ConvertTo-Json
    [IO.File]::WriteAllText($config, $json, [Text.UTF8Encoding]::new($false))
}
```

Prüfe im Browser am HP das Kamerabild über `http://HANDY-IP:8090/snapshot.jpg`. Bei wechselnder IP hilft eine DHCP-Reservierung im Router. WLAN-Debugging ist nur für die Fernbedienung des Telefons relevant.

### 3. Automatisch installieren und testen

```powershell
py -3.13 .\docs\wohnzimmer\start.py --check
if ($LASTEXITCODE) { throw 'Starttest fehlgeschlagen' }
py -3.13 .\docs\wohnzimmer\start.py --offline --check
if ($LASTEXITCODE) { throw 'Offline-Test fehlgeschlagen' }
$ziel = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Start_Billard.bat'
if (!(Test-Path $ziel)) {
    Copy-Item -LiteralPath .\docs\wohnzimmer\Start_Billard.bat -Destination $ziel
}
```

Die Tests starten beide lokalen Dienste kurz ohne Kameraverbindung. Sie prüfen Erreichbarkeit, Modellstart und Scoreboard. Eine vorhandene Desktop-Datei vor Änderungen vergleichen und gegebenenfalls sichern.

### 4. Echten Spielbetrieb prüfen

Starte die Desktop-Datei. Das [Scoreboard](http://127.0.0.1:4321/scoreboard/) muss sich öffnen. Falls nötig im [Vision-Studio](http://127.0.0.1:8765/) die Kamera verbinden und den Tisch einmal kalibrieren. Prüfe die sechs Taschen und die Kugelzahl. Bei laufendem Spiel keine Neukalibrierung und keinen Spielreset auslösen.

```powershell
$s = Invoke-RestMethod http://127.0.0.1:8765/api/state
$s | Select-Object mode, fps, camera_enabled, table_calibrated, ball_count, tracker_state
$s.detector | Select-Object device, detect_ms, custom_yolo_snooker_active, snooker_colors_loaded
```

Erwartet werden **stream**, **OpenVINO CPU (768px)** und beide Modelle aktiv. Miss die FPS mindestens 30 Sekunden bei geöffnetem Scoreboard. Ziel sind 10 bis 15 FPS oder mehr. Bei Bedarf in der Desktop-Datei `BILLARD_CPU_WIDTH` auf 640 oder 1024 setzen und neu starten. 640 kann dicht liegende Kugeln übersehen. Vergleiche deshalb auch die Erkennung. Prüfe einen echten Stoß, Freigabe und Ton sobald jemand am Tisch ist. Melde gemessene FPS, Auflösung und offene Punkte. Eine fehlende Kamera oder ein noch ausstehender echter Stoß gehört in den Abschlussbericht.

## Updates und lokale Daten

- Beim nächsten Start prüft der Starter beide Git-Repos per `git pull --ff-only`. Bereits laufende Spiele bleiben unverändert. Ein erneuter Doppelklick öffnet das vorhandene Scoreboard.
- Die fertigen Modelle in `spielmodelle/` kommen mit dem Tracker. Neue Trainingsläufe werden erst durch einen ausdrücklich veröffentlichten Export verteilt.
- Spielstand, Kamera und Kalibrierung bleiben unter `%LOCALAPPDATA%\Billard\Spielbetrieb\data`. Der letzte erfolgreich gestartete Stand steht in `Spielbetrieb\aktiv.json`. Bei fehlendem Internet oder einem fehlgeschlagenen Update versucht der Starter diesen Stand erneut.
- Nur die lokalen Ports 4321 und 8765 werden benötigt. Bei einem Konflikt die Anwendung identifizieren. Keine fremden Prozesse beenden. Online-Tunnel und Fernsteuerung sind für diesen PC nicht erforderlich.
- Diagnose ohne Update nach erfolgreicher Installation mit `py -3.13 .\docs\wohnzimmer\start.py --offline`. Bei einem fehlgeschlagenen ersten Download nach Wiederherstellung der Verbindung erneut starten.
