# Snooker Vision Tracker

Lokaler Dienst für die Tischkamera und das Scoreboard im Nachbarprojekt `snooker-app`. Der Server wertet Live-Stöße aus und hält den gemeinsamen Spielstand. Punkte lassen sich bei getrennter Verbindung weiterhin lokal eingeben. Lokale Änderungen werden beim Wiederverbinden mit einer laufenden Partie nicht automatisch zusammengeführt.

## Am Tisch

1. Handy fest montieren, Kamera auf 0,6× stellen und Screen Stream per MJPEG starten. Das Handy muss das laufende Kamerabild anzeigen.
2. `Start_Billard.bat` öffnet [Vision Studio](http://127.0.0.1:8765) und [Scoreboard](http://127.0.0.1:4321/scoreboard/). Nach Änderungen im Nachbarprojekt dort vorher `npm run build` ausführen.
3. Im Studio die Perspektive prüfen. Bei der Ersteinrichtung oder nach einer Änderung der Handyposition einmal **Auto-Detect Tisch & Löcher** ausführen. Beim Wiederverbinden lädt der Server die gespeicherten Ecken. Eine geänderte Auflösung oder ein fehlendes Kamerabild sperrt die Auswertung. Bei gleicher Auflösung kann eine leichte Verschiebung unbemerkt bleiben.
4. Spielmodus wählen und Spieler anlegen. Ein kompletter Satz wird nach 35 stabilen Bildern übernommen. Bei einer laufenden Partie den angezeigten Bestand prüfen und **Startbestand bestätigen**. Ab dann begrenzt dieser Bestand die zulässigen Kugeln. Der Spielmodus bleibt ab der Bestätigung bis **Neues Spiel** fest, auch nach einem Neustart, einer Kameratrennung oder wenn beim 8-Ball alle Halben gelocht sind.
5. Nach einem Stoß auf die Wertung warten. Fällige Farben oder Weiß wieder auflegen. Der Tracker prüft, ob die Kugel wieder stabil zu sehen ist. **Wieder aufgesetzt** dient als manuelle Bestätigung. Die exakte Lage auf dem vorgeschriebenen Spot muss ein Spieler prüfen.
6. Bei widersprüchlichem Bestand pausiert die Wertung. Den Tisch prüfen, bei Bedarf manuell werten und fortsetzen. Undo stellt den Stand vor einem gespeicherten Stoß wieder her. Kugeln auf dem Tisch bei Bedarf selbst zurücklegen. Alte Einträge ohne Bestandsdaten lassen sich so nicht zurücknehmen.

## Aufbau und Grenzen

- `app/video_source.py` liest den jeweils jüngsten Frame. Identische MJPEG-Bilder zählen nicht mehrfach. Nach zwei Sekunden ohne frisches Bild meldet der Server eine Unterbrechung.
- `app/pipeline.py` prüft die Tischansicht, ruft die Erkennung auf und erzeugt JPEGs nur auf Anfrage. Das lokale Modell `models/yolo_maxim_snooker.pt` nutzt die entzerrte Draufsicht. Je nach Quelle und Verfügbarkeit gibt es weitere YOLO- und OpenCV-Pfade.
- `app/tracker.py` verfolgt Kugeln, Bewegung und Taschen. War der Tisch beim Stoß verdeckt, vergleicht der Tracker die letzte freie Ansicht mit der stabilen Endlage. Eine deutliche Bewegung von Weiß und mindestens einer weiteren Kugel bei sonst stabiler Geometrie kann einen Stoß ohne Treffer bestätigen. Bei fehlenden Kugeln nach der Verdeckung fordert der Server eine Prüfung an. Gleichfarbige Rote haben eine gemeinsame Obergrenze. Nach vollständiger Verdeckung ist ihre individuelle Identität nicht garantiert.
- `app/game/session.py` gleicht das Stoßergebnis mit dem Bestand ab. `app/game/rules.py` verarbeitet den gesamten Stoß einschließlich Mehrfachtreffern, Fouls, Farbfolge und Undo. Bei Snooker gelten die Hausregeln Easy −1 und Hard −4. Erstkontakt, Free Ball und Foul & Miss erfordern ein menschliches Urteil. 8-Ball und Pyramide verwenden vereinfachte Regeln.
- `app/server.py` speichert in `data/match_state.json` und synchronisiert über `/ws`. Neue Kamerastöße enthalten Positionen vor und nach dem Stoß. Videodateien buchen keine Punkte. Tests verwenden einen temporären Datenordner.

## Entwicklung

Im Projektordner mit eingerichteter Python-Umgebung ausführen.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.run_server
```

Die elf Seitenlicht-Aufnahmen in `scripts/holdout.json` bleiben als separate Testfälle erhalten. Der Export für das Tischmodell schließt sie aus und trennt Trainings- und Validierungsbilder nach Aufnahmeserie. Änderungen am Export wirken erst beim nächsten Training.
