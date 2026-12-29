# Billard Vision

**Ein altes Xiaomi Mi A3 über dem Tisch, ein Scoreboard auf dem Fernseher. Wer zählt die Punkte?**

In den Semesterferien über Weihnachten wollte ich herausfinden, wie weit ich mit einem einzigen Kamerabild komme. Aus dem privaten Experiment wurde ein System, das Stöße verfolgt, versenkte Kugeln erkennt und den Spielstand für drei Billardvarianten aktualisiert.

![8-Ball nach dem Anstoß mit erkannten Kugeln und Bewegungsrichtungen](docs/images/game.jpg)

## Drei Spiele am selben Tisch

| Snooker | 8-Ball | Russische Pyramide |
|:---:|:---:|:---:|
| [![Snooker mit Debug-Markierungen](docs/images/snooker.jpg)](docs/images/snooker.jpg) | [![8-Ball vor dem Anstoß](docs/images/8ball.jpg)](docs/images/8ball.jpg) | [![Pyramide mit Debug-Markierungen](docs/images/pyramid.jpg)](docs/images/pyramid.jpg) |
| Rot, Farbe, Endspiel und Wiederaufsetzen | Volle, Halbe und die entscheidende Acht | Weiße Kugeln, Kontaktprüfung und Mehrfachpots |

Die Bilder stammen aus echten Aufnahmen. Ein Klick öffnet die große Ansicht.

## Was passiert bei einem Stoß?

Die Ultraweitwinkelkamera des Mi A3 liefert über eine eigene Android-App einen MJPEG-Stream. OpenCV entzerrt den Tisch. YOLO findet Kugeln und Taschen. Kleine Farbmodelle unterscheiden unter anderem eine gestreifte Kugel von der Weißen.

Wenn eine Hand die Sicht blockiert, behält der Tracker den letzten stabilen Zustand. Sobald die Kugeln ausgerollt sind, vergleicht er den Bestand vor und nach dem Stoß. Die Spielregeln werten das Ergebnis aus und senden es per WebSocket ans Scoreboard. Eine falsche Wertung lässt sich zurücknehmen.

![Scoreboard mit zwei Beispielspielern und der Snooker-Tischansicht](docs/images/scoreboard.png)

## Wie lernt das System?

Im **YOLO Label Studio** prüfe ich die Vorschläge, korrigiere Kugeln und Taschen und bestätige die Bilder für das überwachte Lernen. Besonders aufschlussreich sind Fehler an den Banden, dunkle Kugeln vor einer Tasche und Halbe, die fast nur ihre weiße Seite zeigen.

[![Label Studio mit einem annotierten 8-Ball-Bild](docs/images/labels.png)](docs/images/labels.png)

**Grenzen.** Bei schnellen Stößen kann der erste Kontakt zwischen zwei Kamerabildern liegen. Bei Snooker und 8-Ball entscheiden die Spieler in solchen Fällen selbst. Pyramide nutzt bei bestimmten Einzelpots die Bewegung einer zweiten Kugel als Indiz. Dichte Startaufstellungen, Verdeckungen und andere Lichtverhältnisse können die Erkennung verfälschen.

## Lokal ausprobieren

1. Unter Windows Python 3.13 mit Python Launcher und Node.js 24 mit npm installieren. Für die automatische Videoanalyse wird zusätzlich FFmpeg mit libx264 im PATH benötigt.
2. [Spielmodelle herunterladen](https://github.com/Mjakinin/billard-vision/releases/tag/v1.0.0) und das ZIP nach `vision/` entpacken. Die vier Dateien gehören direkt in `vision/models/`. Für den Simulator sind sie optional.
3. Einmal `Setup_Billard.bat` ausführen, anschließend `Start_Billard.bat` öffnen. Im [Vision Studio](http://127.0.0.1:8765) den Simulator wählen oder einen MJPEG-Stream verbinden und Tisch sowie Taschen kalibrieren. Die Android-App ist ein separates Projekt.
4. Im [Scoreboard](http://localhost:4321/scoreboard) die Spieler eintragen und den Startbestand prüfen. **A** im Starter beginnt eine Aufnahme, **Strg+C** im Aufnahmefenster beendet sie. Unter [Spielanalysen](http://127.0.0.1:8765/analysen) erscheint danach das Replay mit Stoßprotokoll. **Q** beendet das System.

Das lokale Setup ist für ein vertrauenswürdiges Heimnetz gedacht. Bei installiertem Cloudflared kann der Starter einen öffentlichen Zuschauerlink öffnen. Für rein lokalen Betrieb vor dem Start `VISION_AUTO_TUNNEL=0` setzen.

[Tracker & Training](vision/README.md) · [Scoreboard & Hosting](scoreboard/README.md) · [Modelle und Releases](https://github.com/Mjakinin/billard-vision/releases)
