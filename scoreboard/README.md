# Billard Scoreboard · Snooker, 8-Pool und Pyramide

Diese Astro-App zeigt Spielstand, Spielerwechsel und Wertungen auf dem TV oder im Browser. Du kannst manuell werten oder den [Billard Vision Tracker](../vision/) für die Kameraerkennung verbinden.

![Scoreboard](../docs/images/scoreboard.png)

## Spielen

1. Öffne `/scoreboard` und richte die Spieler ein. Die Startseite liegt unter `/`.
2. Wähle Snooker, 8-Pool oder Pyramide. Bei verbundenem Tracker prüfst du vor dem ersten Stoß den erkannten Spielmodus und den Startbestand.
3. Warte im Kamerabetrieb auf die Freigabe. Prüfe bei strittigen Stößen selbst, welche Kugel zuerst getroffen wurde. Eine falsche Wertung kannst du zurücknehmen und manuell korrigieren.

## Mit Kamera und Spielanalyse

Der lokale Windows-Starter `Start_Billard.bat` im Projektstamm startet beide Anwendungen. Das Scoreboard läuft üblicherweise auf Port 4321, Vision Studio auf Port 8765.

- Mit **A** im Starter beginnt eine Aufnahme mit Trainingsbildern. **Strg+C** im Aufnahmefenster beendet sie. Das Scoreboard zeigt Dauer, Fotostand und Warnungen an.
- Nach dem Speichern findest du das Video mit Stoßprotokoll und einblendbarer Erkennung unter [Vision Studio → Spielanalysen](http://127.0.0.1:8765/analysen). Die Analyse wertet das Video neu aus. Manuelle Korrekturen am Scoreboard fehlen in dieser Ansicht.
- Kamera, Modelle, Trainingsdaten und Aufnahmen bleiben beim Tracker. Für das Scoreboard allein genügt die folgende Installation.

## Lokal starten

```bash
npm install
npm run dev
```

Die App laeuft danach lokal unter der URL, die Astro im Terminal ausgibt.

## Pruefen und bauen

```bash
npm run check
npm run build
npm run preview
```

## Netlify

Die gemeinsame [netlify.toml](../netlify.toml) setzt das Basisverzeichnis auf `scoreboard`. Netlify baut dort mit Node.js 24 und `npm run build`, veröffentlicht `dist` und lädt die Funktion aus `netlify/functions`. Nur die Web-App läuft bei Netlify. Die Bildverarbeitung bleibt lokal.

Für die Live-Anzeige brauchen Tracker und Netlify-Funktion denselben Publikationsschlüssel bzw. dessen Prüfsumme. Eigene Schlüssel lokal verwahren und die Prüfsumme in der Funktion anpassen. Die URL der Funktion lässt sich am Tracker mit `LIVE_ENDPOINT_URL` konfigurieren. Die bestehende Zuschaueradresse bleibt bis zur Domainumstellung aktiv.
