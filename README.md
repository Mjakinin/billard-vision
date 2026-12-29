# Billard Scoreboard · Snooker, 8-Pool und Pyramide

Diese Astro-App zeigt Spielstand, Spielerwechsel und Wertungen auf dem TV oder im Browser. Du kannst manuell werten oder den [Billard Vision Tracker](https://github.com/Mjakinin/snooker-vision-tracker) für die Kameraerkennung verbinden.

<img width="1919" height="1079" alt="grafik" src="https://github.com/user-attachments/assets/c97e4566-9d63-43be-b923-2aaf7adb13e4" />

## Spielen

1. Öffne `/scoreboard` und richte die Spieler ein. Die Startseite liegt unter `/`.
2. Wähle Snooker, 8-Pool oder Pyramide. Bei verbundenem Tracker prüfst du vor dem ersten Stoß den erkannten Spielmodus und den Startbestand.
3. Warte im Kamerabetrieb auf die Freigabe. Prüfe bei strittigen Stößen selbst, welche Kugel zuerst getroffen wurde. Eine falsche Wertung kannst du zurücknehmen und manuell korrigieren.

## Mit Kamera und Spielanalyse

Der lokale Windows-Starter `Start_Billard.bat` im Tracker-Repo startet beide Anwendungen. Prüfe dort die Pfade zu den beiden Projektordnern. Das Scoreboard läuft üblicherweise auf Port 4321, Vision Studio auf Port 8765.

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

Build Command:

```bash
npm run build
```

Publish Directory:

```bash
dist
```

Environment Variables werden nicht benoetigt.

Die App nutzt statische Astro-Routen. Eine SPA-Redirect-Regel ist daher nicht erforderlich.

## Custom Domain

Geplante Domain:

```text
snooker.maxim.tk
```

Bei externem DNS muss ein CNAME fuer `snooker` auf die Netlify-Subdomain der Site gesetzt werden, zum Beispiel:

```text
snooker CNAME snooker-app.netlify.app
```

Danach in Netlify HTTPS/TLS fuer die Custom Domain aktivieren und `/scoreboard` direkt pruefen.
