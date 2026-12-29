# Billard Vision Scoreboard

The Astro web app displays scores, turns and shot history on a TV or in a browser. Score a game manually or connect the [vision tracker](../vision/) for camera-assisted scoring.

![Scoreboard](../docs/images/scoreboard.png)

## Play

1. Open `/scoreboard`, add players and select Snooker, 8-Ball or Russian Pyramid.
2. With the tracker connected, check the game mode and opening ball count before the break.
3. Wait for the ready signal between shots. Judge disputed first contacts yourself. Undo a wrong call and correct the score manually.

## Record and review

The Windows launcher [Start_Billard.bat](../Start_Billard.bat) starts the scoreboard on port 4321 and Vision Studio on port 8765. Press **A** in the launcher to record video and collect training frames. Press **Ctrl+C** in the recording window to stop. The scoreboard shows elapsed time, sample count and warnings.

Open [match analysis](http://127.0.0.1:8765/analysen) to watch the replay alongside a shot log. The tracker reconstructs each game from video, so manual corrections made during play will be missing. Recordings, models and training data stay on the tracker PC.

## Run the scoreboard on its own

From the `scoreboard` directory, run `npm ci` and `npm run dev`. Astro prints the local URL. Use `npm run check`, `npm run build` and `npm run preview` to check the app and preview the production build.

## Netlify

Every push to [main](https://github.com/Mjakinin/billard-vision/tree/main) triggers a production build for [billard.maxim.tk](https://billard.maxim.tk/scoreboard/).

The [GitHub Actions workflow](../.github/workflows/netlify.yml) calls a Netlify build hook for the production branch. Store the hook URL in the repository secret `NETLIFY_BUILD_HOOK`. A successful workflow means Netlify accepted the request. Check the published commit on Netlify to verify deployment.

The root [netlify.toml](../netlify.toml) sets the base directory to `scoreboard`. Netlify uses Node.js 24 to run `npm run build`, publishes `dist` and loads the function from `netlify/functions`. Only the web app and spectator endpoint run on Netlify. Video processing runs locally.

The tracker authenticates with a local publishing key. The function checks it against the configured digest. For your own instance, keep the key outside Git, configure the corresponding digest in the function and set `LIVE_ENDPOINT_URL` on the tracker.
