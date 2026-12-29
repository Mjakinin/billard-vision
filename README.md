# Billard Vision

**Can an old Xiaomi Mi A3 keep score from above a pool table?**

I started this personal project during my university’s Christmas break. I mounted my old phone above the table, put the scoreboard on the TV and tried to teach the computer to follow a whole game from a single camera angle.

![8-Ball after the break with tracked balls and motion vectors](docs/images/game.jpg)

[Open the spectator scoreboard](https://billard.maxim.tk/scoreboard/) · [Download the models](https://github.com/Mjakinin/billard-vision/releases/tag/v1.0.0)

## Three games on one table

| Snooker | 8-Ball | Russian Pyramid |
|:---:|:---:|:---:|
| [![Snooker rack with tracking overlays](docs/images/snooker.jpg)](docs/images/snooker.jpg) | [![8-Ball rack before the break](docs/images/8ball.jpg)](docs/images/8ball.jpg) | [![Pyramid rack with tracking overlays](docs/images/pyramid.jpg)](docs/images/pyramid.jpg) |
| Reds, colours, respots and the final clearance | Solids, stripes and the deciding eight | White balls, contact checks and multiple pots |

These are frames from real games. Click a picture to see it at full resolution.

## Following a shot

A custom Android app streams MJPEG from the Mi A3’s ultrawide camera. OpenCV turns the angled view into a top-down table. YOLO locates balls and pockets. Small colour classifiers help distinguish similar-looking balls, including stripes that show almost nothing but white.

When a player blocks the view, the tracker remembers the last stable layout. Once the balls settle, it compares the table before and after the shot, then checks the result against the balls still in play. The rules engine updates the scoreboard over a WebSocket. Players can undo a call and correct the score.

![Scoreboard with two example players and a Snooker table preview](docs/images/scoreboard.png)

## Training on my own table

The most useful examples often come from mistakes. A dark ball on the lip of a pocket can disappear into the background. A stripe can roll until its coloured band is barely visible. In **YOLO Label Studio**, I review the predictions, correct the ball and pocket labels and confirm frames for supervised learning.

[![Reviewing an annotated 8-Ball frame in Label Studio](docs/images/labels.png)](docs/images/labels.png)

## Where it can go wrong

First contact can happen between frames. Players still judge those calls in Snooker and 8-Ball. For some single pots in Pyramid, the tracker looks for movement of a second ball as evidence of contact. Tight racks, occlusions and changes in lighting can also lead to missed or mistaken detections.

## Try it on Windows

1. Install Python 3.13 with the Python Launcher and Node.js 24 with npm. Automatic video analysis also needs FFmpeg with libx264 on your PATH.
2. [Download the game models](https://github.com/Mjakinin/billard-vision/releases/tag/v1.0.0) and extract the ZIP into `vision/`. The four files go directly in `vision/models/`. You can try the simulator without them.
3. Run `Setup_Billard.bat` once, then launch `Start_Billard.bat`. In [Vision Studio](http://127.0.0.1:8765), choose the simulator or connect an MJPEG stream and calibrate the table and pockets. The Android app is a separate project. Any compatible MJPEG source can supply the video.
4. Add players on the [scoreboard](http://localhost:4321/scoreboard) and check the opening layout. Press **A** in the launcher to record and **Ctrl+C** in the recording window to stop. Open [match analysis](http://127.0.0.1:8765/analysen) to replay the game alongside the shot log. Press **Q** in the launcher to quit.

Use the local setup on a trusted network. If Cloudflared is installed, the launcher can open a public spectator link. Set `VISION_AUTO_TUNNEL=0` before launch to keep the session local.

[Tracker & training](vision/README.md) · [Scoreboard & hosting](scoreboard/README.md) · [Models & releases](https://github.com/Mjakinin/billard-vision/releases)
