import asyncio
from types import SimpleNamespace

import numpy as np

from app.calibration import default_calibration
from app.models import TableHealth
from app.recording import Recording, verify_video
from app.video_source import VideoSourceManager


def test_manual_recording_and_camera_loss(tmp_path):
    async def run():
        source = VideoSourceManager()
        source.mode = "stream"
        calibration = SimpleNamespace(
            warp=lambda image: image,
            check_live_health=lambda *_: TableHealth(visible_pockets=6),
            config=default_calibration(),
        )
        pipe = SimpleNamespace(source=source, calibrator=calibration,
                               camera_enabled=False, locked_mode="8ball")
        rec = Recording(tmp_path, 10, 0, True)
        photos, states = [], []

        async def save(image, mode, hard, kind, pockets):
            photos.append((mode, kind))
            return {"ok": True}

        async def notify(data):
            states.append(data["state"])
            if data["state"] == "missing":
                rec.stop.set()

        async def feed():
            for i in range(20):
                frame = np.full((120, 160, 3), (30, 80, 30), np.uint8)
                frame[0, 0] = i
                source._publish_frame(frame)
                await asyncio.sleep(.05)

        queued = []
        await asyncio.gather(feed(), rec.run(pipe, "", notify, save, None, lambda *args: queued.append(args)))
        assert queued == [(rec.path, "8ball", calibration.config)]
        assert queued[0][2] is not calibration.config
        assert not pipe.camera_enabled and source._previous_stream_frame is None
        assert photos == [("8ball", "rest")]
        assert states[0] == "recording" and states[-2:] == ["missing", "warning"]
        assert rec.frames > 0 and verify_video(rec.path, rec.frames)
        assert not verify_video(rec.path, rec.frames + 5)
    asyncio.run(run())


def test_no_video_when_no_camera_frame(tmp_path):
    async def run():
        source = VideoSourceManager()
        source.mode = "stream"
        rec = Recording(tmp_path, 10, 0, False)
        states = []

        async def notify(data):
            states.append(data["state"])
            rec.stop.set()

        queued = []
        await rec.run(SimpleNamespace(source=source, calibrator=None), "", notify, None, None,
                      lambda *args: queued.append(args))
        assert not queued
        assert states == ["starting", "error"]
        assert rec.frames == 0 and not rec.path.exists()
    asyncio.run(run())
