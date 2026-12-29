from types import SimpleNamespace

from app import detector


def test_standalone_release_uses_table_detector(monkeypatch):
    """The public package does not need the legacy raw-image checkpoints."""
    raw = SimpleNamespace(available=False, device_name="CPU")
    table = SimpleNamespace(available=True, device_name="GPU", color_model=None)
    monkeypatch.setattr(detector, "RawYOLOBallDetector", lambda *a, **kw: raw)
    monkeypatch.setattr(detector, "CustomWarpedYOLODetector", lambda *a, **kw: table)
    manager = detector.DetectorManager()
    assert manager.backend == "yolo"
    assert manager.set_backend("yolo") == "yolo"
    assert manager.status_info()["available"]["yolo"]
    assert manager.status_info()["device"] == "GPU"
