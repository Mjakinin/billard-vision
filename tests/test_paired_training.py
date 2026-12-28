from pathlib import Path
from types import SimpleNamespace
import shutil

import pytest


def test_gate_rejects_ties_and_tradeoffs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_pair import changes, improved

    old = {"old": {"hits": 10, "errors": 1}, "new": {"hits": 20, "errors": 1}}
    def accept(hits, errors):
        return improved(changes(old, {**old, "new": dict(hits=hits, errors=errors)}, ["hits"], ["errors"]))
    assert not accept(20, 1)
    assert not accept(21, 2)
    assert not accept(19, 0)
    assert accept(21, 1)
    assert accept(20, 0)


@pytest.mark.parametrize("yolo,colors", [(False, False), (True, False), (False, True), (True, True)])
def test_activation(tmp_path, monkeypatch, yolo, colors):
    from app import server
    from app.detector import CustomWarpedYOLODetector

    paths = ["yolo_maxim_snooker.pt", "snooker_colors.npz"]
    models = tmp_path / "models"
    models.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    for name in paths:
        if not (server.BASE_DIR / "models" / name).exists():
            pytest.skip("local weights not installed")
        shutil.copyfile(server.BASE_DIR / "models" / name, models / name)
    shutil.copyfile(models / paths[0], run / paths[0])
    shutil.copyfile(models / paths[1], run / "candidate.npz")
    monkeypatch.setattr(server, "BASE_DIR", tmp_path)
    monkeypatch.setattr(server, "_label_version", 42)
    monkeypatch.delenv("VISION_SNOOKER_COLORS", raising=False)
    det = CustomWarpedYOLODetector(models / paths[0])
    head = det.color_model
    manager = SimpleNamespace(custom_yolo_snooker=det)
    monkeypatch.setattr(server.pipeline, "detector", manager)
    decision = dict(errors=[], yolo=yolo, colors=colors)
    server._activate_training(run, decision)
    assert not decision["errors"]
    assert (manager.custom_yolo_snooker is not det) == yolo
    assert (manager.custom_yolo_snooker.color_model is not head) == colors
    assert (server._label_version is None) == (yolo or colors)
    for name, enabled in zip(paths, (yolo, colors)):
        backup = run / ("previous_" + name)
        assert backup.exists() == enabled
        if enabled:
            assert backup.read_bytes() == (models / name).read_bytes()
