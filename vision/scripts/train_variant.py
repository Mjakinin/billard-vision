"""Train an isolated game-specific candidate. Never write active weights."""
import json
import sys
from pathlib import Path

from train_maxim_yolo import DATA_DIR, META_PATH, MODELS_DIR, ROOT, _write_status, export_split
from app.calibration import TableCalibrator, label_pockets
from app.detector import CustomWarpedYOLODetector
import cv2
import yaml


def eligible(meta, mode):
    return sorted(((key, row) for key, row in meta.items()
                   if row.get("game_mode") == mode and row.get("verified")
                   and sum(b["cls"] == "pocket" for b in row["boxes"]) == 6
                   and (DATA_DIR / "images" / (key + ".jpg")).exists()),
                  key=lambda item: item[1]["frame_number"])


def measure(weights, items, mode):
    detector = CustomWarpedYOLODetector(weights)
    if not detector.available:
        raise RuntimeError("Modell nicht ladbar")
    cal = TableCalibrator(ROOT / "data/calibration.json")
    stats = dict(missed=0, extra=0, wrong=0, exact=0)
    for key, row in items:
        frame = cv2.imread(str(DATA_DIR / "images" / (key + ".jpg")))
        pockets = [b for b in row["boxes"] if b["cls"] == "pocket"]
        gt = [b for b in row["boxes"] if b["cls"] != "pocket"]
        cal.config.pockets = label_pockets(cal.config.pockets, pockets)
        balls, _ = detector.detect_warped_with_appearances(frame, cal, game_mode=mode)
        pairs = sorted(((b.x-g["x"])**2+(b.y-g["y"])**2, i, j)
                       for i,b in enumerate(balls) for j,g in enumerate(gt))
        seen, matched = set(), set()
        wrong = 0
        for d,i,j in pairs:
            if d <= 16**2 and i not in seen and j not in matched:
                seen.add(i)
                matched.add(j)
                wrong += balls[i].color != gt[j]["cls"]
        stats["missed"] += len(gt)-len(matched)
        stats["extra"] += len(balls)-len(seen)
        stats["wrong"] += wrong
        stats["exact"] += int(len(gt) == len(matched) == len(balls) and not wrong)
    return stats


def main(run, mode):
    from ultralytics import YOLO
    items = eligible(json.loads(META_PATH.read_bytes()), mode)
    if len(items) < 20:
        raise ValueError("Mindestens 20 bestätigte Bilder mit sechs Taschen nötig.")
    # Reserve the newest block for an independent comparison, separate from epoch selection.
    cut = len(items) // 5
    val_count = max(2, len(items)//10)
    train, val, test = items[:-cut-val_count], items[-cut-val_count:-cut], items[-cut:]
    manifest = {}
    for split, rows in (("train", train), ("val", val), ("test", test)):
        manifest[split] = [row["frame_number"] for _, row in rows]
        if split != "test":
            for folder in ("images","labels"):
                (run / folder / split).mkdir(parents=True)
            export_split(rows, split, run, True, {b["cls"] for _,r in rows for b in r["boxes"] if b["cls"] != "pocket"})
    (run/"split.json").write_text(json.dumps(manifest))
    data = run/"data.yaml"
    data.write_text(yaml.safe_dump(dict(path=run.as_posix(), train="images/train", val="images/val", names=["ball","pocket"])))
    base = MODELS_DIR/"yolo_maxim_snooker.pt"
    if mode == "pyramid" and (MODELS_DIR / "yolo_pyramid.pt").is_file():
        base = MODELS_DIR / "yolo_pyramid.pt"
    model = YOLO(str(base))
    def progress(t):
        _write_status("training", f"{mode} · Epoche {t.epoch+1}/{t.epochs}", 5+80*(t.epoch+1)/t.epochs, mode=mode)
    model.add_callback("on_train_epoch_end", progress)
    result = model.train(data=str(data), project=str(run), name="candidate", epochs=20,
                         imgsz=1024, batch=6, workers=0, freeze=10, optimizer="AdamW",
                         lr0=.0003, patience=8, mosaic=0, flipud=.5, scale=.12,
                         hsv_v=.25, plots=False, verbose=False)
    _write_status("training", "Vergleiche mit aktivem YOLO …", 90, mode=mode)
    candidate = Path(result.save_dir)/"weights/best.pt"
    report = {name: measure(path, test, mode) for name,path in (("active",base),("candidate",candidate))}
    a,b = report.values()
    message = f"{mode} · {len(test)} Testbilder · komplett richtig {a['exact']} → {b['exact']} · übersehen {a['missed']} → {b['missed']} · zusätzlich {a['extra']} → {b['extra']} · Kandidat gespeichert, live unverändert."
    (run/"comparison.json").write_text(json.dumps(report))
    _write_status("done", message, 100, mode=mode, run=run.name)
    print(message)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
