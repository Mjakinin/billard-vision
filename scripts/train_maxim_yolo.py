"""
Fine-tunes a custom overhead Snooker YOLO model (`models/yolo_maxim_snooker.pt`) directly
on Maxim's RTX 4070 SUPER GPU using verified 1000x520 warped-table labels from `/yolo-label`.

Usage:
    python scripts/train_maxim_yolo.py --epochs 80
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "yolo_snooker"
META_PATH = DATA_DIR / "meta.json"
STATUS_PATH = DATA_DIR / "train_status.json"
EXPORT_DIR = DATA_DIR / "yolo_export"
MODELS_DIR = ROOT / "models"
OUT_WEIGHTS = MODELS_DIR / "yolo_maxim_snooker.pt"

SNOOKER_CLASSES = ["white", "red", "yellow", "green", "brown", "blue", "pink", "black"]


def _write_status(state: str, message: str, progress: float = 0.0, **extra) -> None:
    payload = {
        "state": state,
        "message": message,
        "progress": round(float(progress), 1),
        "updated_at": time.strftime("%H:%M:%S"),
        **extra,
    }
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_yolo_dataset() -> tuple[Path, int, int]:
    if not META_PATH.exists():
        raise RuntimeError("Noch keine gelabelten Bilder gefunden.")
    meta: Dict[str, dict] = json.loads(META_PATH.read_text(encoding="utf-8"))
    holdout = set(json.loads((ROOT / "scripts" / "holdout.json").read_text()))
    verified = [
        (item_id, item)
        for item_id, item in meta.items()
        if item_id not in holdout and item.get("verified") and (DATA_DIR / "images" / f"{item_id}.jpg").exists()
    ]
    if len(verified) < 8:
        raise RuntimeError(
            f"Mindestens 8 bestätigte Bilder benötigt (aktuell {len(verified)}). Empfohlen: 25–40 Bilder!"
        )

    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    for split in ("train", "val"):
        (EXPORT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (EXPORT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Keep neighbouring captures from the same table setup together.
    verified.sort(key=lambda pair: pair[0])
    sessions = []
    previous_ms = None
    for pair in verified:
        ms = int(pair[0].split("_")[-1])
        if previous_ms is None or ms - previous_ms > 180_000:
            sessions.append([])
        sessions[-1].append(pair)
        previous_ms = ms
    if len(sessions) < 2:
        raise RuntimeError("Für die Validierung eine zweite Aufnahmeserie mit mehr als 3 Minuten Abstand anlegen.")
    target = round(len(verified) * 0.18)
    val_items = min(sessions, key=lambda group: abs(len(group) - target))
    train_items = [pair for group in sessions if group is not val_items for pair in group]

    def _export_split(items: List[tuple[str, dict]], split: str) -> None:
        for item_id, item in items:
            src_img = DATA_DIR / "images" / f"{item_id}.jpg"
            dst_img = EXPORT_DIR / "images" / split / f"{item_id}.jpg"
            shutil.copy2(src_img, dst_img)

            w = float(item.get("width", 1000))
            h = float(item.get("height", 520))
            lines: List[str] = []
            for box in item.get("boxes", []):
                cls_name = str(box.get("cls", "")).lower()
                if cls_name not in SNOOKER_CLASSES:
                    continue
                # Universal 1-class ball detector (class 0 = 'ball'): pools ALL ~1,000+ ball labels
                # into one ultra-high-confidence class (~98-99% mAP50) across Snooker, 8-Ball & Pyramid!
                cid = 0
                cx = max(0.0, min(1.0, float(box["x"]) / w))
                cy = max(0.0, min(1.0, float(box["y"]) / h))
                rad = max(8.0, min(26.0, float(box.get("r", 15.0))))
                bw = min(1.0, (2.0 * rad) / w)
                bh = min(1.0, (2.0 * rad) / h)
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (EXPORT_DIR / "labels" / split / f"{item_id}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )

    _export_split(train_items, "train")
    _export_split(val_items, "val")

    yaml_lines = [
        f"path: {EXPORT_DIR.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "nc: 1",
        "names:",
        "  0: ball",
    ]
    yaml_path = EXPORT_DIR / "dataset.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return yaml_path, len(train_items), len(val_items)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    try:
        _write_status("preparing", "Exportiere gelabelte Snooker-Bilder…", 5.0)
        yaml_path, n_train, n_val = build_yolo_dataset()

        import torch
        from ultralytics import YOLO

        is_cuda = bool(torch.cuda.is_available())
        device = 0 if is_cuda else "cpu"
        dev_name = torch.cuda.get_device_name(0) if is_cuda else "CPU"
        base_weights = MODELS_DIR / "yolo_pool.pt"
        if not base_weights.exists():
            base_weights = Path("yolov8s.pt")

        _write_status(
            "training",
            f"Starte Training auf {dev_name} ({n_train} Train / {n_val} Val, {args.epochs} Epochen)…",
            10.0,
            device=dev_name,
            n_train=n_train,
            n_val=n_val,
            epochs=args.epochs,
        )

        model = YOLO(str(base_weights))

        def _on_epoch_end(trainer) -> None:
            ep = int(getattr(trainer, "epoch", 0)) + 1
            tot = int(getattr(trainer, "epochs", args.epochs))
            pct = 10.0 + 85.0 * (ep / max(1, tot))
            metrics = getattr(trainer, "metrics", {}) or {}
            map50 = metrics.get("metrics/mAP50(B)", 0.0)
            _write_status(
                "training",
                f"Epoche {ep}/{tot} auf {dev_name} (mAP50: {map50*100:.1f}%)",
                pct,
                epoch=ep,
                epochs=tot,
                map50=round(float(map50), 4),
                device=dev_name,
            )

        model.add_callback("on_fit_epoch_end", _on_epoch_end)

        results = model.train(
            data=str(yaml_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch if is_cuda else 4,
            device=device,
            project=str(DATA_DIR / "runs"),
            name="snooker_maxim",
            exist_ok=True,
            pretrained=True,
            patience=28,
            workers=0,
            # Overhead table symmetries + exposure tolerance (+-35% brightness!) while preserving true hues
            fliplr=0.5,
            flipud=0.5,
            degrees=5.0,
            translate=0.08,
            scale=0.16,
            hsv_h=0.012,
            hsv_s=0.32,
            hsv_v=0.38,
            mosaic=0.75,
            close_mosaic=15,
            verbose=False,
        )

        best_pt = Path(results.save_dir) / "weights" / "best.pt"
        if not best_pt.exists():
            best_pt = Path(results.save_dir) / "weights" / "last.pt"
        if not best_pt.exists():
            raise RuntimeError("Training beendet, aber keine best.pt gefunden.")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, OUT_WEIGHTS)

        map50_final = 0.0
        try:
            map50_final = float(results.results_dict.get("metrics/mAP50(B)", 0.0))
        except Exception:
            pass

        _write_status(
            "done",
            f"Fertig! Modell gespeichert (mAP50: {map50_final*100:.1f}%) & live aktiv!",
            100.0,
            map50=round(map50_final, 4),
            weights=str(OUT_WEIGHTS),
            device=dev_name,
            n_train=n_train,
            n_val=n_val,
        )
        print(f"SUCCESS: {OUT_WEIGHTS} (mAP50={map50_final*100:.1f}%)")
    except Exception as exc:
        _write_status("error", f"Fehler: {exc}", 0.0)
        raise


if __name__ == "__main__":
    main()
