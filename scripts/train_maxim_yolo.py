"""
Fine-tunes a custom overhead Snooker YOLO model (`models/yolo_maxim_snooker.pt`) directly
on Maxim's RTX 4070 SUPER GPU using verified 1000x520 warped-table labels from `/yolo-label`.

Supports:
- Unified 2-class mode (`0: ball`, `1: pocket`) automatically whenever verified images include
  pocket labels (`cls == "pocket"`), falling back cleanly to 1-class (`0: ball`) otherwise.
- Fast `--auto-fill-pockets` bootstrap mode: trains a quick pocket-only YOLO on ~12-25 images
  where Maxim labeled the 6 pockets, then auto-populates the 6 pockets onto all remaining
  images in `data/yolo_snooker/meta.json`!

Usage:
    python scripts/train_maxim_yolo.py --epochs 80
    python scripts/train_maxim_yolo.py --auto-fill-pockets
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / "data" / "yolo_snooker"
META_PATH = DATA_DIR / "meta.json"
STATUS_PATH = DATA_DIR / "train_status.json"
EXPORT_DIR = DATA_DIR / "yolo_export"
POCKET_BOOT_DIR = DATA_DIR / "yolo_pocket_boot"
MODELS_DIR = ROOT / "models"


BALL_CLASSES = {"white", "red", "yellow", "green", "brown", "blue", "pink", "black"}
POCKET_CLASS = "pocket"


def _write_status(state: str, message: str, progress: float = 0.0, **extra) -> None:
    payload = {
        "state": state,
        "message": message,
        "progress": round(float(progress), 1),
        "updated_at": time.strftime("%H:%M:%S"),
        **extra,
    }
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_PATH)


def _split_sessions(items: List[tuple[str, dict]]) -> Tuple[List[tuple[str, dict]], List[tuple[str, dict]]]:
    items = sorted(items, key=lambda pair: pair[0])
    sessions: List[List[tuple[str, dict]]] = []
    previous_ms = None
    for pair in items:
        ms = int(pair[0].split("_")[-1])
        if previous_ms is None or ms - previous_ms > 180_000:
            sessions.append([])
        sessions[-1].append(pair)
        previous_ms = ms
    if len(sessions) < 2:
        # Fallback: hold out last ~20% if all labeled pocket images come from 1 session
        n_val = max(2, round(len(items) * 0.2))
        return items[:-n_val], items[-n_val:]
    target = max(2, round(len(items) * 0.18))
    val_items = min(sessions, key=lambda group: abs(len(group) - target))
    train_items = [pair for group in sessions if group is not val_items for pair in group]
    return train_items, val_items


def _count_pockets(item: dict) -> int:
    return sum(1 for b in item.get("boxes", []) if str(b.get("cls", "")).lower() == POCKET_CLASS)


def _augment_edges(items):
    """One reproducible exposure/contrast variant per difficult training view."""
    import cv2
    import numpy as np
    from app.snooker_edges import dark_edge_example

    rng = np.random.default_rng(42)
    count = 0
    for key, item in items:
        if not dark_edge_example(item["boxes"], item.get("width", 1000), item.get("height", 520)):
            continue
        images = EXPORT_DIR / "images/train"
        labels = EXPORT_DIR / "labels/train"
        frame = cv2.imread(str(images / f"{key}.jpg"))
        # Preserve geometry and hues. Vary contrast about the dark cloth level.
        contrast = rng.uniform(.87, 1.17)
        lut = (np.arange(256) - 48) * contrast + 48 + rng.uniform(-6, 8)
        variant = cv2.LUT(frame, lut.clip(0, 255).astype(np.uint8))
        if not cv2.imwrite(str(images / f"{key}_edge.jpg"), variant):
            raise OSError(f"Could not export {key}")
        shutil.copyfile(labels / f"{key}.txt", labels / f"{key}_edge.txt")
        count += 1
    return count


def export_split(items, split, directory, use_pockets, ball_classes) -> None:
    for item_id, item in items:
        src_img = DATA_DIR / "images" / f"{item_id}.jpg"
        dst_img = directory / "images" / split / f"{item_id}.jpg"
        shutil.copy2(src_img, dst_img)

        w = float(item.get("width", 1000))
        h = float(item.get("height", 520))
        lines: List[str] = []
        for box in item.get("boxes", []):
            cls_name = str(box.get("cls", "")).lower()
            if cls_name in ball_classes:
                cid = 0
                rad = max(8.0, min(26.0, float(box.get("r", 15.0))))
            elif use_pockets and cls_name == POCKET_CLASS:
                cid = 1
                rad = max(12.0, min(36.0, float(box.get("r", 21.0))))
            else:
                continue
            cx = max(0.0, min(1.0, float(box["x"]) / w))
            cy = max(0.0, min(1.0, float(box["y"]) / h))
            bw = min(1.0, (2.0 * rad) / w)
            bh = min(1.0, (2.0 * rad) / h)
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (directory / "labels" / split / f"{item_id}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )

def build_yolo_dataset() -> tuple[Path, int, int, bool]:
    if not META_PATH.exists():
        raise RuntimeError("Noch keine gelabelten Bilder gefunden.")
    meta: Dict[str, dict] = json.loads(META_PATH.read_text(encoding="utf-8"))
    holdout_path = ROOT / "scripts" / "holdout.json"
    holdout = set(json.loads(holdout_path.read_text())) if holdout_path.exists() else set()
    numbers = json.loads((DATA_DIR / "frame_numbers.json").read_text())
    holdout.update(k for k, n in numbers.items() if 59 <= n <= 69 or 212 <= n <= 251)
    verified = [
        (item_id, item)
        for item_id, item in meta.items()
        if item_id not in holdout and item.get("game_mode", "snooker") == "snooker" and item.get("verified") and (DATA_DIR / "images" / f"{item_id}.jpg").exists()
    ]
    if len(verified) < 8:
        raise RuntimeError(
            f"Mindestens 8 bestätigte Bilder benötigt (aktuell {len(verified)}). Empfohlen: 25–40 Bilder!"
        )

    with_pockets = [(k, v) for k, v in verified if _count_pockets(v) >= 6]
    # Use only fully annotated tables for the pocket model (12+ frames and ~85% coverage).
    use_pockets = len(with_pockets) >= 12 and len(with_pockets) >= int(len(verified) * 0.85)
    dataset_items = with_pockets if use_pockets else verified

    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    for split in ("train", "val"):
        (EXPORT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (EXPORT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_items, val_items = _split_sessions(dataset_items)

    export_split(train_items, "train", EXPORT_DIR, use_pockets, BALL_CLASSES)
    export_split(val_items, "val", EXPORT_DIR, use_pockets, BALL_CLASSES)

    yaml_lines = [
        f"path: {EXPORT_DIR.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {2 if use_pockets else 1}",
        "names:",
        "  0: ball",
    ]
    if use_pockets:
        yaml_lines.append("  1: pocket")
    yaml_path = EXPORT_DIR / "dataset.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return yaml_path, len(train_items) + _augment_edges(train_items), len(val_items), use_pockets


def auto_fill_pockets(epochs: int = 35, imgsz: int = 1024) -> int:
    """
    Bootstrap helper: trains a fast pocket-only YOLO on Maxim's ~10-25 pocket-labeled images,
    then auto-detects and fills the 6 pocket circles onto all remaining images in meta.json!
    """
    if not META_PATH.exists():
        raise RuntimeError("Noch keine Bilder in meta.json gefunden.")
    meta: Dict[str, dict] = json.loads(META_PATH.read_text(encoding="utf-8"))
    labeled = [
        (k, v)
        for k, v in meta.items()
        if v.get("game_mode", "snooker") == "snooker" and _count_pockets(v) >= 6 and (DATA_DIR / "images" / f"{k}.jpg").exists()
    ]
    targets = [
        (k, v)
        for k, v in meta.items()
        if v.get("game_mode", "snooker") == "snooker" and _count_pockets(v) < 6 and (DATA_DIR / "images" / f"{k}.jpg").exists()
    ]
    if len(labeled) < 6:
        raise RuntimeError(
            f"Bitte zuerst mindestens 6–15 Bilder mit je 6 Löchern labeln (aktuell {len(labeled)})."
        )
    if not targets:
        _write_status("done", "Alle Bilder haben bereits 6 Löcher! Du kannst direkt trainieren.", 100.0)
        return 0

    _write_status(
        "preparing",
        f"Starte Loch-Bootstrap auf {len(labeled)} gelabelten Bildern → fülle {len(targets)} restliche Bilder …",
        6.0,
    )
    if POCKET_BOOT_DIR.exists():
        shutil.rmtree(POCKET_BOOT_DIR)
    for split in ("train", "val"):
        (POCKET_BOOT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (POCKET_BOOT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_items, val_items = _split_sessions(labeled)
    for split, grp in (("train", train_items), ("val", val_items)):
        for item_id, item in grp:
            shutil.copy2(DATA_DIR / "images" / f"{item_id}.jpg", POCKET_BOOT_DIR / "images" / split / f"{item_id}.jpg")
            w = float(item.get("width", 1000))
            h = float(item.get("height", 520))
            lines = []
            for box in item.get("boxes", []):
                if str(box.get("cls", "")).lower() != POCKET_CLASS:
                    continue
                cx = max(0.0, min(1.0, float(box["x"]) / w))
                cy = max(0.0, min(1.0, float(box["y"]) / h))
                rad = max(12.0, min(36.0, float(box.get("r", 21.0))))
                lines.append(f"0 {cx:.6f} {cy:.6f} {min(1.0, (2.0 * rad) / w):.6f} {min(1.0, (2.0 * rad) / h):.6f}")
            (POCKET_BOOT_DIR / "labels" / split / f"{item_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml_path = POCKET_BOOT_DIR / "dataset.yaml"
    yaml_path.write_text(
        "\n".join([
            f"path: {POCKET_BOOT_DIR.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "nc: 1",
            "names:",
            "  0: pocket",
        ]) + "\n",
        encoding="utf-8",
    )

    import torch
    from ultralytics import YOLO

    is_cuda = bool(torch.cuda.is_available())
    device = 0 if is_cuda else "cpu"
    dev_name = torch.cuda.get_device_name(0) if is_cuda else "CPU"
    base_weights = MODELS_DIR / "yolo_pool.pt"
    if not base_weights.exists():
        base_weights = Path("yolov8s.pt")

    model = YOLO(str(base_weights))

    def _on_ep(trainer) -> None:
        ep = int(getattr(trainer, "epoch", 0)) + 1
        tot = int(getattr(trainer, "epochs", epochs))
        pct = 10.0 + 70.0 * (ep / max(1, tot))
        _write_status("training", f"Loch-Bootstrap Epoche {ep}/{tot} auf {dev_name} …", pct)

    model.add_callback("on_fit_epoch_end", _on_ep)
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=8 if is_cuda else 4,
        device=device,
        project=str(DATA_DIR / "runs"),
        name="pocket_boot",
        exist_ok=True,
        pretrained=True,
        patience=15,
        workers=0,
        fliplr=0.5,
        flipud=0.5,
        degrees=4.0,
        translate=0.08,
        scale=0.14,
        hsv_h=0.012,
        hsv_s=0.30,
        hsv_v=0.35,
        mosaic=0.5,
        close_mosaic=8,
        verbose=False,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"

    _write_status("training", f"Erkenne automatisch 6 Löcher auf {len(targets)} restlichen Bildern …", 84.0)
    boot_model = YOLO(str(best_pt))

    # Nominal 6 pocket anchors so we cleanly pick the single best detection per pocket slot
    anchors = [
        (50.0, 50.0), (500.0, 42.0), (950.0, 50.0),
        (50.0, 470.0), (500.0, 478.0), (950.0, 470.0),
    ]

    # Re-read meta.json right before updating so concurrent edits aren't overwritten
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    filled = 0
    for idx, (item_id, item) in enumerate(targets):
        if item_id not in meta or _count_pockets(meta[item_id]) >= 6:
            continue
        img_path = DATA_DIR / "images" / f"{item_id}.jpg"
        preds = boot_model.predict(str(img_path), imgsz=imgsz, conf=0.22, iou=0.45, verbose=False, device=device)
        raw_pockets: List[Tuple[float, float, float, float]] = []
        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            xyxy = preds[0].boxes.xyxy.cpu().numpy()
            confs = preds[0].boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), cf in zip(xyxy, confs):
                wx = 0.5 * float(x1 + x2)
                wy = 0.5 * float(y1 + y2)
                rad = float(max(14.0, min(30.0, 0.25 * ((x2 - x1) + (y2 - y1)))))
                raw_pockets.append((wx, wy, rad, float(cf)))

        # Pick best detection within 95px of each of the 6 anchors
        chosen: List[dict] = []
        used = set()
        for ax, ay in anchors:
            cands = [
                (i, p) for i, p in enumerate(raw_pockets)
                if i not in used and math.hypot(p[0] - ax, p[1] - ay) <= 95.0
            ]
            if cands:
                best_i, (wx, wy, rad, _) = max(cands, key=lambda pair: pair[1][3])
                used.add(best_i)
                chosen.append({"cls": POCKET_CLASS, "x": round(wx, 1), "y": round(wy, 1), "r": round(rad, 1)})

        if len(chosen) >= 4:
            # Keep all existing ball boxes, replace any partial pocket boxes with predicted pockets
            ball_boxes = [b for b in meta[item_id].get("boxes", []) if str(b.get("cls", "")).lower() != POCKET_CLASS]
            meta[item_id]["boxes"] = ball_boxes + chosen
            filled += 1
        if idx % 10 == 0:
            _write_status("training", f"Auto-Loch-Erkennung: {idx + 1}/{len(targets)} Bilder …", 84.0 + 14.0 * ((idx + 1) / len(targets)))

    META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_status(
        "done",
        f"✅ Fertig! 6 Löcher automatisch auf {filled}/{len(targets)} Bilder übertragen – kurz stichprobenartig prüfen & dann Trainieren klicken!",
        100.0,
        pockets_filled=filled,
    )
    return filled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--auto-fill-pockets", action="store_true")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()

    try:
        if args.auto_fill_pockets:
            auto_fill_pockets(epochs=35, imgsz=args.imgsz)
            return

        _write_status("preparing", "Exportiere gelabelte Snooker-Bilder…", 5.0)
        yaml_path, n_train, n_val, use_pockets = build_yolo_dataset()
        mode_tag = "2-Klassen (Kugeln + 6 Löcher)" if use_pockets else "1-Klasse (Kugeln)"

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
            f"Starte {mode_tag}-Training auf {dev_name} ({n_train} Train / {n_val} Val, {args.epochs} Epochen)…",
            10.0,
            device=dev_name,
            n_train=n_train,
            n_val=n_val,
            epochs=args.epochs,
            has_pockets=use_pockets,
        )

        model = YOLO(str(base_weights))

        def _on_epoch_end(trainer) -> None:
            ep = int(getattr(trainer, "epoch", 0)) + 1
            tot = int(getattr(trainer, "epochs", args.epochs))
            pct = 10.0 + 70.0 * (ep / max(1, tot))
            metrics = getattr(trainer, "metrics", {}) or {}
            map50 = metrics.get("metrics/mAP50(B)", 0.0)
            _write_status(
                "training",
                f"{mode_tag} · Epoche {ep}/{tot} auf {dev_name} (mAP50: {map50*100:.1f}%)",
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
            exist_ok=False,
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

        if args.candidate:
            shutil.copy2(best_pt, args.candidate)
        else:
            _write_status("done", f"YOLO-Kandidat gespeichert unter {best_pt}", 100.)
    except Exception as exc:
        if not args.candidate:
            _write_status("error", f"Fehler: {exc}", 0.0)
        raise


if __name__ == "__main__":
    main()
