"""Compare live detector configurations. Only the server publishes approved weights."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import traceback

from train_maxim_yolo import ROOT, _write_status
import train_snooker_colors as colors
from edge_replay import FIXTURES, replay
from false_ball_check import check_extras


def changes(old, new, gains, losses):
    if not old or old.keys() != new.keys():
        return [-1]
    return [sign * (new[k][m] - old[k][m]) for k in old
            for sign, metrics in ((1, gains), (-1, losses)) for m in metrics]


def improved(delta):
    return bool(delta) and min(delta) >= 0 and max(delta) > 0


def compare(old, new):
    # Older reports without replays keep the conservative raw penalty.
    live = all("live_false_balls" in row for r in (old, new) for row in r["images"].values())
    false_metric = "live_false_balls" if live else "false_balls"
    return (changes(old["images"], new["images"],
                    ("balls", "assigned", "raw", "pockets"),
                    (false_metric, "false_pockets", "cue_errors"))
            + changes(old["video"], new["video"],
                      ("black", "blue"), ("false_black", "longest_gap")))


def select(results):
    baseline = results["installed"]

    def wins(key):
        return key in results and improved(compare(baseline, results[key]))

    yolo, head = wins("yolo"), wins("colors")
    if yolo and head:
        # Either intermediate configuration must also be safe if activation fails.
        if ("combined" in results and all(
                min(compare(results[k], results["combined"])) >= 0 for k in ("yolo", "colors"))):
            return True, True
        return True, False
    return yolo, head


def measure(path, head, split):
    detector = colors.CustomWarpedYOLODetector(path, use_colors=False)
    if not detector.available or not detector.is_universal_ball_model:
        raise ValueError(f"Kein gültiges YOLO-Modell unter {path}")
    if head is not None:
        detector.color_model = colors.SnookerColors(head)
    cal = colors.TableCalibrator(ROOT / "data/calibration.json")
    case_path = FIXTURES / "hand_case.json"
    cases = json.loads(case_path.read_text()) if case_path.exists() else {}

    def check_extra(key, frame, balls, matched, gt):
        case = cases.get(key)
        if case:
            case = dict(case, path=FIXTURES / "hand_reference.mp4")
        return check_extras(detector, cal, frame, balls, matched, gt, case)

    results = {}
    for key in ("test_old", "test_new"):
        if not split[key]:
            raise ValueError(f"Testserie fehlt: {key}")
        stats = Counter()
        frames = colors.detect(split[key], detector, cal, stats, check_extra)
        # Probabilities already include the head and the live dark-pair checks.
        metrics = colors.evaluate(frames, None, 0.)
        results[key] = dict(stats, assigned=metrics["assigned"], raw=metrics["raw"],
                            cue_errors=metrics["cue_errors"])
    return {"images": results, "video": replay(detector)}


def validate(run, candidate, head, errors, progress=None):
    installed = colors.WEIGHTS.with_name("snooker_colors.npz")
    current = installed if installed.exists() else None
    split = colors.dataset()
    tests = {"installed": (colors.WEIGHTS, current)}
    if candidate:
        tests["yolo"] = (candidate, current)
    if head:
        tests["colors"] = (colors.WEIGHTS, head)
    if candidate and head:
        tests["combined"] = (candidate, head)
    results = {}
    for index, (key, paths) in enumerate(tests.items()):
        if progress:
            progress("training", f"Prüfe Bilder und Randvideo {index+1}/{len(tests)} …", 86 + index*3)
        results[key] = measure(*paths, split)
        print(key, results[key], flush=True)
    yolo, color = select(results)
    reasons = {}
    for key, selected in (("yolo", yolo), ("colors", color)):
        if key not in results or selected:
            continue
        delta = compare(results["installed"], results[key])
        if min(delta) < 0:
            reasons[key] = "Rückschritt im Bild- oder Videotest"
        elif not any(delta):
            reasons[key] = "Gleichstand"
        else:
            reasons[key] = "Kombination schwächer"
    result = dict(yolo=yolo, colors=color, errors=errors, comparison=results, reasons=reasons)
    (run / "decision.json").write_text(json.dumps(result, indent=2))
    return result


def main(run):
    errors = []
    candidate = run / colors.WEIGHTS.name
    try:
        subprocess.run([sys.executable, str(ROOT / "scripts/train_maxim_yolo.py"),
                        "--candidate", str(candidate)], check=True)
    except Exception:
        traceback.print_exc()
        errors.append("YOLO")
        candidate = None
    head = run / "candidate.npz"
    try:
        _write_status("training", "Trainiere die Snooker-Farb-KI …", 82)
        colors.main(run)
    except Exception:
        traceback.print_exc()
        errors.append("Farb-KI")
        head = None
    validate(run, candidate, head, errors, _write_status)
    _write_status("training", "Prüfe Aktivierung …", 98)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
