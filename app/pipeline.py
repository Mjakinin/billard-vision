from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.calibration import TableCalibrator
from app.classifier import auto_detect_game_mode
from app.detector import DetectorManager
from app.models import (
    AutoDetectReport,
    BALL_BGR_DISPLAY,
    BALL_LABELS_DE,
    CalibrationConfig,
    DetectedBall,
    DetectorBackend,
    GAME_MODE_LABELS_DE,
    GameMode,
    GameModeReport,
    GameModeSelection,
    Point2D,
    TableHealth,
    VisionEvent,
)
from app.tracker import ShotAndPocketTracker
from app.video_source import VideoSourceManager


class VisionPipeline:
    """
    Runs the live frame-processing loop in a background thread:
    VideoSource -> Homography Warp -> Live Health Check -> Ball Detection -> Shot/Pocket Tracking
    and forwards VisionEvents to an async WebSocket broadcaster.
    """

    def __init__(
        self,
        storage_path: Optional[Path] = None,
        target_fps: float = 24.0,
    ) -> None:
        self.calibrator = TableCalibrator(storage_path=storage_path)
        self.detector = DetectorManager()
        self.tracker = ShotAndPocketTracker(settle_frames=14)
        self.source = VideoSourceManager()
        self.target_fps = target_fps

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.show_overlay: bool = True
        self.crop_to_table: bool = True
        self.paused: bool = False
        self._table_calibrated: bool = False
        self._last_frame_shape: Optional[Tuple[int, int]] = None
        self.latest_raw: Optional[np.ndarray] = None
        self.latest_warped: Optional[np.ndarray] = None
        self.latest_warped_debug: Optional[np.ndarray] = None
        self.latest_raw_debug: Optional[np.ndarray] = None
        self.latest_raw_cropped_debug: Optional[np.ndarray] = None
        self.latest_raw_crop_box: Optional[Tuple[int, int, int, int]] = None
        self.latest_balls: List[DetectedBall] = []
        self.latest_health: TableHealth = TableHealth()
        self.latest_auto_report: Optional[AutoDetectReport] = None
        self.game_mode_selection: GameModeSelection = "auto"
        self.game_mode_report: GameModeReport = GameModeReport()
        self._needs_game_mode_detect: bool = True
        self.recent_events: Deque[VisionEvent] = deque(maxlen=60)
        self.fps_measured: float = 0.0

        self._event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._event_callback: Optional[Callable[[VisionEvent], Any]] = None
        self._last_health_broadcast: Optional[tuple[str, str, int, bool]] = None

    def set_event_broadcaster(
        self,
        loop: asyncio.AbstractEventLoop,
        callback: Callable[[VisionEvent], Any],
    ) -> None:
        self._event_loop = loop
        self._event_callback = callback

    def _emit_event(self, event: VisionEvent) -> None:
        self.recent_events.appendleft(event)
        if self._event_loop and self._event_callback:
            try:
                asyncio.run_coroutine_threadsafe(
                    self._event_callback(event), self._event_loop
                )
            except Exception:
                pass

    def _draw_warped_debug(
        self,
        warped: np.ndarray,
        balls: List[DetectedBall],
        health: TableHealth,
        state: str,
    ) -> np.ndarray:
        canvas = warped.copy()
        cfg = self.calibrator.config

        # Draw 6 pocket zones
        missing_set = set(health.missing_pockets)
        for p in cfg.pockets:
            px, py = int(round(p.x)), int(round(p.y))
            is_missing = p.label in missing_set
            color = (70, 70, 245) if is_missing else (110, 235, 145)
            cv2.circle(canvas, (px, py), int(round(p.radius)), color, 2, cv2.LINE_AA)
            label_y = py + 52 if py < 120 else py - 42
            label_x = max(12, min(cfg.warped_width - 125, px - 42))
            cv2.putText(
                canvas,
                p.label,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        # Draw detected balls & tracks
        for b in balls:
            cx, cy = int(round(b.x)), int(round(b.y))
            r = max(10, int(round(b.radius)))
            bgr = BALL_BGR_DISPLAY.get(b.color, (255, 255, 255))
            ring = (240, 240, 240) if b.color == "black" else bgr
            cv2.circle(canvas, (cx, cy), r + 3, ring, 2, cv2.LINE_AA)

            # Velocity arrow if moving
            if abs(b.vx) > 1.2 or abs(b.vy) > 1.2:
                ex = int(round(cx + b.vx * 3.5))
                ey = int(round(cy + b.vy * 3.5))
                cv2.arrowedLine(canvas, (cx, cy), (ex, ey), (80, 245, 255), 2, tipLength=0.35)

            short = b.label or BALL_LABELS_DE.get(b.color, b.color)
            if b.color.startswith("stripe_"):
                cv2.circle(canvas, (cx, cy), r + 1, (245, 245, 245), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), r + 4, ring, 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                short,
                (cx - 22, max(16, cy - r - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (10, 15, 12),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                short,
                (cx - 22, max(16, cy - r - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (245, 252, 248),
                1,
                cv2.LINE_AA,
            )

        # Compact HUD strip at top
        state_colors = {
            "IDLE": (90, 215, 130),
            "SHOT_IN_PROGRESS": (60, 200, 250),
            "SETTLING": (90, 175, 250),
        }
        sc = state_colors.get(state, (200, 200, 200))
        cv2.rectangle(canvas, (10, 8), (340, 36), (12, 24, 18), -1)
        cv2.rectangle(canvas, (10, 8), (340, 36), sc, 1)
        cv2.putText(
            canvas,
            f"STATUS: {state} | KUGELN: {len(balls)}",
            (20, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            sc,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _draw_raw_hud(
        self, canvas: np.ndarray, balls: List[DetectedBall], state: str
    ) -> np.ndarray:
        d_info = self.detector.status_info()
        state_colors = {
            "IDLE": (90, 215, 130),
            "SHOT_IN_PROGRESS": (60, 200, 250),
            "SETTLING": (90, 175, 250),
        }
        sc = state_colors.get(state, (200, 200, 200))
        gm_lbl = GAME_MODE_LABELS_DE.get(self.tracker.game_mode, self.tracker.game_mode).upper()
        hud_txt = f"{gm_lbl} | {d_info['backend'].upper()} ({d_info['detect_ms']}ms) | {state} | KUGELN: {len(balls)}"
        h, w = canvas.shape[:2]
        if w > 160 and h > 48:
            font_scale = 0.48 if w >= 850 else 0.40
            (tw, _), _ = cv2.getTextSize(hud_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            box_w = min(w - 16, tw + 18)
            box_h = 28 if w >= 850 else 24
            cv2.rectangle(canvas, (8, 6), (8 + box_w, 6 + box_h), (10, 22, 16), -1)
            cv2.rectangle(canvas, (8, 6), (8 + box_w, 6 + box_h), sc, 1)
            cv2.putText(
                canvas,
                hud_txt,
                (15, 6 + box_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                sc,
                1,
                cv2.LINE_AA,
            )
        return canvas

    def _compute_table_crop_box(self, raw_shape: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
        """Computes a clean bounding box around the 4 calibrated table corners (+8% rail margin)."""
        cfg = self.calibrator.config
        if len(cfg.corners) != 4:
            return None
        h, w = raw_shape[:2]
        xs = [c.x for c in cfg.corners]
        ys = [c.y for c in cfg.corners]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(1.0, max_x - min_x)
        span_y = max(1.0, max_y - min_y)
        if span_x < 60 or span_y < 60:
            return None
        pad_x = max(18.0, span_x * 0.085)
        pad_y = max(18.0, span_y * 0.085)
        x1 = max(0, int(round(min_x - pad_x)))
        y1 = max(0, int(round(min_y - pad_y)))
        x2 = min(w, int(round(max_x + pad_x)))
        y2 = min(h, int(round(max_y + pad_y)))
        if x2 - x1 < 80 or y2 - y1 < 80:
            return None
        return (x1, y1, x2, y2)

    def _draw_cropped_raw_debug(
        self,
        raw: np.ndarray,
        crop_box: Tuple[int, int, int, int],
        balls: List[DetectedBall],
        health: TableHealth,
        state: str,
    ) -> np.ndarray:
        """
        Renders the cleanly cropped table view, automatically rotating portrait phone
        captures 90° CCW into horizontal landscape BEFORE drawing upright text & HUD
        so the ENTIRE billiard table + all 6 pockets fill 16:9 TV & scoreboard boxes!
        """
        x1, y1, x2, y2 = crop_box
        cropped = raw[y1:y2, x1:x2].copy()
        cfg = self.calibrator.config
        rot = bool(cfg.rotate_portrait)
        ch, cw = cropped.shape[:2]

        if rot:
            canvas = cv2.rotate(cropped, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            canvas = cropped

        def map_pt(rx: float, ry: float) -> Tuple[int, int]:
            lx = rx - x1
            ly = ry - y1
            if rot:
                # 90° CCW: (x, y) in (cw, ch) -> (y, cw - 1 - x) in (ch, cw)
                return int(round(ly)), int(round(cw - 1 - lx))
            return int(round(lx)), int(round(ly))

        if not self.show_overlay:
            return canvas

        pts = np.array([list(map_pt(c.x, c.y)) for c in cfg.corners], dtype=np.int32)
        if len(pts) == 4:
            cv2.polylines(canvas, [pts], True, (80, 235, 140), 2, cv2.LINE_AA)
            for pt, lbl in zip(pts, ["1", "2", "3", "4"]):
                cv2.circle(canvas, tuple(pt), 6, (15, 32, 24), -1, cv2.LINE_AA)
                cv2.circle(canvas, tuple(pt), 6, (90, 245, 150), 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    lbl,
                    (int(pt[0]) + 8, int(pt[1]) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (220, 245, 230),
                    1,
                    cv2.LINE_AA,
                )

        missing_set = set(health.missing_pockets)
        for p in cfg.pockets:
            rx, ry = self.calibrator.warped_to_raw(p.x, p.y)
            ix, iy = map_pt(rx, ry)
            is_missing = p.label in missing_set
            pcolor = (70, 70, 245) if is_missing else (110, 235, 145)
            pr = max(12, int(round(self.calibrator.expected_raw_ball_radius(rx, ry) * 1.8)))
            cv2.circle(canvas, (ix, iy), pr, pcolor, 2, cv2.LINE_AA)

        for b in balls:
            cx, cy = map_pt(b.raw_x, b.raw_y)
            r = max(7, int(round(b.raw_radius)))
            bgr = BALL_BGR_DISPLAY.get(b.color, (255, 255, 255))
            ring = (240, 240, 240) if b.color in ("black", "eight_8") else bgr
            if b.color.startswith("stripe_"):
                cv2.circle(canvas, (cx, cy), r + 1, (245, 245, 245), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), r + 4, ring, 2, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (cx, cy), r + 3, ring, 2, cv2.LINE_AA)
            short = b.label or BALL_LABELS_DE.get(b.color, b.color)
            cv2.putText(
                canvas,
                short,
                (cx - 20, max(16, cy - r - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (10, 15, 12),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                short,
                (cx - 20, max(16, cy - r - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (245, 252, 248),
                1,
                cv2.LINE_AA,
            )

        return self._draw_raw_hud(canvas, balls, state)

    def _draw_raw_debug(
        self,
        raw: np.ndarray,
        balls: List[DetectedBall],
        health: TableHealth,
        state: str,
        include_hud: bool = True,
    ) -> np.ndarray:
        canvas = raw.copy()
        cfg = self.calibrator.config
        pts = np.array(
            [[int(round(c.x)), int(round(c.y))] for c in cfg.corners],
            dtype=np.int32,
        )
        if len(pts) == 4:
            cv2.polylines(canvas, [pts], True, (80, 235, 140), 2, cv2.LINE_AA)
            labels = ["1", "2", "3", "4"]
            for pt, lbl in zip(pts, labels):
                cv2.circle(canvas, tuple(pt), 7, (15, 32, 24), -1, cv2.LINE_AA)
                cv2.circle(canvas, tuple(pt), 7, (90, 245, 150), 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    lbl,
                    (int(pt[0]) + 10, int(pt[1]) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (220, 245, 230),
                    1,
                    cv2.LINE_AA,
                )

        # Project 6 calibrated pockets directly onto the sharp raw camera frame
        missing_set = set(health.missing_pockets)
        for p in cfg.pockets:
            rx, ry = self.calibrator.warped_to_raw(p.x, p.y)
            ix, iy = int(round(rx)), int(round(ry))
            is_missing = p.label in missing_set
            pcolor = (70, 70, 245) if is_missing else (110, 235, 145)
            pr = max(14, int(round(self.calibrator.expected_raw_ball_radius(rx, ry) * 1.8)))
            cv2.circle(canvas, (ix, iy), pr, pcolor, 2, cv2.LINE_AA)

        # Draw crisp unwarped ball detections & labels directly on raw camera feed
        for b in balls:
            cx, cy = int(round(b.raw_x)), int(round(b.raw_y))
            r = max(7, int(round(b.raw_radius)))
            bgr = BALL_BGR_DISPLAY.get(b.color, (255, 255, 255))
            ring = (240, 240, 240) if b.color in ("black", "eight_8") else bgr
            if b.color.startswith("stripe_"):
                # Double ring (white inner + colored outer) visually distinguishes Halbe (stripes) from Volle (solids)!
                cv2.circle(canvas, (cx, cy), r + 1, (245, 245, 245), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), r + 4, ring, 2, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (cx, cy), r + 3, ring, 2, cv2.LINE_AA)
            short = b.label or BALL_LABELS_DE.get(b.color, b.color)
            cv2.putText(
                canvas,
                short,
                (cx - 22, max(16, cy - r - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (10, 15, 12),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                short,
                (cx - 22, max(16, cy - r - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 252, 248),
                1,
                cv2.LINE_AA,
            )

        if include_hud:
            self._draw_raw_hud(canvas, balls, state)
        return canvas

    def set_game_mode(self, selection: GameModeSelection) -> GameModeReport:
        with self._lock:
            self.game_mode_selection = selection
            if selection == "auto":
                self._needs_game_mode_detect = True
                frame = self.source.read_frame()
                _, apps = self.detector.detect_raw_with_appearances(
                    frame, self.calibrator, game_mode=self.tracker.game_mode, source_mode=self.source.mode
                )
                rep = auto_detect_game_mode(apps, self.calibrator.config)
                self.game_mode_report = rep
                self.tracker.set_game_mode(rep.active)
                self._needs_game_mode_detect = False
            else:
                self._needs_game_mode_detect = False
                self.tracker.set_game_mode(selection)
                self.game_mode_report = GameModeReport(
                    selected=selection,
                    active=selection,
                    auto_detected=False,
                    confidence=1.0,
                    reason=f"Manuell gewählt: {GAME_MODE_LABELS_DE[selection]}",
                )
            rep = self.game_mode_report
        self._emit_event(
            VisionEvent(
                type="game_mode",
                game_mode=rep.active,
                message=rep.reason,
            )
        )
        return rep

    def run_auto_detect(self) -> AutoDetectReport:
        frame = self.source.read_frame()
        report = self.calibrator.auto_detect_table(frame, persist=True)
        with self._lock:
            self.latest_raw = frame
            self._last_frame_shape = frame.shape[:2]
            self.latest_auto_report = report
            self._table_calibrated = bool(report.success)
            if self.game_mode_selection == "auto":
                _, apps = self.detector.detect_raw_with_appearances(
                    frame, self.calibrator, game_mode=self.tracker.game_mode, source_mode=self.source.mode
                )
                gm_rep = auto_detect_game_mode(apps, self.calibrator.config)
                self.game_mode_report = gm_rep
                self.tracker.set_game_mode(gm_rep.active)
                # Keep watching for auto-mode if the table was currently empty (e.g. calibrated before racking balls!)
                self._needs_game_mode_detect = not gm_rep.auto_detected
            else:
                self.tracker.reset_baseline(reset_inventory=True)
        self._emit_event(
            VisionEvent(
                type="game_mode",
                game_mode=self.tracker.game_mode,
                message=self.game_mode_report.reason,
            )
        )
        self._emit_event(
            VisionEvent(
                type="status",
                game_mode=self.tracker.game_mode,
                message=f"{report.message} · {self.game_mode_report.reason}",
                health=self.latest_health,
            )
        )
        return report

    def set_corners(self, corners: List[Point2D]) -> CalibrationConfig:
        with self._lock:
            # Automatically determine landscape vs portrait orientation from the 4 clicked corners
            pts = np.array([[c.x, c.y] for c in corners], dtype=np.float32)
            from app.calibration import order_quad_points

            quad = order_quad_points(pts)
            tl, tr, br, bl = quad
            avg_w = 0.5 * (float(np.linalg.norm(tr - tl)) + float(np.linalg.norm(br - bl)))
            avg_h = 0.5 * (float(np.linalg.norm(bl - tl)) + float(np.linalg.norm(br - tr)))
            self.calibrator.config.rotate_portrait = avg_h > avg_w * 1.15

            self.calibrator.set_corners(corners, persist=False)
            # Re-sample the REAL cloth Lab color from the current camera frame so matte living-room
            # cloth never fails check_live_health() with stale default simulator baize_lab!
            if self.latest_raw is not None:
                warped = self.calibrator.warp(self.latest_raw)
                self.calibrator._update_baize_lab(warped)
                self._last_frame_shape = self.latest_raw.shape[:2]
            self.calibrator.save()
            self._table_calibrated = True
            if self.game_mode_selection == "auto":
                self._needs_game_mode_detect = True
            self.tracker.reset_baseline(reset_inventory=True)
            return self.calibrator.config

    def set_detector_backend(self, backend: DetectorBackend) -> Dict[str, Any]:
        with self._lock:
            self.detector.set_backend(backend)
            self.tracker.reset_baseline()
            return self.detector.status_info()

    def sample_color(self, x: float, y: float, target: str, view: str = "raw") -> CalibrationConfig:
        with self._lock:
            if view in ("raw", "raw_full"):
                img = self.latest_raw
                if view == "raw" and self.crop_to_table and self._table_calibrated and self.latest_raw_crop_box:
                    cx1, cy1, cx2, cy2 = self.latest_raw_crop_box
                    if self.calibrator.config.rotate_portrait:
                        cw = cx2 - cx1
                        # Inverse of 90° CCW map_pt: (px, py) -> lx = cw - 1 - py, ly = px
                        orig_lx = (cw - 1) - y
                        orig_ly = x
                        x = cx1 + orig_lx
                        y = cy1 + orig_ly
                    else:
                        x += cx1
                        y += cy1
            else:
                img = self.latest_warped
            if img is None:
                raise RuntimeError("Noch kein Kamerabild verfügbar.")
            self.calibrator.sample_color_at(img, x, y, target)
            return self.calibrator.config

    def reset_baseline(
        self, reason: str = "Tisch-Zustand neu eingelesen", reset_inventory: bool = False
    ) -> None:
        with self._lock:
            self.tracker.reset_baseline(reset_inventory=reset_inventory)
        self._emit_event(
            VisionEvent(
                type="baseline_reset",
                game_mode=self.tracker.game_mode,
                message=reason,
            )
        )

    def set_paused(self, paused: bool) -> bool:
        with self._lock:
            was_paused = self.paused
            self.paused = bool(paused)
            if was_paused and not self.paused:
                # Silently adopt manually adjusted ball positions without resetting potted inventory
                self.tracker.reset_baseline(reset_inventory=False)
        self._emit_event(
            VisionEvent(
                type="pause_state",
                game_mode=self.tracker.game_mode,
                is_foul=self.paused,
                message="Kamera pausiert (Hand / Ball-in-Hand)" if self.paused else "Kamera-Tracking wieder aktiv",
            )
        )
        return self.paused

    def step_once(self) -> List[VisionEvent]:
        raw = self.source.read_frame()
        if self.source.just_looped:
            self.tracker.reset_baseline(reset_inventory=True)

        # Recover automatically if phone rotates (portrait <-> landscape) or stream resolution changes!
        cur_shape = raw.shape[:2]
        if self._last_frame_shape is not None and cur_shape != self._last_frame_shape:
            self._last_frame_shape = cur_shape
            self._table_calibrated = False
            rep = self.calibrator.auto_detect_table(raw, persist=False)
            with self._lock:
                self.latest_auto_report = rep
                self._table_calibrated = bool(rep.success)
                self.tracker.reset_baseline(reset_inventory=False)
        elif self._last_frame_shape is None:
            self._last_frame_shape = cur_shape

        warped = self.calibrator.warp(raw)
        hand_mask, hand_detected = self.calibrator.detect_hand_mask(raw.shape, warped)
        health = self.calibrator.check_live_health(raw.shape, warped, hand_detected=hand_detected)

        # Auto-detect game mode on first clean, hand-free frame with balls if mode selection is 'auto'
        if (
            self._needs_game_mode_detect
            and self.game_mode_selection == "auto"
            and not health.obstructed
            and not health.hand_detected
        ):
            _, apps = self.detector.detect_raw_with_appearances(
                raw,
                self.calibrator,
                game_mode=self.tracker.game_mode,
                source_mode=self.source.mode,
                warped_frame=warped,
                hand_mask=hand_mask,
                obstructed=health.obstructed,
            )
            if len(apps) >= 3:
                gm_rep = auto_detect_game_mode(apps, self.calibrator.config)
                if gm_rep.auto_detected:
                    self.game_mode_report = gm_rep
                    self.tracker.set_game_mode(gm_rep.active)
                    self._needs_game_mode_detect = False
                    self._emit_event(
                        VisionEvent(
                            type="game_mode",
                            game_mode=gm_rep.active,
                            message=gm_rep.reason,
                        )
                    )

        # Detect balls directly on the sharp UNWARPED raw camera frame, then project (x, y) via Homography!
        detections = self.detector.detect_raw(
            raw,
            self.calibrator,
            game_mode=self.tracker.game_mode,
            source_mode=self.source.mode,
            warped_frame=warped,
            hand_mask=hand_mask,
            obstructed=health.obstructed,
        )
        if self.paused:
            tracked = detections
            events: List[VisionEvent] = []
            hud_state = "PAUSIERT (HAND)"
        else:
            tracked, events = self.tracker.update(
                warped, detections, self.calibrator.config, health, hand_mask=hand_mask
            )
            hud_state = self.tracker.state

        warped_debug = (
            self._draw_warped_debug(warped, tracked, health, hud_state)
            if self.show_overlay
            else warped
        )
        raw_debug = (
            self._draw_raw_debug(raw, tracked, health, hud_state, include_hud=True)
            if self.show_overlay
            else raw
        )
        crop_box = self._compute_table_crop_box(raw.shape[:2]) if self._table_calibrated else None
        if crop_box is not None:
            raw_cropped_debug = self._draw_cropped_raw_debug(
                raw, crop_box, tracked, health, hud_state
            )
        else:
            raw_cropped_debug = raw_debug

        with self._lock:
            self.latest_raw = raw
            self.latest_warped = warped
            self.latest_warped_debug = warped_debug
            self.latest_raw_debug = raw_debug
            self.latest_raw_cropped_debug = raw_cropped_debug
            self.latest_raw_crop_box = crop_box
            self.latest_balls = tracked
            self.latest_health = health

        # Broadcast health change quietly only when state changes
        health_sig = (
            health.level,
            health.message,
            health.visible_pockets,
            health.obstructed,
        )
        if health_sig != self._last_health_broadcast:
            self._last_health_broadcast = health_sig
            self._emit_event(
                VisionEvent(
                    type="health",
                    health=health,
                    message=health.message,
                )
            )

        for evt in events:
            self._emit_event(evt)

        return events

    def _loop(self) -> None:
        # Initial auto-detect on simulator frame so first launch works out-of-the-box
        try:
            first_frame = self.source.read_frame()
            with self._lock:
                self.latest_raw = first_frame
            if self.source.mode == "simulator":
                report = self.calibrator.auto_detect_table(first_frame, persist=False)
                with self._lock:
                    self.latest_auto_report = report
                    self._table_calibrated = bool(report.success)
        except Exception:
            pass

        frame_interval = 1.0 / max(self.target_fps, 1.0)
        tick_count = 0
        fps_start = time.perf_counter()

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                self.step_once()
            except Exception as exc:
                self.source.last_error = str(exc)

            tick_count += 1
            now = time.perf_counter()
            if now - fps_start >= 1.0:
                self.fps_measured = round(tick_count / (now - fps_start), 1)
                tick_count = 0
                fps_start = now

            sleep_s = frame_interval - (time.perf_counter() - t0)
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vision-loop")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.source.close()

    def get_jpeg(self, view: str = "warped") -> Optional[bytes]:
        with self._lock:
            if view == "raw_full":
                frame = self.latest_raw_debug
            elif view == "raw":
                frame = (
                    self.latest_raw_cropped_debug
                    if (self.crop_to_table and self._table_calibrated and self.latest_raw_cropped_debug is not None)
                    else self.latest_raw_debug
                )
            else:
                frame = self.latest_warped_debug
            if frame is None:
                return None
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            return buf.tobytes() if ok else None

    def get_state_dict(self) -> Dict[str, Any]:
        with self._lock:
            ball_counts: Dict[str, int] = {}
            for b in self.latest_balls:
                ball_counts[b.color] = ball_counts.get(b.color, 0) + 1
            return {
                "mode": self.source.mode,
                "source_label": self.source.source_label,
                "last_error": self.source.last_error,
                "tracker_state": self.tracker.state,
                "fps": self.fps_measured,
                "detector": self.detector.status_info(),
                "game_mode": self.game_mode_report.model_dump(),
                "inventory_potted": list(self.tracker.assigner.potted),
                "show_overlay": self.show_overlay,
                "crop_to_table": self.crop_to_table,
                "paused": self.paused,
                "table_calibrated": self._table_calibrated,
                "ball_count": len(self.latest_balls),
                "ball_counts": ball_counts,
                "health": self.latest_health.model_dump(),
                "auto_detect": (
                    self.latest_auto_report.model_dump()
                    if self.latest_auto_report
                    else None
                ),
                "calibration": self.calibrator.config.model_dump(),
                "recent_events": [e.model_dump() for e in list(self.recent_events)[:25]],
            }
