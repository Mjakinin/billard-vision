from __future__ import annotations

import asyncio
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.calibration import TableCalibrator
from app.classifier import auto_detect_game_mode
from app.detector import DetectorManager
from app.game.session import GameSession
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

        self._lock = threading.RLock()
        self.frame_lock = threading.RLock()
        self.session: Optional[GameSession] = None
        self._jpeg_cache = {}
        self._hud = "IDLE"
        self._frame_id = 0
        self._last_signal = None
        self._signal_sent_at = 0.0
        self._stable_rack = 0
        self._previous_counts = None
        self.live_replay = False
        self._last_source = None
        self._invalid_view = False
        self._stale = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.show_overlay: bool = True
        self.crop_to_table: bool = True
        self.paused: bool = False
        self.camera_enabled: bool = True
        self._table_calibrated: bool = False
        self._yolo_pocket_samples: Dict[str, List[Tuple[float, float, float]]] = {}
        self._yolo_pockets_locked: bool = False
        self._last_frame_shape: Optional[Tuple[int, int]] = None
        self.latest_raw: Optional[np.ndarray] = None
        self.latest_warped: Optional[np.ndarray] = None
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
        if event.type != "play_signal":
            self.recent_events.appendleft(event)
        if self._event_loop and self._event_callback:
            try:
                asyncio.run_coroutine_threadsafe(
                    self._event_callback(event), self._event_loop
                )
            except Exception:
                pass

    @staticmethod
    def _blend_rect(
        canvas: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: Tuple[int, int, int],
        alpha: float = 0.72,
    ) -> None:
        h, w = canvas.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = canvas[y1:y2, x1:x2]
        fill = np.empty_like(roi)
        fill[:] = color
        cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0.0, roi)

    def _draw_pill_label(
        self,
        canvas: np.ndarray,
        text: str,
        cx: int,
        bottom_y: int,
        accent_bgr: Tuple[int, int, int],
        font_scale: float = 0.38,
    ) -> None:
        h, w = canvas.shape[:2]
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        pad_x, pad_y = 6, 3
        pw = tw + pad_x * 2 + 4
        ph = th + pad_y * 2
        x1 = max(4, min(w - pw - 4, cx - pw // 2))
        y2 = max(ph + 4, min(h - 4, bottom_y))
        y1 = y2 - ph
        x2 = x1 + pw
        self._blend_rect(canvas, x1, y1, x2, y2, (12, 22, 18), alpha=0.74)
        cv2.rectangle(canvas, (x1, y1), (x1 + 2, y2 - 1), accent_bgr, -1)
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (42, 68, 56), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            text,
            (x1 + pad_x + 2, y2 - pad_y - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (242, 250, 246),
            1,
            cv2.LINE_AA,
        )

    def _draw_broadcast_balls(
        self,
        canvas: np.ndarray,
        items: List[Tuple[int, int, int, DetectedBall]],
        show_velocity: bool = False,
        font_scale: float = 0.38,
    ) -> None:
        # Sort so unique colors render labels on top of dense red packs cleanly
        drawn_labels: List[Tuple[int, int]] = []
        prioritized = sorted(
            items,
            key=lambda it: (1 if it[3].color == "red" else 0, it[1]),
        )
        for cx, cy, r, b in prioritized:
            bgr = BALL_BGR_DISPLAY.get(b.color, (255, 255, 255))
            ring = (235, 238, 242) if b.color in ("black", "eight_8") else bgr
            # Crisp dark contrast halo + anti-aliased colored broadcast ring
            cv2.circle(canvas, (cx, cy), r + 3, (10, 16, 14), 3, cv2.LINE_AA)
            if b.color.startswith("stripe_"):
                cv2.circle(canvas, (cx, cy), r + 1, (248, 248, 248), 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), r + 4, ring, 2, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (cx, cy), r + 3, ring, 2, cv2.LINE_AA)

            if show_velocity and (abs(b.vx) > 1.2 or abs(b.vy) > 1.2):
                ex = int(round(cx + b.vx * 3.5))
                ey = int(round(cy + b.vy * 3.5))
                cv2.arrowedLine(canvas, (cx, cy), (ex, ey), (95, 240, 255), 2, cv2.LINE_AA, tipLength=0.35)

            short = b.label or BALL_LABELS_DE.get(b.color, b.color)
            if cy - r - 20 < 42 and cx < 350:
                ly = min(canvas.shape[0] - 6, cy + r + 22)
            else:
                ly = max(20, cy - r - 5)
            # Avoid cluttered overlapping "Rot" pills inside tight Snooker clusters while
            # ALWAYS showing labels for unique colors (White, Pink, Black, Blue, 8-Ball, etc.)!
            is_crowded_red = b.color == "red" and any(
                abs(cx - px) < 30 and abs(ly - py) < 16 for px, py in drawn_labels
            )
            if not is_crowded_red:
                self._draw_pill_label(canvas, short, cx, ly, ring, font_scale=font_scale)
                drawn_labels.append((cx, ly))

    def _draw_broadcast_hud(
        self, canvas: np.ndarray, balls: List[DetectedBall], state: str
    ) -> np.ndarray:
        state_map = {
            "IDLE": ("BEREIT", (105, 228, 152)),
            "SHOT_IN_PROGRESS": ("STOSS LAEUFT", (78, 206, 255)),
            "SETTLING": ("AUSROLLEN", (108, 190, 255)),
            "PAUSIERT (HAND)": ("PAUSIERT", (95, 178, 250)),
        }
        st_lbl, sc = state_map.get(state, (state, (205, 220, 212)))
        gm_lbl = GAME_MODE_LABELS_DE.get(self.tracker.game_mode, self.tracker.game_mode).upper()
        fps_txt = f"{self.fps_measured:.0f} FPS" if self.fps_measured > 0 else "LIVE"
        hud_txt = f"{gm_lbl}  |  {len(balls)} KUGELN  |  {st_lbl}  |  {fps_txt}"
        h, w = canvas.shape[:2]
        if w > 180 and h > 44:
            font_scale = 0.45 if w >= 850 else 0.37
            (tw, th), _ = cv2.getTextSize(hud_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            box_w = min(w - 20, tw + 34)
            box_h = 30 if w >= 850 else 25
            x1, y1 = 10, 8
            x2, y2 = x1 + box_w, y1 + box_h
            self._blend_rect(canvas, x1, y1, x2, y2, (8, 18, 14), alpha=0.78)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (52, 86, 70), 1, cv2.LINE_AA)
            cv2.circle(canvas, (x1 + 12, y1 + box_h // 2), 4, sc, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                hud_txt,
                (x1 + 24, y1 + (box_h + th) // 2 - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (236, 248, 242),
                1,
                cv2.LINE_AA,
            )
        return canvas

    def _draw_warped_debug(
        self,
        warped: np.ndarray,
        balls: List[DetectedBall],
        health: TableHealth,
        state: str,
    ) -> np.ndarray:
        canvas = warped.copy()
        cfg = self.calibrator.config
        missing_set = set(health.missing_pockets)

        # Subtle translucent pocket guides (never visually cover lip-hanging balls!)
        guide = canvas.copy()
        for p in cfg.pockets:
            px, py = int(round(p.x)), int(round(p.y))
            is_missing = p.label in missing_set
            color = (75, 85, 250) if is_missing else (115, 232, 158)
            cv2.circle(guide, (px, py), int(round(p.radius)), color, 1 if not is_missing else 2, cv2.LINE_AA)
            cv2.drawMarker(guide, (px, py), color, cv2.MARKER_CROSS, 6, 1, cv2.LINE_AA)
        cv2.addWeighted(guide, 0.52, canvas, 0.48, 0.0, canvas)

        ball_items = [
            (int(round(b.x)), int(round(b.y)), max(10, int(round(b.radius))), b)
            for b in balls
        ]
        self._draw_broadcast_balls(canvas, ball_items, show_velocity=True, font_scale=0.38)
        return self._draw_broadcast_hud(canvas, balls, state)

    def _draw_raw_hud(
        self, canvas: np.ndarray, balls: List[DetectedBall], state: str
    ) -> np.ndarray:
        return self._draw_broadcast_hud(canvas, balls, state)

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
        Renders the cleanly cropped TV-Broadcast table view, rotating portrait phone
        captures 90° CCW into horizontal landscape BEFORE drawing upright pills & HUD
        so the ENTIRE billiard table + all 6 pockets fill 16:9 TV & scoreboard boxes!
        """
        x1, y1, x2, y2 = crop_box
        cropped = raw[y1:y2, x1:x2].copy()
        cfg = self.calibrator.config
        rot = bool(cfg.rotate_portrait)
        ch, cw = cropped.shape[:2]

        canvas = cv2.rotate(cropped, cv2.ROTATE_90_COUNTERCLOCKWISE) if rot else cropped

        def map_pt(rx: float, ry: float) -> Tuple[int, int]:
            lx = rx - x1
            ly = ry - y1
            if rot:
                return int(round(ly)), int(round(cw - 1 - lx))
            return int(round(lx)), int(round(ly))

        if not self.show_overlay:
            return canvas

        guide = canvas.copy()
        missing_set = set(health.missing_pockets)
        for p in cfg.pockets:
            rx, ry = self.calibrator.warped_to_raw(p.x, p.y)
            ix, iy = map_pt(rx, ry)
            is_missing = p.label in missing_set
            pcolor = (75, 85, 250) if is_missing else (115, 232, 158)
            pr = max(11, int(round(self.calibrator.expected_raw_ball_radius(rx, ry) * (p.radius / 14.5))))
            cv2.circle(guide, (ix, iy), pr, pcolor, 1 if not is_missing else 2, cv2.LINE_AA)
        cv2.addWeighted(guide, 0.46, canvas, 0.54, 0.0, canvas)

        ball_items = [
            (*map_pt(b.raw_x, b.raw_y), max(7, int(round(b.raw_radius))), b)
            for b in balls
        ]
        self._draw_broadcast_balls(canvas, ball_items, show_velocity=False, font_scale=0.38)
        return self._draw_broadcast_hud(canvas, balls, state)

    def _draw_raw_debug(
        self,
        raw: np.ndarray,
        balls: List[DetectedBall],
        health: TableHealth,
        state: str,
        include_hud: bool = True,
        show_corners: bool = False,
    ) -> np.ndarray:
        canvas = raw.copy()
        cfg = self.calibrator.config
        guide = canvas.copy()
        pts = np.array(
            [[int(round(c.x)), int(round(c.y))] for c in cfg.corners],
            dtype=np.int32,
        )
        if show_corners and len(pts) == 4:
            cv2.polylines(guide, [pts], True, (110, 225, 155), 1, cv2.LINE_AA)
            for pt in pts:
                cv2.circle(guide, tuple(pt), 5, (110, 235, 160), -1, cv2.LINE_AA)

        missing_set = set(health.missing_pockets)
        for p in cfg.pockets:
            rx, ry = self.calibrator.warped_to_raw(p.x, p.y)
            ix, iy = int(round(rx)), int(round(ry))
            is_missing = p.label in missing_set
            pcolor = (75, 85, 250) if is_missing else (115, 232, 158)
            pr = max(12, int(round(self.calibrator.expected_raw_ball_radius(rx, ry) * (p.radius / 14.5))))
            cv2.circle(guide, (ix, iy), pr, pcolor, 1 if not is_missing else 2, cv2.LINE_AA)
        cv2.addWeighted(guide, 0.46, canvas, 0.54, 0.0, canvas)

        ball_items = [
            (int(round(b.raw_x)), int(round(b.raw_y)), max(7, int(round(b.raw_radius))), b)
            for b in balls
        ]
        self._draw_broadcast_balls(canvas, ball_items, show_velocity=False, font_scale=0.40)

        if include_hud:
            self._draw_broadcast_hud(canvas, balls, state)
        return canvas

    @property
    def locked_mode(self) -> Optional[GameMode]:
        # A camera reconnect or a file loop may reset the temporary tracker.
        # The saved rack outlives that tracker and owns the mode until New Game.
        rack = self.session.rack if self.session else None
        if rack:
            return rack["mode"]
        return self.tracker.game_mode if self.tracker.assigner.locked else None

    @property
    def can_detect_mode(self) -> bool:
        return self.game_mode_selection == "auto" and self.locked_mode is None

    def set_game_mode(self, selection: GameModeSelection) -> GameModeReport:
        with self.frame_lock, self._lock:
            locked = self.locked_mode
            if locked is not None and selection != locked:
                return self.game_mode_report
            if selection == self.game_mode_selection == self.tracker.game_mode:
                return self.game_mode_report
            self.game_mode_selection = selection
            if selection == "auto":
                self._needs_game_mode_detect = True
                self._stable_rack = 0
                frame = self.source.read_frame()
                warped = self.calibrator.warp(frame)
                _, apps = self.detector.detect_raw_with_appearances(
                    frame, self.calibrator, game_mode=self.tracker.game_mode,
                    source_mode=self.source.mode, warped_frame=warped,
                )
                rep = auto_detect_game_mode(apps, self.calibrator.config)
                self.game_mode_report = rep
                if rep.auto_detected and self.tracker.game_mode != rep.active:
                    self.tracker.set_game_mode(rep.active)
                self._needs_game_mode_detect = not rep.auto_detected
            else:
                self._needs_game_mode_detect = False
                if self.tracker.game_mode != selection:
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
        previous = self.calibrator.config.model_copy(deep=True)
        report = self.calibrator.auto_detect_table(frame, persist=False)
        if not report.success or (self.source.mode == "stream" and report.status != "ok"):
            self.calibrator.config = previous
            self.calibrator._rebuild_homography()
            return report
        if self.source.mode == "stream":
            self.calibrator.config.source_shape = list(frame.shape[:2])
            self.calibrator.save()
        self.reset_yolo_pocket_calibration()
        with self._lock:
            self.latest_raw = frame
            self._last_frame_shape = frame.shape[:2]
            self.latest_auto_report = report
            self._table_calibrated = bool(report.success)
            if self.can_detect_mode:
                warped = self.calibrator.warp(frame)
                _, apps = self.detector.detect_raw_with_appearances(
                    frame, self.calibrator, game_mode=self.tracker.game_mode,
                    source_mode=self.source.mode, warped_frame=warped,
                )
                gm_rep = auto_detect_game_mode(apps, self.calibrator.config)
                self.game_mode_report = gm_rep
                self.tracker.set_game_mode(gm_rep.active)
                # Keep watching for auto-mode if the table was currently empty (e.g. calibrated before racking balls!)
                self._needs_game_mode_detect = not gm_rep.auto_detected
            else:
                self.tracker.reset_baseline()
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
                self.calibrator.refine_pockets_from_warped(warped)
                self._last_frame_shape = self.latest_raw.shape[:2]
            if self.source.mode == "stream":
                self.calibrator.config.source_shape = list(self._last_frame_shape or [])
                self.calibrator.save()
            self.reset_yolo_pocket_calibration()
            self._table_calibrated = True
            if self.can_detect_mode:
                self._needs_game_mode_detect = True
            self.tracker.reset_baseline()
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

    def start_auto_game_detection(self, reason: str = "Neues Spiel – erkenne Spielmodus …") -> None:
        """Unlocks mode selection back to Auto-Detect and immediately classifies the current frame if visible."""
        with self.frame_lock, self._lock:
            self.game_mode_selection = "auto"
            self._needs_game_mode_detect = True
            self._stable_rack = 0
            self._previous_counts = None
            self.tracker.reset_baseline(reset_inventory=True)
            rep = GameModeReport(
                selected="auto",
                active=self.tracker.game_mode,
                auto_detected=False,
                confidence=0.0,
                reason="Kein Spiel erkannt – Kugeln aufbauen oder Modus wählen",
            )
            if (
                self.latest_raw is not None
                and self.latest_warped is not None
                and not self.latest_health.obstructed
                and not self.latest_health.hand_detected
            ):
                _, apps = self.detector.detect_raw_with_appearances(
                    self.latest_raw,
                    self.calibrator,
                    game_mode=self.tracker.game_mode,
                    source_mode="replay" if self.live_replay else self.source.mode,
                    warped_frame=self.latest_warped,
                    obstructed=False,
                )
                rep = auto_detect_game_mode(apps, self.calibrator.config)
                if rep.auto_detected:
                    if rep.active != self.tracker.game_mode:
                        self.tracker.set_game_mode(rep.active)
                    self._needs_game_mode_detect = False
            self.game_mode_report = rep
        self._emit_event(
            VisionEvent(
                type="game_mode" if rep.auto_detected else "baseline_reset",
                game_mode=rep.active,
                message=rep.reason if rep.auto_detected else reason,
            )
        )

    def reset_baseline(
        self, reason: str = "Tisch-Zustand neu eingelesen", reset_inventory: bool = False
    ) -> None:
        with self.frame_lock, self._lock:
            self._stable_rack = 0
            self.tracker.reset_baseline(reset_inventory=reset_inventory)
        self._emit_event(
            VisionEvent(
                type="baseline_reset",
                game_mode=self.tracker.game_mode,
                message=reason,
            )
        )

    def reset_yolo_pocket_calibration(self) -> None:
        with self._lock:
            self._yolo_pocket_samples = {}
            self._yolo_pockets_locked = False

    def _maybe_calibrate_pockets_from_yolo(self) -> None:
        """
        Accumulates calm 6/6 pocket predictions from Maxim's 2-class Custom YOLO over ~10 frames,
        computes the rock-steady median (x, y, radius) per pocket, locks them (0px jitter during play),
        and persists them to calibration.json!
        """
        custom_det = self.detector.table_detector(self.tracker.game_mode)
        if self._yolo_pockets_locked or not custom_det.has_pocket_class:
            return
        raw_pockets = list(custom_det.latest_yolo_pockets)
        if len(raw_pockets) < 6:
            return
        cfg = self.calibrator.config
        w, h, m = float(cfg.warped_width), float(cfg.warped_height), float(cfg.margin)
        anchors = {
            "top_left": (m, m),
            "top_middle": (w / 2.0, m - 4.0),
            "top_right": (w - m, m),
            "bottom_left": (m, h - m),
            "bottom_middle": (w / 2.0, h - m + 4.0),
            "bottom_right": (w - m, h - m),
        }
        matched: Dict[str, Tuple[float, float, float]] = {}
        used: set[int] = set()
        for pid, (ax, ay) in anchors.items():
            cands = [
                (i, p)
                for i, p in enumerate(raw_pockets)
                if i not in used and float(np.hypot(p[0] - ax, p[1] - ay)) <= 95.0
            ]
            if not cands:
                return
            best_i, (wx, wy, pr, _) = max(cands, key=lambda pair: pair[1][3])
            used.add(best_i)
            matched[pid] = (wx, wy, pr)

        for pid, val in matched.items():
            self._yolo_pocket_samples.setdefault(pid, []).append(val)

        if all(len(self._yolo_pocket_samples.get(pid, [])) >= 10 for pid in anchors):
            for p in cfg.pockets:
                pts = self._yolo_pocket_samples.get(p.id)
                if not pts:
                    continue
                arr = np.array(pts, dtype=np.float32)
                p.x = round(float(np.median(arr[:, 0])), 1)
                p.y = round(float(np.median(arr[:, 1])), 1)
                p.radius = round(float(np.clip(np.median(arr[:, 2]), 16.0, 28.0)), 1)
            self._yolo_pockets_locked = True
            self._yolo_pocket_samples.clear()
            if self.source.mode == "stream":
                self.calibrator.save()
            self._emit_event(
                VisionEvent(
                    type="status",
                    game_mode=self.tracker.game_mode,
                    message="✓ Alle 6 Löcher automatisch per Custom-YOLO kalibriert",
                )
            )

    def set_camera_enabled(self, enabled: bool) -> bool:
        with self.frame_lock, self._lock:
            was_enabled = self.camera_enabled
            self.camera_enabled = bool(enabled)
            if not self.camera_enabled:
                if self.tracker.state != "IDLE":
                    self._emit_event(VisionEvent(type="shot_cancelled", message="Manueller Modus aktiviert"))
                self.tracker.reset_baseline()
                self._stable_rack = 0
                self._previous_counts = None
                self._invalid_view = False
                self._stale = False
                self.paused = False
                self.latest_health = TableHealth(
                    level="ok",
                    obstructed=False,
                    message="Manueller Modus (ohne Kamera)",
                )
            elif not was_enabled:
                self.tracker.reset_baseline()
                self._stable_rack = 0
                self._previous_counts = None
                self._stale = False
                self.latest_health = TableHealth(
                    level="ok",
                    obstructed=False,
                    message="Kamera aktiviert – pruefe Tisch …",
                )
        self._publish_health(self.latest_health)
        return self.camera_enabled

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
        with self.frame_lock:
            return self._step()

    def _step(self) -> List[VisionEvent]:
        raw = self.source.read_frame()
        self._stale = False
        if self.source.just_looped:
            self.tracker.reset_baseline(reset_inventory=True)

        live = self.source.mode == "stream" or self.live_replay
        cur_shape = raw.shape[:2]
        if self._last_source != self.source.mode:
            self._last_source = self.source.mode
            self._stable_rack = 0
        if self._last_frame_shape is None and (not live or cur_shape != (512, 512)):
            self._last_frame_shape = cur_shape
        changed = self._last_frame_shape != cur_shape
        if changed and not live:
            self._last_frame_shape = cur_shape
            self.latest_auto_report = self.calibrator.auto_detect_table(raw, persist=False)
            self._table_calibrated = self.latest_auto_report.success
            self.tracker.reset_baseline()

        warped = self.calibrator.warp(raw)
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        hand_mask, hand_detected = self.calibrator.detect_hand_mask(raw.shape, warped, lab)
        if hand_detected and self.tracker.game_mode == "8ball":
            hand_mask = self.calibrator.filter_pool_rails(hand_mask)
            hand_detected = bool(cv2.countNonZero(hand_mask))
        health = self.calibrator.check_live_health(raw.shape, warped, hand_detected, lab)
        # Android settings and standby can have the same luminance as dark cloth.
        # Verify green chroma in the playing area, independent of ball detections.
        sample = warped[70:-70:8, 70:-70:8]
        blue, green, red = cv2.split(sample)
        cloth_visible = np.mean((green > red) & (green >= blue) & (green > 18)) > 0.48
        if live and (changed or not self._table_calibrated or not cloth_visible
                     or health.baize_coverage < 0.45 or cur_shape == (512, 512)):
            if not self._invalid_view:
                if self.tracker.state != "IDLE":
                    self._emit_event(VisionEvent(type="shot_cancelled", message="Bild unterbrochen"))
                self.tracker.reset_baseline()
            self._invalid_view = True
            health = health.model_copy(update=dict(
                obstructed=True, level="error",
                message="Kamerabild prüfen – Wertung gesperrt, Kalibrierung bleibt erhalten"))
        else:
            self._invalid_view = False
        mode = self.tracker.game_mode
        self.tracker.require_cue = live
        if self.live_replay and self.tracker._baseline_ready and self._stable_rack >= 8 and not self.tracker.assigner.locked:
            self.tracker.assigner.lock(self.tracker._current_stable_counts())
        detections, apps = [], []
        if not health.obstructed:
            detections, apps = self.detector.detect_raw_with_appearances(
                raw, self.calibrator, game_mode=mode,
                source_mode="replay" if self.live_replay else self.source.mode,
                warped_frame=warped, hand_mask=hand_mask, obstructed=False, lab_frame=lab)
            if live and not hand_detected and not self._yolo_pockets_locked:
                self._maybe_calibrate_pockets_from_yolo()
        if (
            self.can_detect_mode
            and not health.obstructed
            and not health.hand_detected
            and self._needs_game_mode_detect
        ):
            prev_detected = bool(self.game_mode_report.auto_detected)
            prev_reason = self.game_mode_report.reason
            rep = auto_detect_game_mode(apps, self.calibrator.config)
            self.game_mode_report = rep
            if rep.auto_detected:
                self._needs_game_mode_detect = False
                mode_changed = rep.active != mode
                if mode_changed:
                    self.tracker.set_game_mode(rep.active)
                    self._stable_rack = 0
                    self._previous_counts = None
                    detections = []
                if mode_changed or not prev_detected:
                    self._emit_event(VisionEvent(type="game_mode", game_mode=rep.active, message=rep.reason))
            else:
                self._needs_game_mode_detect = True
                if prev_detected or prev_reason != rep.reason:
                    self._emit_event(VisionEvent(type="status", game_mode=mode, message=rep.reason))

        if self.paused:
            tracked = detections
            events: List[VisionEvent] = []
            hud_state = "PAUSIERT (HAND)"
        else:
            tracked, events = self.tracker.update(
                warped, detections, self.calibrator.config, health, hand_mask=hand_mask,
                frame_time=self.source.frame_time if self.source.mode != "simulator" else None,
            )
            hud_state = self.tracker.state

        counts = self.tracker._current_stable_counts()
        clean = (counts and not self.paused and not health.obstructed and not health.hand_detected
                 and self.tracker.state == "IDLE" and all(t.speed < 2 for t in self.tracker.tracks.values()
                                                         if not t.missed_frames))
        # Briefly held tracks preserve readiness, but cannot confirm the rack.
        setup = counts
        if live and self.locked_mode is None and self.tracker.game_mode == "snooker":
            setup = dict(Counter(b.color for b in tracked))
        self._stable_rack = self._stable_rack + 1 if clean and setup == self._previous_counts else 0
        self._previous_counts = setup
        if self.session:
            if self._stable_rack >= 8 and self.locked_mode is None and setup == counts:
                self.session.auto_lock(counts)
            if events:
                events = self.session.observe(events)
            self.session.check_visibility(counts, bool(clean), time.monotonic())
        with self._lock:
            self._frame_id += 1
            self.latest_raw, self.latest_warped = raw, warped
            self.latest_raw_crop_box = self._compute_table_crop_box(cur_shape) if self._table_calibrated else None
            self.latest_balls, self.latest_health = tracked, health
            self._hud = hud_state

        self._publish_health(health)
        for evt in events:
            self._emit_event(evt)
        if self.session and self.source.mode == "stream" and self.camera_enabled:
            signal = self.session.play_signal(health, counts)
            now = time.monotonic()
            # Heartbeats come only from fresh frames. No stale green light on a frozen stream.
            if signal != self._last_signal or now - self._signal_sent_at >= .75:
                self._last_signal, self._signal_sent_at = signal, now
                self._emit_event(VisionEvent(type="play_signal", signal=signal[0], message=signal[1]))
        return events

    def _publish_health(self, health: TableHealth) -> None:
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

    def _mark_stale(self) -> None:
        with self.frame_lock:
            if self.source.mode != "stream" or self._stale or not self.source.last_error:
                return
            self._stale = True
            self._stable_rack = 0
            if self.tracker.state != "IDLE":
                self._emit_event(VisionEvent(type="shot_cancelled", message="Kamerabild unterbrochen"))
            self.tracker.reset_baseline()
            self.latest_health = TableHealth(level="error", obstructed=True, message=self.source.last_error)
            self._publish_health(self.latest_health)

    def _loop(self) -> None:
        frame_interval = 1.0 / max(self.target_fps, 1.0)
        tick_count = 0
        fps_start = time.perf_counter()

        while not self._stop_event.is_set():
            if not self.camera_enabled:
                self.fps_measured = 0.0
                self._stop_event.wait(0.20)
                continue
            t0 = time.perf_counter()
            try:
                if self.source.fresh_frame():
                    self.step_once()
                    tick_count += 1
                elif self.source.last_error and not self._stale:
                    self._mark_stale()
            except Exception as exc:
                import logging
                logging.exception("Vision frame failed")
                self.source.last_error = str(exc)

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
        # Initialize before exposing the API; no late simulator calibration may
        # overwrite the phone geometry or interleave with a WebSocket handshake.
        if self.source.mode == "simulator":
            frame = self.source.read_frame()
            self.latest_auto_report = self.calibrator.auto_detect_table(frame, persist=False)
            self._table_calibrated = self.latest_auto_report.success
            self.step_once()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vision-loop")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.source.close()

    def get_jpeg(self, view: str = "warped") -> Optional[bytes]:
        # Grab references atomically. Drawing and JPEG compression do not block tracking.
        with self._lock:
            if self.latest_raw is None or self.latest_warped is None:
                return None
            key = (self._frame_id, self.show_overlay, self.crop_to_table)
            cached = self._jpeg_cache.get(view)
            if cached and cached[0] == key:
                return cached[1]
            raw, warped = self.latest_raw, self.latest_warped
            args = (self.latest_balls, self.latest_health, self._hud)
            crop = self.latest_raw_crop_box
        if view == "raw_clean":
            frame = raw
        elif view == "warped_clean":
            frame = warped
        elif view == "raw" and crop and self.crop_to_table:
            frame = self._draw_cropped_raw_debug(raw, crop, *args)
        elif view in ("raw", "raw_full"):
            frame = self._draw_raw_debug(raw, *args, show_corners=view == "raw_full") if self.show_overlay else raw
        else:
            frame = self._draw_warped_debug(warped, *args) if self.show_overlay else warped
        quality = 95 if view.endswith("_clean") else 82
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        data = buf.tobytes()
        self._jpeg_cache[view] = (key, data)
        return data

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
                "rack_locked": self.locked_mode is not None,
                "remaining": self.tracker.assigner.remaining.copy(),
                "ready_frames": self._stable_rack,
                "pending": sorted(self.tracker._pending_respots | (self.session.missing if self.session else set())),
                "inventory_potted": list(self.tracker.assigner.potted),
                "show_overlay": self.show_overlay,
                "crop_to_table": self.crop_to_table,
                "paused": self.paused,
                "camera_enabled": self.camera_enabled,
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
