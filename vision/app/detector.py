from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.calibration import TableCalibrator
from app.snooker_colors import COLORS, SnookerColors, crop
from app import pool_colors
from app.classifier import (
    BallAppearance,
    extract_ball_appearance,
    label_and_category,
    score_ball_probs,
)
from app.models import (
    CalibrationConfig,
    DetectedBall,
    DetectorBackend,
    GameMode,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _top_class(probs: Dict[str, float]) -> Tuple[str, float]:
    if not probs:
        return "red", 0.0
    best = max(probs, key=probs.get)  # type: ignore[arg-type]
    return best, round(float(probs[best]), 3)


def _is_middle_pocket_liner_clip(
    wx: float,
    wy: float,
    config: CalibrationConfig,
    app: BallAppearance,
    det_conf: float,
    max_r: float = 0.0,
    exp_r: float = 0.0,
) -> bool:
    """
    Filters static white triangular middle-pocket jaw clips along the side rails.
    - Matches either medium-conf clips near the middle pocket center OR any tiny
      white-and-green-bounce clip (< 68% of expected local ball radius) right on the side rails.
    """
    mid_x = config.warped_width * 0.5
    m = config.margin
    on_side_rail = wy <= m + 50.0 or wy >= config.warped_height - m - 50.0
    if not on_side_rail:
        return False
    greenish_half = (46.0 <= app.color_h <= 90.0) and (app.color_a < 110.0)
    if not (app.white_ratio >= 0.50 and greenish_half):
        return False
    near_mid = abs(wx - mid_x) <= 95.0
    is_tiny_vs_balls = exp_r > 0.0 and max_r > 0.0 and max_r < exp_r * 0.68
    return is_tiny_vs_balls or (near_mid and det_conf < 0.78)


def _expected_raw_radius_fn(
    cands: List[Tuple[float, float, float, float, float, bool]]
):
    """
    Builds a camera-independent expected ball-radius estimator `expected_r(raw_y)` directly
    from high-confidence balls in the current frame using `max_r = 0.5 * max(bw, bh)` so
    cushion-tucked balls aren't underestimated:
    - On top-down ceiling cameras, slope ~ 0 so it collapses cleanly to the frame median radius.
    - On angled cameras, a robust linear trend handles perspective foreshortening automatically.
    Works at ANY camera height or resolution (480p tablet to 4K phone).
    """
    refs = [(c[1], c[3]) for c in cands if c[4] >= 0.48]
    if len(refs) < 4:
        refs = [(c[1], c[3]) for c in cands]
    if len(refs) < 3:
        return lambda _y: 0.0

    ys = np.array([r[0] for r in refs], dtype=np.float64)
    rs = np.array([r[1] for r in refs], dtype=np.float64)
    med_r = float(np.median(rs))
    # Reject extreme tiny outliers before estimating perspective scale
    inliers = rs >= med_r * 0.65
    if int(np.sum(inliers)) >= 3:
        ys = ys[inliers]
        rs = rs[inliers]
        med_r = float(np.median(rs))

    y_span = float(np.max(ys) - np.min(ys))
    if len(ys) >= 4 and y_span >= 45.0:
        slope, intercept = np.polyfit(ys, rs, 1)
        if -0.005 <= slope <= 0.06:
            lo_r = float(np.percentile(rs, 10)) * 0.85
            hi_r = float(np.percentile(rs, 90)) * 1.15
            return lambda y: float(np.clip(slope * y + intercept, lo_r, hi_r))

    return lambda _y: med_r


class SnookerBallDetector:
    """
    Lightweight, CPU-friendly Raw-Frame OpenCV Ball Detector (works on any laptop!).
    Detects balls directly on the UNWARPED raw camera frame with felt-shadow suppression
    and Jacobian perspective size scaling, then projects (raw_x, raw_y) -> (x, y).
    """

    def __init__(self) -> None:
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _build_warped_playfield_mask(
        self, shape: Tuple[int, int], config: CalibrationConfig
    ) -> np.ndarray:
        h, w = shape
        m = config.margin
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(mask, (m + 6, m + 6), (w - m - 7, h - m - 7), 255, -1)
        for pocket in config.pockets:
            cv2.circle(mask, (int(round(pocket.x)), int(round(pocket.y))), 30, 0, -1)
        return mask

    def _extract_centers_from_blob(
        self,
        gray_img: np.ndarray,
        fg_mask: np.ndarray,
        contour: np.ndarray,
        x: int,
        y: int,
        bw: int,
        bh: int,
        area: float,
        ball_r: float,
    ) -> List[Tuple[float, float, float]]:
        single_area = math.pi * ball_r * ball_r
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        peri = cv2.arcLength(contour, True)
        circularity = (4.0 * math.pi * area) / max(peri * peri, 1.0)

        if area > single_area * 38.0:
            return []
        if aspect > 4.2 or (area > single_area * 1.75 and circularity < 0.19 and min(bw, bh) < 46):
            return []

        if area <= single_area * 1.75:
            if aspect > 3.8 or circularity < 0.35:
                return []
            roi = fg_mask[y : y + bh, x : x + bw]
            moments = cv2.moments(roi)
            if moments["m00"] <= 0:
                return []
            cx = x + moments["m10"] / moments["m00"]
            cy = y + moments["m01"] / moments["m00"]
            minor_r = min(bw, bh) * 0.5
            eq_r = math.sqrt(area / math.pi)
            est_r = max(5.0, min(ball_r * 1.35, min(eq_r, minor_r * 1.15)))
            return [(float(cx), float(cy), float(est_r))]

        pad = 6
        h, w = fg_mask.shape
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)

        cluster_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        shifted = contour - np.array([[[x1, y1]]], dtype=contour.dtype)
        cv2.drawContours(cluster_mask, [shifted], -1, 255, -1)

        gray_roi = cv2.GaussianBlur(gray_img[y1:y2, x1:x2], (5, 5), 0)
        candidates: List[Tuple[float, float, float, float]] = []

        circles = cv2.HoughCircles(
            gray_roi,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(8.0, ball_r * 1.58),
            param1=65,
            param2=13,
            minRadius=max(5, int(round(ball_r * 0.65))),
            maxRadius=max(10, int(round(ball_r * 1.32))),
        )
        if circles is not None:
            for cx_l, cy_l, cr in np.round(circles[0, :]).astype(int):
                if 0 <= cy_l < cluster_mask.shape[0] and 0 <= cx_l < cluster_mask.shape[1]:
                    if cluster_mask[cy_l, cx_l] > 0:
                        candidates.append((float(x1 + cx_l), float(y1 + cy_l), float(cr), 2.0))

        dist = cv2.distanceTransform(cluster_mask, cv2.DIST_L2, 5)
        dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
        peak_window = max(7, int(round(ball_r * 1.32)) | 1)
        dilated = cv2.dilate(
            dist_smooth,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_window, peak_window)),
        )
        local_max = (dist_smooth >= dilated - 1e-4) & (dist_smooth >= ball_r * 0.46)
        num_labels, _, _, centroids = cv2.connectedComponentsWithStats(
            local_max.astype(np.uint8)
        )
        for idx in range(1, num_labels):
            px, py = centroids[idx]
            peak_val = float(dist[int(round(py)), int(round(px))])
            candidates.append(
                (
                    float(x1 + px),
                    float(y1 + py),
                    max(ball_r * 0.72, min(ball_r * 1.2, peak_val)),
                    1.0,
                )
            )

        candidates.sort(key=lambda c: (c[3], c[2]), reverse=True)
        filtered: List[Tuple[float, float, float]] = []
        for cx, cy, cr, _ in candidates:
            if all(
                math.hypot(cx - k[0], cy - k[1]) >= ball_r * 1.38 for k in filtered
            ):
                filtered.append((cx, cy, cr))
        return filtered

    def _is_felt_shadow_ghost(
        self,
        lab_img: np.ndarray,
        hsv_img: np.ndarray,
        baize_hsv_h: float,
        cx: float,
        cy: float,
        radius: float,
        config: CalibrationConfig,
    ) -> bool:
        h, w = lab_img.shape[:2]
        ix, iy = int(round(cx)), int(round(cy))
        r = max(4, int(round(radius * 0.9)))
        x1, x2 = max(0, ix - r), min(w, ix + r + 1)
        y1, y2 = max(0, iy - r), min(h, iy + r + 1)
        if x2 <= x1 or y2 <= y1:
            return True
        roi_lab = lab_img[y1:y2, x1:x2].astype(np.float32)
        roi_hsv = hsv_img[y1:y2, x1:x2].astype(np.float32)

        med_l = float(np.median(roi_lab[:, :, 0]))
        med_a = float(np.median(roi_lab[:, :, 1]))
        med_b = float(np.median(roi_lab[:, :, 2]))
        max_l = float(np.percentile(roi_lab[:, :, 0], 96))
        med_h = float(np.median(roi_hsv[:, :, 0]))

        chroma_diff = math.hypot(med_a - config.baize_lab.a, med_b - config.baize_lab.b)
        hue_diff = min(abs(med_h - baize_hsv_h), 180.0 - abs(med_h - baize_hsv_h))
        has_specular = (max_l - med_l) >= 34.0
        if chroma_diff < 22.0 and hue_diff < 7.5 and med_l > 44.0 and not has_specular:
            return True
        return False

    def _compute_baize_hue(
        self, hsv_img: np.ndarray, playfield_mask: np.ndarray
    ) -> float:
        sample = hsv_img[::4, ::4]
        smask = playfield_mask[::4, ::4]
        vals = sample[smask > 0]
        if len(vals) < 50:
            return 62.0
        return float(np.median(vals[:, 0]))

    def detect_raw_with_appearances(
        self,
        raw_frame: np.ndarray,
        calibrator: TableCalibrator,
        game_mode: GameMode = "snooker",
    ) -> Tuple[List[DetectedBall], List[BallAppearance]]:
        config = calibrator.config
        h, w = raw_frame.shape[:2]
        playfield_mask = calibrator.raw_playfield_mask((h, w), inset_px=6, pocket_hole_r=30)

        lab = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
        lab_f = lab.astype(np.float32)

        small_l = cv2.resize(lab_f[:, :, 0], (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_AREA)
        small_blur = cv2.GaussianBlur(small_l, (39, 39), 0)
        local_l = cv2.resize(small_blur, (w, h), interpolation=cv2.INTER_LINEAR)

        b = config.baize_lab
        dl = lab_f[:, :, 0] - local_l
        da = lab_f[:, :, 1] - b.a
        db = lab_f[:, :, 2] - b.b
        chroma_diff = np.hypot(da, db)
        delta_e = np.sqrt(0.95 * dl * dl + 1.25 * da * da + 1.25 * db * db)

        baize_h = self._compute_baize_hue(hsv, playfield_mask)
        hue_diff = np.minimum(
            np.abs(hsv[:, :, 0].astype(np.float32) - baize_h),
            180.0 - np.abs(hsv[:, :, 0].astype(np.float32) - baize_h),
        )

        is_shadow_px = (
            (chroma_diff < 19.0)
            & (hue_diff < 7.0)
            & (lab_f[:, :, 0] > 48.0)
            & (dl < 20.0)
        )
        fg = np.where((delta_e > 25.0) & (~is_shadow_px) & (playfield_mask > 0), 255, 0).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kernel_close)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        paired: List[Tuple[DetectedBall, BallAppearance]] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 55.0:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx_est, cy_est = x + bw * 0.5, y + bh * 0.5
            expected_r = calibrator.expected_raw_ball_radius(cx_est, cy_est)
            min_area = max(55.0, math.pi * (expected_r * 0.42) ** 2)
            if area < min_area:
                continue

            centers = self._extract_centers_from_blob(
                gray, fg, cnt, x, y, bw, bh, area, expected_r
            )
            for rcx, rcy, est_r in centers:
                app = extract_ball_appearance(lab, hsv, rcx, rcy, est_r, config)
                probs = score_ball_probs(app, game_mode, config)
                color, conf = _top_class(probs)
                if color in ("green", "solid_6", "stripe_14") and self._is_felt_shadow_ghost(
                    lab, hsv, baize_h, rcx, rcy, est_r, config
                ):
                    continue
                wx, wy = calibrator.raw_to_warped(rcx, rcy)
                m = config.margin
                if not (m <= wx <= config.warped_width - m and m <= wy <= config.warped_height - m):
                    continue
                lbl, cat = label_and_category(color)
                paired.append(
                    (
                        DetectedBall(
                            color=color,
                            label=lbl,
                            category=cat,
                            confidence=conf,
                            x=round(wx, 1),
                            y=round(wy, 1),
                            radius=round(config.ball_radius_px, 1),
                            raw_x=round(rcx, 1),
                            raw_y=round(rcy, 1),
                            raw_radius=round(est_r, 1),
                            white_ratio=app.white_ratio,
                            class_probs=probs,
                        ),
                        app,
                    )
                )

        paired.sort(key=lambda item: item[0].confidence, reverse=True)
        unique_balls: List[DetectedBall] = []
        unique_apps: List[BallAppearance] = []
        for det, app in paired:
            if all(
                math.hypot(det.x - u.x, det.y - u.y) >= config.ball_radius_px * 1.12
                for u in unique_balls
            ):
                unique_balls.append(det)
                unique_apps.append(app)
        return unique_balls, unique_apps

    def detect_raw(
        self,
        raw_frame: np.ndarray,
        calibrator: TableCalibrator,
        game_mode: GameMode = "snooker",
    ) -> List[DetectedBall]:
        balls, _ = self.detect_raw_with_appearances(raw_frame, calibrator, game_mode)
        return balls

    def detect(
        self,
        warped_frame: np.ndarray,
        config: CalibrationConfig,
        game_mode: GameMode = "snooker",
    ) -> List[DetectedBall]:
        """Direct warped-frame detection (kept for backward compatibility with unit tests)."""
        h, w = warped_frame.shape[:2]
        playfield_mask = self._build_warped_playfield_mask((h, w), config)

        lab = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2HSV)
        warped_gray = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2GRAY)
        lab_f = lab.astype(np.float32)

        small_l = cv2.resize(lab_f[:, :, 0], (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        small_blur = cv2.GaussianBlur(small_l, (39, 39), 0)
        local_baize_l = cv2.resize(small_blur, (w, h), interpolation=cv2.INTER_LINEAR)
        b = config.baize_lab

        dl = lab_f[:, :, 0] - local_baize_l
        da = lab_f[:, :, 1] - b.a
        db = lab_f[:, :, 2] - b.b
        delta_e = np.sqrt(0.95 * dl * dl + 1.25 * da * da + 1.25 * db * db)

        fg = np.where((delta_e > 25.5) & (playfield_mask > 0), 255, 0).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kernel_close)

        ball_r = config.ball_radius_px
        min_area = max(145.0, math.pi * (ball_r * 0.46) ** 2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[DetectedBall] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            centers = self._extract_centers_from_blob(
                warped_gray, fg, cnt, x, y, bw, bh, area, ball_r
            )
            for cx, cy, est_r in centers:
                app = extract_ball_appearance(lab, hsv, cx, cy, est_r, config)
                probs = score_ball_probs(app, game_mode, config)
                color, conf = _top_class(probs)
                m = config.margin
                near_rail = (
                    cx < m + 20 or cx > w - m - 20 or cy < m + 20 or cy > h - m - 20
                )
                if color == "green" and near_rail and est_r < 9.0:
                    continue
                lbl, cat = label_and_category(color)
                detections.append(
                    DetectedBall(
                        color=color,
                        label=lbl,
                        category=cat,
                        confidence=conf,
                        x=round(cx, 1),
                        y=round(cy, 1),
                        radius=round(est_r, 1),
                        raw_x=round(cx, 1),
                        raw_y=round(cy, 1),
                        raw_radius=round(est_r, 1),
                        white_ratio=app.white_ratio,
                        class_probs=probs,
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        unique: List[DetectedBall] = []
        for det in detections:
            if all(
                math.hypot(det.x - u.x, det.y - u.y) >= ball_r * 1.15 for u in unique
            ):
                unique.append(det)
        return unique


class RawYOLOBallDetector:
    """
    GPU-accelerated (CUDA RTX 4070 SUPER) / CPU-compatible YOLOv8 Raw-Frame Ball Detector.
    Runs directly on the unwarped raw camera frame, filters cue sticks and middle-pocket liner clips,
    computes full probability distributions via the pixel-splitter, and projects (raw_x, raw_y) -> (x, y).
    """

    def __init__(self, weights_path: Path, conf_threshold: float = 0.28) -> None:
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self._model = None
        self.device_name: str = "CPU"
        self.is_cuda: bool = False
        self.available: bool = False
        self.error: Optional[str] = None
        self._load()

    def _load(self) -> None:
        if not self.weights_path.exists():
            self.error = f"Gewichte nicht gefunden: {self.weights_path.name}"
            return
        try:
            import torch
            from ultralytics import YOLO

            self.is_cuda = bool(torch.cuda.is_available())
            self.device_name = (
                f"CUDA: {torch.cuda.get_device_name(0)}" if self.is_cuda else "CPU"
            )
            model = YOLO(str(self.weights_path))
            if self.is_cuda:
                model.to("cuda:0")
            self._model = model
            self.available = True
            self.error = None
        except Exception as exc:
            self.error = str(exc)
            self.available = False

    @staticmethod
    def _is_overhead_table(config: CalibrationConfig) -> bool:
        if len(config.corners) != 4:
            return False
        c = config.corners
        edges = [
            math.hypot(c[(i + 1) % 4].x - c[i].x, c[(i + 1) % 4].y - c[i].y)
            for i in range(4)
        ]
        if min(edges) < 60.0:
            return False
        r02 = min(edges[0], edges[2]) / max(edges[0], edges[2])
        r13 = min(edges[1], edges[3]) / max(edges[1], edges[3])
        return r02 >= 0.76 and r13 >= 0.76

    @staticmethod
    def _is_faint_chalk_spot(
        app: BallAppearance,
        config: CalibrationConfig,
        lab_img: Optional[np.ndarray] = None,
        gray_img: Optional[np.ndarray] = None,
        cx: float = 0.0,
        cy: float = 0.0,
        radius: float = 8.0,
    ) -> bool:
        """
        Rejects flat white chalk smudges / break-spot marks on green baize.
        Computes local Sobel edge ONLY on the tiny candidate patch (0.02ms vs 70ms full-frame!).
        """
        if app.color_ratio >= 0.16 or app.black_ratio >= 0.16:
            return False
        b = config.baize_lab
        de = math.sqrt(
            0.75 * (app.body_l - b.l) ** 2
            + 1.5 * (app.body_a - b.a) ** 2
            + 1.5 * (app.body_b - b.b) ** 2
        )
        if (app.body_l - b.l) < 52.0 and de < 46.0:
            return True
        if b.a >= 104.0 and lab_img is not None and gray_img is not None:
            ih, iw = lab_img.shape[:2]
            ix, iy = int(round(cx)), int(round(cy))
            rr = max(4, int(round(radius * 1.15)))
            pl = lab_img[max(0, iy - rr) : min(ih, iy + rr + 1), max(0, ix - rr) : min(iw, ix + rr + 1), 0]
            pg = gray_img[max(0, iy - rr - 3) : min(ih, iy + rr + 4), max(0, ix - rr - 3) : min(iw, ix + rr + 4)]
            if pl.size >= 9 and pg.shape[0] >= 5 and pg.shape[1] >= 5:
                pg_f = pg.astype(np.float32)
                pe = np.hypot(
                    cv2.Sobel(pg_f, cv2.CV_32F, 1, 0, ksize=3),
                    cv2.Sobel(pg_f, cv2.CV_32F, 0, 1, ksize=3),
                )
                p90_l = float(np.percentile(pl, 90))
                edge_p90 = float(np.percentile(pe, 90))
                if p90_l < float(b.l) + 86.0 and edge_p90 < 115.0:
                    return True
        return False

    @staticmethod
    def _local_baize_l(
        lab_img: np.ndarray,
        cx: float,
        cy: float,
        radius: float,
        config: CalibrationConfig,
    ) -> Optional[float]:
        """Samples median local green-baize lightness in a ring 1.4R..2.4R around a ball."""
        if float(config.baize_lab.a) < 104.0:
            return None
        ih, iw = lab_img.shape[:2]
        r_out = max(8, int(round(radius * 2.4)))
        r_in = max(5, int(round(radius * 1.35)))
        ix, iy = int(round(cx)), int(round(cy))
        x1, x2 = max(0, ix - r_out), min(iw, ix + r_out + 1)
        y1, y2 = max(0, iy - r_out), min(ih, iy + r_out + 1)
        if x2 <= x1 or y2 <= y1:
            return None
        yy, xx = np.ogrid[y1:y2, x1:x2]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        ring = (d2 >= r_in * r_in) & (d2 <= r_out * r_out)
        rl = lab_img[y1:y2, x1:x2][ring]
        if len(rl) < 10:
            return None
        green = rl[rl[:, 1] <= config.baize_lab.a + 8.0]
        if len(green) >= 8:
            return float(np.median(green[:, 0]))
        return float(config.baize_lab.l)

    @staticmethod
    def _detect_cue_line_mask(
        warped_frame: np.ndarray,
        config: CalibrationConfig,
        hand_mask: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        Detects long straight cue sticks entering over the table via HoughLinesP on
        non-green foreground pixels so neither YOLO nor Cluster-Assist ever spawns fake
        balls along a cue shaft while a player is aiming!
        """
        wh, ww = warped_frame.shape[:2]
        cue_mask = np.zeros((wh, ww), dtype=np.uint8)
        m = config.margin
        lab_w = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        small_l = cv2.resize(lab_w[:, :, 0], (max(16, ww // 8), max(16, wh // 8)), interpolation=cv2.INTER_AREA)
        bg_l = cv2.resize(cv2.GaussianBlur(small_l, (15, 15), 0), (ww, wh), interpolation=cv2.INTER_LINEAR)
        b = config.baize_lab
        de = np.sqrt(
            0.75 * (lab_w[:, :, 0] - bg_l) ** 2
            + 1.5 * (lab_w[:, :, 1] - b.a) ** 2
            + 1.5 * (lab_w[:, :, 2] - b.b) ** 2
        )
        pmask = np.zeros((wh, ww), dtype=np.uint8)
        pmask[m + 4 : wh - m - 4, m + 4 : ww - m - 4] = 255
        dark_ball_fg = (lab_w[:, :, 0] <= 38.0) & ((bg_l - lab_w[:, :, 0]) >= 15.0)
        fg = np.where(((de > 25.0) | dark_ball_fg) & (pmask > 0), 255, 0).astype(np.uint8)
        if int(cv2.countNonZero(fg)) < 120:
            return cue_mask

        # Isolate thin straight lines: subtract ball-sized opened blobs? No, cue sticks can be 6-18px wide,
        # so run Canny/HoughLinesP directly on `fg` and keep ONLY long straight segments anchored near
        # a rail border OR hand_mask (length >= 85px -> impossible for a 20px ball or even 3 balls in a row!)
        edges = cv2.Canny(fg, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, math.pi / 180.0, threshold=42, minLineLength=82, maxLineGap=18)
        if lines is None:
            return cue_mask

        for seg in lines.reshape(-1, 4):
            x1, y1, x2, y2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
            seg_len = math.hypot(x2 - x1, y2 - y1)
            if seg_len < 82.0:
                continue
            # Check whether at least one endpoint starts near the cushion rail or inside hand_mask
            near_rail = any(
                (px <= m + 45 or px >= ww - m - 45 or py <= m + 45 or py >= wh - m - 45)
                for px, py in ((x1, y1), (x2, y2))
            )
            near_hand = False
            if hand_mask is not None and hand_mask.shape[:2] == (wh, ww):
                near_hand = bool(hand_mask[y1, x1] > 0 or hand_mask[y2, x2] > 0)
            if not (near_rail or near_hand):
                continue
            # Verify the line corridor itself is mostly non-green foreground (not a straight gap between balls)
            xs_s = np.linspace(x1, x2, 16).astype(np.int32)
            ys_s = np.linspace(y1, y2, 16).astype(np.int32)
            fg_hit = float(np.mean(fg[ys_s, xs_s] > 0))
            if fg_hit < 0.55:
                continue
            # Draw slightly extended 22px-thick mask along the cue shaft
            ux, uy = (x2 - x1) / seg_len, (y2 - y1) / seg_len
            ex1 = int(np.clip(round(x1 - ux * 16), 0, ww - 1))
            ey1 = int(np.clip(round(y1 - uy * 16), 0, wh - 1))
            ex2 = int(np.clip(round(x2 + ux * 16), 0, ww - 1))
            ey2 = int(np.clip(round(y2 + uy * 16), 0, wh - 1))
            cv2.line(cue_mask, (ex1, ey1), (ex2, ey2), 255, thickness=22)

        return cue_mask

    def _assist_overhead_clusters(
        self,
        raw_frame: np.ndarray,
        warped_frame: np.ndarray,
        calibrator: TableCalibrator,
        lab_raw: np.ndarray,
        hsv_raw: np.ndarray,
        gray_raw: np.ndarray,
        game_mode: GameMode,
        existing_balls: List[DetectedBall],
        cue_boxes: List[Tuple[float, float, float, float]],
        hand_mask: Optional[np.ndarray],
        cue_line_mask: Optional[np.ndarray] = None,
        roi_offset: Tuple[int, int] = (0, 0),
    ) -> List[Tuple[DetectedBall, BallAppearance]]:
        """
        Fast (<2ms) overhead cluster & tight-rack assist:
        Fills touching rack/cluster balls that pretrained YOLO misses on overhead tables,
        using multi-channel Lab radial-gradient voting strictly inside non-green foreground
        regions outside pockets, rails, cue sticks, and hands.
        """
        config = calibrator.config
        wh, ww = warped_frame.shape[:2]
        rh, rw = raw_frame.shape[:2]

        # Estimate warped ball radius from YOLO detections (fallback 10.5px for 8ft overhead)
        w_radii: List[float] = []
        for det in existing_balls:
            wx1, wy1 = calibrator.raw_to_warped(det.raw_x - det.raw_radius, det.raw_y)
            wx2, wy2 = calibrator.raw_to_warped(det.raw_x + det.raw_radius, det.raw_y)
            r_w = 0.5 * math.hypot(wx2 - wx1, wy2 - wy1)
            if 7.5 <= r_w <= 22.0:
                w_radii.append(r_w)
        est_r = float(np.median(w_radii)) if w_radii else 10.5
        est_r = float(np.clip(est_r, 9.2, 18.0))

        lab_w = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Local illumination background so overhead lamp gradients never trigger false foreground
        small_l = cv2.resize(lab_w[:, :, 0], (max(16, ww // 8), max(16, wh // 8)), interpolation=cv2.INTER_AREA)
        bg_l = cv2.resize(cv2.GaussianBlur(small_l, (15, 15), 0), (ww, wh), interpolation=cv2.INTER_LINEAR)
        bcfg = config.baize_lab
        dl = lab_w[:, :, 0] - bg_l
        da = lab_w[:, :, 1] - bcfg.a
        db = lab_w[:, :, 2] - bcfg.b
        de = np.sqrt(0.75 * dl * dl + 1.5 * da * da + 1.5 * db * db)

        m = config.margin
        b_pad = max(2, m - 3)
        pmask = np.zeros((wh, ww), dtype=np.uint8)
        pmask[b_pad : wh - b_pad, b_pad : ww - b_pad] = 255
        for p in config.pockets:
            cv2.circle(pmask, (int(round(p.x)), int(round(p.y))), max(14, int(round(p.radius * 0.55))), 0, -1)

        if hand_mask is not None and hand_mask.shape[:2] == (wh, ww):
            pmask[hand_mask > 0] = 0

        if cue_line_mask is not None and cue_line_mask.shape[:2] == (wh, ww):
            pmask[cue_line_mask > 0] = 0

        for cx1, cy1, cx2, cy2 in cue_boxes:
            pts = np.array(
                [
                    calibrator.raw_to_warped(cx1, cy1),
                    calibrator.raw_to_warped(cx2, cy1),
                    calibrator.raw_to_warped(cx2, cy2),
                    calibrator.raw_to_warped(cx1, cy2),
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(pmask, pts, 0)

        dark_ball_fg = (lab_w[:, :, 0] <= 38.0) & ((bg_l - lab_w[:, :, 0]) >= 15.0)
        fg = np.where(((de > 25.0) | dark_ball_fg) & (pmask > 0), 255, 0).astype(np.uint8)
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k5)
        # Morphological opening with a ball-core disk (~11px for 20px balls) vaporizes thin wooden
        # cue-stick shafts (6-10px wide) even when the cue touches a ball, while keeping balls intact!
        open_d = max(9, int(round(est_r * 1.10))) | 1
        k_cue = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_d, open_d))
        fg_clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_cue)

        # Also remove any remaining elongated cue-butt / bridge-stick blobs (aspect ratio >= 3.2)
        # AND any large border-touching arm/sleeve/hand blob (> 2.5 ball areas touching the rail)
        ball_area_est = math.pi * est_r * est_r
        contours_fg, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours_fg:
            c_area = cv2.contourArea(cnt)
            if c_area < 40:
                continue
            bx_c, by_c, bw_c, bh_c = cv2.boundingRect(cnt)
            touches_rail = (
                bx_c <= m + 16
                or by_c <= m + 16
                or bx_c + bw_c >= ww - m - 16
                or by_c + bh_c >= wh - m - 16
            )
            if touches_rail and c_area >= ball_area_est * 5.5:
                cv2.drawContours(fg_clean, [cnt], -1, 0, -1)
                continue
            (_, _), (rw_c, rh_c), _ = cv2.minAreaRect(cnt)
            long_s = max(rw_c, rh_c)
            short_s = max(1.0, min(rw_c, rh_c))
            if (long_s / short_s >= 3.2 and short_s <= est_r * 2.5) or (
                long_s >= est_r * 5.2 and short_s <= est_r * 2.1
            ):
                cv2.drawContours(fg_clean, [cnt], -1, 0, -1)
        fg = fg_clean
        if int(cv2.countNonZero(fg)) < 90:
            return []

        # Crop radial-gradient voting strictly to the foreground bounding box (+pad) for ~10x speedup!
        fx, fy, fw, fh = cv2.boundingRect(fg)
        pad = int(round(est_r + 8))
        rx1, ry1 = max(0, fx - pad), max(0, fy - pad)
        rx2, ry2 = min(ww, fx + fw + pad), min(wh, fy + fh + pad)
        sub_h, sub_w = ry2 - ry1, rx2 - rx1
        sub_fg = fg[ry1:ry2, rx1:rx2]
        sub_lab = lab_w[ry1:ry2, rx1:rx2]

        # Multi-channel Lab (L + a + b) radial-gradient voting for circles of radius est_r
        sub_acc = np.zeros((sub_h, sub_w), dtype=np.float32)
        for ch_idx, weight in ((0, 1.0), (1, 1.3), (2, 1.3)):
            ch = sub_lab[:, :, ch_idx]
            gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
            gm = np.hypot(gx, gy)
            thr = 18.0 if ch_idx == 0 else 10.0
            ys, xs = np.where((sub_fg > 0) & (gm > thr))
            if len(xs) == 0:
                continue
            ux = gx[ys, xs] / (gm[ys, xs] + 1e-6)
            uy = gy[ys, xs] / (gm[ys, xs] + 1e-6)
            for rad in (est_r - 1.0, est_r, est_r + 1.0):
                for sgn in (1.0, -1.0):
                    vx = np.round(xs + sgn * rad * ux).astype(np.int32)
                    vy = np.round(ys + sgn * rad * uy).astype(np.int32)
                    ok = (vx >= 0) & (vx < sub_w) & (vy >= 0) & (vy < sub_h)
                    np.add.at(sub_acc, (vy[ok], vx[ok]), weight)

        sub_acc = cv2.GaussianBlur(sub_acc, (7, 7), 1.4)
        sub_acc[sub_fg == 0] = 0.0

        min_sep = max(17, int(round(est_r * 1.56)))
        anchor_pts: List[Tuple[float, float]] = [(d.x, d.y) for d in existing_balls]
        for ax, ay in anchor_pts:
            lx, ly = int(round(ax - rx1)), int(round(ay - ry1))
            if -min_sep <= lx < sub_w + min_sep and -min_sep <= ly < sub_h + min_sep:
                cv2.circle(sub_acc, (lx, ly), min_sep, 0.0, -1)

        min_de_vote = min(38.0, max(26.0, float(config.baize_lab.l) * 0.42))
        min_de_cc = min(42.0, max(29.0, float(config.baize_lab.l) * 0.46))

        cand_centers: List[Tuple[float, float, float]] = []
        rr_cov = max(4, int(round(est_r * 0.78)))
        rr_core = max(2, int(round(est_r * 0.38)))
        for _ in range(24):
            _, maxv, _, maxloc = cv2.minMaxLoc(sub_acc)
            if maxv < 11.5:
                break
            lx, ly = maxloc
            cv2.circle(sub_acc, (lx, ly), min_sep, 0.0, -1)
            cx, cy = lx + rx1, ly + ry1
            near_rail = (
                cx <= m + 22
                or cx >= ww - m - 22
                or cy <= m + 22
                or cy >= wh - m - 22
            )
            min_fg_cov = 0.44 if near_rail else 0.62
            p_fg = fg[max(0, cy - rr_cov) : min(wh, cy + rr_cov + 1), max(0, cx - rr_cov) : min(ww, cx + rr_cov + 1)]
            p_de = de[max(0, cy - rr_cov) : min(wh, cy + rr_cov + 1), max(0, cx - rr_cov) : min(ww, cx + rr_cov + 1)]
            p_l = lab_w[max(0, cy - rr_cov) : min(wh, cy + rr_cov + 1), max(0, cx - rr_cov) : min(ww, cx + rr_cov + 1), 0]
            p_bgl = bg_l[max(0, cy - rr_cov) : min(wh, cy + rr_cov + 1), max(0, cx - rr_cov) : min(ww, cx + rr_cov + 1)]
            # Core check (inner 38% radius): rejects empty green baize gaps trapped between 3 touching balls!
            c_de = de[max(0, cy - rr_core) : min(wh, cy + rr_core + 1), max(0, cx - rr_core) : min(ww, cx + rr_core + 1)]
            c_l = lab_w[max(0, cy - rr_core) : min(wh, cy + rr_core + 1), max(0, cx - rr_core) : min(ww, cx + rr_core + 1), 0]
            c_bgl = bg_l[max(0, cy - rr_core) : min(wh, cy + rr_core + 1), max(0, cx - rr_core) : min(ww, cx + rr_core + 1)]
            if p_fg.size == 0 or c_de.size == 0 or float(np.mean(p_fg > 0)) < min_fg_cov:
                continue
            is_dark_ball = float(np.mean(c_l)) <= 38.0 and float(np.mean(c_bgl - c_l)) >= 15.0
            if float(np.mean(p_de)) < min_de_vote and not is_dark_ball:
                continue
            if float(np.mean(c_de)) < min_de_vote * 0.80 and not is_dark_ball:
                continue
            cand_centers.append((float(cx), float(cy), min(0.82, 0.45 + float(maxv) / 80.0)))
            anchor_pts.append((float(cx), float(cy)))

        # Also rescue small isolated compact uncovered blobs (e.g. half-green striped ball or black ball on dark felt)
        num_cc, _, stats, cents = cv2.connectedComponentsWithStats(fg)
        ball_area = math.pi * est_r * est_r
        for cid in range(1, num_cc):
            area = float(stats[cid, cv2.CC_STAT_AREA])
            bw_c = float(stats[cid, cv2.CC_STAT_WIDTH])
            bh_c = float(stats[cid, cv2.CC_STAT_HEIGHT])
            if not (ball_area * 0.35 <= area <= ball_area * 2.2):
                continue
            if max(bw_c, bh_c) / max(min(bw_c, bh_c), 1.0) > 1.75:
                continue
            cx, cy = float(cents[cid][0]), float(cents[cid][1])
            if any(math.hypot(cx - ax, cy - ay) < min_sep for ax, ay in anchor_pts):
                continue
            ix, iy = int(round(cx)), int(round(cy))
            p_de = de[max(0, iy - rr_cov) : min(wh, iy + rr_cov + 1), max(0, ix - rr_cov) : min(ww, ix + rr_cov + 1)]
            p_l = lab_w[max(0, iy - rr_cov) : min(wh, iy + rr_cov + 1), max(0, ix - rr_cov) : min(ww, ix + rr_cov + 1), 0]
            p_bgl = bg_l[max(0, iy - rr_cov) : min(wh, iy + rr_cov + 1), max(0, ix - rr_cov) : min(ww, ix + rr_cov + 1)]
            is_dark_ball = p_l.size > 0 and float(np.mean(p_l)) <= 38.0 and float(np.mean(p_bgl - p_l)) >= 15.0
            if p_de.size == 0 or (float(np.mean(p_de)) < min_de_cc and not is_dark_ball):
                continue
            cand_centers.append((cx, cy, 0.56))
            anchor_pts.append((cx, cy))

        recovered: List[Tuple[DetectedBall, BallAppearance]] = []
        off_x, off_y = roi_offset
        for wx, wy, det_conf in cand_centers:
            rcx, rcy = calibrator.warped_to_raw(wx, wy)
            if not (4 <= rcx < rw - 4 and 4 <= rcy < rh - 4):
                continue
            # Estimate raw radius matching est_r
            rx2, ry2 = calibrator.warped_to_raw(wx + est_r, wy)
            raw_r = float(np.clip(math.hypot(rx2 - rcx, ry2 - rcy), 5.0, 28.0))
            lx, ly = rcx - off_x, rcy - off_y
            loc_l = self._local_baize_l(lab_raw, lx, ly, raw_r, config)
            app = extract_ball_appearance(
                lab_raw,
                hsv_raw,
                lx,
                ly,
                raw_r,
                config,
                is_yolo_cueball=False,
                det_conf=det_conf,
                local_baize_l=loc_l,
            )
            if self._is_faint_chalk_spot(app, config, lab_raw, gray_raw, lx, ly, raw_r):
                continue
            # Reject wooden rail / middle-pocket jaw slivers at extreme top/bottom cushion edges
            if (wy <= m + 15 or wy >= wh - m - 15) and app.body_l < 98.0 and 134.0 <= app.body_a <= 165.0:
                continue
            # Reject empty cloth gaps between touching balls whose own body matches baize Lab
            ref_l = float(loc_l) if loc_l is not None else float(config.baize_lab.l)
            if (
                abs(app.body_l - ref_l) < 16.0
                and abs(app.body_a - float(config.baize_lab.a)) < 18.0
                and abs(app.body_b - float(config.baize_lab.b)) < 18.0
            ):
                continue
            probs = score_ball_probs(app, game_mode, config)
            color, color_conf = _top_class(probs)
            combined_conf = round(float(det_conf) * 0.45 + float(color_conf) * 0.55, 3)
            lbl, cat = label_and_category(color)
            recovered.append(
                (
                    DetectedBall(
                        color=color,
                        label=lbl,
                        category=cat,
                        confidence=combined_conf,
                        x=round(wx, 1),
                        y=round(wy, 1),
                        radius=round(config.ball_radius_px, 1),
                        raw_x=round(rcx, 1),
                        raw_y=round(rcy, 1),
                        raw_radius=round(raw_r, 1),
                        white_ratio=app.white_ratio,
                        is_yolo_cueball=False,
                        class_probs=probs,
                    ),
                    app,
                )
            )
        return recovered

    def detect_raw_with_appearances(
        self,
        raw_frame: np.ndarray,
        calibrator: TableCalibrator,
        game_mode: GameMode = "snooker",
        warped_frame: Optional[np.ndarray] = None,
        hand_mask: Optional[np.ndarray] = None,
        obstructed: bool = False,
    ) -> Tuple[List[DetectedBall], List[BallAppearance]]:
        if not self.available or self._model is None:
            return [], []

        config = calibrator.config
        h, w = raw_frame.shape[:2]
        playfield_mask = calibrator.raw_playfield_mask((h, w), inset_px=4, pocket_hole_r=34)

        # Crop to the calibrated table ROI before running YOLO when the table occupies a
        # smaller portion of the screen (e.g. phone screen-share with black UI bars!), and
        # upscale small ROIs so 12px balls reach YOLO's optimal 25-40px detection scale!
        roi_x1, roi_y1, roi_x2, roi_y2 = 0, 0, w, h
        used_roi_crop = False
        used_roi_rot = False
        roi_scale = 1.0
        if len(config.corners) == 4:
            xs = [c.x for c in config.corners]
            ys = [c.y for c in config.corners]
            bx1 = max(0, int(min(xs) - 24))
            by1 = max(0, int(min(ys) - 24))
            bx2 = min(w, int(max(xs) + 24))
            by2 = min(h, int(max(ys) + 24))
            bw_roi, bh_roi = bx2 - bx1, by2 - by1
            if bw_roi >= 120 and bh_roi >= 120 and (bw_roi * bh_roi) < (w * h * 0.72):
                roi_x1, roi_y1, roi_x2, roi_y2 = bx1, by1, bx2, by2
                used_roi_crop = True

        infer_img = raw_frame[roi_y1:roi_y2, roi_x1:roi_x2] if used_roi_crop else raw_frame
        crop_h_orig, crop_w_orig = infer_img.shape[:2]
        if used_roi_crop and config.rotate_portrait and crop_h_orig > crop_w_orig * 1.1:
            infer_img = cv2.rotate(infer_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            used_roi_rot = True
        if used_roi_crop and not self.is_cuda and max(infer_img.shape[:2]) < 560:
            roi_scale = min(1.8, 640.0 / max(infer_img.shape[:2]))
            infer_img = cv2.resize(
                infer_img, None, fx=roi_scale, fy=roi_scale, interpolation=cv2.INTER_LINEAR
            )

        imgsz = 1280 if self.is_cuda else 640
        eff_conf = min(self.conf_threshold, 0.20) if used_roi_crop else self.conf_threshold
        results = self._model.predict(
            infer_img,
            imgsz=imgsz,
            conf=eff_conf,
            iou=0.45,
            verbose=False,
            device=0 if self.is_cuda else "cpu",
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return [], []

        # Convert ONLY the table ROI (saves ~70ms/frame on 2392x1080 FullHD phone screens!)
        roi_bgr = raw_frame[roi_y1:roi_y2, roi_x1:roi_x2] if used_roi_crop else raw_frame
        lab_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        hsv_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        gray_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        # Keep offset variables for mapping raw coords -> ROI coords
        off_x = roi_x1 if used_roi_crop else 0
        off_y = roi_y1 if used_roi_crop else 0

        boxes = results[0].boxes
        xyxy_raw = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        names = getattr(self._model, "names", {}) or {}

        # Map ROI inference box coordinates back into full raw_frame pixel space
        xyxy = []
        for x1, y1, x2, y2 in xyxy_raw:
            x1 /= roi_scale
            y1 /= roi_scale
            x2 /= roi_scale
            y2 /= roi_scale
            if used_roi_rot:
                # Inverse of 90° CCW rotation from (crop_w_orig, crop_h_orig) -> (crop_h_orig, crop_w_orig)
                rx1 = (crop_w_orig - 1) - y2
                rx2 = (crop_w_orig - 1) - y1
                ry1 = x1
                ry2 = x2
                x1, y1, x2, y2 = rx1, ry1, rx2, ry2
            xyxy.append((x1 + roi_x1, y1 + roi_y1, x2 + roi_x1, y2 + roi_y1))

        # First collect cue-stick boxes & deduplicate overlapping YOLO ball/cueball boxes
        # Tuple: (rcx, rcy, est_r, max_r, det_conf, is_cue)
        cue_boxes: List[Tuple[float, float, float, float]] = []
        raw_cands: List[Tuple[float, float, float, float, float, bool]] = []
        for (x1, y1, x2, y2), det_conf, cls_id in zip(xyxy, confs, cls_ids):
            cls_name = str(names.get(int(cls_id), "")).lower()
            if "cue" in cls_name and "ball" not in cls_name:
                cue_boxes.append((float(x1), float(y1), float(x2), float(y2)))
                continue
            bw = float(x2 - x1)
            bh = float(y2 - y1)
            if bw < 6 or bh < 6:
                continue
            if max(bw, bh) / max(min(bw, bh), 1.0) > 2.4:
                continue
            rcx = 0.5 * float(x1 + x2)
            rcy = 0.5 * float(y1 + y2)
            est_r = max(4.5, 0.5 * min(bw, bh))
            max_r = max(4.5, 0.5 * max(bw, bh))
            cal_exp_r = calibrator.expected_raw_ball_radius(rcx, rcy)
            if cal_exp_r >= 4.0 and max_r > cal_exp_r * 2.6:
                continue
            is_cue = "cueball" in cls_name
            raw_cands.append((rcx, rcy, est_r, max_r, float(det_conf), is_cue))

        # Sort highest YOLO confidence first; merge overlapping boxes while preserving cueball flag
        raw_cands.sort(key=lambda c: c[4], reverse=True)
        merged_cands: List[Tuple[float, float, float, float, float, bool]] = []
        for cand in raw_cands:
            rcx, rcy, est_r, max_r, det_conf, is_cue = cand
            matched_idx = None
            for idx, m in enumerate(merged_cands):
                if math.hypot(rcx - m[0], rcy - m[1]) < max(est_r, m[2]) * 1.05:
                    matched_idx = idx
                    break
            if matched_idx is not None:
                if is_cue and not merged_cands[matched_idx][5] and det_conf >= merged_cands[matched_idx][4] * 0.75:
                    old = merged_cands[matched_idx]
                    merged_cands[matched_idx] = (old[0], old[1], old[2], old[3], old[4], True)
            else:
                merged_cands.append(cand)

        # Keep only playfield candidates to compute camera-independent relative ball radius
        playfield_cands: List[Tuple[float, float, float, float, float, bool]] = []
        for cand in merged_cands:
            rcx, rcy, est_r, max_r, det_conf, is_cue = cand
            ix, iy = int(round(rcx)), int(round(rcy))
            if 0 <= ix < w and 0 <= iy < h and playfield_mask[iy, ix] > 0:
                playfield_cands.append(cand)
        expected_r_fn = _expected_raw_radius_fn(playfield_cands)

        cue_line_mask: Optional[np.ndarray] = None
        if not obstructed and self._is_overhead_table(config) and warped_frame is not None:
            cue_line_mask = self._detect_cue_line_mask(warped_frame, config, hand_mask)

        paired: List[Tuple[DetectedBall, BallAppearance]] = []
        for rcx, rcy, est_r, max_r, det_conf, is_cue in playfield_cands:
            exp_r = expected_r_fn(rcy)
            # Dynamic relative size filter:
            # - Reject any extremely tiny outlier (< 48% of local ball size)
            # - Reject tiny low/mid-confidence artifacts (< 66% of local ball size with conf < 0.65)
            #   while keeping genuine cushion-tucked balls (higher conf, full width)
            if exp_r > 0.0:
                if max_r < exp_r * 0.48 or max_r > exp_r * 2.25:
                    continue
                if det_conf < 0.65 and max_r < exp_r * 0.66:
                    continue
            # Cue-tip / ferrule proximity filter: ignore small or weak detections overlapping a YOLO cue box
            if cue_boxes:
                on_cue = any(
                    (cx1 - 8.0 <= rcx <= cx2 + 8.0 and cy1 - 8.0 <= rcy <= cy2 + 8.0)
                    for cx1, cy1, cx2, cy2 in cue_boxes
                )
                if on_cue and ((exp_r > 0.0 and max_r < exp_r * 0.76) or det_conf < 0.45):
                    continue

            wx, wy = calibrator.raw_to_warped(rcx, rcy)
            m = config.margin
            if not (m - 8 <= wx <= config.warped_width - m + 8 and m - 8 <= wy <= config.warped_height - m + 8):
                continue
            # For large 68mm Russian Pyramid balls that stack visibly high inside the pocket cups,
            # also enforce the exact YOLO-calibrated pocket drop radii (0.88 * R_hole).
            if game_mode == "pyramid" and any(
                math.hypot(wx - p.x, wy - p.y) <= p.radius * 0.88
                for p in config.pockets
            ):
                continue

            # Ignore fake YOLO detections landing directly on a human hand/sleeve or cue shaft!
            ix_w, iy_w = int(round(wx)), int(round(wy))
            if hand_mask is not None and 0 <= ix_w < hand_mask.shape[1] and 0 <= iy_w < hand_mask.shape[0]:
                if hand_mask[iy_w, ix_w] > 0:
                    continue
            if cue_line_mask is not None and 0 <= ix_w < cue_line_mask.shape[1] and 0 <= iy_w < cue_line_mask.shape[0]:
                if cue_line_mask[iy_w, ix_w] > 0 and det_conf < 0.76:
                    continue

            # When YOLO boxes only the bright white cap of a striped ball (est_r < exp_r), expand
            # sampling radius gently toward local median ball radius so the colored stripe is captured too!
            sample_r_use = est_r
            if float(config.baize_lab.a) >= 104.0 and exp_r > 0.0 and est_r < exp_r * 0.96:
                cap_mult = 1.15 if (is_cue or est_r < exp_r * 0.86) else 0.98
                sample_r_use = min(exp_r * cap_mult, est_r * 1.55)
            loc_l = self._local_baize_l(lab_roi, rcx - off_x, rcy - off_y, sample_r_use, config)
            app = extract_ball_appearance(
                lab_roi,
                hsv_roi,
                rcx - off_x,
                rcy - off_y,
                sample_r_use,
                config,
                is_yolo_cueball=is_cue,
                det_conf=det_conf,
                local_baize_l=loc_l,
            )
            if self._is_faint_chalk_spot(app, config, lab_roi, gray_roi, rcx - off_x, rcy - off_y, est_r):
                continue
            if _is_middle_pocket_liner_clip(wx, wy, config, app, det_conf, max_r=max_r, exp_r=exp_r):
                continue

            probs = score_ball_probs(app, game_mode, config)
            color, color_conf = _top_class(probs)
            combined_conf = round(float(det_conf) * 0.5 + float(color_conf) * 0.5, 3)
            lbl, cat = label_and_category(color)

            paired.append(
                (
                    DetectedBall(
                        color=color,
                        label=lbl,
                        category=cat,
                        confidence=combined_conf,
                        x=round(wx, 1),
                        y=round(wy, 1),
                        radius=round(config.ball_radius_px, 1),
                        raw_x=round(rcx, 1),
                        raw_y=round(rcy, 1),
                        raw_radius=round(est_r, 1),
                        white_ratio=app.white_ratio,
                        is_yolo_cueball=is_cue,
                        class_probs=probs,
                    ),
                    app,
                )
            )

        paired.sort(key=lambda item: item[0].confidence, reverse=True)
        unique_balls: List[DetectedBall] = []
        unique_apps: List[BallAppearance] = []
        for det, app in paired:
            if all(
                math.hypot(det.x - u.x, det.y - u.y) >= config.ball_radius_px * 1.05
                for u in unique_balls
            ):
                unique_balls.append(det)
                unique_apps.append(app)

        # On clean near-overhead tables (e.g. ceiling-mounted camera), recover tight-rack &
        # touching cluster balls missed by pretrained YOLO in <2ms without touching angled cams.
        if (
            not obstructed
            and self._is_overhead_table(config)
            and warped_frame is not None
        ):
            assisted = self._assist_overhead_clusters(
                raw_frame,
                warped_frame,
                calibrator,
                lab_roi,
                hsv_roi,
                gray_roi,
                game_mode,
                unique_balls,
                cue_boxes,
                hand_mask,
                cue_line_mask=cue_line_mask,
                roi_offset=(off_x, off_y),
            )
            for det, app in assisted:
                if all(
                    math.hypot(det.x - u.x, det.y - u.y) >= config.ball_radius_px * 1.02
                    for u in unique_balls
                ):
                    unique_balls.append(det)
                    unique_apps.append(app)

        return unique_balls, unique_apps

    def detect_raw(
        self,
        raw_frame: np.ndarray,
        calibrator: TableCalibrator,
        game_mode: GameMode = "snooker",
        warped_frame: Optional[np.ndarray] = None,
        hand_mask: Optional[np.ndarray] = None,
        obstructed: bool = False,
    ) -> List[DetectedBall]:
        balls, _ = self.detect_raw_with_appearances(
            raw_frame,
            calibrator,
            game_mode,
            warped_frame=warped_frame,
            hand_mask=hand_mask,
            obstructed=obstructed,
        )
        return balls


class CustomBallClassifierNN:
    """
    GPU-accelerated custom YOLOv8n-cls ball classifier trained directly on Maxim's
    labeled living-room ball crops (`models/ball_cls_maxim.pt`).
    Classifies all balls on the table in one ~1.5ms GPU batch and filters `not_a_ball`!
    """

    def __init__(self, weights_path: Path) -> None:
        self.weights_path = weights_path
        self._model = None
        self.available: bool = False
        self.is_cuda: bool = False
        self.classes: List[str] = []
        self.reload()

    def reload(self) -> bool:
        if not self.weights_path.exists():
            self._model = None
            self.available = False
            self.classes = []
            return False
        try:
            import torch
            from ultralytics import YOLO

            self.is_cuda = bool(torch.cuda.is_available())
            model = YOLO(str(self.weights_path))
            if self.is_cuda:
                model.to("cuda:0")
            self._model = model
            names = getattr(model, "names", {}) or {}
            self.classes = [str(names[i]) for i in sorted(names.keys())]
            self.available = True
            return True
        except Exception:
            self._model = None
            self.available = False
            return False

    def refine_8ball_detections(
        self,
        warped_frame: np.ndarray,
        balls: List[DetectedBall],
        apps: List[BallAppearance],
    ) -> Tuple[List[DetectedBall], List[BallAppearance]]:
        if not self.available or self._model is None or not balls:
            return balls, apps
        wh, ww = warped_frame.shape[:2]
        crops: List[np.ndarray] = []
        valid_idx: List[int] = []
        r_box = 18
        for i, b in enumerate(balls):
            ix, iy = int(round(b.x)), int(round(b.y))
            x1, x2 = max(0, ix - r_box), min(ww, ix + r_box)
            y1, y2 = max(0, iy - r_box), min(wh, iy + r_box)
            patch = warped_frame[y1:y2, x1:x2]
            if patch.shape[0] < 16 or patch.shape[1] < 16:
                continue
            crops.append(cv2.resize(patch, (64, 64), interpolation=cv2.INTER_CUBIC))
            valid_idx.append(i)
        if not crops:
            return balls, apps

        results = self._model.predict(
            crops, imgsz=64, verbose=False, device=0 if self.is_cuda else "cpu"
        )
        names = getattr(self._model, "names", {}) or {}
        drop_indices: set[int] = set()
        for res, bi in zip(results, valid_idx):
            if res.probs is None:
                continue
            p_vec = res.probs.data.cpu().numpy()
            nn_probs: Dict[str, float] = {}
            not_ball_p = 0.0
            for cid, pv in enumerate(p_vec):
                cname = str(names.get(int(cid), ""))
                if cname == "not_a_ball":
                    not_ball_p = float(pv)
                elif cname:
                    nn_probs[cname] = float(pv)
            if not_ball_p >= 0.62:
                drop_indices.add(bi)
                continue
            if not nn_probs:
                continue
            # Renormalize over valid ball classes and blend 80% neural + 20% optical heuristic
            s_nn = sum(nn_probs.values()) + 1e-9
            nn_norm = {k: v / s_nn for k, v in nn_probs.items()}
            det = balls[bi]
            merged: Dict[str, float] = {}
            all_keys = set(det.class_probs.keys()) | set(nn_norm.keys())
            tot = 0.0
            for k in all_keys:
                val = 0.80 * nn_norm.get(k, 1e-4) + 0.20 * det.class_probs.get(k, 1e-4)
                merged[k] = val
                tot += val
            merged = {k: round(v / tot, 5) for k, v in merged.items()}
            top_c, top_p = _top_class(merged)
            lbl, cat = label_and_category(top_c)
            det.color = top_c
            det.label = lbl
            det.category = cat
            det.class_probs = merged
            det.confidence = round(0.5 * det.confidence + 0.5 * top_p, 3)

        if not drop_indices:
            return balls, apps
        kept_b = [b for i, b in enumerate(balls) if i not in drop_indices]
        kept_a = [a for i, a in enumerate(apps) if i not in drop_indices]
        return kept_b, kept_a


class CustomWarpedYOLODetector:
    """Detect balls and pockets on the rectified table. Supports legacy colour YOLOs."""

    def __init__(self, weights_path: Path, conf_threshold: float = 0.28, *, use_colors: bool = True) -> None:
        self.use_colors = use_colors
        self.color_model: Optional[SnookerColors] = None
        self.pool_model = None
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self._model = None
        self.available: bool = False
        self.is_cuda: bool = False
        self.device_name: str = "CPU"
        self.error: Optional[str] = None
        self.has_pocket_class: bool = False
        self.is_universal_ball_model: bool = False
        self.latest_yolo_pockets: List[Tuple[float, float, float, float]] = []
        self.reload()

    def reload(self) -> bool:
        self._model = None
        self.available = False
        self.has_pocket_class = False
        self.is_universal_ball_model = False
        self.latest_yolo_pockets = []
        self.color_model = None
        self.error = None
        if not self.weights_path.exists():
            return False
        try:
            import torch
            from ultralytics import YOLO

            self.is_cuda = bool(torch.cuda.is_available())
            self.device_name = (
                f"CUDA: {torch.cuda.get_device_name(0)}" if self.is_cuda else "CPU"
            )
            self._model = YOLO(str(self.weights_path))
            names = getattr(self._model, "names", {}) or {}
            lower_names = {str(v).lower() for v in names.values()}
            self.has_pocket_class = any(
                v in ("pocket", "pockets") for v in lower_names
            )
            self.is_universal_ball_model = (
                ("ball" in lower_names or "balls" in lower_names)
                and lower_names.issubset({"ball", "balls", "pocket", "pockets"})
            ) or (len(names) == 1 and "0" in lower_names)
            pool_path = self.weights_path.with_name("pool_colors.npz")
            if self.use_colors and pool_path.exists():
                try:
                    self.pool_model = pool_colors.PoolColors(pool_path)
                except Exception as exc:
                    logging.getLogger(__name__).warning("Using classic pool colours: %s", exc)
            path = self.weights_path.with_name("snooker_colors.npz")
            if (self.is_universal_ball_model and self.use_colors and path.exists()
                    and os.getenv("VISION_SNOOKER_COLORS", "1") != "0"):
                try:
                    self.color_model = SnookerColors(path)
                except Exception as exc:
                    logging.getLogger(__name__).warning("Using classic Snooker colours: %s", exc)
            self.available = True
            return True
        except Exception as exc:
            self.error = str(exc)
            return False

    def detect_warped_with_appearances(
        self,
        warped_frame: np.ndarray,
        calibrator: TableCalibrator,
        hand_mask: Optional[np.ndarray] = None,
        game_mode: GameMode = "snooker",
        lab_frame: Optional[np.ndarray] = None,
    ) -> Tuple[List[DetectedBall], List[BallAppearance]]:
        if not self.available or self._model is None or warped_frame is None:
            return [], []

        config = calibrator.config
        wh, ww = warped_frame.shape[:2]
        names = getattr(self._model, "names", {}) or {}
        is_single_ball_cls = self.is_universal_ball_model
        # For 1-class / 2-class universal ball(+pocket) detector use clean conf directly; for 8-class model fuse split classes
        raw_conf = self.conf_threshold if is_single_ball_cls else min(0.12, self.conf_threshold * 0.5)
        check_dark_pair = game_mode == "snooker" and is_single_ball_cls and self.color_model is not None
        check_stripes = game_mode == "8ball" and is_single_ball_cls and self.pool_model is not None
        if check_stripes:
            raw_conf = min(raw_conf, .005)
        if check_dark_pair:
            raw_conf = min(raw_conf, .12)
        results = self._model.predict(
            warped_frame,
            imgsz=1024,
            conf=raw_conf,
            iou=0.55 if is_single_ball_cls else 0.65,
            verbose=False,
            device=0 if self.is_cuda else "cpu",
        )
        self.latest_yolo_pockets = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return [], []

        # Transfer boxes once, including confidence and class.
        boxes = results[0].boxes.cpu()
        xyxy = boxes.xyxy.numpy()
        confs = boxes.conf.numpy()
        cls_ids = boxes.cls.numpy().astype(int)

        lab_w = lab_frame if lab_frame is not None else cv2.cvtColor(warped_frame, cv2.COLOR_BGR2LAB)
        hsv_w = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2HSV)

        # Group overlapping class predictions belonging to the SAME physical ball (dist < 13.5px)
        order = np.argsort(-confs)
        clusters: List[Dict[str, object]] = []
        m = config.margin
        for idx in order:
            x1, y1, x2, y2 = [float(v) for v in xyxy[idx]]
            conf = float(confs[idx])
            cid = int(cls_ids[idx])
            cname = str(names.get(cid, "")).lower()
            wx = 0.5 * (x1 + x2)
            wy = 0.5 * (y1 + y2)
            if cname in ("pocket", "pockets"):
                if conf >= 0.30:
                    pr = float(np.clip(0.25 * ((x2 - x1) + (y2 - y1)), 14.0, 34.0))
                    self.latest_yolo_pockets.append((wx, wy, pr, conf))
                continue
            if not is_single_ball_cls and cname not in COLORS:
                continue
            rad = float(np.clip(0.25 * ((x2 - x1) + (y2 - y1)), 8.0, 22.0))
            if not (m - 8 <= wx <= ww - m + 8 and m - 8 <= wy <= wh - m + 8):
                # An off-centre table can put a playable lip beyond the nominal margin.
                # Require the centre to be on the cloth side, then still check the drop below.
                if not (game_mode == "snooker" and self.has_pocket_class and conf >= .80
                        and rad >= 13.8 and any(
                            math.hypot(wx - p.x, wy - p.y) <= 2.2 * p.radius
                            and (wx - p.x) * (ww / 2 - p.x) + (wy - p.y) * (wh / 2 - p.y) > 0
                            for p in config.pockets
                        )):
                    continue
            if game_mode == "pyramid":
                # 68mm Russian Pyramid balls stacked in a corner pocket protrude to ~0.95*R,
                # while playable jaw-hanging balls sit at >= 1.0*R (e.g. 18.8px vs 19.9px at R=19.7).
                if any(
                    math.hypot(wx - p.x, wy - p.y)
                    <= (p.radius * 0.97 if self.has_pocket_class else min(18.5, p.radius * 0.92))
                    for p in config.pockets
                ):
                    continue
            else:
                # A full ball on the lip can straddle the drop boundary by 1–2 px
                # as the predicted centre jitters. Keep the inner pocket excluded.
                lip_margin = 2.0 if conf >= 0.72 and rad >= 13.8 else 0.0
                if any(
                    math.hypot(wx - p.x, wy - p.y)
                    <= (p.radius * 0.88 - lip_margin if self.has_pocket_class else min(15.5, p.radius * 0.78))
                    for p in config.pockets
                ):
                    continue
            # Reject tiny, weak half-crescents of already-potted balls peeking from under the pocket rim
            # (real playable lip-hanging balls have r >= 13.8px and YOLO conf >= 0.80).
            if rad < 12.6 and conf < 0.72 and any(
                math.hypot(wx - p.x, wy - p.y) <= p.radius * 1.25
                for p in config.pockets
            ):
                continue

            matched = None
            for cl in clusters:
                if math.hypot(wx - float(cl["x"]), wy - float(cl["y"])) < 13.5:
                    matched = cl
                    break
            if matched is None:
                clusters.append(
                    {
                        "x": wx,
                        "y": wy,
                        "r": rad,
                        "total_conf": conf,
                        "cls_scores": {cname: conf},
                    }
                )
            else:
                cs = matched["cls_scores"]
                assert isinstance(cs, dict)
                prev = float(cs.get(cname, 0.0))
                if conf > prev:
                    cs[cname] = conf
                    matched["total_conf"] = float(sum(cs.values()))

        balls: List[DetectedBall] = []
        apps: List[BallAppearance] = []
        model = self.color_model if game_mode == "snooker" else None
        pool = self.pool_model if game_mode == "8ball" else None
        if game_mode == "8ball":
            clusters = [cl for cl in clusters if not pool_colors.pocket_debris(
                warped_frame, cl["x"], cl["y"], cl["r"], config.pockets)]
            if pool and clusters:
                pool_scores = pool.predict([pool_colors.features(
                    warped_frame, round(cl["x"], 1), round(cl["y"], 1), round(cl["r"], 1))
                    for cl in clusters])
        if model is not None and clusters:
            learned = model.predict([
                crop(warped_frame, round(cl["x"], 1), round(cl["y"], 1), round(cl["r"], 1))
                for cl in clusters
            ])
        for index, cl in enumerate(clusters):
            total_conf = float(cl["total_conf"])
            weak = total_conf < self.conf_threshold
            if weak and check_stripes:
                # A dark stripe can look like two disconnected white caps to YOLO.
                x, y = cl["x"], cl["y"]
                if (not 12 <= cl["r"] <= 19 or any(math.hypot(x-b.x, y-b.y) < 18 for b in balls)
                        or any(math.hypot(x-p.x, y-p.y) < 1.5*p.radius for p in config.pockets)):
                    continue
                patch = cv2.getRectSubPix(warped_frame, (23, 17), (x, y))
                if (np.count_nonzero(patch.min(2) > 130) < 40
                        or np.count_nonzero(patch.max(2) < 52) < 75):
                    continue
            if weak and not (check_dark_pair or check_stripes):
                continue
            wx = float(cl["x"])
            wy = float(cl["y"])
            rad = float(cl["r"])
            cs = cl["cls_scores"]
            assert isinstance(cs, dict)

            ix, iy = int(round(wx)), int(round(wy))
            if hand_mask is not None and 0 <= ix < hand_mask.shape[1] and 0 <= iy < hand_mask.shape[0]:
                if hand_mask[iy, ix] > 0 and total_conf < 0.72:
                    continue

            if weak and check_dark_pair and not any(b.color == "white" and 18 <= math.hypot(b.x-wx, b.y-wy) <= 35 for b in balls):
                continue
            rcx, rcy = calibrator.warped_to_raw(wx, wy)
            rx2, ry2 = calibrator.warped_to_raw(wx + rad, wy)
            raw_r = float(np.clip(math.hypot(rx2 - rcx, ry2 - rcy), 5.0, 32.0))
            app = extract_ball_appearance(
                lab_w,
                hsv_w,
                wx,
                wy,
                rad,
                config,
                is_yolo_cueball=("white" in cs),
                det_conf=min(0.99, total_conf),
            )
            app_probs = score_ball_probs(app, game_mode, config)
            if model is not None:
                probs = {
                    name: (1 - model.mix) * app_probs.get(name, 0.) + model.mix * float(score)
                    for name, score in zip(COLORS, learned[index])
                }
            elif pool is not None:
                probs = pool.blend(app_probs, pool_scores[index])
            elif is_single_ball_cls or game_mode != "snooker":
                probs = app_probs
            else:
                y_sum = max(1e-6, float(sum(cs.values())))
                probs = {}
                tot = 0.0
                for k in COLORS:
                    y_p = float(cs.get(k, 0.0)) / y_sum
                    a_p = float(app_probs.get(k, 1e-4))
                    val = 0.72 * a_p + 0.28 * y_p
                    probs[k] = val
                    tot += val
                probs = {k: round(v / tot, 5) for k, v in probs.items()}
            top_c, top_p = _top_class(probs)
            # When the cue touches a dark ball, compare it to a separately
            # detected black. Keep low-confidence boxes out of normal play.
            if check_dark_pair and top_c == "black" and any(b.color == "black" for b in balls):
                black = next(b for b in balls if b.color == "black")
                if (not any(b.color == "blue" for b in balls)
                        and any(b.color == "white" and 18 <= math.hypot(b.x-wx, b.y-wy) <= 35 for b in balls)):
                    patch = crop(warped_frame, wx, wy, rad)
                    reference = crop(warped_frame, black.x, black.y, black.radius)
                    if (patch[:, :, 0].max() > 55
                            and np.median(patch[:, :, 0]) >= np.median(reference[:, :, 0]) + 9):
                        probs["blue"], probs["black"] = probs["black"], probs["blue"]
                        top_c, top_p = _top_class(probs)
            if weak and check_stripes and (not top_c.startswith("stripe_") or top_p < .12):
                continue
            if weak and check_dark_pair and top_c != "blue":
                continue
            lbl, cat = label_and_category(top_c)
            balls.append(
                DetectedBall(
                    color=top_c,
                    label=lbl,
                    category=cat,
                    confidence=round(min(0.99, 0.45 * min(1.0, total_conf) + 0.55 * top_p), 3),
                    x=round(wx, 1),
                    y=round(wy, 1),
                    radius=round(rad, 1),
                    raw_x=round(rcx, 1),
                    raw_y=round(rcy, 1),
                    raw_radius=round(raw_r, 1),
                    white_ratio=app.white_ratio,
                    is_yolo_cueball=(top_c == "white"),
                    class_probs=probs,
                )
            )
            apps.append(app)
        return balls, apps


class DetectorManager:
    """
    Manages switchable Raw-Frame detection backends so users can compare
    YOLO (GPU/CPU) vs lightweight OpenCV (Raw) live at runtime across all 3 game modes.
    """

    def __init__(self) -> None:
        self.opencv = SnookerBallDetector()
        self.yolo_pool = RawYOLOBallDetector(MODELS_DIR / "yolo_pool.pt", conf_threshold=0.25)
        self.yolo_snooker = RawYOLOBallDetector(MODELS_DIR / "yolo_snooker.pt", conf_threshold=0.25)
        self.custom_yolo_snooker = CustomWarpedYOLODetector(
            MODELS_DIR / "yolo_maxim_snooker.pt", conf_threshold=0.28
        )
        self._pyramid_detector = None
        self.ball_cls_nn = CustomBallClassifierNN(MODELS_DIR / "ball_cls_maxim.pt")
        self.backend: DetectorBackend = (
            "yolo" if self.yolo_pool.available or self.custom_yolo_snooker.available else "opencv_raw"
        )
        self.last_detect_ms: float = 0.0

    def table_detector(self, mode):
        if mode == "pyramid":
            if self._pyramid_detector is None:
                self._pyramid_detector = CustomWarpedYOLODetector(
                    MODELS_DIR / "yolo_pyramid.pt", use_colors=False)
            if self._pyramid_detector.available:
                return self._pyramid_detector
        return self.custom_yolo_snooker

    def set_backend(self, backend: DetectorBackend) -> str:
        if backend == "yolo" and not (self.yolo_pool.available or self.custom_yolo_snooker.available):
            self.yolo_pool._load()
            if not self.yolo_pool.available:
                raise RuntimeError(f"YOLO (Allround) nicht verfügbar: {self.yolo_pool.error}")
        if backend == "yolo_snooker" and not self.yolo_snooker.available:
            self.yolo_snooker._load()
            if not self.yolo_snooker.available:
                raise RuntimeError(f"YOLO (Snooker) nicht verfügbar: {self.yolo_snooker.error}")
        self.backend = backend
        return self.backend

    def status_info(self) -> Dict[str, object]:
        device = (
            (self.custom_yolo_snooker if self.custom_yolo_snooker.available else self.yolo_pool).device_name
            if self.backend == "yolo"
            else (
                self.yolo_snooker.device_name
                if self.backend == "yolo_snooker"
                else "CPU (OpenCV)"
            )
        )
        return {
            "backend": self.backend,
            "device": device,
            "detect_ms": round(self.last_detect_ms, 1),
            "snooker_colors_loaded": self.custom_yolo_snooker.color_model is not None,
            "custom_cls_active": self.ball_cls_nn.available,
            "custom_cls_classes": len(self.ball_cls_nn.classes),
            "custom_yolo_snooker_active": self.custom_yolo_snooker.available,
            "available": {
                "yolo": self.yolo_pool.available or self.custom_yolo_snooker.available,
                "yolo_snooker": self.yolo_snooker.available,
                "opencv_raw": True,
            },
        }

    def detect_raw_with_appearances(
        self,
        raw_frame: np.ndarray,
        calibrator: TableCalibrator,
        game_mode: GameMode = "snooker",
        source_mode: str = "file",
        warped_frame: Optional[np.ndarray] = None,
        hand_mask: Optional[np.ndarray] = None,
        obstructed: bool = False,
        lab_frame: Optional[np.ndarray] = None,
    ) -> Tuple[List[DetectedBall], List[BallAppearance]]:
        t0 = time.perf_counter()
        custom = self.table_detector(game_mode)
        if source_mode == "simulator":
            # Built-in 2D simulator uses crisp synthetic OpenCV circles -> OpenCV Raw detects 100% cleanly!
            balls, apps = self.opencv.detect_raw_with_appearances(raw_frame, calibrator, game_mode)
        elif (
            source_mode in ("stream", "replay")
            and self.backend in ("yolo", "yolo_snooker")
            and warped_frame is not None
            and custom.available
            and (
                game_mode == "snooker"
                or custom.is_universal_ball_model
            )
        ):
            balls, apps = custom.detect_warped_with_appearances(
                warped_frame, calibrator, hand_mask=hand_mask, game_mode=game_mode, lab_frame=lab_frame
            )
        elif self.backend == "yolo" and self.yolo_pool.available:
            balls, apps = self.yolo_pool.detect_raw_with_appearances(
                raw_frame,
                calibrator,
                game_mode,
                warped_frame=warped_frame,
                hand_mask=hand_mask,
                obstructed=obstructed,
            )
        elif self.backend == "yolo_snooker" and self.yolo_snooker.available:
            balls, apps = self.yolo_snooker.detect_raw_with_appearances(
                raw_frame,
                calibrator,
                game_mode,
                warped_frame=warped_frame,
                hand_mask=hand_mask,
                obstructed=obstructed,
            )
        else:
            balls, apps = self.opencv.detect_raw_with_appearances(raw_frame, calibrator, game_mode)

        if (
            source_mode in ("stream", "replay")
            and game_mode == "8ball"
            and warped_frame is not None
            and self.ball_cls_nn.available
        ):
            balls, apps = self.ball_cls_nn.refine_8ball_detections(warped_frame, balls, apps)

        self.last_detect_ms = (time.perf_counter() - t0) * 1000.0
        return balls, apps

    def detect_raw(
        self,
        raw_frame: np.ndarray,
        calibrator: TableCalibrator,
        game_mode: GameMode = "snooker",
        source_mode: str = "file",
        warped_frame: Optional[np.ndarray] = None,
        hand_mask: Optional[np.ndarray] = None,
        obstructed: bool = False,
    ) -> List[DetectedBall]:
        balls, _ = self.detect_raw_with_appearances(
            raw_frame,
            calibrator,
            game_mode,
            source_mode=source_mode,
            warped_frame=warped_frame,
            hand_mask=hand_mask,
            obstructed=obstructed,
        )
        return balls
