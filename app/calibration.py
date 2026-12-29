from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.models import (
    AutoDetectReport,
    CalibrationConfig,
    ColorPrototype,
    POCKET_LABELS_DE,
    PocketZone,
    Point2D,
    TableHealth,
)

WARPED_W = 1000
WARPED_H = 520
MARGIN = 45


def bgr_to_lab_proto(bgr: Tuple[int, int, int]) -> ColorPrototype:
    patch = np.uint8([[list(bgr)]])
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)[0, 0]
    return ColorPrototype(l=float(lab[0]), a=float(lab[1]), b=float(lab[2]))


def label_pockets(zones: List[PocketZone], boxes: List[dict]) -> List[PocketZone]:
    """Reuse the recorded geometry for frames captured with a different camera setup."""
    return [
        zone.model_copy(update={"x": b["x"], "y": b["y"], "radius": b["r"]})
        for zone, b in zip(zones, boxes)
    ]


def default_pockets(
    width: int = WARPED_W, height: int = WARPED_H, margin: int = MARGIN
) -> List[PocketZone]:
    mid_x = width / 2.0
    return [
        PocketZone(
            id="top_left",
            label=POCKET_LABELS_DE["top_left"],
            x=float(margin),
            y=float(margin),
            radius=38.0,
        ),
        PocketZone(
            id="top_middle",
            label=POCKET_LABELS_DE["top_middle"],
            x=float(mid_x),
            y=float(margin - 8),
            radius=36.0,
        ),
        PocketZone(
            id="top_right",
            label=POCKET_LABELS_DE["top_right"],
            x=float(width - margin),
            y=float(margin),
            radius=38.0,
        ),
        PocketZone(
            id="bottom_left",
            label=POCKET_LABELS_DE["bottom_left"],
            x=float(margin),
            y=float(height - margin),
            radius=38.0,
        ),
        PocketZone(
            id="bottom_middle",
            label=POCKET_LABELS_DE["bottom_middle"],
            x=float(mid_x),
            y=float(height - margin + 8),
            radius=36.0,
        ),
        PocketZone(
            id="bottom_right",
            label=POCKET_LABELS_DE["bottom_right"],
            x=float(width - margin),
            y=float(height - margin),
            radius=38.0,
        ),
    ]


def default_ball_colors() -> Dict[str, ColorPrototype]:
    """Realistic default Lab prototypes for standard snooker balls."""
    return {
        "white": bgr_to_lab_proto((240, 242, 244)),
        "red": bgr_to_lab_proto((30, 32, 196)),
        "yellow": bgr_to_lab_proto((24, 212, 238)),
        "green": bgr_to_lab_proto((46, 102, 22)),
        "brown": bgr_to_lab_proto((34, 72, 128)),
        "blue": bgr_to_lab_proto((198, 92, 26)),
        "pink": bgr_to_lab_proto((176, 132, 238)),
        "black": bgr_to_lab_proto((22, 22, 26)),
    }


def default_calibration(frame_w: int = 1280, frame_h: int = 720) -> CalibrationConfig:
    corners = [
        Point2D(x=frame_w * 0.12, y=frame_h * 0.14),
        Point2D(x=frame_w * 0.88, y=frame_h * 0.14),
        Point2D(x=frame_w * 0.88, y=frame_h * 0.86),
        Point2D(x=frame_w * 0.12, y=frame_h * 0.86),
    ]
    return CalibrationConfig(
        corners=corners,
        warped_width=WARPED_W,
        warped_height=WARPED_H,
        margin=MARGIN,
        pockets=default_pockets(),
        baize_lab=bgr_to_lab_proto((58, 148, 68)),
        ball_colors=default_ball_colors(),
        ball_radius_px=15.0,
    )


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


class TableCalibrator:
    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self.storage_path = storage_path
        self.config = default_calibration()
        self._homography: Optional[np.ndarray] = None
        self._inv_homography: Optional[np.ndarray] = None
        self._valid_mask_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._raw_playfield_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
        if storage_path and storage_path.exists():
            self.load()
        else:
            self._rebuild_homography()

    def _dst_corners(self) -> np.ndarray:
        m = float(self.config.margin)
        w = float(self.config.warped_width)
        h = float(self.config.warped_height)
        if self.config.rotate_portrait:
            # 90-degree CCW non-mirrored mapping: vertical/portrait table -> horizontal 1000x520
            return np.array(
                [[m, h - m], [m, m], [w - m, m], [w - m, h - m]],
                dtype=np.float32,
            )
        return np.array(
            [[m, m], [w - m, m], [w - m, h - m], [m, h - m]],
            dtype=np.float32,
        )

    def _rebuild_homography(self) -> None:
        if len(self.config.corners) != 4:
            self._homography = None
            self._inv_homography = None
            return
        src = order_quad_points(
            np.array([[p.x, p.y] for p in self.config.corners], dtype=np.float32)
        )
        dst = self._dst_corners()
        self._homography = cv2.getPerspectiveTransform(src, dst)
        self._inv_homography = cv2.getPerspectiveTransform(dst, src)
        self._valid_mask_cache.clear()
        self._raw_playfield_cache.clear()

    def set_corners(self, corners: List[Point2D], persist: bool = True) -> None:
        if len(corners) != 4:
            raise ValueError("Es werden genau 4 Tischecken benötigt.")
        ordered = order_quad_points(
            np.array([[c.x, c.y] for c in corners], dtype=np.float32)
        )
        self.config.corners = [Point2D(x=float(p[0]), y=float(p[1])) for p in ordered]
        self._rebuild_homography()
        if persist:
            self.save()

    def reset_defaults(self, frame_w: int = 1280, frame_h: int = 720) -> CalibrationConfig:
        self.config = default_calibration(frame_w, frame_h)
        self._rebuild_homography()
        self.save()
        return self.config

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_path.write_text(
            self.config.model_dump_json(indent=2), encoding="utf-8"
        )

    def load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            self._rebuild_homography()
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self.config = CalibrationConfig.model_validate(data)
        except Exception:
            self.config = default_calibration()
        self._rebuild_homography()

    def warp(self, frame: np.ndarray) -> np.ndarray:
        if self._homography is None:
            self._rebuild_homography()
        assert self._homography is not None
        return cv2.warpPerspective(
            frame,
            self._homography,
            (self.config.warped_width, self.config.warped_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def warp_valid_mask(self, frame_shape: Tuple[int, int]) -> np.ndarray:
        """Returns a cached binary mask of which pixels in the warped canvas came from inside the camera frame."""
        if self._homography is None:
            self._rebuild_homography()
        assert self._homography is not None
        key = (int(frame_shape[0]), int(frame_shape[1]))
        cached = self._valid_mask_cache.get(key)
        if cached is not None:
            return cached
        h, w = key
        ones = np.full((h, w), 255, dtype=np.uint8)
        mask = cv2.warpPerspective(
            ones,
            self._homography,
            (self.config.warped_width, self.config.warped_height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        self._valid_mask_cache[key] = mask
        return mask

    def raw_to_warped(self, x: float, y: float) -> Tuple[float, float]:
        if self._homography is None:
            self._rebuild_homography()
        assert self._homography is not None
        pt = np.array([[[x, y]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._homography)[0, 0]
        return float(out[0]), float(out[1])

    def warped_to_raw(self, x: float, y: float) -> Tuple[float, float]:
        if self._inv_homography is None:
            self._rebuild_homography()
        assert self._inv_homography is not None
        pt = np.array([[[x, y]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._inv_homography)[0, 0]
        return float(out[0]), float(out[1])

    def raw_playfield_mask(
        self, frame_shape: Tuple[int, int], inset_px: int = -3, pocket_hole_r: int = 18
    ) -> np.ndarray:
        """
        Projects the inner warped baize mask (minus the 6 static pocket holes) back into
        the raw camera frame so detectors search strictly inside the unwarped table surface
        including balls resting flush against the cushions (`inset_px = -3`).
        """
        if self._inv_homography is None:
            self._rebuild_homography()
        assert self._inv_homography is not None
        h, w = int(frame_shape[0]), int(frame_shape[1])
        key = (h, w, inset_px)
        cached = self._raw_playfield_cache.get(key)
        if cached is not None:
            return cached

        ww, wh = self.config.warped_width, self.config.warped_height
        m = self.config.margin
        x0 = max(2, m + inset_px)
        y0 = max(2, m + inset_px)
        wmask = np.zeros((wh, ww), dtype=np.uint8)
        cv2.rectangle(
            wmask,
            (x0, y0),
            (ww - x0 - 1, wh - y0 - 1),
            255,
            -1,
        )
        for p in self.config.pockets:
            cv2.circle(wmask, (int(round(p.x)), int(round(p.y))), pocket_hole_r, 0, -1)

        raw_mask = cv2.warpPerspective(
            wmask,
            self._inv_homography,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        self._raw_playfield_cache[key] = raw_mask
        return raw_mask

    def expected_raw_ball_radius(self, raw_x: float, raw_y: float) -> float:
        """Estimates expected ball radius in raw pixels at (raw_x, raw_y) using the local homography Jacobian."""
        wx, wy = self.raw_to_warped(raw_x, raw_y)
        r_w = self.config.ball_radius_px
        rx1, ry1 = self.warped_to_raw(wx + r_w, wy)
        rx2, ry2 = self.warped_to_raw(wx, wy + r_w)
        r1 = float(np.hypot(rx1 - raw_x, ry1 - raw_y))
        r2 = float(np.hypot(rx2 - raw_x, ry2 - raw_y))
        return max(5.0, min(42.0, 0.5 * (r1 + r2)))

    def _intersect_lines(
        self, line1: Tuple[float, float, float, float], line2: Tuple[float, float, float, float]
    ) -> Optional[np.ndarray]:
        vx1, vy1, x1, y1 = line1
        vx2, vy2, x2, y2 = line2
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-6:
            return None
        rhs_x = x2 - x1
        rhs_y = y2 - y1
        t = (rhs_x * (-vy2) - rhs_y * (-vx2)) / det
        return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)

    def _fit_quad_from_contour(self, contour: np.ndarray) -> np.ndarray:
        """
        Recovers the exact 4 geometric table corners by fitting 4 straight cushion lines
        directly to the outermost green-baize boundary pixels along each rail's central span.
        Resistant to corner pocket cutouts, middle pocket notches, AND players leaning over a rail.
        """
        pts = contour.reshape(-1, 2).astype(np.float32)
        if len(pts) >= 20:
            x_min, y_min = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            x_max, y_max = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            bw = max(x_max - x_min, 1.0)
            bh = max(y_max - y_min, 1.0)

            # 1) Top & Bottom rails: determine each rail's OWN horizontal span first (handles perspective trapezoids!)
            bins = 32
            top_pts: List[List[float]] = []
            bot_pts: List[List[float]] = []

            top_band = pts[pts[:, 1] <= y_min + bh * 0.14]
            if len(top_band) >= 6:
                tx_min, tx_max = float(np.min(top_band[:, 0])), float(np.max(top_band[:, 0]))
                tbw = max(tx_max - tx_min, 1.0)
                xs_top = np.linspace(tx_min + tbw * 0.14, tx_max - tbw * 0.14, bins + 1)
                for i in range(bins):
                    in_col = pts[(pts[:, 0] >= xs_top[i]) & (pts[:, 0] < xs_top[i + 1])]
                    if len(in_col) == 0:
                        continue
                    y_top = float(np.min(in_col[:, 1]))
                    if y_top <= y_min + bh * 0.16:
                        top_pts.append([float(0.5 * (xs_top[i] + xs_top[i + 1])), y_top])

            bot_band = pts[pts[:, 1] >= y_max - bh * 0.14]
            if len(bot_band) >= 6:
                bx_min, bx_max = float(np.min(bot_band[:, 0])), float(np.max(bot_band[:, 0]))
                bbw = max(bx_max - bx_min, 1.0)
                xs_bot = np.linspace(bx_min + bbw * 0.14, bx_max - bbw * 0.14, bins + 1)
                for i in range(bins):
                    in_col = pts[(pts[:, 0] >= xs_bot[i]) & (pts[:, 0] < xs_bot[i + 1])]
                    if len(in_col) == 0:
                        continue
                    y_bot = float(np.max(in_col[:, 1]))
                    if y_bot >= y_max - bh * 0.16:
                        bot_pts.append([float(0.5 * (xs_bot[i] + xs_bot[i + 1])), y_bot])

            # Keep only the outermost 65% of top/bot samples so an arm dipping inward is discarded cleanly
            if len(top_pts) >= 8:
                arr_t = np.array(top_pts, dtype=np.float32)
                thr_t = float(np.percentile(arr_t[:, 1], 65))
                top_pts = arr_t[arr_t[:, 1] <= thr_t + 3.0].tolist()
            if len(bot_pts) >= 8:
                arr_b = np.array(bot_pts, dtype=np.float32)
                thr_b = float(np.percentile(arr_b[:, 1], 35))
                bot_pts = arr_b[arr_b[:, 1] >= thr_b - 3.0].tolist()

            # 2) Left & Right rails: sample outermost min-x / max-x per y-bin across middle 74% of height
            #    (skipping exact middle 12% around middle pockets if notched!)
            left_pts: List[List[float]] = []
            right_pts: List[List[float]] = []
            ys_side = np.linspace(y_min + bh * 0.12, y_max - bh * 0.12, bins + 1)
            mid_y = 0.5 * (y_min + y_max)
            for i in range(bins):
                yc = float(0.5 * (ys_side[i] + ys_side[i + 1]))
                if abs(yc - mid_y) < bh * 0.08:
                    continue
                in_row = pts[(pts[:, 1] >= ys_side[i]) & (pts[:, 1] < ys_side[i + 1])]
                if len(in_row) == 0:
                    continue
                x_l = float(np.min(in_row[:, 0]))
                x_r = float(np.max(in_row[:, 0]))
                if x_l < x_min + bw * 0.42:
                    left_pts.append([x_l, yc])
                if x_r > x_max - bw * 0.42:
                    right_pts.append([x_r, yc])

            if all(len(lst) >= 6 for lst in (top_pts, bot_pts, left_pts, right_pts)):
                fitted = {}
                for k, lst in (
                    ("top", top_pts),
                    ("bottom", bot_pts),
                    ("left", left_pts),
                    ("right", right_pts),
                ):
                    arr = np.array(lst, dtype=np.float32)
                    vx, vy, x0, y0 = cv2.fitLine(arr, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                    fitted[k] = (float(vx), float(vy), float(x0), float(y0))

                tl = self._intersect_lines(fitted["top"], fitted["left"])
                tr = self._intersect_lines(fitted["top"], fitted["right"])
                br = self._intersect_lines(fitted["bottom"], fitted["right"])
                bl = self._intersect_lines(fitted["bottom"], fitted["left"])
                if all(p is not None for p in (tl, tr, br, bl)):
                    quad = order_quad_points(np.array([tl, tr, br, bl], dtype=np.float32))
                    # Sanity check: fitted corners stay reasonably close to contour bounding box
                    if (
                        np.min(quad[:, 0]) >= x_min - bw * 0.25
                        and np.max(quad[:, 0]) <= x_max + bw * 0.25
                        and np.min(quad[:, 1]) >= y_min - bh * 0.25
                        and np.max(quad[:, 1]) <= y_max + bh * 0.25
                    ):
                        return quad

        # Fallback: polygon approximation or minAreaRect
        hull = cv2.convexHull(contour)
        peri = cv2.arcLength(hull, True)
        for eps_factor in (0.015, 0.02, 0.03, 0.04, 0.05, 0.065, 0.08):
            approx = cv2.approxPolyDP(hull, eps_factor * peri, True)
            if len(approx) == 4:
                return order_quad_points(approx.reshape(4, 2))
        rect = cv2.minAreaRect(hull)
        return order_quad_points(cv2.boxPoints(rect))

    def _is_portrait_table(self, quad: np.ndarray, green_mask: np.ndarray) -> bool:
        """
        Determines whether the table's long rails run vertically (portrait/end-mounted camera,
        like World Snooker TV & end-wall room cams) vs horizontally (side-mounted camera).
        """
        tl, tr, br, bl = quad
        top_w = float(np.linalg.norm(tr - tl))
        bot_w = float(np.linalg.norm(br - bl))
        left_h = float(np.linalg.norm(bl - tl))
        right_h = float(np.linalg.norm(br - tr))
        avg_w = 0.5 * (top_w + bot_w)
        avg_h = 0.5 * (left_h + right_h)

        # Clearly wide horizontal table with mild perspective taper -> landscape
        taper = max(bot_w, top_w) / max(min(bot_w, top_w), 1.0)
        if avg_w > avg_h * 1.48 and taper < 1.18:
            return False
        # Tall or strongly perspective-foreshortened end-view trapezoid -> portrait
        if avg_h >= avg_w * 0.72 and taper >= 1.18:
            return True
        if avg_h > avg_w * 1.05:
            return True

        # Tie-breaker: check which pair of rail midpoints has darker/non-green middle-pocket notches
        h, w = green_mask.shape
        def midpoint_non_green(p1: np.ndarray, p2: np.ndarray) -> float:
            mx, my = int(round((p1[0] + p2[0]) * 0.5)), int(round((p1[1] + p2[1]) * 0.5))
            r = 16
            roi = green_mask[max(0, my - r):min(h, my + r), max(0, mx - r):min(w, mx + r)]
            return 1.0 - float(np.mean(roi > 0)) if roi.size else 0.0

        lr_notch = midpoint_non_green(tl, bl) + midpoint_non_green(tr, br)
        tb_notch = midpoint_non_green(tl, tr) + midpoint_non_green(bl, br)
        return lr_notch > tb_notch + 0.08

    def _inspect_pockets(
        self, frame_shape: Tuple[int, int], warped: np.ndarray
    ) -> Tuple[int, List[str]]:
        valid_mask = self.warp_valid_mask(frame_shape)
        missing: List[str] = []
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        for pocket in self.config.pockets:
            cx, cy = int(round(pocket.x)), int(round(pocket.y))
            r = int(round(pocket.radius * 0.7))
            x1, x2 = max(0, cx - r), min(w, cx + r)
            y1, y2 = max(0, cy - r), min(h, cy + r)
            if x2 <= x1 or y2 <= y1:
                missing.append(pocket.label)
                continue
            valid_roi = valid_mask[y1:y2, x1:x2]
            in_frame_ratio = float(np.mean(valid_roi > 0))
            if in_frame_ratio < 0.72:
                missing.append(pocket.label)
                continue
            # Check the outer rail side of the pocket so black-masked/void regions are flagged as missing
            ox = int(round(pocket.x + (16 if pocket.x > w * 0.6 else (-16 if pocket.x < w * 0.4 else 0))))
            oy = int(round(pocket.y + (16 if pocket.y > h * 0.5 else -16)))
            ox1, ox2 = max(0, ox - 10), min(w, ox + 10)
            oy1, oy2 = max(0, oy - 10), min(h, oy + 10)
            outer_roi = gray[oy1:oy2, ox1:ox2]
            if outer_roi.size == 0 or float(np.mean(outer_roi)) < 8.0:
                missing.append(pocket.label)

        visible = len(self.config.pockets) - len(missing)
        return visible, missing

    def refine_pockets_from_warped(self, warped: np.ndarray) -> None:
        """
        Automatically centers all 6 pocket zones onto the real dark circular pocket cavities
        in the warped table image whenever Auto-Detect or manual 4-corner calibration runs.
        Prevents pockets from ever staying misaligned after camera or corner adjustments!
        """
        h, w = warped.shape[:2]
        m = self.config.margin
        if h < m * 3 or w < m * 3:
            return
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        dark_score = np.clip((72.0 - L) / 72.0, 0.0, 1.0)
        is_red = np.clip((A - 148.0) / 25.0, 0.0, 1.0)
        is_green = ((A < 123.0) & (L > 40.0)).astype(np.float32)
        is_wood = ((L > 52.0) & (B > 148.0) & (A > 136.0)).astype(np.float32)
        score_map = dark_score * (1.0 - is_red) * (1.0 - 0.85 * is_green) * (1.0 - 0.9 * is_wood)
        r = 19
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        kern = ((xx * xx + yy * yy) <= r * r).astype(np.float32)
        kern /= float(kern.sum())
        conv = cv2.filter2D(score_map, cv2.CV_32F, kern, borderType=cv2.BORDER_CONSTANT)

        boxes = {
            "top_left": (m + 4.0, m + 2.0, max(0, m - 6), min(w, m + 36), max(0, m - 8), min(h, m + 26)),
            "top_middle": (w / 2.0, m - 3.0, max(0, int(w / 2) - 32), min(w, int(w / 2) + 32), max(0, m - 20), min(h, m + 10)),
            "top_right": (w - m - 4.0, m + 2.0, max(0, w - m - 36), min(w, w - m + 6), max(0, m - 8), min(h, m + 26)),
            "bottom_left": (m + 4.0, h - m - 2.0, max(0, m - 6), min(w, m + 36), max(0, h - m - 26), min(h, h - m + 8)),
            "bottom_middle": (w / 2.0, h - m + 3.0, max(0, int(w / 2) - 32), min(w, int(w / 2) + 32), max(0, h - m - 10), min(h, h - m + 20)),
            "bottom_right": (w - m - 4.0, h - m - 2.0, max(0, w - m - 36), min(w, w - m + 6), max(0, h - m - 26), min(h, h - m + 8)),
        }
        for p in self.config.pockets:
            spec = boxes.get(p.id)
            if not spec:
                continue
            nx, ny, x0, x1, y0, y1 = spec
            if x1 <= x0 or y1 <= y0:
                continue
            roi = conv[y0:y1, x0:x1]
            ry, rx = np.mgrid[y0:y1, x0:x1]
            best_map = roi - 0.0025 * np.hypot(rx - nx, ry - ny)
            idx = int(np.argmax(best_map))
            by, bx = divmod(idx, roi.shape[1])
            peak = float(roi[by, bx])
            if peak >= 0.05:
                p.x = round(float(x0 + bx), 1)
                p.y = round(float(y0 + by), 1)
            else:
                p.x = round(float(nx), 1)
                p.y = round(float(ny), 1)

    def auto_detect_table(self, frame: np.ndarray, persist: bool = True) -> AutoDetectReport:
        """Automatically detects the green baize, 4 table corners, baize color, and verifies all 6 pockets."""
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Primary pass: saturated tournament/club green baize (S>=75, V>=40 cleanly rejects dark background walls)
        lower_green = np.array([32, 75, 40], dtype=np.uint8)
        upper_green = np.array([96, 255, 240], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_green, upper_green)

        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_area = max((cv2.contourArea(c) for c in contours), default=0.0)

        # Dark home tables can be almost neutral under automatic white balance.
        # Look for the full cloth even if a small, more saturated patch was found.
        if best_area < 0.30 * h * w:
            blue, green, red = cv2.split(cv2.GaussianBlur(frame, (13, 13), 0).astype(np.int16))
            matte = ((green >= red - 3) & (green >= blue - 5) & (green > 21) & (green < 236))
            matte_mask = cv2.morphologyEx(matte.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel_close)
            matte_mask = cv2.morphologyEx(matte_mask, cv2.MORPH_OPEN, kernel_open)
            candidates, _ = cv2.findContours(matte_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if candidates:
                cloth = max(candidates, key=cv2.contourArea)
                area = cv2.contourArea(cloth)
                (_, _), (cw, ch), _ = cv2.minAreaRect(cloth)
                aspect = max(cw, ch) / max(1., min(cw, ch))
                if (area > max(best_area, .3 * h * w) and 1.45 <= aspect <= 2.6
                        and area > .75 * cw * ch and np.median((green - red)[matte]) > 0):
                    mask, contours = matte_mask, [cloth]
        if not contours:
            return AutoDetectReport(
                success=False,
                status="error",
                message="Kein grünes Billardtuch erkannt – Bildausschnitt oder Licht prüfen.",
                corners_found=0,
                pockets_visible=0,
                missing_pockets=[p.label for p in self.config.pockets],
                confidence=0.0,
            )

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        area_ratio = area / float(h * w)
        if area_ratio < 0.15:
            return AutoDetectReport(
                success=False,
                status="error",
                message="Billardtisch im Bild zu klein oder nicht eindeutig sichtbar.",
                corners_found=0,
                pockets_visible=0,
                missing_pockets=[p.label for p in self.config.pockets],
                confidence=round(area_ratio, 3),
            )

        quad = self._fit_quad_from_contour(largest)
        corners = [Point2D(x=float(p[0]), y=float(p[1])) for p in quad]

        # Check whether corners sit dangerously close to raw camera edges
        border_pad = 8.0
        clipped_corners = sum(
            1
            for p in corners
            if p.x <= border_pad
            or p.x >= w - border_pad
            or p.y <= border_pad
            or p.y >= h - border_pad
        )

        # Auto-detect whether table is oriented vertically (end-view) vs horizontally (side-view)
        self.config.rotate_portrait = self._is_portrait_table(quad, mask)

        # Apply corners & update homography
        self.set_corners(corners, persist=False)
        warped = self.warp(frame)

        # Sample true median baize color in CIE-Lab from the clean green interior
        self._update_baize_lab(warped)

        # Auto-center all 6 pockets onto the actual dark pocket holes on real camera tables
        # (synthetic simulator frames already match exact nominal geometry)
        if self.config.baize_lab.a >= 100.0:
            self.refine_pockets_from_warped(warped)

        # Verify all 6 pockets
        pockets_visible, missing_pockets = self._inspect_pockets(frame.shape, warped)

        # Compute confidence based on contour solidity & pocket visibility
        quad_area = cv2.contourArea(quad.reshape(-1, 1, 2))
        solidity = min(1.0, area / max(quad_area, 1.0))
        confidence = round(float(solidity * (pockets_visible / 6.0)), 3)

        if persist:
            self.save()

        if pockets_visible < 6 or clipped_corners > 0:
            missing_txt = ", ".join(missing_pockets) if missing_pockets else "Randbereich knapp"
            return AutoDetectReport(
                success=True,
                status="warning",
                message=(
                    f"Nur {pockets_visible}/6 Taschen sauber sichtbar ({missing_txt}) – "
                    "Kamera etwas höher/weiter weg oder Ecken kurz nachziehen."
                ),
                corners_found=4 - clipped_corners,
                pockets_visible=pockets_visible,
                missing_pockets=missing_pockets,
                confidence=confidence,
                corners=corners,
            )

        return AutoDetectReport(
            success=True,
            status="ok",
            message=f"Tisch & alle 6/6 Taschen automatisch erkannt ({int(confidence * 100)}%).",
            corners_found=4,
            pockets_visible=6,
            missing_pockets=[],
            confidence=confidence,
            corners=corners,
        )

    def _update_baize_lab(self, warped: np.ndarray) -> None:
        m = self.config.margin + 25
        roi = warped[
            m : self.config.warped_height - m, m : self.config.warped_width - m
        ]
        if roi.size == 0:
            return
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        green_mask = cv2.inRange(
            hsv,
            np.array([32, 35, 35], dtype=np.uint8),
            np.array([96, 255, 235], dtype=np.uint8),
        )
        green_pixels = lab[green_mask > 0]
        if len(green_pixels) <= 200:
            matte_mask = cv2.inRange(
                hsv,
                np.array([40, 14, 40], dtype=np.uint8),
                np.array([98, 130, 230], dtype=np.uint8),
            ) & ((lab[:, :, 1] <= 124).astype(np.uint8) * 255)
            green_pixels = lab[matte_mask > 0]
        if len(green_pixels) > 200:
            med = np.median(green_pixels, axis=0)
            self.config.baize_lab = ColorPrototype(
                l=float(med[0]), a=float(med[1]), b=float(med[2])
            )

    def sample_color_at(
        self, warped: np.ndarray, x: float, y: float, target: str
    ) -> ColorPrototype:
        """1-click color pipette on warped frame for 'baize' or any snooker ball color."""
        h, w = warped.shape[:2]
        cx, cy = int(round(x)), int(round(y))
        r = 8 if target != "baize" else 16
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        pixels = lab[mask > 0]
        if len(pixels) == 0:
            raise ValueError("Punkt liegt außerhalb des Bildes.")

        # Exclude harsh white specular highlight pixels for non-white colors
        if target not in ("white", "baize"):
            chroma = np.hypot(pixels[:, 1].astype(np.float32) - 128.0, pixels[:, 2].astype(np.float32) - 128.0)
            non_glare = pixels[(pixels[:, 0] < 225) | (chroma > 18.0)]
            if len(non_glare) >= 8:
                pixels = non_glare

        med = np.median(pixels, axis=0)
        proto = ColorPrototype(l=float(med[0]), a=float(med[1]), b=float(med[2]))
        if target == "baize":
            self.config.baize_lab = proto
        elif target in self.config.ball_colors:
            self.config.ball_colors[target] = proto
            if target not in self.config.custom_colors:
                self.config.custom_colors.append(target)
        else:
            raise ValueError(f"Unbekannte Zielfarbe: {target}")
        self.save()
        return proto

    def filter_pool_rails(self, mask):
        """Remove long, narrow side rails without erasing a hand crossing the rail."""
        if mask is None or len(self.config.pockets) != 6:
            return mask
        h, w = mask.shape
        xs = sorted(p.x for p in self.config.pockets)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = mask
        for contour in contours:
            x, _, width, height = cv2.boundingRect(contour)
            if height < .55*h or width > .05*w:
                continue
            if x+width <= xs[1]+.012*w or x >= xs[-2]-.012*w:
                if result is mask:
                    result = mask.copy()
                cv2.drawContours(result, [contour], -1, 0, cv2.FILLED)
        return result

    def detect_hand_mask(
        self, raw_shape: Tuple[int, int], warped: np.ndarray, lab_frame: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, bool]:
        """
        Detects border-touching human hand/arm blobs on the warped table while cleanly
        ignoring:
          - Interior ball clusters (e.g. 15 touching Snooker reds don't touch the rail border)
          - Thin cue sticks (erased by 29x29 morphological opening)
          - Dark green cushion shadows (tested in CIE-Lab chroma distance, not lightness!)
        Returns `(full_warped_hand_mask, hand_detected)`.
        """
        h, w = warped.shape[:2]
        full_mask = np.zeros((h, w), dtype=np.uint8)
        m = self.config.margin + 18
        if h <= 2 * m or w <= 2 * m:
            return full_mask, False

        inner = warped[m : h - m, m : w - m]
        valid = self.warp_valid_mask(raw_shape)[m : h - m, m : w - m].copy()
        for p in self.config.pockets:
            cv2.circle(
                valid,
                (int(round(p.x - m)), int(round(p.y - m))),
                int(round(p.radius + 10)),
                0,
                -1,
            )
        lab = (cv2.cvtColor(inner, cv2.COLOR_BGR2LAB) if lab_frame is None
               else lab_frame[m:-m, m:-m]).astype(np.float32)
        b = self.config.baize_lab
        chroma_d = cv2.magnitude(lab[:, :, 1] - b.a, lab[:, :, 2] - b.b)
        if b.a >= 104.0:
            # Matte living-room baize: scale dark-sleeve & pale-hand L thresholds relative to
            # current baize brightness b.l so lower camera exposures (b.l ~ 66, where static
            # corner rail/lamp shadows reach L~16..35) NEVER create a permanent false hand_mask!
            dark_sleeve_l = 12.0 if float(b.l) < 85.0 else min(85.0, float(b.l) - 26.0)
            # Patterned sweaters (white/grey knit stripes) sit at L~126..150 with neutral chroma -> catch them too!
            bright_hand_l = max(126.0, min(185.0, float(b.l) + 44.0))
            min_non_green_a = max(125.0, float(b.a) + 5.0)
            non_green = (
                (
                    (chroma_d >= 18.0)
                    | ((lab[:, :, 0] < dark_sleeve_l) & (lab[:, :, 1] >= min_non_green_a))
                    | ((lab[:, :, 0] > bright_hand_l) & (lab[:, :, 1] >= min_non_green_a))
                )
                & (valid > 0)
            ).astype(np.uint8) * 255
            open_sz = 23
            min_area = 1400
            min_dim = 24
        else:
            non_green = (((chroma_d >= 20.0) | (lab[:, :, 0] < 38.0)) & (valid > 0)).astype(np.uint8) * 255
            open_sz = 29
            min_area = 2200
            min_dim = 28

        # Run morphology at half resolution. All thresholds below are in
        # original table pixels and the resulting mask is restored exactly.
        small = non_green[::2, ::2]
        if b.a >= 104.0:
            # Bridge thin black/white knit-sweater stripes into one solid arm blob before opening,
            # so striped sleeves are no longer shredded away (balls stay separate: gap > 7px).
            small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            size = 9
            min_area = 1200
            min_dim = 20
        else:
            size = (open_sz // 2) | 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        opened = cv2.morphologyEx(small, cv2.MORPH_OPEN, k)
        ih, iw = opened.shape
        num, labels, stats, _ = cv2.connectedComponentsWithStats(opened)

        found = False
        inner_hand = np.zeros((ih, iw), dtype=np.uint8)
        border_stubs: List[Tuple[int, int, int, int, int]] = []
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            touches = x <= 3 or y <= 3 or x + bw >= iw - 4 or y + bh >= ih - 4
            if touches and area * 4 >= min_area and min(bw, bh) * 2 >= min_dim:
                inner_hand[labels == i] = 255
                found = True
            elif touches and area * 4 >= 300:
                border_stubs.append((i, int(x), int(y), int(bw), int(bh)))

        # Bridge a wrist/watchband gap: if a sleeve stub touches the rail directly adjacent
        # (<= 24 px) to a large interior hand blob, include both as one arm/hand!
        if border_stubs:
            for i in range(1, num):
                x, y, bw, bh, area = stats[i]
                touches = x <= 3 or y <= 3 or x + bw >= iw - 4 or y + bh >= ih - 4
                if touches or area * 4 < min_area or min(bw, bh) * 2 < min_dim or max(bw, bh) * 2 < 60:
                    continue
                for si, sx, sy, sbw, sbh in border_stubs:
                    dx = max(0, max(x - (sx + sbw), sx - (x + bw)))
                    dy = max(0, max(y - (sy + sbh), sy - (y + bh)))
                    if dx <= 12 and dy <= 12:
                        inner_hand[labels == i] = 255
                        inner_hand[labels == si] = 255
                        found = True
                        break

        if found:
            # Dilate slightly so a ball carried/nudged right by fingertips counts as touching the hand
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            inner_hand = cv2.dilate(inner_hand, kernel)
            full_mask[m:h-m, m:w-m] = cv2.resize(
                inner_hand, (w-2*m, h-2*m), interpolation=cv2.INTER_NEAREST)
        return full_mask, found

    def check_live_health(
        self,
        raw_shape: Tuple[int, int],
        warped: np.ndarray,
        hand_detected: Optional[bool] = None,
        lab_frame: Optional[np.ndarray] = None,
    ) -> TableHealth:
        """Evaluates live camera/table health without spamming popups."""
        visible_pockets, missing = self._inspect_pockets(raw_shape, warped)

        # Measure how much of the inner playfield still looks like green baize
        m = self.config.margin + 12
        inner = warped[
            m : self.config.warped_height - m, m : self.config.warped_width - m
        ]
        # Health is an area statistic. Sampling every fourth pixel suffices.
        sample = (cv2.cvtColor(inner, cv2.COLOR_BGR2LAB) if lab_frame is None
                  else lab_frame[m:-m, m:-m])[::4, ::4].astype(np.float32)
        b = self.config.baize_lab
        dist_sq = (0.5 * (sample[:, :, 0] - b.l) ** 2
                   + 1.2 * (sample[:, :, 1] - b.a) ** 2
                   + 1.2 * (sample[:, :, 2] - b.b) ** 2)
        baize_coverage = float(np.mean(dist_sq < 38.0 ** 2))
        if hand_detected is None:
            _, hand_detected = self.detect_hand_mask(raw_shape, warped)

        # Normal snooker rack with 22 balls covers ~4-7% of table; >24% non-baize indicates heavy arm/body obstruction
        obstructed = baize_coverage < 0.76

        if visible_pockets < 6:
            return TableHealth(
                level="error",
                message=f"Nur {visible_pockets}/6 Taschen sichtbar ({', '.join(missing)})",
                visible_pockets=visible_pockets,
                missing_pockets=missing,
                obstructed=obstructed,
                hand_detected=hand_detected,
                baize_coverage=round(baize_coverage, 3),
            )
        if baize_coverage < 0.45:
            return TableHealth(
                level="error",
                message="Tisch verdeckt oder Kamera verrutscht – bitte kurz prüfen",
                visible_pockets=visible_pockets,
                missing_pockets=[],
                obstructed=True,
                hand_detected=True,
                baize_coverage=round(baize_coverage, 3),
            )
        if obstructed:
            return TableHealth(
                level="warning",
                message="Arm/Hindernis über dem Tisch – warte auf freies Bild",
                visible_pockets=visible_pockets,
                missing_pockets=[],
                obstructed=True,
                hand_detected=True,
                baize_coverage=round(baize_coverage, 3),
            )
        return TableHealth(
            level="ok",
            message="Tisch & 6/6 Taschen OK",
            visible_pockets=6,
            missing_pockets=[],
            obstructed=False,
            hand_detected=hand_detected,
            baize_coverage=round(baize_coverage, 3),
        )
