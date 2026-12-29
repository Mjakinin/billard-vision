from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.calibration import MARGIN, WARPED_H, WARPED_W, default_pockets
from app.models import BallColor, GameMode, PocketId

# Realistic BGR colors for simulated Snooker, 8-Ball Pool, and Russian Pyramid balls
SIM_BALL_BGR: Dict[str, Tuple[int, int, int]] = {
    "white": (240, 242, 244),
    "red": (30, 32, 196),
    "yellow": (24, 212, 238),
    "green": (46, 102, 22),
    "brown": (34, 72, 128),
    "blue": (198, 92, 26),
    "pink": (176, 132, 238),
    "black": (22, 22, 26),
    # 8-Ball Pool colors
    "solid_1": (24, 212, 238),
    "solid_2": (205, 92, 26),
    "solid_3": (32, 32, 204),
    "solid_4": (162, 46, 124),
    "solid_5": (24, 125, 238),
    "solid_6": (46, 118, 28),
    "solid_7": (36, 56, 118),
    "eight_8": (22, 22, 26),
    "stripe_9": (24, 212, 238),
    "stripe_10": (205, 92, 26),
    "stripe_11": (32, 32, 204),
    "stripe_12": (162, 46, 124),
    "stripe_13": (24, 125, 238),
    "stripe_14": (46, 118, 28),
    "stripe_15": (36, 56, 118),
    # Russian Pyramid
    "pyramid_white": (240, 242, 244),
    "pyramid_cue": (24, 212, 238),
}


@dataclass
class SimBall:
    ball_id: int
    color: BallColor
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 15.0
    active: bool = True


class SnookerSimulator:
    """
    Generates realistic 1280x720 overhead-tilted Snooker camera frames
    with 2D physics, lighting vignette, 3D ball shading, specular highlights,
    and deterministic demo shots so the full OpenCV pipeline can be tested
    without a physical table.
    """

    def __init__(self, frame_w: int = 1280, frame_h: int = 720) -> None:
        self.frame_w = frame_w
        self.frame_h = frame_h
        self._lock = threading.Lock()
        self.pockets = default_pockets(WARPED_W, WARPED_H, MARGIN)
        self.balls: List[SimBall] = []
        self.rack_mode: GameMode = "snooker"
        self._pending_respot_white_at: Optional[float] = None
        self._obstruction_until: float = 0.0
        self._last_step_ts = time.perf_counter()

        # Subtle realistic overhead perspective (camera slightly angled from bottom)
        self._src_quad = np.array(
            [[0, 0], [WARPED_W, 0], [WARPED_W, WARPED_H], [0, WARPED_H]],
            dtype=np.float32,
        )
        self._dst_quad = np.array(
            [
                [frame_w * 0.11, frame_h * 0.10],
                [frame_w * 0.89, frame_h * 0.11],
                [frame_w * 0.93, frame_h * 0.90],
                [frame_w * 0.07, frame_h * 0.89],
            ],
            dtype=np.float32,
        )
        self._to_camera_H = cv2.getPerspectiveTransform(self._src_quad, self._dst_quad)
        self._camera_mask = cv2.warpPerspective(
            np.full((WARPED_H, WARPED_W), 255, dtype=np.uint8),
            self._to_camera_H,
            (self.frame_w, self.frame_h),
            flags=cv2.INTER_NEAREST,
        ) > 0

        # Pre-render static table base (rails, baize gradient, markings, 6 pockets)
        self._table_base = self._build_table_base()
        self._room_bg = self._build_room_bg()
        self.reset_rack()

    def _build_room_bg(self) -> np.ndarray:
        bg = np.full((self.frame_h, self.frame_w, 3), (26, 24, 22), dtype=np.uint8)
        # Subtle dark floor grain
        rng = np.random.default_rng(42)
        noise = rng.integers(-4, 5, size=(self.frame_h, self.frame_w, 1), dtype=np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return bg

    def _build_table_base(self) -> np.ndarray:
        canvas = np.zeros((WARPED_H, WARPED_W, 3), dtype=np.uint8)
        # Wooden mahogany frame
        canvas[:, :] = (32, 52, 88)
        cv2.rectangle(canvas, (8, 8), (WARPED_W - 9, WARPED_H - 9), (44, 72, 118), 6)

        # Green baize with realistic subtle overhead lamp vignette
        yy, xx = np.mgrid[0:WARPED_H, 0:WARPED_W].astype(np.float32)
        dx = (xx - WARPED_W / 2.0) / (WARPED_W * 0.6)
        dy = (yy - WARPED_H / 2.0) / (WARPED_H * 0.6)
        vignette = np.clip(1.06 - 0.16 * (dx * dx + dy * dy), 0.86, 1.06)

        baize = np.zeros((WARPED_H, WARPED_W, 3), dtype=np.float32)
        baize[:, :, 0] = 58.0 * vignette  # B
        baize[:, :, 1] = 148.0 * vignette  # G
        baize[:, :, 2] = 68.0 * vignette  # R
        rng = np.random.default_rng(7)
        baize += rng.normal(0, 1.6, size=baize.shape)
        baize_u8 = np.clip(baize, 0, 255).astype(np.uint8)

        m = MARGIN
        canvas[m : WARPED_H - m, m : WARPED_W - m] = baize_u8[
            m : WARPED_H - m, m : WARPED_W - m
        ]

        # Subtle cushion edge shadow
        cv2.rectangle(canvas, (m, m), (WARPED_W - m, WARPED_H - m), (38, 108, 46), 3)

        # Baulk line & D-arc (classic snooker markings, subtle white)
        baulk_x = int(m + (WARPED_W - 2 * m) * 0.21)
        mid_y = WARPED_H // 2
        cv2.line(canvas, (baulk_x, m + 4), (baulk_x, WARPED_H - m - 4), (95, 175, 105), 1)
        cv2.ellipse(
            canvas,
            (baulk_x, mid_y),
            (62, 62),
            0,
            90,
            270,
            (95, 175, 105),
            1,
            cv2.LINE_AA,
        )

        # Draw 6 dark pocket cutouts + brass trim
        for pocket in self.pockets:
            px, py = int(round(pocket.x)), int(round(pocket.y))
            cv2.circle(canvas, (px, py), 27, (40, 118, 155), 3, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 24, (14, 16, 16), -1, cv2.LINE_AA)

        return canvas

    def reset_rack(self, mode: Optional[GameMode] = None) -> None:
        with self._lock:
            if mode is not None:
                self.rack_mode = mode
            m = MARGIN
            pw = WARPED_W - 2 * m
            ph = WARPED_H - 2 * m
            baulk_x = m + pw * 0.21
            mid_y = WARPED_H / 2.0

            if self.rack_mode == "8ball":
                # Spread 8-Ball Pool rack (all 16 unique numbered balls: 1-7 solid, 8 black, 9-15 stripe, white)
                coords = [
                    ("white", m + pw * 0.18, mid_y),
                    ("solid_1", m + pw * 0.30, m + ph * 0.22),
                    ("solid_2", m + pw * 0.40, m + ph * 0.78),
                    ("solid_3", m + pw * 0.50, m + ph * 0.20),
                    ("solid_4", m + pw * 0.58, m + ph * 0.80),
                    ("solid_5", m + pw * 0.68, m + ph * 0.24),
                    ("solid_6", m + pw * 0.78, m + ph * 0.76),
                    ("solid_7", m + pw * 0.86, m + ph * 0.22),
                    ("eight_8", m + pw * 0.52, mid_y),
                    ("stripe_9", m + pw * 0.30, m + ph * 0.78),
                    ("stripe_10", m + pw * 0.42, m + ph * 0.25),
                    ("stripe_11", m + pw * 0.52, m + ph * 0.75),
                    ("stripe_12", m + pw * 0.64, m + ph * 0.45),
                    ("stripe_13", m + pw * 0.74, m + ph * 0.48),
                    ("stripe_14", m + pw * 0.84, m + ph * 0.52),
                    ("stripe_15", m + pw * 0.86, m + ph * 0.78),
                ]
                balls = [SimBall(i + 1, col, x, y) for i, (col, x, y) in enumerate(coords)]
            elif self.rack_mode == "pyramid":
                # Russian Pyramid rack (15 white object balls + 1 yellow cue ball)
                balls = [SimBall(1, "pyramid_cue", m + pw * 0.20, mid_y)]
                red_start_x = m + pw * 0.64
                spacing = 38.0
                bid = 2
                for col in range(5):
                    for row in range(col + 1):
                        rx = red_start_x + col * (spacing * 0.87)
                        ry = mid_y + (row - col / 2.0) * spacing
                        balls.append(SimBall(bid, "pyramid_white", rx, ry))
                        bid += 1
            else:
                balls = [
                    # Cue ball in D
                    SimBall(1, "white", baulk_x - 35, mid_y - 24),
                    # Baulk colors (Yellow, Brown, Green)
                    SimBall(2, "yellow", baulk_x, mid_y + 62),
                    SimBall(3, "brown", baulk_x, mid_y),
                    SimBall(4, "green", baulk_x, mid_y - 62),
                    # Center Blue
                    SimBall(5, "blue", m + pw * 0.50, mid_y),
                    # Pink
                    SimBall(6, "pink", m + pw * 0.69, mid_y),
                    # Black
                    SimBall(7, "black", m + pw * 0.92, mid_y),
                ]

                # 10 spread-out & triangle reds so shots look authentic and visually clear
                red_start_x = m + pw * 0.75
                spacing = 34.0
                bid = 8
                for col in range(4):
                    for row in range(col + 1):
                        rx = red_start_x + col * (spacing * 0.87)
                        ry = mid_y + (row - col / 2.0) * spacing
                        balls.append(SimBall(bid, "red", rx, ry))
                        bid += 1

                # Two loose practice reds near middle/left pockets for clean demo shots
                balls.append(SimBall(bid, "red", m + pw * 0.16, m + ph * 0.20))
                balls.append(SimBall(bid + 1, "red", m + pw * 0.56, m + ph * 0.80))

            self.balls = balls
            self._pending_respot_white_at = None
            self._obstruction_until = 0.0
            self._last_step_ts = time.perf_counter()

    def _find_pocket(self, pocket_id: str):
        for p in self.pockets:
            if p.id == pocket_id:
                return p
        return self.pockets[0]

    def _ensure_ball_available(self, color: BallColor) -> SimBall:
        candidates = [b for b in self.balls if b.active and b.color == color]
        if candidates:
            return candidates[0]
        # Re-place the color if already potted so demo triggers always work
        new_id = max((b.ball_id for b in self.balls), default=0) + 1
        ball = SimBall(new_id, color, WARPED_W * 0.55, WARPED_H * 0.48)
        self.balls.append(ball)
        return ball

    def shoot_pot(self, color: BallColor, pocket_id: PocketId = "top_left") -> dict:
        """Triggers a realistic shot potting a ball of `color` into `pocket_id`."""
        with self._lock:
            pocket = self._find_pocket(pocket_id)
            candidates = [b for b in self.balls if b.active and b.color == color]
            if not candidates:
                target = self._ensure_ball_available(color)
            else:
                # Pick the ball of that color closest to the requested pocket
                target = min(
                    candidates,
                    key=lambda b: math.hypot(b.x - pocket.x, b.y - pocket.y),
                )

            # Give target a crisp velocity straight toward the pocket mouth
            dx = pocket.x - target.x
            dy = pocket.y - target.y
            dist = max(math.hypot(dx, dy), 1.0)
            speed = max(460.0, min(780.0, dist * 1.45 + 240.0))
            target.vx = (dx / dist) * speed
            target.vy = (dy / dist) * speed

            # Clear any non-target balls out of the direct shot corridor so demo shots cleanly reach the pocket
            ux, uy = dx / dist, dy / dist
            for other in self.balls:
                if not other.active or other.ball_id == target.ball_id:
                    continue
                ox, oy = other.x - target.x, other.y - target.y
                proj = ox * ux + oy * uy
                if -20.0 < proj < dist + 20.0:
                    perp = abs(-ox * uy + oy * ux)
                    if perp < 46.0:
                        sign = 1.0 if (-ox * uy + oy * ux) >= 0 else -1.0
                        push = 68.0 - perp
                        other.x = float(np.clip(other.x - uy * sign * push, MARGIN + 26, WARPED_W - MARGIN - 26))
                        other.y = float(np.clip(other.y + ux * sign * push, MARGIN + 26, WARPED_H - MARGIN - 26))

            # Also give the cue ball a realistic gentle follow/roll (away from pockets)
            cue = next((b for b in self.balls if b.active and b.color == "white"), None)
            if cue and target.color != "white":
                cue_dx = WARPED_W * 0.5 - cue.x
                cue_dy = WARPED_H * 0.5 - cue.y
                cue_d = max(math.hypot(cue_dx, cue_dy), 1.0)
                cue.vx = (cue_dx / cue_d) * 140.0
                cue.vy = (cue_dy / cue_d) * 140.0

            return {"action": "pot", "color": color, "pocket": pocket_id}

    def shoot_miss(self) -> dict:
        """Triggers a cue-ball cushion bounce shot with no balls potted."""
        with self._lock:
            cue = self._ensure_ball_available("white")
            # Aim toward center of opposite long rail so it bounces cleanly away from pockets
            target_x = WARPED_W * 0.34 if cue.x > WARPED_W * 0.5 else WARPED_W * 0.66
            target_y = MARGIN + 28.0 if cue.y > WARPED_H * 0.5 else WARPED_H - MARGIN - 28.0
            dx = target_x - cue.x
            dy = target_y - cue.y
            dist = max(math.hypot(dx, dy), 1.0)
            cue.vx = (dx / dist) * 320.0
            cue.vy = (dy / dist) * 320.0
            return {"action": "miss"}

    def shoot_foul_white(self, pocket_id: PocketId = "bottom_left") -> dict:
        """Pots the white cue ball into a pocket to trigger a foul."""
        return self.shoot_pot("white", pocket_id)

    def shoot_double_pot(self) -> dict:
        """Pots a red into top_left and yellow into bottom_left in the same shot."""
        self.shoot_pot("red", "top_left")
        self.shoot_pot("yellow", "bottom_left")
        return {"action": "double_pot", "colors": ["red", "yellow"]}

    def trigger_obstruction(self, duration_sec: float = 2.5) -> dict:
        with self._lock:
            self._obstruction_until = time.perf_counter() + duration_sec
            return {"action": "obstruction", "duration_sec": duration_sec}

    def is_moving(self) -> bool:
        with self._lock:
            return any(
                b.active and (abs(b.vx) > 2.0 or abs(b.vy) > 2.0)
                for b in self.balls
            )

    def step(self, dt: Optional[float] = None) -> None:
        now = time.perf_counter()
        if dt is None:
            dt = min(0.05, max(0.005, now - self._last_step_ts))
        self._last_step_ts = now

        with self._lock:
            substeps = 3
            sub_dt = dt / substeps
            min_x = MARGIN + 15.0
            max_x = WARPED_W - MARGIN - 15.0
            min_y = MARGIN + 15.0
            max_y = WARPED_H - MARGIN - 15.0

            for _ in range(substeps):
                for b in self.balls:
                    if not b.active:
                        continue
                    b.x += b.vx * sub_dt
                    b.y += b.vy * sub_dt

                    # Rolling friction
                    speed = math.hypot(b.vx, b.vy)
                    if speed > 0:
                        decel = 185.0 * sub_dt
                        if speed <= decel:
                            b.vx = 0.0
                            b.vy = 0.0
                        else:
                            scale = (speed - decel) / speed
                            b.vx *= scale
                            b.vy *= scale

                    # Check pocket capture before cushion bounce (generous pocket jaw matching real openings)
                    potted = False
                    near_pocket_mouth = False
                    for pocket in self.pockets:
                        pdist = math.hypot(b.x - pocket.x, b.y - pocket.y)
                        if pdist < 36.0:
                            b.active = False
                            b.vx = 0.0
                            b.vy = 0.0
                            potted = True
                            if b.color == "white":
                                self._pending_respot_white_at = now + 2.2
                            break
                        if pdist < 46.0:
                            near_pocket_mouth = True
                    if potted:
                        continue

                    # Cushion rebounds (skip rebound right inside a pocket mouth so angled shots fall cleanly)
                    if not near_pocket_mouth:
                        if b.x < min_x:
                            b.x = min_x
                            b.vx = abs(b.vx) * 0.82
                        elif b.x > max_x:
                            b.x = max_x
                            b.vx = -abs(b.vx) * 0.82
                        if b.y < min_y:
                            b.y = min_y
                            b.vy = abs(b.vy) * 0.82
                        elif b.y > max_y:
                            b.y = max_y
                            b.vy = -abs(b.vy) * 0.82

                # Simple elastic ball-ball collisions
                active_balls = [b for b in self.balls if b.active]
                n = len(active_balls)
                for i in range(n):
                    bi = active_balls[i]
                    for j in range(i + 1, n):
                        bj = active_balls[j]
                        dx = bj.x - bi.x
                        dy = bj.y - bi.y
                        dist = math.hypot(dx, dy)
                        min_d = bi.radius + bj.radius
                        if 0.01 < dist < min_d:
                            nx, ny = dx / dist, dy / dist
                            overlap = (min_d - dist) * 0.5
                            bi.x -= nx * overlap
                            bi.y -= ny * overlap
                            bj.x += nx * overlap
                            bj.y += ny * overlap
                            rvx = bj.vx - bi.vx
                            rvy = bj.vy - bi.vy
                            vel_along_normal = rvx * nx + rvy * ny
                            if vel_along_normal < 0:
                                impulse = -0.94 * vel_along_normal
                                bi.vx -= impulse * nx
                                bi.vy -= impulse * ny
                                bj.vx += impulse * nx
                                bj.vy += impulse * ny

            # Respot cue ball smoothly after foul settlement
            if (
                self._pending_respot_white_at is not None
                and now >= self._pending_respot_white_at
                and not any(
                    b.active and (abs(b.vx) > 2.0 or abs(b.vy) > 2.0)
                    for b in self.balls
                )
            ):
                cue = next((b for b in self.balls if b.color == "white"), None)
                if cue:
                    cue.active = True
                    cue.x = MARGIN + (WARPED_W - 2 * MARGIN) * 0.21 - 35
                    cue.y = WARPED_H / 2.0 - 24
                    cue.vx = 0.0
                    cue.vy = 0.0
                self._pending_respot_white_at = None

    def render_warped(self) -> np.ndarray:
        with self._lock:
            img = self._table_base.copy()
            for b in self.balls:
                if not b.active:
                    continue
                cx, cy = int(round(b.x)), int(round(b.y))
                r = int(round(b.radius))
                bgr = SIM_BALL_BGR[b.color]

                # Soft drop shadow
                cv2.circle(img, (cx + 3, cy + 4), r, (24, 65, 28), -1, cv2.LINE_AA)
                if b.color.startswith("stripe_"):
                    # Realistic striped 8-ball: ivory-white sphere with colored center band!
                    cv2.circle(img, (cx, cy), r, (215, 218, 220), -1, cv2.LINE_AA)
                    cv2.circle(img, (cx - 1, cy - 1), max(2, r - 1), (242, 244, 245), -1, cv2.LINE_AA)
                    # Draw colored band clipped to the ball circle
                    band_h = max(4, int(r * 0.62))
                    band_mask = np.zeros((2 * r + 3, 2 * r + 3), dtype=np.uint8)
                    cv2.circle(band_mask, (r + 1, r + 1), max(2, r - 1), 255, -1)
                    band_rect = np.zeros_like(band_mask)
                    cv2.rectangle(band_rect, (0, r + 1 - band_h // 2), (2 * r + 2, r + 1 + band_h // 2), 255, -1)
                    clipped = (band_mask > 0) & (band_rect > 0)
                    y0, x0 = cy - r - 1, cx - r - 1
                    patch = img[y0 : y0 + 2 * r + 3, x0 : x0 + 2 * r + 3]
                    if patch.shape[:2] == clipped.shape:
                        patch[clipped] = bgr
                else:
                    # Slightly darker rim for 3D depth
                    rim = tuple(max(0, int(c * 0.72)) for c in bgr)
                    cv2.circle(img, (cx, cy), r, rim, -1, cv2.LINE_AA)
                    # Core color disc
                    cv2.circle(img, (cx - 1, cy - 1), max(2, r - 2), bgr, -1, cv2.LINE_AA)
                    if b.color == "eight_8":
                        # Small authentic white number dot on the 8-ball
                        cv2.circle(img, (cx, cy), max(2, r // 3), (242, 244, 245), -1, cv2.LINE_AA)
                # Realistic specular glare spot
                cv2.circle(
                    img,
                    (cx - r // 3, cy - r // 3),
                    max(2, r // 4),
                    (250, 250, 250),
                    -1,
                    cv2.LINE_AA,
                )

            # Optional arm/shadow obstruction simulation
            if time.perf_counter() < self._obstruction_until:
                pts = np.array(
                    [[220, 0], [560, 0], [640, 340], [340, 380]], dtype=np.int32
                )
                cv2.fillPoly(img, [pts], (68, 76, 98))
                cv2.putText(
                    img,
                    "SIMULATED ARM / OBSTRUCTION",
                    (270, 195),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (220, 230, 240),
                    2,
                    cv2.LINE_AA,
                )
            return img

    def render_frame(self, step_dt: Optional[float] = None) -> np.ndarray:
        self.step(step_dt)
        table_img = self.render_warped()
        frame = self._room_bg.copy()
        warped_table = cv2.warpPerspective(
            table_img, self._to_camera_H, (self.frame_w, self.frame_h)
        )
        frame[self._camera_mask] = warped_table[self._camera_mask]
        return frame
