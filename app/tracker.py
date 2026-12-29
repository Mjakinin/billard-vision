from __future__ import annotations

from collections import Counter, deque
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.classifier import GlobalBallAssigner, label_and_category
from app.models import (
    BALL_CATEGORIES,
    BALL_LABELS_DE,
    BALL_POINTS,
    CalibrationConfig,
    DetectedBall,
    GAME_INVENTORIES,
    GameMode,
    PocketZone,
    TableHealth,
    VisionEvent,
    new_id,
)


@dataclass
class BallTrack:
    track_id: int
    x: float
    y: float
    radius: float
    raw_x: float = 0.0
    raw_y: float = 0.0
    raw_radius: float = 12.0
    vx: float = 0.0
    vy: float = 0.0
    inst_speed: float = 0.0
    missed_frames: int = 0
    seen_frames: int = 1
    calm_frames: int = 0
    obs_count: int = 0
    is_locked: bool = False
    mismatch_calm_frames: int = 0
    squatter_frames: int = 0
    belief: Dict[str, float] = field(default_factory=dict)
    last_obs_probs: Dict[str, float] = field(default_factory=dict)
    assigned_color: str = "red"
    assigned_conf: float = 0.5
    ever_near_pocket: Optional[PocketZone] = None
    last_pocket_dist: float = 9999.0
    shot_travel: float = 0.0
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    last_dx: float = 0.0
    last_dy: float = 0.0
    consistent_dir: bool = False
    spawned_in_hand: bool = False
    clear_hand_frames: int = 0
    spawned_near_pocket: bool = False
    white_ratio: float = 0.0
    pool_cap: float = 1.0

    @property
    def stable_color(self) -> str:
        if self.assigned_color:
            return self.assigned_color
        if self.belief:
            return max(self.belief, key=self.belief.get)  # type: ignore[arg-type]
        return "red"

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def update_belief(
        self,
        obs_probs: Dict[str, float],
        fallback_color: str,
        speed: float,
        white_ratio: float,
        shot_active: bool = False,
    ) -> None:
        """
        Converging temporal Bayesian belief update with Motion Identity Freeze:
        - Accumulates calm stationary evidence with a diminishing learning rate 1/(n+1.5)
          until locked (`calm_frames >= 8`), eliminating idle flicker.
        - Once locked, FREEZES identity during shots / motion (`speed > 1.8` or `shot_active`)
          because a rolling ball cannot physically change its color/number while blurred
          or showing its white polar cap.
        """
        if not obs_probs:
            obs_probs = {fallback_color: 0.9}
        self.last_obs_probs = dict(obs_probs)

        if not self.belief:
            self.belief = dict(obs_probs)
            self.assigned_color = fallback_color
            self.obs_count = 1
            if not shot_active and speed <= 1.8:
                self.calm_frames = 1
            return

        # Hard Identity Freeze: once calmly established, never corrupt identity mid-roll/mid-shot!
        if self.is_locked and (shot_active or speed > 1.8):
            self.mismatch_calm_frames = 0
            return

        # Polar-Cap & Overexposed-Color Protection:
        # - A locked striped ball (Halbe 9..15) can stop white-cap-up (wr >= 0.62).
        # - A locked bright Snooker color (Pink / Yellow) can roll under a bright ceiling lamp
        #   and look pale white (e.g. P(pink)~0.14, P(white)~0.82) — protect it while its own
        #   color remains plausible (>= 4%), WITHOUT trapping a real calibrated White ball
        #   (P(pink) < 2%, P(white) > 98%) inside the Pink slot forever!
        is_protected_from_white = self.assigned_color.startswith("stripe_") or (
            self.assigned_color in ("pink", "yellow")
            and obs_probs.get(self.assigned_color, 0.0) >= 0.04
        )
        if (
            self.is_locked
            and is_protected_from_white
            and (white_ratio >= 0.62 or obs_probs.get("white", 0.0) >= 0.45)
        ):
            self.mismatch_calm_frames = 0
            return

        # IDLE Sanity-Unlock: if a locked track sits completely stationary after a chaotic collision
        # and 6 consecutive calm frames strongly contradict its locked identity (P < 2.5%), auto-heal!
        if self.is_locked and not shot_active and speed <= 1.8:
            p_cur = obs_probs.get(self.assigned_color, 0.0)
            if p_cur < 0.025:
                self.mismatch_calm_frames += 1
                if self.mismatch_calm_frames >= 6:
                    self.is_locked = False
                    self.calm_frames = 1
                    self.obs_count = 1
                    self.mismatch_calm_frames = 0
                    self.belief = dict(obs_probs)
                    self.assigned_color = fallback_color
                    return
            else:
                self.mismatch_calm_frames = 0

        if not shot_active and speed <= 1.8:
            self.calm_frames += 1
            self.obs_count += 1
            alpha = max(0.025, 1.0 / (self.obs_count + 1.5))
            if self.calm_frames >= 8:
                alpha = min(alpha, 0.03)
            if self.calm_frames >= 5:
                self.is_locked = True
        elif speed > 8.0:
            alpha = 0.03  # Unlocked fast-rolling ball: tiny update only
        else:
            self.obs_count += 1
            alpha = 0.14 if self.seen_frames < 5 else 0.06

        # If a known non-white striped ball momentarily flashes >68% white while rotating, dampen update
        if self.assigned_color.startswith("stripe_") and white_ratio > 0.68 and self.seen_frames >= 5:
            alpha = min(alpha, 0.015)

        keys = set(self.belief.keys()) | set(obs_probs.keys())
        updated: Dict[str, float] = {}
        total = 0.0
        for k in keys:
            old_p = self.belief.get(k, 1e-4)
            new_p = obs_probs.get(k, 1e-4)
            val = (1.0 - alpha) * old_p + alpha * new_p
            updated[k] = val
            total += val
        if total > 0:
            self.belief = {k: v / total for k, v in updated.items()}


@dataclass
class DisappearedTrack:
    track_id: int
    color: str
    last_x: float
    last_y: float
    vx: float
    vy: float
    pocket: PocketZone
    pocket_dist: float
    was_locked: bool = False
    shot_travel: float = 0.0


SOFT_CUE_SHIFT = 7.0  # pixels in the rectified table view


class ShotAndPocketTracker:
    """
    Multi-frame ball tracker + Global Exclusion Principle (Hungarian Assignment) +
    Bayesian Temporal Track Memory + Snooker / 8-Ball / Russian Pyramid shot state machine.
    """

    def __init__(self, settle_frames: int = 14, game_mode: GameMode = "snooker") -> None:
        self.settle_frames = settle_frames
        self.require_cue = False
        self.external_rules = False
        self._shot_start_positions = []
        self._last_frame_time = None
        self._quiet_since = None
        self._settle_origin = {}
        self.game_mode: GameMode = game_mode
        self.assigner = GlobalBallAssigner(game_mode=game_mode)
        self.state: str = "IDLE"  # IDLE | SHOT_IN_PROGRESS | SETTLING
        self.tracks: Dict[int, BallTrack] = {}
        self._next_track_id = 1
        self._prev_gray: Optional[np.ndarray] = None

        self._open_jump = False
        self._cue_view = {}
        self._cue_gap = 0
        self._cue_handled = False
        self._scratch_pocket = None
        self._pocket_hits = 0
        self._rest_views = deque(maxlen=4)
        self._active_shot_id: Optional[str] = None
        self._calm_streak = 0
        self._baseline_counts: Dict[str, int] = {}
        self._baseline_positions: List[Tuple[str, float, float]] = []
        self._baseline_ready = False
        self._shot_disappearances: List[DisappearedTrack] = []
        self._shot_midtable_losses: List[DisappearedTrack] = []
        self._pending_respots: set[str] = set()
        self._return_streak = 0
        self._shot_had_obstruction = False
        self._occluded_idle = False
        self._clear_frames = 0
        self._shot_had_hand = False
        self._shot_free_rolling_frames = 0
        self._shot_peak_speed = 0.0
        self._shot_max_travel = 0.0
        self._post_shot_cooldown = 0
        self._respot_cooldown = 0
        self._prev_hand_mask: Optional[np.ndarray] = None
        self._dynamic_hand_cooldown: int = 0
        self._settle_verify_wait: int = 0
        self._idle_drop_confirm: int = 0
        self._prev_idle_counts: Dict[str, int] = {}
        self._pool_views = []

    def set_game_mode(self, mode: GameMode) -> None:
        self.game_mode = mode
        self.assigner.reset(mode)
        self.reset_baseline()
        self._pending_respots.clear()

    def reset_baseline(self, reset_inventory: bool = False) -> None:
        """Resets snapshot cleanly (e.g. after Undo, video loop, or new rack setup)."""
        self.state = "IDLE"
        self._active_shot_id = None
        self._calm_streak = 0
        self._open_jump = False
        self._cue_view.clear()
        self._cue_gap = 0
        self._cue_handled = False
        self._scratch_pocket = None
        self._pocket_hits = 0
        self._pool_views.clear()
        self._rest_views.clear()
        self._shot_disappearances.clear()
        self._shot_midtable_losses.clear()
        self._quiet_since = None
        self._last_frame_time = None
        self._shot_had_obstruction = False
        self._occluded_idle = False
        self._clear_frames = 0
        self._shot_had_hand = False
        self._shot_free_rolling_frames = 0
        self._shot_peak_speed = 0.0
        self._shot_max_travel = 0.0
        self._post_shot_cooldown = 0
        self._respot_cooldown = 0
        self._prev_hand_mask = None
        self._dynamic_hand_cooldown = 0
        self._settle_verify_wait = 0
        self._idle_drop_confirm = 0
        self._return_streak = 0
        self._prev_idle_counts = {}
        self._baseline_ready = False
        self._baseline_counts = {}
        self._baseline_positions = []
        self.tracks.clear()
        self._prev_gray = None
        if reset_inventory:
            self.assigner.reset(self.game_mode)
            self._pending_respots.clear()

    def _nearest_pocket(
        self, x: float, y: float, pockets: List[PocketZone]
    ) -> Tuple[PocketZone, float]:
        best = pockets[0]
        best_d = math.hypot(x - best.x, y - best.y)
        for p in pockets[1:]:
            d = math.hypot(x - p.x, y - p.y)
            if d < best_d:
                best = p
                best_d = d
        return best, best_d

    def _ray_projected_pocket(
        self, x: float, y: float, vx: float, vy: float, pockets: List[PocketZone]
    ) -> Tuple[PocketZone, float]:
        """Projects a fast ball's velocity vector forward to estimate which pocket it headed into."""
        spd = math.hypot(vx, vy)
        if spd < 2.0:
            return self._nearest_pocket(x, y, pockets)
        ux, uy = vx / spd, vy / spd
        best_p = pockets[0]
        best_score = 1e9
        for p in pockets:
            dx = p.x - x
            dy = p.y - y
            along = dx * ux + dy * uy
            if along <= -15.0:
                continue
            perp = abs(dx * (-uy) + dy * ux)
            dist = math.hypot(dx, dy)
            score = perp * 2.2 + dist * 0.35
            if score < best_score:
                best_score = score
                best_p = p
        if best_score >= 1e8:
            return self._nearest_pocket(x, y, pockets)
        # Distance from pocket centre to the forward ray, not distance travelled.
        return best_p, abs((best_p.x - x) * (-uy) + (best_p.y - y) * ux)

    def _frame_motion_ratio(
        self, warped: np.ndarray, config: CalibrationConfig
    ) -> float:
        m = config.margin + 6
        roi = warped[
            m : config.warped_height - m, m : config.warped_width - m
        ]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return 0.0
        diff = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray
        return float(np.mean(diff > 24))

    def _run_global_exclusion_assignment(self, shot_active: bool = False) -> None:
        """
        Applies the Exclusion Principle (Ausschlussprinzip) via Hungarian Algorithm across
        all active tracks with hysteresis stickiness:
        - Stationary locked tracks get strong stickiness (eliminates idle domino-flips).
        - Rolling / mid-shot locked tracks get hard stickiness (identity stays frozen in flight).
        - Tracks currently disappearing into pockets reserve their slots mid-shot.
        """
        # Assign slots to visible tracks and briefly held established tracks
        # so a 1-2 frame detector blink NEVER releases a ball's slot and triggers a neighbor flip!
        active_beliefs = {
            tid: tr.belief
            for tid, tr in self.tracks.items()
            if tr.belief
            and (
                tr.missed_frames == 0
                or (tr.seen_frames >= 4 and tr.missed_frames <= (3 if shot_active else self._idle_hold(tr)))
            )
        }
        if not active_beliefs:
            return

        # Release a stale unique colour only after repeated conflicting observations
        # on two stationary tracks. A lone overexposed pink must keep its slot.
        if not shot_active:
            singleton_ids = {
                k for k, v in GAME_INVENTORIES[self.game_mode].items() if v == 1
            }
            for tid_a in list(active_beliefs.keys()):
                tr_a = self.tracks[tid_a]
                s_col = tr_a.assigned_color
                if (
                    s_col not in singleton_ids
                    or tr_a.missed_frames > 0
                    or tr_a.speed > 1.8
                    or not tr_a.last_obs_probs
                ):
                    tr_a.squatter_frames = 0
                    continue
                current = tr_a.last_obs_probs.get(s_col, 0.0)
                likely_cue = (
                    self.game_mode == "snooker" and s_col != "white" and current < .10
                    and tr_a.last_obs_probs.get("white", 0.) >= .85
                )
                if current < .05 or likely_cue:
                    claimant_tid = next(
                        (
                            tid_b
                            for tid_b in active_beliefs
                            if tid_b != tid_a
                            and self.tracks[tid_b].assigned_color != s_col
                            and self.tracks[tid_b].missed_frames == 0
                            and self.tracks[tid_b].speed <= 1.8
                            and self.tracks[tid_b].last_obs_probs.get(s_col, 0.0) >= (.90 if current >= .05 else .75)
                        ),
                        None,
                    )
                    if claimant_tid is not None:
                        tr_a.squatter_frames += 1
                        if tr_a.squatter_frames >= 3:
                            tr_b = self.tracks[claimant_tid]
                            for tr_fix, fix_tid in ((tr_a, tid_a), (tr_b, claimant_tid)):
                                tr_fix.is_locked = False
                                tr_fix.calm_frames = 1
                                tr_fix.obs_count = 1
                                tr_fix.mismatch_calm_frames = 0
                                tr_fix.squatter_frames = 0
                                tr_fix.assigned_color = ""
                                if tr_fix.last_obs_probs:
                                    tr_fix.belief = dict(tr_fix.last_obs_probs)
                                    active_beliefs[fix_tid] = tr_fix.belief
                    else:
                        tr_a.squatter_frames = 0
                else:
                    tr_a.squatter_frames = 0

        temp_excluded: Dict[str, int] = {}
        for d in self._shot_disappearances:
            temp_excluded[d.color] = temp_excluded.get(d.color, 0) + 1

        # A pocket observation is provisional. A reappearing singleton can reclaim
        # its existing slot, but never a slot removed from the rack.
        if self.game_mode in ("snooker", "8ball"):
            for tid in active_beliefs:
                tr = self.tracks[tid]
                if tr.missed_frames or tr.seen_frames < 3 or tr.spawned_in_hand:
                    continue
                for color in list(temp_excluded):
                    if color != "white" and self.game_mode != "snooker":
                        continue
                    if GAME_INVENTORIES[self.game_mode].get(color) != 1:
                        continue
                    if tr.last_obs_probs.get(color, 0) >= 0.65 or (
                        color == "white" and tr.white_ratio >= 0.78
                        and tr.last_obs_probs.get("white", 0) >= 0.4
                    ):
                        del temp_excluded[color]

        prev_assigns: Dict[int, Tuple[str, float]] = {}
        for tid in active_beliefs:
            tr = self.tracks[tid]
            if not tr.assigned_color:
                continue
            if tr.is_locked and (shot_active or tr.speed > 1.8):
                sticky = 9.0
            elif tr.is_locked:
                sticky = 6.0
            elif tr.seen_frames >= 3:
                sticky = 1.15
            else:
                sticky = 0.0
            if sticky > 0.0:
                prev_assigns[tid] = (tr.assigned_color, sticky)

        assignments = self.assigner.assign(
            active_beliefs,
            temporarily_excluded=temp_excluded if temp_excluded else None,
            previous_assignments=prev_assigns if prev_assigns else None,
        )
        for tid in active_beliefs.keys() - assignments.keys():
            self.tracks[tid].assigned_color = "unknown"
            self.tracks[tid].assigned_conf = 0.0
        for tid, (ball_id, conf) in assignments.items():
            tr = self.tracks[tid]
            tr.assigned_color = ball_id
            tr.assigned_conf = conf

    def _appearance_match_penalty(self, tr: BallTrack, det: DetectedBall) -> float:
        """
        Computes an appearance-mismatch penalty (in warped pixels) between an existing track
        and a candidate detection so colliding balls (e.g. white cue ball hitting green 6-ball)
        NEVER swap track IDs on impact!
        """
        if tr.seen_frames < 2 or not tr.belief or not det.class_probs:
            return 0.0

        # Hard physical guard: pure white cue ball vs solid non-white colored ball cannot become each other
        hard_pen = 0.0
        cur_c = tr.stable_color
        if (
            cur_c == "white"
            and self.game_mode != "pyramid"
            and det.white_ratio < 0.16
            and det.class_probs.get("white", 0.0) < 0.25
        ):
            hard_pen = 95.0
        elif (
            cur_c not in ("white", "pyramid_white", "pink", "yellow")
            and not cur_c.startswith("stripe_")
            and det.white_ratio >= 0.78
            and det.class_probs.get("white", 0.0) >= 0.65
        ):
            hard_pen = 95.0

        # Smooth Bhattacharyya compatibility over full color probability distributions
        keys = set(tr.belief.keys()) | set(det.class_probs.keys())
        bc = 0.0
        for k in keys:
            p1 = tr.belief.get(k, 0.0)
            p2 = det.class_probs.get(k, 0.0)
            if p1 > 0.0 and p2 > 0.0:
                bc += math.sqrt(p1 * p2)
        p_same = float(det.class_probs.get(cur_c, 0.0))
        compat = min(1.0, max(bc, p_same))
        # A rotating stripe can briefly show only its white cap. Trust a
        # continuous short motion, never bridge a gap or a long jump on colour.
        if (self.game_mode == "8ball" and tr.is_locked and cur_c.startswith("stripe_")
                and not tr.missed_frames and det.white_ratio >= .62
                and math.hypot(det.x-tr.x, det.y-tr.y) <= 1.25*det.radius):
            compat = max(compat, .8)
        return hard_pen + (1.0 - compat) * 58.0

    def _idle_hold(self, tr: BallTrack) -> int:
        # Dark blue can briefly merge with the cloth beside the cue ball.
        if (self.game_mode == "snooker" and tr.stable_color == "blue"
                and tr.seen_frames >= 4 and tr.speed < 2):
            return 12
        return 6

    def _update_tracks(
        self,
        detections: List[DetectedBall],
        config: CalibrationConfig,
        record_disappearances: bool,
        hand_mask: Optional[np.ndarray] = None,
        hand_detected: bool = False,
    ) -> List[DetectedBall]:
        track_ids = list(self.tracks.keys())
        unmatched_tracks = set(track_ids)
        unmatched_dets = set(range(len(detections)))

        pairs: List[Tuple[float, int, int]] = []
        for tid in track_ids:
            tr = self.tracks[tid]
            steps = tr.missed_frames + 1
            decay_sum = sum(0.92**k for k in range(steps))
            pred_x = tr.x + tr.vx * decay_sum
            pred_y = tr.y + tr.vy * decay_sum
            is_cue_track = tr.stable_color in ("white", "pyramid_cue")
            base_cap = 380.0 if is_cue_track else 240.0
            base_win = 135.0 if is_cue_track else 90.0
            max_match_dist = min(base_cap, base_win + tr.missed_frames * 28.0 + tr.speed * 1.35)
            for di, det in enumerate(detections):
                d_pred = math.hypot(det.x - pred_x, det.y - pred_y)
                d_raw = math.hypot(det.x - tr.x, det.y - tr.y)
                d_spatial = min(d_pred, d_raw)
                if d_spatial <= max_match_dist:
                    # At a collision the cue can land exactly on a colour's last
                    # position. Do not let proximity steal a clear cue observation.
                    if (self.require_cue and self.assigner.locked and self.game_mode == "snooker"
                            and tr.stable_color not in ("white", "unknown")
                            and det.class_probs.get("white", 0) >= .9 and det.confidence >= .8):
                        continue
                    app_pen = self._appearance_match_penalty(tr, det)
                    # Reject impossible hard-mismatch jumps (e.g. white track jumping onto solid green ball)
                    if app_pen >= 130.0 and d_spatial > 12.0:
                        continue
                    # Long-distance fast-shot jumps (>135px at 5-7 FPS) require compatible ball color!
                    if d_spatial > 135.0 and app_pen > 36.0:
                        continue
                    pairs.append((d_spatial + app_pen, tid, di))

        pairs.sort(key=lambda item: item[0])
        det_to_tid: Dict[int, int] = {}
        for _, tid, di in pairs:
            if tid in unmatched_tracks and di in unmatched_dets:
                unmatched_tracks.remove(tid)
                unmatched_dets.remove(di)
                det_to_tid[di] = tid

        # Low-FPS fast-break rescue for unique cue ball: if the white cue ball flew >380px in 1-2 frames
        # across the whole table, link the sole unmatched 'white' track to the sole unmatched white detection!
        for tid in list(unmatched_tracks):
            tr = self.tracks[tid]
            if tr.stable_color == "white" and tr.missed_frames <= (5 if self.game_mode == "snooker" else 3):
                white_cands = [
                    di
                    for di in unmatched_dets
                    if detections[di].white_ratio >= 0.58
                    or detections[di].class_probs.get("white", 0.0) >= 0.55
                ]
                if len(white_cands) == 1:
                    di = white_cands[0]
                    unmatched_tracks.remove(tid)
                    unmatched_dets.remove(di)
                    det_to_tid[di] = tid

        # Update matched tracks
        for di, tid in det_to_tid.items():
            tr = self.tracks[tid]
            det = detections[di]
            step_div = max(1, tr.missed_frames + 1)
            new_vx = (det.x - tr.x) / step_div
            new_vy = (det.y - tr.y) / step_div
            # Check whether this frame moved in the SAME direction as the previous step (dot > 0)
            # Back-and-forth neighbor swaps inside tight racks (267 -> 255 -> 267) have dot < 0!
            tr.consistent_dir = (new_vx * tr.last_dx + new_vy * tr.last_dy) > 2.5
            tr.last_dx = new_vx
            tr.last_dy = new_vy
            tr.inst_speed = math.hypot(new_vx, new_vy)
            if record_disappearances and tr.inst_speed >= 2.2:
                tr.shot_travel += math.hypot(det.x - tr.x, det.y - tr.y)
            tr.vx = 0.65 * new_vx + 0.35 * tr.vx
            tr.vy = 0.65 * new_vy + 0.35 * tr.vy
            if tr.inst_speed < 2.2 and tr.seen_frames >= 3:
                # Strong stationary EMA + deadband eliminates 1-2px box jitter & pulsing circles on still balls
                pos_alpha = 0.12 if tr.inst_speed < 1.2 else 0.30
                tr.x = pos_alpha * det.x + (1.0 - pos_alpha) * tr.x
                tr.y = pos_alpha * det.y + (1.0 - pos_alpha) * tr.y
                tr.raw_x = pos_alpha * det.raw_x + (1.0 - pos_alpha) * tr.raw_x
                tr.raw_y = pos_alpha * det.raw_y + (1.0 - pos_alpha) * tr.raw_y
                tr.radius = 0.12 * det.radius + 0.88 * tr.radius
                tr.raw_radius = 0.12 * det.raw_radius + 0.88 * tr.raw_radius
                if not record_disappearances and not (
                    self.require_cue and tr.stable_color == "white" and self.assigner.locked
                    and math.hypot(tr.x - tr.anchor_x, tr.y - tr.anchor_y) >= 2.0
                ):
                    tr.anchor_x = 0.85 * tr.anchor_x + 0.15 * tr.x
                    tr.anchor_y = 0.85 * tr.anchor_y + 0.15 * tr.y
            else:
                tr.x = det.x
                tr.y = det.y
                tr.raw_x = det.raw_x
                tr.raw_y = det.raw_y
                if tr.seen_frames >= 2:
                    tr.radius = 0.25 * det.radius + 0.75 * tr.radius
                    tr.raw_radius = 0.25 * det.raw_radius + 0.75 * tr.raw_radius
                else:
                    tr.radius = det.radius
                    tr.raw_radius = det.raw_radius
                if tr.seen_frames <= 2 and not record_disappearances:
                    tr.anchor_x = det.x
                    tr.anchor_y = det.y
            tr.missed_frames = 0
            tr.seen_frames += 1
            tr.white_ratio = det.white_ratio
            if tr.spawned_in_hand:
                if not self._ball_inside_mask(tr.x, tr.y, hand_mask) and tr.speed < 2.2:
                    tr.clear_hand_frames += 1
                    if tr.clear_hand_frames >= 3:
                        tr.spawned_in_hand = False
                else:
                    tr.clear_hand_frames = 0
            tr.update_belief(
                det.class_probs,
                det.color,
                tr.speed,
                det.white_ratio,
                shot_active=record_disappearances,
            )

            pocket, pdist = self._nearest_pocket(tr.x, tr.y, config.pockets)
            if pdist < pocket.radius * 1.85:
                tr.ever_near_pocket = pocket
                tr.last_pocket_dist = pdist

        # Spawn new tracks for unmatched detections
        for di in unmatched_dets:
            det = detections[di]
            tid = self._next_track_id
            self._next_track_id += 1
            tr = BallTrack(
                track_id=tid,
                x=det.x,
                y=det.y,
                radius=det.radius,
                raw_x=det.raw_x,
                raw_y=det.raw_y,
                raw_radius=det.raw_radius,
                anchor_x=det.x,
                anchor_y=det.y,
                spawned_in_hand=self._ball_inside_mask(det.x, det.y, hand_mask),
                white_ratio=det.white_ratio,
            )
            tr.update_belief(
                det.class_probs,
                det.color,
                0.0,
                det.white_ratio,
                shot_active=record_disappearances,
            )
            pocket, pdist = self._nearest_pocket(tr.x, tr.y, config.pockets)
            if pdist < pocket.radius * 1.85:
                tr.ever_near_pocket = pocket
                tr.last_pocket_dist = pdist
            if pdist < pocket.radius * 1.25:
                tr.spawned_near_pocket = True
            self.tracks[tid] = tr
            det_to_tid[di] = tid

        # Age unmatched tracks & record pocket / fast-shot disappearances
        to_remove: List[int] = []
        for tid in unmatched_tracks:
            tr = self.tracks[tid]
            tr.missed_frames += 1

            proj_x = tr.x + tr.vx * 1.6
            proj_y = tr.y + tr.vy * 1.6
            pocket, pdist = self._nearest_pocket(proj_x, proj_y, config.pockets)
            raw_pocket, raw_dist = self._nearest_pocket(tr.x, tr.y, config.pockets)
            chosen_pocket, chosen_dist = (
                (pocket, pdist) if pdist <= raw_dist else (raw_pocket, raw_dist)
            )
            if tr.ever_near_pocket is not None and raw_dist < 80 and tr.last_pocket_dist < chosen_dist:
                chosen_pocket = tr.ever_near_pocket
                chosen_dist = tr.last_pocket_dist

            eff_pr = max(36.0, chosen_pocket.radius)
            near_pocket = (chosen_dist <= eff_pr * 1.35) or (
                chosen_dist <= eff_pr * 2.2 and tr.speed >= 3.0
            )
            # Quick pocket expiry only for balls right at the hole or rolling into it;
            # slow/settling balls perched near a pocket jaw get 10 frames so brief flickers never fake-pot!
            if record_disappearances:
                max_miss = 4 if near_pocket else 10
            else:
                max_miss = max(8, self._idle_hold(tr) + 1)

            if self.assigner.locked and tr.is_locked and tr.speed < 2:
                # An incomplete sleeve mask can hide several stationary balls.
                # Preserve their slots until the clear view can confirm a drop.
                if (self.require_cue and hand_detected) or (
                    not record_disappearances and self._ball_inside_mask(tr.x, tr.y, hand_mask)
                ):
                    tr.missed_frames = min(tr.missed_frames, 1)
                    continue
            if tr.missed_frames >= max_miss:
                to_remove.append(tid)
                in_hand_static = self._ball_inside_mask(tr.x, tr.y, hand_mask) and tr.speed < 2.5
                min_seen_req = 6 if tr.spawned_near_pocket else 2
                if (
                    record_disappearances
                    and tr.seen_frames >= min_seen_req
                    and not tr.spawned_in_hand
                    and not in_hand_static
                ):
                    if chosen_dist <= eff_pr * (2.15 if self.require_cue else 3.0):
                        self._shot_disappearances.append(
                            DisappearedTrack(
                                track_id=tr.track_id,
                                color=tr.stable_color,
                                last_x=tr.x,
                                last_y=tr.y,
                                vx=tr.vx,
                                vy=tr.vy,
                                pocket=chosen_pocket,
                                pocket_dist=chosen_dist,
                                was_locked=tr.is_locked,
                                shot_travel=tr.shot_travel,
                            )
                        )
                    else:
                        ray_p, ray_d = self._ray_projected_pocket(
                            tr.x, tr.y, tr.vx, tr.vy, config.pockets
                        )
                        self._shot_midtable_losses.append(
                            DisappearedTrack(
                                track_id=tr.track_id,
                                color=tr.stable_color,
                                last_x=tr.x,
                                last_y=tr.y,
                                vx=tr.vx,
                                vy=tr.vy,
                                pocket=ray_p,
                                pocket_dist=ray_d,
                                was_locked=tr.is_locked,
                                shot_travel=tr.shot_travel,
                            )
                        )

        for tid in to_remove:
            del self.tracks[tid]

        # Run Global Exclusion Assignment (Hungarian Algorithm) with hysteresis stickiness
        self._run_global_exclusion_assignment(shot_active=record_disappearances)

        # Write globally assigned identity, label, category & velocity back onto detections,
        # suppress 1-frame weak noise ghosts (<0.50 conf on frame 1), AND hold established
        # stationary tracks across brief misses to reduce flicker.
        output: List[DetectedBall] = []
        emitted_tids: set[int] = set()
        for di, det in enumerate(detections):
            tid = det_to_tid.get(di)
            if tid is not None and tid in self.tracks:
                tr = self.tracks[tid]
                if tr.stable_color == "unknown" or (tr.seen_frames < 2 and det.confidence < 0.50):
                    continue
                lbl, cat = label_and_category(tr.stable_color)
                det.track_id = tid
                det.color = tr.stable_color
                det.label = lbl
                det.category = cat
                det.confidence = tr.assigned_conf
                det.x = round(tr.x, 1)
                det.y = round(tr.y, 1)
                det.radius = round(tr.radius, 1)
                det.raw_x = round(tr.raw_x, 1)
                det.raw_y = round(tr.raw_y, 1)
                det.raw_radius = round(tr.raw_radius, 1)
                det.vx = round(tr.vx, 2)
                det.vy = round(tr.vy, 2)
                emitted_tids.add(tid)
                output.append(det)

        for tid, tr in self.tracks.items():
            if tid in emitted_tids or tr.stable_color == "unknown":
                continue
            max_hold = self._idle_hold(tr) if not record_disappearances else 2
            if (
                tr.seen_frames >= 4
                and 1 <= tr.missed_frames <= max_hold
                and tr.speed < 2.2
                and (not record_disappearances or tr.last_pocket_dist > 58.0)
            ):
                lbl, cat = label_and_category(tr.stable_color)
                output.append(
                    DetectedBall(
                        track_id=tid,
                        color=tr.stable_color,
                        label=lbl,
                        category=cat,
                        confidence=tr.assigned_conf,
                        x=round(tr.x, 1),
                        y=round(tr.y, 1),
                        radius=round(tr.radius, 1),
                        raw_x=round(tr.raw_x, 1),
                        raw_y=round(tr.raw_y, 1),
                        raw_radius=round(tr.raw_radius, 1),
                        vx=0.0,
                        vy=0.0,
                    )
                )

        return output

    def _current_stable_counts(
        self, allow_brief_flicker: bool = False, include_pocket_edge: bool = False
    ) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for tr in self.tracks.values():
            if tr.spawned_in_hand or tr.stable_color == "unknown":
                continue
            min_seen = 2 if include_pocket_edge else (6 if tr.spawned_near_pocket else 2)
            visible = tr.missed_frames == 0 and tr.seen_frames >= min_seen
            brief_flicker = allow_brief_flicker and tr.missed_frames <= 2 and tr.seen_frames >= max(5, min_seen)
            if visible or brief_flicker:
                c = tr.stable_color
                counts[c] = counts.get(c, 0) + 1
        return counts

    def _current_positions(self) -> List[Tuple[str, float, float]]:
        return [
            (tr.stable_color, tr.x, tr.y)
            for tr in self.tracks.values()
            if not tr.spawned_in_hand and tr.stable_color != "unknown"
            and tr.missed_frames == 0
            and tr.seen_frames >= (6 if tr.spawned_near_pocket else 2)
        ]

    def _surviving_balls_max_shift(self, cur_positions: List[Tuple[str, float, float]]) -> float:
        """One-to-one geometry, independent of temporary colour changes.

        Unmatched rows/columns may be occluded or potted. Two neighbouring
        balls may never both claim the same starting position.
        """
        if not self._baseline_positions or not cur_positions:
            return 0.0
        distances = np.array([
            [math.hypot(x - bx, y - by) for _, bx, by in self._baseline_positions]
            for _, x, y in cur_positions
        ])
        rows, cols = linear_sum_assignment(distances)
        return float(distances[rows, cols].max())

    def _hidden_stroke_evidence(self, positions) -> bool:
        """Require two independent movements, with the other balls still aligned."""
        if self.game_mode not in ("snooker", "8ball"):
            return False
        before = self._baseline_positions
        cue = [(x, y) for c, x, y in before if c == "white"]
        now = [(x, y) for c, x, y in positions if c == "white"]
        if len(cue) != 1 or len(now) != 1 or math.dist(cue[0], now[0]) < 45:
            return False
        # A label exchange cannot empty the original spot. A camera shift moves
        # the whole field. A respot or ball-in-hand alone cannot move a second ball.
        if any(math.dist(cue[0], (x, y)) < 22 for _, x, y in positions):
            return False
        others = [(x, y) for c, x, y in before if c != "white"]
        moved = [min(math.dist((x, y), p) for p in others)
                 for c, x, y in positions if c != "white" and others]
        return bool(moved and max(moved) >= 30 and sum(d <= 10 for d in moved) >= len(moved) / 2)

    def _has_touching_neighbor(
        self, x: float, y: float, cur_positions: List[Tuple[str, float, float]], radius_px: float = 26.0
    ) -> bool:
        return any(math.hypot(cx - x, cy - y) <= radius_px for _, cx, cy in cur_positions)

    def _pyramid_glancing_contact(self, survivors, disappeared_ids):
        # A tiny shift alone is detector jitter. Require a tracked pot next to
        # the survivor and a displacement away from the last point of contact.
        for lost in self._shot_disappearances:
            if lost.track_id not in disappeared_ids:
                continue
            for color, x, y in survivors:
                before = [(bx, by) for c, bx, by in self._baseline_positions if c == color]
                if not before:
                    continue
                bx, by = min(before, key=lambda pt: math.dist(pt, (x, y)))
                dx, dy = bx - lost.last_x, by - lost.last_y
                distance = math.hypot(dx, dy)
                if 18 <= distance <= 32 and (x-bx)*dx + (y-by)*dy >= 2.5*distance:
                    return True
        return False

    def _evaluate_settled_shot(
        self, config: CalibrationConfig, post_table_clear: bool = True
    ) -> List[VisionEvent]:
        events: List[VisionEvent] = []
        shot_id = self._active_shot_id or new_id("shot")
        post_counts = self._current_stable_counts(allow_brief_flicker=True, include_pocket_edge=True)

        total_pre = sum(self._baseline_counts.values())
        total_post = sum(post_counts.values())
        # Before-vs-after fast-shot safety net (for low-FPS cams where a smashed ball blurs out mid-flight):
        # Only active when table wasn't obstructed, a real brisk shot happened, and total ball count dropped!
        fast_shot_budget = (
            max(0, total_pre - total_post)
            if (post_table_clear and (not self._shot_had_obstruction or self._shot_free_rolling_frames >= 2) and self._shot_peak_speed >= 8.0)
            else 0
        )

        confirmed_pots: List[Tuple[str, PocketZone]] = []
        used_disappear_ids: set[int] = set()
        used_midtable_ids: set[int] = set()
        cur_positions = self._current_positions()

        cue_key_pre = "pyramid_cue" if self.game_mode == "pyramid" else "white"
        base_cue_pts = [(bx, by) for cc, bx, by in self._baseline_positions if cc == cue_key_pre]
        cur_cue_pts = [(cx, cy) for cc, cx, cy in cur_positions if cc == cue_key_pre]
        cue_shift = (math.dist(base_cue_pts[0], cur_cue_pts[0])
                     if len(base_cue_pts) == len(cur_cue_pts) == 1 else 0.0)
        # Hand removal can mimic a rolling colour near a pocket. A real cue
        # can also return to its starting point, so check travel as well.
        if (self.require_cue and self.game_mode == "snooker" and total_post < total_pre
                and len(base_cue_pts) == len(cur_cue_pts) == 1 and cue_shift < SOFT_CUE_SHIFT
                and not any(t.stable_color == "white" and not t.missed_frames
                            and not t.spawned_in_hand and t.shot_travel >= 2 * SOFT_CUE_SHIFT
                            for t in self.tracks.values())):
            return [VisionEvent(type="shot_cancelled", game_mode=self.game_mode, shot_id=shot_id,
                                message="Weiße unbewegt – fehlende Kugel prüfen")]
        surviving_shift_pre = (
            self._surviving_balls_max_shift(cur_positions) if self.game_mode == "pyramid" else 0.0
        )
        cue_moved_or_gone = (
            (len(base_cue_pts) == 1 and (not cur_cue_pts or cue_shift >= 15.0))
            or (
                self.game_mode == "pyramid"
                and (surviving_shift_pre >= 12.0 or self._shot_max_travel >= 12.0)
            )
        )
        mini_tap = (self.require_cue and self.game_mode in ("snooker", "8ball")
                    and cue_shift >= SOFT_CUE_SHIFT and not self._shot_had_obstruction)
        # Gate before-vs-after clean subset inference on POST-SHOT table clearness (NOT whether a bridge
        # hand briefly existed mid-shot!), eliminating frequent 'Bestand unklar' and missed Black pots.
        strict_clean_subset = (
            1 <= (total_pre - total_post) <= 3
            and post_table_clear
            and (not self._shot_had_obstruction or self._shot_free_rolling_frames >= 2)
            and cue_moved_or_gone
            and all(post_counts.get(k, 0) <= self._baseline_counts.get(k, 0) for k in post_counts)
        )

        unknown_dis = [
            d
            for d in self._shot_disappearances
            if d.color == "unknown"
            and d.pocket_dist <= max(45.0, d.pocket.radius * 2.2)
            and (d.shot_travel >= 8.0 or math.hypot(d.vx, d.vy) >= 3.0)
        ]
        unknown_dis.sort(key=lambda d: d.pocket_dist)

        for color, pre_n in self._baseline_counts.items():
            post_n = post_counts.get(color, 0)
            # Physical inventory cap: you can NEVER pot more balls of `color` than physically
            # exist in the game or remain on the table! E.g. in Snooker with 15 reds still on the
            # table (post_n == 15), a transient cue/hand phantom blob inflating pre_n to 16 MUST
            # yield missing_n == 0 (impossible to pot a 16th red!).
            inv_max = GAME_INVENTORIES[self.game_mode].get(color, pre_n)
            rem_cap = max(self.assigner.remaining.get(color, 0), post_n)
            effective_pre_n = min(pre_n, inv_max, rem_cap)
            missing_n = max(0, effective_pre_n - post_n)
            if missing_n <= 0:
                continue

            if color == "white" and self._scratch_pocket:
                confirmed_pots.append((color, self._scratch_pocket))
                continue

            matching_dis = [
                d
                for d in self._shot_disappearances
                if d.color == color
                and d.track_id not in used_disappear_ids
                and (
                    not self.require_cue
                    or d.shot_travel >= 3.0
                    or math.hypot(d.vx, d.vy) > 1.8
                    # Lip-hanging balls tapped straight into a pocket in 1 frame drop with ~0 pre-drop travel!
                    or (
                        d.was_locked
                        and (cue_moved_or_gone or (mini_tap and math.dist(base_cue_pts[0], (d.last_x, d.last_y)) <= 45))
                        and post_table_clear
                        and (not self._shot_had_obstruction or self._shot_free_rolling_frames >= 2)
                        and d.pocket_dist <= max(36.0, d.pocket.radius * 1.75)
                    )
                )
                # Guard against touching-ball occlusion (e.g. 14 resting right beside white cue ball!):
                # if a slow/stationary track disappeared outside the immediate pocket mouth AND another
                # visible ball sits right next to it, it was merged/occluded — NOT potted!
                and not (
                    d.pocket_dist > d.pocket.radius * 1.30
                    and math.hypot(d.vx, d.vy) < 1.8
                    and self._has_touching_neighbor(d.last_x, d.last_y, cur_positions, radius_px=24.0)
                )
            ]
            matching_dis.sort(key=lambda d: d.pocket_dist)

            matching_mid = [
                d
                for d in self._shot_midtable_losses
                if d.color == color
                and d.track_id not in used_midtable_ids
                and math.hypot(d.vx, d.vy) >= 3.5
                and (not self.require_cue or (d.pocket_dist <= 36.0 and d.was_locked))
            ]
            matching_mid.sort(key=lambda d: d.pocket_dist)

            any_mid_for_color = [
                d
                for d in self._shot_midtable_losses
                if d.color == color and d.track_id not in used_midtable_ids
            ]

            pre_pts_avail = [(bx, by) for cc, bx, by in self._baseline_positions if cc == color]
            cur_pts_color = [(cx, cy) for cc, cx, cy in cur_positions if cc == color]
            used_pre_idx: set[int] = set()
            if color == "red" and cur_pts_color and len(pre_pts_avail) > len(cur_pts_color):
                # Each surviving red can explain only one original position.
                distances = [[math.dist(a, b) for b in cur_pts_color] for a in pre_pts_avail]
                matched, _ = linear_sum_assignment(distances)
                used_pre_idx.update(matched)

            for i in range(missing_n):
                if i < len(matching_dis):
                    chosen = matching_dis[i]
                    used_disappear_ids.add(chosen.track_id)
                    confirmed_pots.append((color, chosen.pocket))
                    if pre_pts_avail:
                        near_idx = min(
                            (j for j in range(len(pre_pts_avail)) if j not in used_pre_idx),
                            key=lambda j: math.hypot(pre_pts_avail[j][0] - chosen.last_x, pre_pts_avail[j][1] - chosen.last_y),
                            default=None,
                        )
                        if near_idx is not None:
                            used_pre_idx.add(near_idx)
                    if fast_shot_budget > 0:
                        fast_shot_budget -= 1
                elif any(d.track_id not in used_disappear_ids for d in unknown_dis) and (
                    not self.require_cue or (cue_moved_or_gone and post_table_clear)
                ):
                    # A fast ball jumped onto a new track while its ghost held the slot briefly,
                    # then rolled straight into a pocket as 'unknown' -> link to the missing color!
                    chosen_u = next(d for d in unknown_dis if d.track_id not in used_disappear_ids)
                    used_disappear_ids.add(chosen_u.track_id)
                    confirmed_pots.append((color, chosen_u.pocket))
                    if fast_shot_budget > 0:
                        fast_shot_budget -= 1
                elif fast_shot_budget > 0 and matching_mid:
                    chosen_mid = matching_mid.pop(0)
                    used_midtable_ids.add(chosen_mid.track_id)
                    fast_shot_budget -= 1
                    confirmed_pots.append((color, chosen_mid.pocket))
                elif total_post < total_pre and (
                    not self.require_cue
                    or (strict_clean_subset and color != "white")
                ):
                    rem_indices = [j for j in range(len(pre_pts_avail)) if j not in used_pre_idx]
                    if rem_indices:
                        best_idx = max(
                            rem_indices,
                            key=lambda j: min(
                                (math.hypot(pre_pts_avail[j][0] - cx, pre_pts_avail[j][1] - cy) for cx, cy in cur_pts_color),
                                default=999.0,
                            ),
                        )
                        best_pt = pre_pts_avail[best_idx]
                        pocket, pdist = self._nearest_pocket(best_pt[0], best_pt[1], config.pockets)
                        if not self.require_cue:
                            if (
                                not self._has_touching_neighbor(best_pt[0], best_pt[1], cur_positions, radius_px=24.0)
                                and pdist <= pocket.radius * 2.2
                            ):
                                used_pre_idx.add(best_idx)
                                confirmed_pots.append((color, pocket))
                                if fast_shot_budget > 0:
                                    fast_shot_budget -= 1
                        else:
                            # Strict clean subset on a calm, clear live table (zero invented colors,
                            # cue moved/potted): infer exact potted ball even on stop-shots where White
                            # stops on the potted ball's old spot!
                            chosen_pocket = pocket
                            if any_mid_for_color:
                                mid_d = any_mid_for_color.pop(0)
                                used_midtable_ids.add(mid_d.track_id)
                                chosen_pocket = mid_d.pocket
                            used_pre_idx.add(best_idx)
                            confirmed_pots.append((color, chosen_pocket))
                            if fast_shot_budget > 0:
                                fast_shot_budget -= 1

        if self.game_mode == "8ball" and self.require_cue:
            # One physical disappearance permits at most one pot, even on a label swap.
            visible = sum(not t.missed_frames and t.seen_frames >= 3 and not t.spawned_in_hand
                          for t in self.tracks.values())
            budget = max(0, total_pre - max(total_post, visible))
            if len(confirmed_pots) > budget:
                direct = {d.color for d in self._shot_disappearances if d.track_id in used_disappear_ids}
                confirmed_pots.sort(key=lambda pair: pair[0] not in direct)
                confirmed_pots = confirmed_pots[:budget]

        surviving_shift = self._surviving_balls_max_shift(cur_positions)
        cue_key = "pyramid_cue" if self.game_mode == "pyramid" else "white"
        cue_potted = any(c == cue_key for c, _ in confirmed_pots)
        locked_roller_potted = any(
            d.track_id in used_disappear_ids and d.was_locked and d.shot_travel >= 16.0
            for d in self._shot_disappearances
        )
        # Physical zero-motion law: if a cue stick / hand waved over the table and EVERY single
        # surviving ball (including the cue ball!) stayed on the exact same spot (< 12px shift)
        # and no locked ball rolled into a pocket, ZERO real shot happened -> NEVER emit fake pots!
        no_real_ball_moved = (
            surviving_shift < 12.0
            and not cue_moved_or_gone
            and not mini_tap
            and not cue_potted
            and not locked_roller_potted
        )
        if no_real_ball_moved:
            self._baseline_counts = post_counts
            self._baseline_positions = self._current_positions()
            return [
                VisionEvent(
                    type="shot_cancelled",
                    game_mode=self.game_mode,
                    shot_id=shot_id,
                    message="Keine Kugel bewegt – Kö/Hand ignoriert",
                )
            ]

        # Physical Respot / Cue-Ball Law (Snooker & 8-Ball):
        # 1) If total balls on table INCREASED (`total_post > total_pre`) with no pots -> player just
        #    placed/respotted a ball back onto the table by hand!
        # 2) If NO balls were potted and the white cue ball was present before & after the shot yet
        #    barely moved (`white_shift < 10.0 px`) -> someone manually nudged/respotted an object ball
        #    (e.g. rolling Yellow/Blue back onto its spot), NOT a real cue shot!
        if not confirmed_pots:
            revealed = (self.game_mode == "8ball" and self.assigner.locked
                        and total_post <= sum(self.assigner.remaining.values())
                        and cue_shift >= 25 and self._shot_free_rolling_frames >= 2)
            if total_post > total_pre and not revealed:
                self._baseline_counts = post_counts
                self._baseline_positions = self._current_positions()
                return [
                    VisionEvent(
                        type="shot_cancelled",
                        game_mode=self.game_mode,
                        shot_id=shot_id,
                        message="Kugel zurückgelegt – kein Stoß",
                    )
                ]
            if (self.game_mode in ("snooker", "8ball") and base_cue_pts and cur_cue_pts
                    and cue_shift < 10 and not mini_tap):
                self._baseline_counts = post_counts
                self._baseline_positions = cur_positions
                return [VisionEvent(type="shot_cancelled", game_mode=self.game_mode, shot_id=shot_id,
                                    message="Weiße unbewegt – Hand-Respot ignoriert")]

        # Suppress fake miss / stolen turn when:
        # 1. No balls were potted and total physical displacement OR tracked ball travel is tiny
        #    (prevents label swaps, micro-jitter, or touching-ball flickers from firing fake misses!), OR
        # 2. A human hand moved/placed/respotted a ball manually (Ball-in-Hand / Strafball / Respot)
        #    so no ball ever rolled freely across open baize (`free_rolling_frames < 2`)!
        hand_only = self.require_cue and self._shot_had_hand and post_table_clear and total_pre == total_post
        hidden_stroke = (self._shot_had_obstruction or hand_only) and self._hidden_stroke_evidence(cur_positions)
        # A bridge hand can hide the entire contact. Require a second ball
        # displaced near the cue and a stable background before trusting a short stroke.
        contact = False
        if mini_tap and self._shot_had_hand and post_table_clear and total_pre == total_post:
            others = [(x, y) for c, x, y in cur_positions if c != "white"]
            shifts = [(math.dist(base_cue_pts[0], (x, y)), min(math.dist((x, y), q) for q in others))
                      for c, x, y in self._baseline_positions if c != "white" and others]
            contact = (any(d <= cue_shift + 36 and shift >= 10 for d, shift in shifts)
                       and sum(shift <= 5 for _, shift in shifts) >= len(shifts) // 2)
        fast_miss = (self._open_jump and post_table_clear and cue_shift >= 80
                     and self._baseline_counts == post_counts and not self._shot_had_obstruction)
        if not confirmed_pots and not hidden_stroke and (
            (surviving_shift < 18.0 and not mini_tap)
            or (self._shot_max_travel < 22.0 and not mini_tap)
            or (self._shot_had_hand and self._shot_free_rolling_frames < 2 and not contact and not fast_miss)
            or (self._shot_had_obstruction and self._shot_free_rolling_frames < 3)
        ):
            self._baseline_counts = post_counts
            self._baseline_positions = self._current_positions()
            return [
                VisionEvent(
                    type="shot_cancelled",
                    game_mode=self.game_mode,
                    shot_id=shot_id,
                    message="Kein echter Stoß – abgebrochen",
                )
            ]

        snooker_colors = {"yellow", "green", "brown", "blue", "pink", "black"}
        reds_on_table = post_counts.get("red", 0) if self.game_mode == "snooker" else None
        # Russian Pyramid (Freie Pyramide) contact rule:
        # Potting ANY ball directly into a pocket without touching another ball = Foul!
        # Guard stop-shots (where cue ball rolls across table and stops on the potted ball's spot)
        # by requiring BOTH surviving_shift < 8px AND max_surviving_travel < 12px!
        max_surviving_travel = max(
            (
                tr.shot_travel
                for tr in self.tracks.values()
                if tr.missed_frames == 0 and tr.stable_color != "unknown" and not tr.spawned_in_hand
            ),
            default=0.0,
        )
        merged_stop_shot = bool(self._shot_midtable_losses) or any(
            tr.missed_frames > 0
            and tr.track_id not in used_disappear_ids
            and tr.shot_travel >= 12.0
            and min(
                (math.hypot(tr.x - cx, tr.y - cy) for _, cx, cy in cur_positions),
                default=999.0,
            ) <= 45.0
            for tr in self.tracks.values()
        )
        pyramid_no_contact = (
            self.game_mode == "pyramid"
            and len(confirmed_pots) == 1
            and len(used_disappear_ids) <= 1
            and not merged_stop_shot
            and surviving_shift < 8.0
            and max_surviving_travel < 12.0
            and not self._pyramid_glancing_contact(cur_positions, used_disappear_ids)
            and not self._shot_had_obstruction
        )
        foul_occurred = False
        for color, pocket in confirmed_pots:
            # In Snooker & 8-Ball potting 'white' is a foul; in Russian Pyramid potting any ball is valid (+1)
            # UNLESS it rolled straight into a pocket without touching any other ball!
            is_foul = ((color == "white") and (self.game_mode != "pyramid")) or pyramid_no_contact
            if is_foul:
                foul_occurred = True
            needs_respot = (
                (
                    self.game_mode == "snooker"
                    and color in snooker_colors
                    and (reds_on_table is not None and reds_on_table > 0)
                )
                or pyramid_no_contact
            )
            if not self.external_rules:
                if needs_respot:
                    self._pending_respots.add(color)
                if not pyramid_no_contact:
                    self.assigner.mark_potted(color, reds_on_table=reds_on_table)
            lbl = BALL_LABELS_DE.get(color, color)
            cat = BALL_CATEGORIES.get(color, self.game_mode)
            pts = 0 if pyramid_no_contact else BALL_POINTS.get(color, 1)
            events.append(
                VisionEvent(
                    type="ball_potted",
                    game_mode=self.game_mode,
                    shot_id=shot_id,
                    ball=color,
                    ball_label=lbl,
                    ball_category=cat,
                    points=pts,
                    is_foul=is_foul,
                    needs_respot=needs_respot,
                    reds_remaining=reds_on_table,
                    pocket=pocket.id,
                    pocket_label=pocket.label,
                    message=(
                        f"Foul (kein Kontakt): {lbl} · {pocket.label} (1 Kugel zurücklegen)"
                        if pyramid_no_contact
                        else (
                            f"{lbl} · {pocket.label} (Bitte zurücklegen)"
                            if needs_respot
                            else f"{lbl} · {pocket.label}"
                        )
                    ),
                )
            )

        potted_count = len(confirmed_pots)
        non_foul_pots = (
            0
            if pyramid_no_contact
            else sum(
                1 for c, _ in confirmed_pots if not (c == "white" and self.game_mode != "pyramid")
            )
        )
        switch_turn = foul_occurred or (non_foul_pots == 0)

        events.append(
            VisionEvent(
                type="shot_ended",
                game_mode=self.game_mode,
                shot_id=shot_id,
                reds_remaining=reds_on_table,
                potted_count=potted_count,
                foul_occurred=foul_occurred,
                switch_turn=switch_turn,
                message=(
                    "Foul – Spielerwechsel"
                    if foul_occurred
                    else (
                        f"{non_foul_pots} Kugel(n) gelocht – Spieler bleibt dran"
                        if non_foul_pots > 0
                        else "Kein Treffer – Spielerwechsel"
                    )
                ),
            )
        )

        self._baseline_counts = post_counts
        self._baseline_positions = self._current_positions()
        return events

    def _ball_inside_mask(self, x: float, y: float, mask: Optional[np.ndarray]) -> bool:
        if mask is None:
            return False
        mh, mw = mask.shape[:2]
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < mw and 0 <= iy < mh:
            return bool(mask[iy, ix] > 0)
        return False

    def _is_real_roller(self, tr: BallTrack, visible_tracks, hand_mask) -> bool:
        if self._ball_inside_mask(tr.x, tr.y, hand_mask):
            return False
        if tr.seen_frames < 3:
            return False
        disp = math.hypot(tr.x - tr.anchor_x, tr.y - tr.anchor_y)
        in_tight_pack = any(
            other.track_id != tr.track_id
            and math.hypot(other.x - tr.x, other.y - tr.y) <= 28.0
            for other in visible_tracks
        )
        # Clear fast jump (>= 15px in 1 step and >= 24px from resting anchor) on an OPEN ball
        # immediately proves a real shot at low FPS (never fires on tight-pack neighbor swaps)!
        if (not in_tight_pack) and tr.inst_speed >= 15.0 and disp >= 24.0:
            return True
        if not (tr.inst_speed > 3.0 and tr.speed > 2.4 and tr.consistent_dir):
            return False
        min_disp = 18.0 if in_tight_pack else 8.5
        return disp >= min_disp

    def _record_travel(self, visible_tracks, hand_mask, max_free_inst_speed):
        cur_max_travel = max(
            (tr.shot_travel for tr in visible_tracks if not self._ball_inside_mask(tr.x, tr.y, hand_mask)),
            default=0.0,
        )
        self._shot_max_travel = max(self._shot_max_travel, cur_max_travel)
        if max_free_inst_speed > 3.2:
            self._shot_free_rolling_frames += 1

    def _separate_dark_pair(self, frame, balls, pockets):
        # Only use a relative comparison when both dark balls are on the rack.
        # The camera loses blue saturation at the rails.
        if not (self.assigner.remaining.get("black") and self.assigner.remaining.get("blue")):
            return
        dark = [b for b in balls if b.color in ("black", "blue")]
        if len(dark) != 2 or any(b.color != "black" for b in dark):
            return

        def blue_level(ball):
            x, y = round(ball.x), round(ball.y)
            patch = frame[max(0, y-6):y+6, max(0, x-6):x+6, 0]
            return float(np.median(patch)) if patch.size else 0.

        (low, black), (high, blue) = sorted(((blue_level(b), b) for b in dark), key=lambda pair: pair[0])
        if (black.class_probs.get("black", 0) >= .9 and 25 <= high <= 80 and high - low >= 15
                and any(math.hypot(blue.x-p.x, blue.y-p.y) < p.radius * 3 for p in pockets)):
            probs = blue.class_probs.copy()
            mass = probs.get("black", 0.) + probs.get("blue", 0.)
            probs.update(blue=mass * .8, black=mass * .2)
            blue.class_probs = probs

    @staticmethod
    def _pocket_white(frame, pocket):
        """Fraction of the pocket centre covered by pixels bright in all three channels."""
        x, y = round(pocket.x), round(pocket.y)
        r = min(14, max(1, round(.72 * pocket.radius)))
        patch = frame[max(0, y-r):y+r, max(0, x-r):x+r]
        if not patch.size:
            return 0.
        mask = cv2.inRange(patch, (126, 126, 126), (255, 255, 255))
        return cv2.countNonZero(mask) / mask.size

    @staticmethod
    def _rail_cluster(mask, detections):
        """A compact group of balls can join the rail in the dilated hand mask."""
        if mask is None:
            return False
        x, y, w, h = cv2.boundingRect(mask)
        if not (0 < w <= 100 and 0 < h <= 100):
            return False
        balls = [b for b in detections if b.confidence >= .8 and 13 <= b.radius <= 19
                 and x <= b.x < x+w and y <= b.y < y+h]
        if len(balls) < 3:
            return False
        residual = mask[y:y+h, x:x+w].copy()
        area = cv2.countNonZero(residual)
        for b in balls:
            cv2.circle(residual, (round(b.x)-x, round(b.y)-y), round(b.radius)+12, 0, -1)
        return cv2.countNonZero(residual) < .04 * area

    @staticmethod
    def _pocket_fragment(ball, pockets):
        # A sunken red can remain visible as a small disc. Keep full-size
        # balls hanging on the jaws, and never apply this to dark colours.
        return (ball.color == "red" and ball.radius < 13.5
                and any(math.hypot(ball.x-p.x, ball.y-p.y) <= p.radius * 1.07 for p in pockets))

    def _watch_cue_drop(self, frame, pockets, cue, hand_mask):
        # The detector deliberately excludes balls inside a pocket. Look for a
        # new bright patch just as White leaves the cloth, before losing its track.
        if self._cue_handled:
            if (cue and self._cue_view and cue.inst_speed >= 15
                    and (cue.consistent_dir or math.hypot(cue.x - cue.anchor_x, cue.y - cue.anchor_y) >= 45)
                    and not cue.spawned_in_hand and not self._ball_inside_mask(cue.x, cue.y, hand_mask)):
                self._cue_handled = False
                return
            if (cue and not cue.spawned_in_hand and cue.seen_frames >= 3
                    and cue.speed < 2 and cue.last_obs_probs.get("white", 0) >= .5):
                # Restore the cue anchor even if a different ball is still hidden.
                self._baseline_positions = [pt for pt in self._baseline_positions if pt[0] != "white"]
                self._baseline_positions.append(("white", cue.x, cue.y))
                cue.anchor_x, cue.anchor_y = cue.x, cue.y
                # A cue placed on a hidden cluster is still being arranged.
                # A new stroke can start as soon as the cue leaves that cluster.
                self._cue_view = {p.id: self._pocket_white(frame, p) for p in pockets}
                missing = Counter(self._baseline_counts) - Counter(self._current_stable_counts())
                self._cue_handled = bool(missing) and any(
                    t is not cue and math.hypot(cue.x - t.x, cue.y - t.y) < 45
                    for t in self.tracks.values()
                )
            return
        if cue:
            self._pocket_hits = 0
            self._cue_gap = 0
            self._scratch_pocket = None
            self._cue_view = {p.id: self._pocket_white(frame, p) for p in pockets}
            return
        self._cue_gap += 1
        if self._cue_gap > 4 or not self._cue_view:
            return
        # A hand lifting the cue ball can be disconnected from the rail mask.
        # Check the old cue spot locally during the first missing frames only.
        spot = next(((round(x), round(y)) for c, x, y in self._baseline_positions if c == "white"), None)
        if spot and not self._scratch_pocket:
            x, y = spot
            patch = frame[max(0, y-22):y+22, max(0, x-22):x+22]
            if patch.size:
                b, g, r = cv2.split(patch.astype(np.int16))
                if np.mean((r-b > 36) & (r-g > 10) & (g > 75) & (r > 110)) > .35:
                    self._cue_handled = True
                    self._cue_view.clear()
                    return
        hits = [p for p in pockets if not self._ball_inside_mask(p.x, p.y, hand_mask)
                and self._pocket_white(frame, p) - self._cue_view.get(p.id, 1.) >= .14]
        if len(hits) == 1:
            self._pocket_hits = self._pocket_hits + 1 if self._scratch_pocket == hits[0] else 1
            self._scratch_pocket = hits[0]

    def _record_rest(self, clear: bool) -> None:
        if not clear:
            self._rest_views.clear()
            return
        self._rest_views.append({t.track_id: t.last_obs_probs for t in self.tracks.values()
                                 if not t.missed_frames and not t.spawned_in_hand})

    def _stable_pool_balls(self, frame, balls, mask, pockets):
        """Keep a ball's centre through box jitter only while the same pixels remain."""
        def patch(b):
            return cv2.getRectSubPix(frame, (21, 17), (b.x, b.y))

        result = list(balls)
        # An off-centre table can leave a playable strip beyond YOLO's margin.
        if len(pockets) == 6 and not any(b.color == "white" for b in balls):
            xs = sorted(p.x for p in pockets)
            for left, right in ((int(xs[0]), 52), (frame.shape[1]-52, int(xs[-1]))):
                if right <= left:
                    continue
                start = max(0, left-14)
                bright = cv2.inRange(frame[:, start:right+14], (140,140,140), (255,255,255))
                for contour in cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    u,v,w,h = cv2.boundingRect(contour)
                    x,y = start+u+w/2, v+h/2
                    if (left <= x <= right and 18 <= w <= 30 and 12 <= h <= 24
                            and cv2.contourArea(contour) > .6*w*h and 45 < y < frame.shape[0]-45
                            and not self._ball_inside_mask(x,y,mask)
                            and all(math.hypot(x-p.x,y-p.y)>1.5*p.radius for p in pockets)
                            and all(math.hypot(x-b.x,y-b.y)>18 for b in balls)):
                        result.append(DetectedBall(x=x,y=y,radius=16,color="white",white_ratio=.8,
                                                   confidence=.65,class_probs={"white":.85}))
                        break
        for old, reference in self._pool_views:
            if self._ball_inside_mask(old.x, old.y, mask):
                continue
            # Reject low-contrast cloth speckles even if they remain static.
            if (np.count_nonzero(reference.max(2) >= 100) < 12
                    or cv2.norm(reference, patch(old), cv2.NORM_L1) > 8 * reference.size):
                continue
            idx = next((i for i, b in enumerate(result)
                        if math.hypot(b.x-old.x, b.y-old.y) < 14), None)
            if idx is None:
                # A rim fragment next to a real ball must never become a second ball.
                if any(math.hypot(old.x-p.x, old.y-p.y) < p.radius * 1.5 for p in pockets):
                    continue
                result.append(old)
            else:
                result[idx] = old
        # A stripe touching a dark solid can disappear from YOLO entirely.
        # Check for a separate pair of caps just outside the detected ball.
        if self.assigner.locked and len(result) < sum(self.assigner.remaining.values()):
            for b in list(result):
                if not (b.color.startswith("solid_") or b.color == "eight_8"):
                    continue
                roi = cv2.getRectSubPix(frame, (89, 89), (b.x, b.y))
                caps = cv2.inRange(roi, (125, 125, 125), (255, 255, 255))
                cv2.circle(caps, (44,44), 13, 0, -1)
                for contour in cv2.findContours(cv2.dilate(caps, np.ones((9,9),np.uint8)),
                                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    u,v,w,h = cv2.boundingRect(contour)
                    if not (20 <= w <= 34 and 15 <= h <= 30):
                        continue
                    cx,cy = b.x+u+w/2-44, b.y+v+h/2-44
                    if (math.hypot(cx-b.x,cy-b.y)>33 or self._ball_inside_mask(cx,cy,mask)
                            or any(math.hypot(cx-a.x,cy-a.y)<19 for a in result)
                            or any(math.hypot(cx-p.x,cy-p.y)<1.6*p.radius for p in pockets)):
                        continue
                    pixels = cv2.getRectSubPix(frame,(21,17),(cx,cy))
                    dark = pixels[pixels.max(2)<72]
                    if len(dark)<95 or not 65<=np.count_nonzero(pixels.min(2)>125)<=180:
                        continue
                    blue,green,red = np.median(dark,axis=0)
                    if green>blue+6 and green>red and self.assigner.remaining.get("stripe_14"):
                        result.append(DetectedBall(x=cx,y=cy,radius=15,color="stripe_14",
                                                   confidence=.5,class_probs={"stripe_14":.5}))
                        break
        # A short roll may leave only the two white caps visible. Look locally
        # around a missing stripe, never across the whole table or inside a hand.
        for c, x, y in self._baseline_positions:
            if (not c.startswith("stripe_") or not self.assigner.remaining.get(c)
                    or any(math.hypot(b.x-x, b.y-y) < 15 for b in result)):
                continue
            roi = cv2.getRectSubPix(frame, (103, 103), (float(x), float(y)))
            caps = cv2.inRange(roi, (125, 125, 125), (255, 255, 255))
            blobs = cv2.dilate(caps, np.ones((9, 9), np.uint8))
            for contour in cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                u, v, w, h = cv2.boundingRect(contour)
                if not (20 <= w <= 35 and 15 <= h <= 31):
                    continue
                points = caps[v:v+h, u:u+w]
                if not 30 <= cv2.countNonZero(points) <= 180 or cv2.connectedComponents(points)[0] < 3:
                    continue
                cx, cy = x + u + w/2 - 51, y + v + h/2 - 51
                if (self._ball_inside_mask(cx, cy, mask)
                        or any(math.hypot(cx-p.x, cy-p.y) < p.radius * 1.4 for p in pockets)
                        or any(math.hypot(b.x-cx, b.y-cy) < 19 for b in result)):
                    continue
                core = cv2.getRectSubPix(frame, (21, 17), (cx, cy))
                if np.count_nonzero(core.max(2) < 48) >= 90:
                    result.append(DetectedBall(x=cx, y=cy, radius=15, color=c,
                                               confidence=.5, class_probs={c: .5}))
                    break
        # Keep the original reference, never integrate gradual movement as drift.
        previous = {id(b): view for b, view in self._pool_views}
        self._pool_views = [(b, previous[id(b)] if id(b) in previous else patch(b))
                              for b in result if b.color not in ("white", "unknown")
                              and not self._ball_inside_mask(b.x, b.y, mask)]
        return result

    def _pool_rest(self):
        # Rebuild identities from settled observations, without carrying a collision
        # through to the next shot. A stationary ball has a strong positional prior.
        evidence = {}
        for tid, tr in self.tracks.items():
            if tr.missed_frames or tr.spawned_in_hand or tr.seen_frames < 2:
                continue
            votes = Counter()
            for view in self._rest_views:
                votes.update(view.get(tid, {}))
            if not votes:
                votes.update(tr.last_obs_probs)
            total = sum(votes.values()) or 1.
            scores = {c: v / total for c, v in votes.items()}
            # Keep a solid with a small number patch when the stripe alternative
            # would require a large white cap. Use actual pixels, not exposure ratio.
            if tr.pool_cap < .18:
                for color in scores:
                    if color.startswith("stripe_"):
                        scores[color] *= .35
            cue_likely = scores.get("white", 0) >= .2 and max(scores, key=scores.get) == "white"
            for c, x, y in self._baseline_positions:
                if cue_likely and c != "white":
                    continue
                if math.hypot(x-tr.x, y-tr.y) < 10 and scores.get(c, 0) >= .025:
                    scores[c] *= 5
            evidence[tid] = scores
            if cue_likely:
                scores["white"] *= 2
        assigned = self.assigner.assign(evidence, min_slot_prob=.01)
        if len(assigned) != len(evidence):
            return
        for tid, (c, prob) in assigned.items():
            tr = self.tracks[tid]
            tr.assigned_color, tr.assigned_conf = c, min(prob, 1.)
            tr.belief = tr.last_obs_probs.copy()

    def _reconcile_rest(self) -> None:
        """Reassign stable endpoints from fresh observations within the starting rack."""
        if self.game_mode == "8ball" and self.require_cue and self.assigner.locked:
            self._pool_rest()
            return
        if len(self._rest_views) < self._rest_views.maxlen or not self._baseline_counts:
            return
        views = self._rest_views
        ids = views[-1].keys()
        if not ids or any(v.keys() != ids for v in views):
            return
        # Do not let a missed track or a new candidate steal a slot.
        if any(t.missed_frames <= 2 and t.track_id not in ids for t in self.tracks.values()):
            return
        evidence = {}
        for tid in ids:
            tr = self.tracks[tid]
            votes = Counter()
            for v in views:
                votes.update(v[tid])
            scores = {c: n / len(views) for c, n in votes.items()}
            # A stripe can stop on its white cap. Keep the prior as a competing
            # hypothesis while assigning the single cue across the whole table.
            if self.game_mode == "8ball" and tr.white_ratio >= .62:
                for c, prob in tr.belief.items():
                    if c.startswith("stripe_"):
                        scores[c] = max(scores.get(c, 0), .85 * prob)
            evidence[tid] = scores
        fresh = GlobalBallAssigner(self.game_mode)
        allowed = Counter(self._baseline_counts) & Counter(self.assigner.remaining)
        if not allowed:
            return
        fresh.lock(dict(allowed))
        result = fresh.assign(evidence, min_slot_prob=.12)
        if len(result) != len(ids):
            return
        changes = [(self.tracks[i], c, prob) for i, (c, prob) in result.items()
                   if c != self.tracks[i].stable_color]
        # After a collision the surviving ball may inherit the potted track.
        # Allow one missing slot to change only with consistent independent views.
        replaced = Counter(t.stable_color for t, _, _ in changes if t.stable_color != "unknown")
        lost = replaced - Counter(c for _, c, _ in changes)
        if lost:
            if (self.game_mode != "snooker" or sum(lost.values()) != 1
                    or sum(self._baseline_counts.values()) != len(ids) + 1 or "white" in lost
                    or any(min(v[t.track_id].get(c, 0) for v in views) < .80 for t, c, _ in changes)):
                return
        if not changes or any(prob < .7 or prob < evidence[t.track_id].get(t.stable_color, 0) + .35
                              for t, c, prob in changes):
            return
        for tr, c, prob in changes:
            tr.assigned_color, tr.assigned_conf = c, prob
            tr.belief = evidence[tr.track_id].copy()
            tr.mismatch_calm_frames = 0

    def _ready_to_score(self, frame_time: Optional[float]) -> bool:
        """Require rest and recheck temporary gaps before committing a shot."""
        # Give trailing balls extra time when another ball has already vanished.
        if frame_time is None:
            minimum = max(4, self.settle_frames) if self.require_cue else self.settle_frames
            quiet = self._calm_streak >= minimum
        else:
            rest_seconds = 0.27
            if self.require_cue:
                rest_seconds = 0.75 if self._shot_disappearances else 0.45
                if self.game_mode == "8ball" and any(
                        t.stable_color == "white" and not t.missed_frames and t.seen_frames >= 5
                        and t.speed < 1.0 and t.inst_speed < 1.0 for t in self.tracks.values()):
                    rest_seconds = .50
            quiet = self._calm_streak >= 4 and frame_time - self._quiet_since >= rest_seconds
        if quiet and self.require_cue and self.game_mode in ("snooker", "8ball"):
            # A unique colour can blink out near a rail just like the cue.
            visible_now = {tr.stable_color for tr in self.tracks.values()
                           if not tr.missed_frames and tr.seen_frames >= 2 and not tr.spawned_in_hand}
            missing_single = any(
                n and c not in visible_now and c not in self._pending_respots
                and (c == "white" or (self.game_mode == "snooker" and c != "red"))
                for c, n in self._baseline_counts.items()
            )
            any_blink = any(
                tr.seen_frames >= 5
                and 1 <= tr.missed_frames <= 2
                and tr.stable_color != "unknown"
                and not tr.spawned_in_hand
                for tr in self.tracks.values()
            )
            any_pocket_edge_young = any(
                tr.spawned_near_pocket
                and tr.missed_frames == 0
                and 2 <= tr.seen_frames < 6
                and tr.stable_color != "unknown"
                and not tr.spawned_in_hand
                for tr in self.tracks.values()
            )
            if missing_single and (
                self._settle_verify_wait < 10 or (
                    frame_time is not None and frame_time - self._quiet_since < 1.15
                )
            ):
                # Recheck a missing singleton before committing a pot.
                self._settle_verify_wait += 1
                quiet = False
            elif (any_blink or any_pocket_edge_young) and self._settle_verify_wait < 6:
                # Wait briefly for any 1-2 frame detector blink to resolve before checking inventory
                self._settle_verify_wait += 1
                quiet = False
        return quiet

    def _pyramid_return(self, health, hand_mask):
        # Count only a fully visible, settled table. All old whites can
        # still be present during a foul, so one matching track proves nothing.
        positions = self._current_positions()
        expected = Counter(self.assigner.remaining)
        clear = (not health.hand_detected and not health.obstructed
                 and Counter(c for c, _, _ in positions) == expected
                 and all(t.speed < 1.8 and t.inst_speed < 3 and not self._ball_inside_mask(t.x, t.y, hand_mask)
                         for t in self.tracks.values() if not t.missed_frames))
        self._return_streak = self._return_streak + 1 if clear else 0
        if self._return_streak < 5:
            return []
        self._return_streak = self._idle_drop_confirm = 0
        self._baseline_positions = positions
        self._baseline_counts = dict(+expected)
        self._baseline_ready = True
        self._respot_cooldown = .30
        returned = sorted(self._pending_respots)
        self._pending_respots.clear()
        return [VisionEvent(type="ball_respotted", game_mode="pyramid", ball=c,
                            ball_label=BALL_LABELS_DE[c], message="Kugel zurückgelegt ✓")
                for c in returned]

    def update(
        self,
        warped_frame: np.ndarray,
        detections: List[DetectedBall],
        config: CalibrationConfig,
        health: TableHealth,
        hand_mask: Optional[np.ndarray] = None,
        frame_time: Optional[float] = None,
    ) -> Tuple[List[DetectedBall], List[VisionEvent]]:
        elapsed = (max(0., frame_time - self._last_frame_time)
                   if frame_time is not None and self._last_frame_time is not None else 1 / 20)
        if frame_time is not None:
            if self._last_frame_time is not None and frame_time - self._last_frame_time > 1.0:
                self.reset_baseline()
            self._last_frame_time = frame_time
        events: List[VisionEvent] = []
        motion_ratio = self._frame_motion_ratio(warped_frame, config)

        if self.require_cue and self.game_mode == "pyramid":
            # A sunk ball can leave a small bright crescent just outside the pocket mask.
            detections = [b for b in detections if not (
                b.radius < 15 and any(math.hypot(b.x-p.x, b.y-p.y) < 1.45*p.radius for p in config.pockets)
            )]

        if self.require_cue and self.game_mode == "snooker":
            detections = [b for b in detections if not self._pocket_fragment(b, config.pockets)]
            if health.hand_detected and not health.obstructed and self._rail_cluster(hand_mask, detections):
                health.hand_detected = False
                hand_mask = None

        if health.obstructed:
            self._return_streak = 0
            self._rest_views.clear()
            if (self.state == "IDLE" and self.require_cue and self.assigner.locked
                    and self._baseline_ready and not self._pending_respots
                    and self.game_mode in ("snooker", "8ball") and not self._respot_cooldown):
                self._occluded_idle = True
                self._clear_frames = 0
            if self.state in ("SHOT_IN_PROGRESS", "SETTLING"):
                self._shot_had_obstruction = True
                self._shot_had_hand = True
                self._calm_streak = 0
            self._quiet_since = None
            return [], events

        record_dis = self.state in ("SHOT_IN_PROGRESS", "SETTLING")
        if (warped_frame is not None and self.game_mode == "snooker" and self.require_cue
                and self.assigner.locked and not health.hand_detected):
            self._separate_dark_pair(warped_frame, detections, config.pockets)
        if self.game_mode == "8ball" and self.require_cue and warped_frame is not None:
            detections = self._stable_pool_balls(warped_frame, detections, hand_mask, config.pockets)
        tracked = self._update_tracks(
            detections, config, record_disappearances=record_dis, hand_mask=hand_mask,
            hand_detected=health.hand_detected,
        )

        if (self.game_mode == "pyramid" and self.state == "IDLE"
                and self.assigner.locked and self._pending_respots):
            return tracked, self._pyramid_return(health, hand_mask)

        # Keep the actual mask for contact and trajectory checks. An aiming
        # hand may not veto settlement if every expected ball is observed now.
        if self.require_cue and health.hand_detected and self.assigner.locked:
            expected = Counter(self.assigner.remaining)
            for color in self._pending_respots:
                if color not in self._baseline_counts:
                    expected.pop(color, None)
            if self.game_mode == "8ball" and self.state == "SETTLING" and self._calm_streak >= 3:
                # A new bridge hand away from an observed pocket should not join two shots.
                for lost in self._shot_disappearances:
                    if (lost.color != "white" and lost.shot_travel >= 20
                            and lost.pocket_dist <= max(45, 2 * lost.pocket.radius)
                            and not self._ball_inside_mask(lost.pocket.x, lost.pocket.y, hand_mask)
                            and not self._ball_inside_mask(lost.last_x, lost.last_y, hand_mask)):
                        expected.pop(lost.color, None)
            if expected and Counter(self._current_stable_counts()) == expected:
                health.hand_detected = False

        blocked = self.require_cue and record_dis and health.hand_detected
        if blocked:
            self._calm_streak = self._settle_verify_wait = 0
            self._quiet_since = None
            self._shot_had_hand = True

        # Track dynamic hand/arm entry & withdrawal (ignores static clipped rail corners or fixed lamp shades!)
        if hand_mask is not None:
            if self._prev_hand_mask is not None and self._prev_hand_mask.shape == hand_mask.shape:
                hand_change_px = int(cv2.countNonZero(cv2.absdiff(hand_mask, self._prev_hand_mask)))
                if hand_change_px >= 900:
                    self._dynamic_hand_cooldown = 8
            self._prev_hand_mask = hand_mask.copy()
        if self._dynamic_hand_cooldown > 0:
            self._dynamic_hand_cooldown -= 1
        self._post_shot_cooldown = max(0., round(self._post_shot_cooldown - elapsed, 8))
        self._respot_cooldown = max(0., round(self._respot_cooldown - elapsed, 8))

        # Compute both overall ball speed and "free-rolling" directional motion (balls NOT carried by a hand!):
        # Requiring directional EMA speed > 2.6 AND net displacement >= 8px from resting anchor kills
        # in-place cluster oscillations (e.g. y = 268 <-> 272 -> net 0.3px!) while catching real shots!
        visible_tracks = [tr for tr in self.tracks.values() if tr.missed_frames == 0 and tr.stable_color != "unknown"]
        max_speed = max((tr.speed for tr in visible_tracks), default=0.0)
        free_inst_speeds = [
            tr.inst_speed
            for tr in visible_tracks
            if not self._ball_inside_mask(tr.x, tr.y, hand_mask)
        ]
        max_free_inst_speed = max(free_inst_speeds, default=0.0)
        real_free_roller = any(self._is_real_roller(tr, visible_tracks, hand_mask) for tr in visible_tracks)
        ball_touched_by_hand = any(
            tr.inst_speed > 2.2 and self._ball_inside_mask(tr.x, tr.y, hand_mask)
            for tr in visible_tracks
        )

        if (warped_frame is not None and self.require_cue and self.game_mode == "snooker"
                and self.assigner.locked and self.state == "IDLE" and "white" not in self._pending_respots):
            self._watch_cue_drop(warped_frame, config.pockets,
                                 next((t for t in visible_tracks if t.stable_color == "white"), None), hand_mask)

        # Low-FPS fast-shot safety backup: ONLY trigger if the old cue-ball spot is now PHYSICALLY EMPTY
        # (no ball of ANY color within 24px -> impossible for a label swap to fake a teleport!)
        # AND the cue ball reappeared away from hand with real white_ratio >= 0.55!
        cue_teleported_disp = 0.0
        fast_idle_rescue = False
        if (
            self.state == "IDLE"
            and self._baseline_ready
            and not self._occluded_idle
            and not ball_touched_by_hand
        ):
            cue_key = "pyramid_cue" if self.game_mode == "pyramid" else "white"
            base_cues = [(bx, by) for cc, bx, by in self._baseline_positions if cc == cue_key]
            cur_cues = [
                tr
                for tr in visible_tracks
                if tr.stable_color == cue_key
                and tr.seen_frames >= 2
                and not tr.spawned_in_hand
                and (cue_key == "pyramid_cue" or tr.white_ratio >= 0.55
                     or (self.game_mode == "snooker" and tr.last_obs_probs.get("white", 0) >= .9))
                and not self._ball_inside_mask(tr.x, tr.y, hand_mask)
            ]
            stable_now_chk = self._current_stable_counts(include_pocket_edge=True)
            total_base = sum(self._baseline_counts.values())
            total_now = sum(stable_now_chk.values())
            clean_drop_now = (
                1 <= (total_base - total_now) <= 3
                and all(stable_now_chk.get(k, 0) <= self._baseline_counts.get(k, 0) for k in stable_now_chk)
            )
            if len(base_cues) == 1 and len(cur_cues) == 1:
                bx0, by0 = base_cues[0]
                old_spot_occupied = any(
                    math.hypot(tr.x - bx0, tr.y - by0) <= 24.0 for tr in visible_tracks
                )
                d_cue = math.hypot(cur_cues[0].x - bx0, cur_cues[0].y - by0)
                if not old_spot_occupied:
                    if self._dynamic_hand_cooldown == 0 and d_cue >= 45.0:
                        cue_teleported_disp = d_cue
                    elif (
                        self.require_cue
                        and not health.hand_detected
                        and d_cue >= 32.0
                        and (clean_drop_now or self._dynamic_hand_cooldown == 0)
                    ):
                        cue_teleported_disp = d_cue

            # Fast-pot / stop-shot / White-straight-in-pocket rescue in IDLE:
            # If a blazing fast shot finished while the hand cooldown was active (or White stopped
            # after moving 15-40px while potting a Red, or White itself rocketed into a pocket),
            # never freeze in IDLE or overwrite baseline — trigger clean shot evaluation once calm!
            if (
                self.require_cue
                and self.assigner.locked
                and "white" not in self._pending_respots
                and self._respot_cooldown == 0
                and self._post_shot_cooldown == 0
                and not health.hand_detected
                and clean_drop_now
                and (len(base_cues) == 1 or self.game_mode == "pyramid")
            ):
                white_gone_now = (
                    len(base_cues) == 1
                    and self._baseline_counts.get(cue_key, 0) >= 1
                    and stable_now_chk.get(cue_key, 0) == 0
                    and (self.game_mode != "snooker" or self._scratch_pocket is not None
                         or total_base - total_now > 1)
                    and not any(tr.stable_color == cue_key and tr.missed_frames <= 1 for tr in self.tracks.values())
                )
                white_shifted_now = (
                    len(base_cues) == 1
                    and len(cur_cues) == 1
                    and math.hypot(cur_cues[0].x - base_cues[0][0], cur_cues[0].y - base_cues[0][1]) >= 15.0
                )
                cur_pos_now = self._current_positions() if self.game_mode == "pyramid" else []
                pyramid_any_moved = (
                    self.game_mode == "pyramid"
                    and self._surviving_balls_max_shift(cur_pos_now) >= 12.0
                )
                pyramid_direct_drop = False
                if (
                    self.game_mode == "pyramid"
                    and not pyramid_any_moved
                    and (total_base - total_now) in (1, 2)
                    and self._dynamic_hand_cooldown == 0
                    and self._baseline_positions
                    and cur_pos_now
                ):
                    # Catch blazing-fast 1-frame direct pots (e.g. ball near pocket mouth dropped
                    # in <100ms with zero other balls moving) while ignoring tight-rack merges!
                    vanished_pts = [
                        (bx, by)
                        for _, bx, by in self._baseline_positions
                        if min((math.hypot(bx - cx, by - cy) for _, cx, cy in cur_pos_now), default=999.0) >= 24.0
                    ]
                    if len(vanished_pts) == total_base - total_now == 2:
                        a, b = vanished_pts
                        # Both balls must have been touching at the same pocket.
                        for pocket in config.pockets:
                            center = (pocket.x, pocket.y)
                            near, far = sorted((math.dist(a, center), math.dist(b, center)))
                            if math.dist(a, b) <= 42 and near <= 1.8*pocket.radius and far <= 3.2*pocket.radius:
                                pyramid_direct_drop = True
                                break
                    elif len(vanished_pts) == total_base - total_now == 1:
                        vx0, vy0 = vanished_pts[0]
                        if not self._has_touching_neighbor(vx0, vy0, cur_pos_now, radius_px=42.0):
                            pyramid_direct_drop = True
                if white_gone_now or white_shifted_now or pyramid_any_moved or pyramid_direct_drop:
                    self._idle_drop_confirm += 1
                    req_confirm = (
                        10 if (white_gone_now and self.game_mode != "pyramid")
                        else (6 if pyramid_direct_drop else 5)
                    )
                    if self._idle_drop_confirm >= req_confirm:
                        fast_idle_rescue = True
                else:
                    self._idle_drop_confirm = 0
            else:
                self._idle_drop_confirm = 0
        else:
            self._idle_drop_confirm = 0

        cooldown_ok = (
            self._respot_cooldown == 0
            and ((self._post_shot_cooldown == 0) or (max_free_inst_speed > 9.5) or (cue_teleported_disp >= 32.0))
        )
        if self.require_cue and self.game_mode in ("snooker", "8ball"):
            real_free_roller = any(
                tr.stable_color == "white" and not tr.spawned_in_hand and self._is_real_roller(tr, visible_tracks, hand_mask)
                for tr in visible_tracks
            )
            # Mini-tap sensitivity: a soft touch (White creeps >= 7px off its resting spot,
            # outside any hand blob) is a real stroke too, e.g. kissing a Red hanging over a pocket!
            if not real_free_roller and self.state == "IDLE" and self._baseline_ready:
                real_free_roller = any(
                    tr.stable_color == "white"
                    and not tr.spawned_in_hand
                    and tr.seen_frames >= 5
                    and tr.missed_frames == 0
                    and not self._ball_inside_mask(tr.x, tr.y, hand_mask)
                    and math.hypot(tr.x - tr.anchor_x, tr.y - tr.anchor_y) >= SOFT_CUE_SHIFT
                    and (tr.inst_speed >= 1.6 or tr.consistent_dir)
                    for tr in visible_tracks
                )
            # A return of the White cue ball from ball-in-hand is not a stroke; however,
            # a forgotten colored respot (yellow..black) must NEVER freeze shot detection!
            if "white" in self._pending_respots or self._cue_handled:
                real_free_roller = False
                cue_teleported_disp = 0.0
                fast_idle_rescue = False
            # A colour returning must not swallow a distinct fast cue stroke.
            if self._respot_cooldown and self._baseline_counts.get("white") and not ball_touched_by_hand:
                cooldown_ok = real_free_roller and any(
                    t.stable_color == "white" and t.inst_speed >= 15 and t.seen_frames >= 5
                    and t.last_obs_probs.get("white", 0) >= .8 for t in visible_tracks)
        shot_start_moving = (real_free_roller or cue_teleported_disp >= 32.0 or fast_idle_rescue) and cooldown_ok
        if self.require_cue and not self.assigner.locked:
            shot_start_moving = False
        # Once a shot is already in progress, keep tracking until all balls settle:
        # Use 2.8 px/frame + consistent_dir hysteresis in SETTLING so a single 1-frame 2.5px box
        # twitch on a stationary ball NEVER resets SETTLING back to SHOT_IN_PROGRESS!
        has_directional_motion = any(
            tr.speed > 2.6 and tr.consistent_dir for tr in visible_tracks
        )
        is_moving = (max_speed > 2.8) or has_directional_motion or (motion_ratio > 0.045)
        is_restarting_motion = (max_speed > 3.8) or has_directional_motion or (motion_ratio > 0.055)

        # A slow roller may never cross the per-frame velocity threshold.
        # Compare with the start of the entire quiet interval, not the last frame.
        if self.require_cue and record_dis:
            positions = {t.track_id: (t.x, t.y) for t in visible_tracks
                         if t.seen_frames >= 2 and not t.spawned_in_hand}
            if not self._calm_streak or positions.keys() != self._settle_origin.keys() or any(
                math.dist(pt, self._settle_origin[tid]) > 3.0 for tid, pt in positions.items()
            ):
                self._settle_origin = positions
                self._quiet_since = frame_time
                self._calm_streak = 0
                self._settle_verify_wait = 0

        if self.require_cue and record_dis and self.game_mode in ("snooker", "8ball"):
            if not self._calm_streak:
                self._rest_views.clear()
            self._record_rest(not blocked and not is_moving)

        if self.state == "IDLE":
            recovered = False
            if self._occluded_idle:
                # A player leaning over the table can hide the entire stroke.
                # Preserve the last free view until tracks have settled again.
                rolling = real_free_roller and any(
                    t.stable_color == "white" and t.consistent_dir for t in visible_tracks)
                if self._pending_respots or self._respot_cooldown or rolling:
                    self._occluded_idle = False
                else:
                    clear = not (health.hand_detected or self._dynamic_hand_cooldown or is_moving)
                    self._record_rest(clear)
                    self._clear_frames = self._clear_frames + 1 if clear else 0
                    if self._clear_frames < 6:
                        return tracked, events
                    self._reconcile_rest()
                    complete = self._current_stable_counts() == self._baseline_counts
                    if not complete and self._clear_frames < 14:
                        return tracked, events
                    self._occluded_idle = False
                    positions = self._current_positions()
                    recovered = self._hidden_stroke_evidence(positions)
                    if not complete and not recovered:
                        return tracked, [VisionEvent(
                            type="shot_cancelled", game_mode=self.game_mode, requires_review=True,
                            message="Nach Verdeckung keine sichere Wertung – bei Bedarf manuell korrigieren")]
                    shot_start_moving = recovered
                    if not recovered:
                        self._baseline_positions = positions
            if shot_start_moving and self._baseline_ready:
                self.state = "SETTLING" if fast_idle_rescue else "SHOT_IN_PROGRESS"
                self._rest_views.clear()
                self._shot_start_positions = list(self._baseline_positions)
                self._active_shot_id = new_id("shot")
                self._settle_origin = {}
                self._calm_streak = 2 if fast_idle_rescue else 0
                self._quiet_since = frame_time if fast_idle_rescue else None
                self._shot_disappearances.clear()
                self._shot_midtable_losses.clear()
                self._shot_had_obstruction = recovered
                self._shot_had_hand = bool(ball_touched_by_hand or self._dynamic_hand_cooldown > 0) and not fast_idle_rescue
                # A continuous jump between two exposed endpoints can take just one
                # frame. A hand elsewhere on the cloth is not evidence of carrying.
                self._open_jump = (
                    self.require_cue and self.game_mode in ("snooker", "8ball") and real_free_roller
                    and not recovered and not ball_touched_by_hand
                    and hand_mask is not None and not self._dynamic_hand_cooldown
                    and any(t.stable_color == "white" and t.seen_frames >= 6 and t.inst_speed >= 80
                            and t.last_obs_probs.get("white", 0) >= .85
                            and not self._ball_inside_mask(t.x, t.y, hand_mask)
                            and not self._ball_inside_mask(t.anchor_x, t.anchor_y, hand_mask)
                            for t in visible_tracks)
                )
                self._shot_free_rolling_frames = (
                    0 if recovered else (2 if (cue_teleported_disp >= 32.0 or fast_idle_rescue) else 1)
                )
                self._shot_peak_speed = max(max_speed, cue_teleported_disp * 0.5, 16.0 if fast_idle_rescue else 0.0)
                self._shot_max_travel = max(max_free_inst_speed * 2.0, cue_teleported_disp, 35.0 if fast_idle_rescue else 0.0)
                self._settle_verify_wait = 0
                self._idle_drop_confirm = 0
                for tr in self.tracks.values():
                    tr.shot_travel = 0.0
                events.append(
                    VisionEvent(
                        type="shot_started",
                        game_mode=self.game_mode,
                        shot_id=self._active_shot_id,
                        message="Stoß nach Verdeckung erkannt" if recovered else "Stoß erkannt …",
                    )
                )
            else:
                stable_counts = self._current_stable_counts()
                if stable_counts:
                    snooker_singletons = ("white", "yellow", "green", "brown", "blue", "pink", "black")
                    ref_counts = self._prev_idle_counts if self._prev_idle_counts else self._baseline_counts
                    if self._baseline_ready and any(
                        ref_counts.get(c, 0) == 0 and stable_counts.get(c, 0) > 0
                        for c in snooker_singletons
                    ):
                        self._respot_cooldown = .30 if self.require_cue else 1.4
                    self._prev_idle_counts = dict(stable_counts)
                    # Wait until any moving arm settles before overwriting baseline if balls are temporarily covered
                    covered_missing = (
                        (health.hand_detected or self._dynamic_hand_cooldown > 0)
                        and self._baseline_ready
                        and sum(stable_counts.values()) < sum(self._baseline_counts.values())
                    )
                    if self.assigner.locked:
                        covered_missing |= any(stable_counts.get(c, 0) < n for c, n in self.assigner.remaining.items()
                                               if c not in self._pending_respots)
                    # Keep the pre-contact layout while a slow cue is creeping.
                    creeping = self.require_cue and self._baseline_ready and any(
                        t.stable_color == "white" and t.inst_speed >= 1.0 and not t.spawned_in_hand
                        for t in visible_tracks)
                    if not covered_missing and not creeping and self._dynamic_hand_cooldown == 0 and self._idle_drop_confirm == 0:
                        self._baseline_counts = stable_counts
                        self._baseline_positions = self._current_positions()
                        self._baseline_ready = True
                    # Locked pyramid racks handle returns before any shot detection.
                    if self._pending_respots:
                        returned = [
                            c for c in self._pending_respots
                            if (
                                stable_counts.get(c, 0) >= max(1, self.assigner.remaining.get(c, 1))
                                if c == "pyramid_white"
                                else stable_counts.get(c, 0) > 0
                            )
                            and (
                                not self.assigner.locked
                                or any(
                                    t.stable_color == c and t.missed_frames == 0 and t.seen_frames >= 5
                                    and t.speed < 1.8 and (t.last_obs_probs.get(c, 0) > 0.55
                                         or (self.game_mode == "8ball" and c == "white"
                                             and t.calm_frames >= 5 and t.white_ratio >= .50
                                             and t.last_obs_probs.get(c, 0) >= .12))
                                    and not self._ball_inside_mask(t.x, t.y, hand_mask)
                                    for t in self.tracks.values()
                                )
                            )
                        ]
                        for c in returned:
                            self._pending_respots.discard(c)
                            self._respot_cooldown = .30 if self.require_cue else 1.4
                            lbl = BALL_LABELS_DE.get(c, c)
                            events.append(
                                VisionEvent(
                                    type="ball_respotted",
                                    game_mode=self.game_mode,
                                    ball=c,
                                    ball_label=lbl,
                                    reds_remaining=stable_counts.get("red", 0) if self.game_mode == "snooker" else None,
                                    message=f"{lbl} wieder zurückgelegt ✓",
                                )
                            )

        elif blocked and not is_moving:
            # Keep tracking motion, but only count consecutive clear frames as rest.
            return tracked, events
        elif self.state == "SHOT_IN_PROGRESS":
            self._shot_peak_speed = max(self._shot_peak_speed, max_speed)
            self._record_travel(visible_tracks, hand_mask, max_free_inst_speed)
            if ball_touched_by_hand or self._dynamic_hand_cooldown > 0:
                self._shot_had_hand = True
            if not is_moving:
                if not self._calm_streak:
                    self._quiet_since = frame_time
                self._calm_streak += 1
                if self._calm_streak >= 3:
                    self.state = "SETTLING"
            else:
                self._calm_streak = 0

        elif self.state == "SETTLING":
            self._record_travel(visible_tracks, hand_mask, max_free_inst_speed)
            if is_restarting_motion or (self.require_cue and is_moving):
                self.state = "SHOT_IN_PROGRESS"
                self._calm_streak = 0
                self._settle_verify_wait = 0
            else:
                self._calm_streak += 1
                if frame_time is not None and self._quiet_since is None:
                    self._quiet_since = frame_time
                if self._ready_to_score(frame_time):
                    post_table_clear = not health.obstructed and (
                        not self.require_cue or not health.hand_detected
                    )
                    if self.require_cue and self.assigner.locked and post_table_clear:
                        if self.game_mode == "8ball" and warped_frame is not None:
                            for tr in self.tracks.values():
                                patch = cv2.getRectSubPix(warped_frame, (21, 17), (tr.x, tr.y))
                                tr.pool_cap = float((patch.min(2) > 125).mean())
                        self._reconcile_rest()
                    pocket = self._scratch_pocket
                    if pocket and not (
                            post_table_clear and not self._shot_had_obstruction
                            and Counter(self._current_stable_counts()) + Counter(white=1) == self._baseline_counts
                            and (self._pocket_hits >= 2 or
                                 self._pocket_white(warped_frame, pocket) >= self._cue_view[pocket.id] + .06)
                            and not self._ball_inside_mask(pocket.x, pocket.y, hand_mask)):
                        self._scratch_pocket = None
                    settled_events = self._evaluate_settled_shot(config, post_table_clear=post_table_clear)
                    self._scratch_pocket = None
                    self._cue_view.clear()
                    events.extend(settled_events)
                    if any(e.type == "shot_ended" for e in settled_events):
                        self._post_shot_cooldown = .50
                    self.state = "IDLE"
                    self._active_shot_id = None
                    self._calm_streak = 0
                    self._settle_verify_wait = 0
                    self._idle_drop_confirm = 0
                    self._shot_disappearances.clear()
                    self._shot_midtable_losses.clear()
                    self._shot_had_hand = False
                    self._shot_free_rolling_frames = 0
                    self._shot_max_travel = 0.0
                    for tr in self.tracks.values():
                        tr.anchor_x = tr.x
                        tr.anchor_y = tr.y
                        tr.vx = tr.vy = tr.last_dx = tr.last_dy = 0.0
                        tr.shot_travel = tr.inst_speed = 0.0
                        tr.consistent_dir = False

        return tracked, events
