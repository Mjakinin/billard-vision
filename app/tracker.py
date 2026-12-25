from __future__ import annotations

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
        self.game_mode: GameMode = game_mode
        self.assigner = GlobalBallAssigner(game_mode=game_mode)
        self.state: str = "IDLE"  # IDLE | SHOT_IN_PROGRESS | SETTLING
        self.tracks: Dict[int, BallTrack] = {}
        self._next_track_id = 1
        self._prev_gray: Optional[np.ndarray] = None

        self._active_shot_id: Optional[str] = None
        self._calm_streak = 0
        self._baseline_counts: Dict[str, int] = {}
        self._baseline_positions: List[Tuple[str, float, float]] = []
        self._baseline_ready = False
        self._shot_disappearances: List[DisappearedTrack] = []
        self._shot_midtable_losses: List[DisappearedTrack] = []
        self._pending_respots: set[str] = set()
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
        # Assign slots to visible tracks + briefly held established tracks (missed_frames <= 3)
        # so a 1-2 frame detector blink NEVER releases a ball's slot and triggers a neighbor flip!
        active_beliefs = {
            tid: tr.belief
            for tid, tr in self.tracks.items()
            if tr.belief
            and (
                tr.missed_frames == 0
                or (tr.seen_frames >= 4 and tr.missed_frames <= (3 if shot_active else 6))
            )
        }
        if not active_beliefs:
            return

        # IDLE Singleton Squatter Auto-Heal:
        # If a calm locked track accidentally squats on a unique singleton slot (e.g. White
        # locked as 'pink' with P_obs(pink) < 5%) while ANOTHER calm track on the table is
        # unmistakably that singleton (P_obs(pink) >= 75%, stuck in 'red'), evict the squatter
        # after 3 calm frames so both snap immediately into their true 99% identities!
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
                if tr_a.last_obs_probs.get(s_col, 0.0) < 0.05:
                    claimant_tid = next(
                        (
                            tid_b
                            for tid_b in active_beliefs
                            if tid_b != tid_a
                            and self.tracks[tid_b].assigned_color != s_col
                            and self.tracks[tid_b].missed_frames == 0
                            and self.tracks[tid_b].speed <= 1.8
                            and self.tracks[tid_b].last_obs_probs.get(s_col, 0.0) >= 0.75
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
        return hard_pen + (1.0 - compat) * 58.0

    def _update_tracks(
        self,
        detections: List[DetectedBall],
        config: CalibrationConfig,
        record_disappearances: bool,
        hand_mask: Optional[np.ndarray] = None,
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
            if tr.stable_color == "white" and tr.missed_frames <= 3:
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
                if not record_disappearances:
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
                max_miss = 8

            if self.assigner.locked and not record_disappearances and tr.is_locked and tr.speed < 2:
                # A stationary occlusion keeps its identity until the table is visible.
                if self._ball_inside_mask(tr.x, tr.y, hand_mask):
                    tr.missed_frames = min(tr.missed_frames, 3)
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
                    if chosen_dist <= eff_pr * (1.55 if self.require_cue else 3.0):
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
        # stationary tracks across brief 1-3 frame misses so circles stop blinking on/off!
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
            max_hold = 6 if not record_disappearances else 2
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

    def _evaluate_settled_shot(self, config: CalibrationConfig) -> List[VisionEvent]:
        events: List[VisionEvent] = []
        shot_id = self._active_shot_id or new_id("shot")
        post_counts = self._current_stable_counts(allow_brief_flicker=True, include_pocket_edge=True)

        total_pre = sum(self._baseline_counts.values())
        total_post = sum(post_counts.values())
        # Before-vs-after fast-shot safety net (for low-FPS cams where a smashed ball blurs out mid-flight):
        # Only active when table wasn't obstructed, a real brisk shot happened, and total ball count dropped!
        fast_shot_budget = (
            max(0, total_pre - total_post)
            if (not self._shot_had_obstruction and self._shot_peak_speed >= 8.0)
            else 0
        )

        confirmed_pots: List[Tuple[str, PocketZone]] = []
        used_disappear_ids: set[int] = set()
        used_midtable_ids: set[int] = set()
        cur_positions = self._current_positions()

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

            matching_dis = [
                d
                for d in self._shot_disappearances
                if d.color == color
                and d.track_id not in used_disappear_ids
                and (not self.require_cue or d.shot_travel >= 3.0 or math.hypot(d.vx, d.vy) > 1.8)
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

            for i in range(missing_n):
                if i < len(matching_dis):
                    chosen = matching_dis[i]
                    used_disappear_ids.add(chosen.track_id)
                    confirmed_pots.append((color, chosen.pocket))
                    if fast_shot_budget > 0:
                        fast_shot_budget -= 1
                elif fast_shot_budget > 0 and matching_mid:
                    chosen_mid = matching_mid.pop(0)
                    used_midtable_ids.add(chosen_mid.track_id)
                    fast_shot_budget -= 1
                    confirmed_pots.append((color, chosen_mid.pocket))
                elif total_post < total_pre and not self.require_cue:
                    pre_pts = [(bx, by) for cc, bx, by in self._baseline_positions if cc == color]
                    cur_pts = [(cx, cy) for cc, cx, cy in cur_positions if cc == color]
                    if pre_pts:
                        best_pt = max(
                            pre_pts,
                            key=lambda pt: min(
                                (math.hypot(pt[0] - cx, pt[1] - cy) for cx, cy in cur_pts),
                                default=999.0,
                            ),
                        )
                        pocket, pdist = self._nearest_pocket(best_pt[0], best_pt[1], config.pockets)
                        if (
                            pdist <= pocket.radius * 2.2
                            and not self._has_touching_neighbor(best_pt[0], best_pt[1], cur_positions, radius_px=28.0)
                        ):
                            confirmed_pots.append((color, pocket))
                            if fast_shot_budget > 0:
                                fast_shot_budget -= 1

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
            if total_post > total_pre:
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
            if self.game_mode in ("snooker", "8ball"):
                base_w = [(bx, by) for cc, bx, by in self._baseline_positions if cc == "white"]
                cur_w = [(cx, cy) for cc, cx, cy in cur_positions if cc == "white"]
                if len(base_w) == 1 and len(cur_w) == 1:
                    white_shift = math.hypot(cur_w[0][0] - base_w[0][0], cur_w[0][1] - base_w[0][1])
                    if white_shift < 10.0:
                        self._baseline_counts = post_counts
                        self._baseline_positions = self._current_positions()
                        return [
                            VisionEvent(
                                type="shot_cancelled",
                                game_mode=self.game_mode,
                                shot_id=shot_id,
                                message="Weiße unbewegt – Hand-Respot ignoriert",
                            )
                        ]

        # Suppress fake miss / stolen turn when:
        # 1. No balls were potted and total physical displacement OR tracked ball travel is tiny
        #    (prevents label swaps, micro-jitter, or touching-ball flickers from firing fake misses!), OR
        # 2. A human hand moved/placed/respotted a ball manually (Ball-in-Hand / Strafball / Respot)
        #    so no ball ever rolled freely across open baize (`free_rolling_frames < 2`)!
        hidden_stroke = self._shot_had_obstruction and self._hidden_stroke_evidence(cur_positions)
        if not confirmed_pots and not hidden_stroke and (
            surviving_shift < 18.0
            or self._shot_max_travel < 22.0
            or (self._shot_had_hand and self._shot_free_rolling_frames < 2)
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
        foul_occurred = False
        for color, pocket in confirmed_pots:
            # In Snooker & 8-Ball potting 'white' is a foul; in Russian Pyramid potting the colored cue ball is valid (+1)!
            is_foul = (color == "white") and (self.game_mode != "pyramid")
            if is_foul:
                foul_occurred = True
            needs_respot = (
                self.game_mode == "snooker"
                and color in snooker_colors
                and (reds_on_table is not None and reds_on_table > 0)
            )
            if not self.external_rules:
                if needs_respot:
                    self._pending_respots.add(color)
                self.assigner.mark_potted(color, reds_on_table=reds_on_table)
            lbl = BALL_LABELS_DE.get(color, color)
            cat = BALL_CATEGORIES.get(color, self.game_mode)
            pts = BALL_POINTS.get(color, 1)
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
                        f"{lbl} · {pocket.label} (Bitte zurücklegen)"
                        if needs_respot
                        else f"{lbl} · {pocket.label}"
                    ),
                )
            )

        potted_count = len(confirmed_pots)
        non_foul_pots = sum(
            1 for c, _ in confirmed_pots if not (c == "white" and self.game_mode != "pyramid")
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

    def update(
        self,
        warped_frame: np.ndarray,
        detections: List[DetectedBall],
        config: CalibrationConfig,
        health: TableHealth,
        hand_mask: Optional[np.ndarray] = None,
        frame_time: Optional[float] = None,
    ) -> Tuple[List[DetectedBall], List[VisionEvent]]:
        if frame_time is not None:
            if self._last_frame_time is not None and frame_time - self._last_frame_time > 1.0:
                self.reset_baseline()
            self._last_frame_time = frame_time
        events: List[VisionEvent] = []
        motion_ratio = self._frame_motion_ratio(warped_frame, config)

        if health.obstructed:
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
        tracked = self._update_tracks(
            detections, config, record_disappearances=record_dis, hand_mask=hand_mask
        )

        # Track dynamic hand/arm entry & withdrawal (ignores static clipped rail corners or fixed lamp shades!)
        if hand_mask is not None:
            if self._prev_hand_mask is not None and self._prev_hand_mask.shape == hand_mask.shape:
                hand_change_px = int(cv2.countNonZero(cv2.absdiff(hand_mask, self._prev_hand_mask)))
                if hand_change_px >= 900:
                    self._dynamic_hand_cooldown = 8
            self._prev_hand_mask = hand_mask.copy()
        if self._dynamic_hand_cooldown > 0:
            self._dynamic_hand_cooldown -= 1
        if self._post_shot_cooldown > 0:
            self._post_shot_cooldown -= 1
        if self._respot_cooldown > 0:
            self._respot_cooldown -= 1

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
        # Check real free-rolling directional motion:
        # - Must move in a consistent forward direction (consistent_dir: dot(prev_step, cur_step) > 0),
        #   instantly rejecting back-and-forth neighbor swaps inside tight 15-ball racks!
        # - Open balls require >= 8.5px net displacement from resting anchor; tightly clustered balls
        #   (touching neighbor within 28px) require >= 18px so intra-pack 12px swaps never trigger shots!
        def _is_real_roller(tr: BallTrack) -> bool:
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

        real_free_roller = any(_is_real_roller(tr) for tr in visible_tracks)
        ball_touched_by_hand = any(
            tr.inst_speed > 2.2 and self._ball_inside_mask(tr.x, tr.y, hand_mask)
            for tr in visible_tracks
        )

        # Low-FPS fast-shot safety backup: ONLY trigger if the old cue-ball spot is now PHYSICALLY EMPTY
        # (no ball of ANY color within 28px -> impossible for a label swap to fake a teleport!)
        # AND the cue ball calmly reappeared >= 45px away with real white_ratio >= 0.55!
        cue_teleported_disp = 0.0
        if (
            self.state == "IDLE"
            and self._baseline_ready
            and self._dynamic_hand_cooldown == 0
            and not ball_touched_by_hand
        ):
            cue_key = "pyramid_cue" if self.game_mode == "pyramid" else "white"
            base_cues = [(bx, by) for cc, bx, by in self._baseline_positions if cc == cue_key]
            cur_cues = [
                tr
                for tr in visible_tracks
                if tr.stable_color == cue_key
                and tr.seen_frames >= 3
                and (cue_key == "pyramid_cue" or tr.white_ratio >= 0.55)
                and not self._ball_inside_mask(tr.x, tr.y, hand_mask)
            ]
            if len(base_cues) == 1 and len(cur_cues) == 1:
                bx0, by0 = base_cues[0]
                old_spot_occupied = any(
                    math.hypot(tr.x - bx0, tr.y - by0) <= 28.0 for tr in visible_tracks
                )
                if not old_spot_occupied:
                    d_cue = math.hypot(cur_cues[0].x - bx0, cur_cues[0].y - by0)
                    if d_cue >= 45.0:
                        cue_teleported_disp = d_cue

        cooldown_ok = (
            self._respot_cooldown == 0
            and ((self._post_shot_cooldown == 0) or (max_free_inst_speed > 9.5) or (cue_teleported_disp >= 45.0))
        )
        if self.require_cue and self.game_mode in ("snooker", "8ball"):
            real_free_roller = any(
                tr.stable_color == "white" and not tr.spawned_in_hand and _is_real_roller(tr)
                for tr in visible_tracks
            )
            # A return from ball-in-hand or a static jump under an arm is not a stroke.
            if self._pending_respots:
                real_free_roller = False
                cue_teleported_disp = 0.0
        shot_start_moving = (real_free_roller or cue_teleported_disp >= 45.0) and cooldown_ok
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
                    self._clear_frames = self._clear_frames + 1 if clear else 0
                    if self._clear_frames < 6:
                        return tracked, events
                    complete = self._current_stable_counts() == self._baseline_counts
                    if not complete and self._clear_frames < 14:
                        return tracked, events
                    self._occluded_idle = False
                    if not complete:
                        return tracked, [VisionEvent(
                            type="shot_cancelled", game_mode=self.game_mode, requires_review=True,
                            message="Bestand nach Verdeckung unklar – bitte Stoß prüfen")]
                    positions = self._current_positions()
                    recovered = self._hidden_stroke_evidence(positions)
                    shot_start_moving = recovered
                    if not recovered:
                        self._baseline_positions = positions
            if shot_start_moving and self._baseline_ready:
                self.state = "SHOT_IN_PROGRESS"
                self._shot_start_positions = list(self._baseline_positions)
                self._active_shot_id = new_id("shot")
                self._calm_streak = 0
                self._shot_disappearances.clear()
                self._shot_midtable_losses.clear()
                self._shot_had_obstruction = recovered
                self._shot_had_hand = bool(ball_touched_by_hand or self._dynamic_hand_cooldown > 0)
                self._shot_free_rolling_frames = 0 if recovered else (2 if cue_teleported_disp >= 45.0 else 1)
                self._shot_peak_speed = max(max_speed, cue_teleported_disp * 0.5)
                self._shot_max_travel = max(max_free_inst_speed * 2.0, cue_teleported_disp)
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
                    if self._baseline_ready and any(
                        self._baseline_counts.get(c, 0) == 0 and stable_counts.get(c, 0) > 0
                        for c in snooker_singletons
                    ):
                        self._respot_cooldown = 6 if self.require_cue else 28
                    # Wait until any moving arm settles before overwriting baseline if balls are temporarily covered
                    covered_missing = (
                        (health.hand_detected or self._dynamic_hand_cooldown > 0)
                        and self._baseline_ready
                        and sum(stable_counts.values()) < sum(self._baseline_counts.values())
                    )
                    if self.assigner.locked:
                        covered_missing |= any(stable_counts.get(c, 0) < n for c, n in self.assigner.remaining.items()
                                               if c not in self._pending_respots)
                    if not covered_missing and self._dynamic_hand_cooldown == 0:
                        self._baseline_counts = stable_counts
                        self._baseline_positions = self._current_positions()
                        self._baseline_ready = True
                    # Detect when a forgotten or expected Snooker colored ball has been placed back
                    if self._pending_respots:
                        returned = [c for c in self._pending_respots if stable_counts.get(c, 0) > 0
                                    and (not self.assigner.locked or any(
                                        t.stable_color == c and t.missed_frames == 0 and t.seen_frames >= 5
                                        and t.speed < 1.8 and t.last_obs_probs.get(c, 0) > 0.55
                                        and not self._ball_inside_mask(t.x, t.y, hand_mask)
                                        for t in self.tracks.values()))]
                        for c in returned:
                            self._pending_respots.discard(c)
                            self._respot_cooldown = 6 if self.require_cue else 28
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

        elif self.state == "SHOT_IN_PROGRESS":
            self._shot_peak_speed = max(self._shot_peak_speed, max_speed)
            cur_max_travel = max(
                (tr.shot_travel for tr in visible_tracks if not self._ball_inside_mask(tr.x, tr.y, hand_mask)),
                default=0.0,
            )
            self._shot_max_travel = max(self._shot_max_travel, cur_max_travel)
            if ball_touched_by_hand or self._dynamic_hand_cooldown > 0:
                self._shot_had_hand = True
            if max_free_inst_speed > 3.2:
                self._shot_free_rolling_frames += 1
            if not is_moving:
                if not self._calm_streak:
                    self._quiet_since = frame_time
                self._calm_streak += 1
                if self._calm_streak >= 3:
                    self.state = "SETTLING"
            else:
                self._calm_streak = 0

        elif self.state == "SETTLING":
            cur_max_travel = max(
                (tr.shot_travel for tr in visible_tracks if not self._ball_inside_mask(tr.x, tr.y, hand_mask)),
                default=0.0,
            )
            self._shot_max_travel = max(self._shot_max_travel, cur_max_travel)
            if max_free_inst_speed > 3.2:
                self._shot_free_rolling_frames += 1
            if is_restarting_motion:
                self.state = "SHOT_IN_PROGRESS"
                self._calm_streak = 0
            else:
                self._calm_streak += 1
                if frame_time is not None and self._quiet_since is None:
                    self._quiet_since = frame_time
                quiet = (self._calm_streak >= self.settle_frames if frame_time is None
                         else self._calm_streak >= 4 and frame_time - self._quiet_since >= 0.27)
                if quiet:
                    settled_events = self._evaluate_settled_shot(config)
                    events.extend(settled_events)
                    if any(e.type == "shot_ended" for e in settled_events):
                        self._post_shot_cooldown = 10
                    self.state = "IDLE"
                    self._active_shot_id = None
                    self._calm_streak = 0
                    self._shot_disappearances.clear()
                    self._shot_midtable_losses.clear()
                    self._shot_had_hand = False
                    self._shot_free_rolling_frames = 0
                    self._shot_max_travel = 0.0
                    for tr in self.tracks.values():
                        tr.anchor_x = tr.x
                        tr.anchor_y = tr.y

        return tracked, events
