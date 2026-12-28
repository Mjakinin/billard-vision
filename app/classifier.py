from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.models import (
    BALL_CATEGORIES,
    BALL_LABELS_DE,
    CalibrationConfig,
    GAME_INVENTORIES,
    GameMode,
    GameModeReport,
)


@dataclass
class BallAppearance:
    """Decomposed surface pixel features of a detected ball on the sharp raw frame."""

    white_ratio: float
    black_ratio: float
    color_ratio: float
    # Summary of pure chromatic pixels (excluding white stripe, glare, shadow & felt bleed)
    color_h: float
    color_s: float
    color_v: float
    color_l: float
    color_a: float
    color_b: float
    # Summary of overall body (for Snooker / fallback)
    body_h: float
    body_s: float
    body_v: float
    body_l: float
    body_a: float
    body_b: float
    is_yolo_cueball: bool = False
    det_conf: float = 0.8


def _circular_hue_diff(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 180.0
    return min(d, 180.0 - d)


def _circular_weighted_mean_hue(hues: np.ndarray, weights: np.ndarray) -> float:
    ang = hues * (2.0 * math.pi / 180.0)
    w_sum = float(np.sum(weights)) + 1e-6
    s = float(np.sum(np.sin(ang) * weights)) / w_sum
    c = float(np.sum(np.cos(ang) * weights)) / w_sum
    return (math.atan2(s, c) * 180.0 / (2.0 * math.pi)) % 180.0


def extract_ball_appearance(
    lab_img: np.ndarray,
    hsv_img: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    config: CalibrationConfig,
    is_yolo_cueball: bool = False,
    det_conf: float = 0.8,
    local_baize_l: Optional[float] = None,
) -> BallAppearance:
    """
    Separates ball surface pixels into White (ivory/stripe), Black, and Pure Chromatic pixels,
    discarding green baize edge bleed and small specular highlights.
    Chalk-tolerant: tiny blue chalk dots (<10% of area) do not overpower dominant ball pixels.
    """
    h, w = lab_img.shape[:2]
    ix, iy = int(round(cx)), int(round(cy))
    # Sample up to 90% of ball radius on matte overhead tables (78% on angled broadcast)
    # so both colored stripe AND outer white caps on 8-ball stripes are always captured.
    is_matte_baize = float(config.baize_lab.a) >= 104.0
    sample_frac = 0.90 if is_matte_baize else 0.78
    sample_r = max(4, int(round(radius * sample_frac)))
    x1, x2 = max(0, ix - sample_r), min(w, ix + sample_r + 1)
    y1, y2 = max(0, iy - sample_r), min(h, iy + sample_r + 1)
    if x2 <= x1 or y2 <= y1:
        return BallAppearance(0, 0, 0, 0, 0, 0, 0, 128, 128, 0, 0, 0, 0, 128, 128, is_yolo_cueball, det_conf)

    roi_lab = lab_img[y1:y2, x1:x2]
    roi_hsv = hsv_img[y1:y2, x1:x2]
    yy, xx = np.ogrid[y1:y2, x1:x2]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= (sample_r ** 2)
    pl = roi_lab[disc].astype(np.float32)
    ph = roi_hsv[disc].astype(np.float32)
    if len(pl) < 6:
        return BallAppearance(0, 0, 0, 0, 0, 0, 0, 128, 128, 0, 0, 0, 0, 128, 128, is_yolo_cueball, det_conf)

    # 1. Remove green baize background bleed at the outer 1-2px edge of YOLO boxes
    b = config.baize_lab
    ref_l = float(local_baize_l) if local_baize_l is not None else float(b.l)
    baize_dist_ab = np.hypot(pl[:, 1] - b.a, pl[:, 2] - b.b)
    if is_matte_baize:
        # On matte gray-green cloth (S~30), only strip desaturated cloth bleed (S<85)
        # so vibrant emerald stripes (14 Grün, S>95) are NEVER mistaken for background!
        is_felt_edge = (
            (baize_dist_ab < 18.0)
            & (ph[:, 1] < 85.0)
            & (np.abs(pl[:, 0] - ref_l) < 34.0)
        )
    else:
        is_felt_edge = (
            (baize_dist_ab < 20.0)
            & (ph[:, 0] >= 48.0)
            & (ph[:, 0] <= 86.0)
            & (pl[:, 0] >= b.l - 38.0)
            & (pl[:, 0] <= b.l + 28.0)
        )
    if int(np.sum(~is_felt_edge)) >= 8:
        pl = pl[~is_felt_edge]
        ph = ph[~is_felt_edge]

    # 2. Inner core summary (62% radius) for solid Snooker color matching
    core_r = max(3, int(round(radius * 0.62)))
    core_disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= (core_r ** 2)
    core_l = roi_lab[core_disc].astype(np.float32)
    core_h = roi_hsv[core_disc].astype(np.float32)
    if len(core_l) < 5:
        core_l, core_h = pl, ph

    non_glare = (core_l[:, 0] < 222.0) | (core_h[:, 1] > 75.0)
    body_l_px = core_l[non_glare] if int(np.sum(non_glare)) >= 5 else core_l
    body_h_px = core_h[non_glare] if int(np.sum(non_glare)) >= 5 else core_h
    if len(body_l_px) >= 12:
        order = np.argsort(body_l_px[:, 0])
        s_idx, e_idx = int(len(order) * 0.15), max(int(len(order) * 0.15) + 4, int(len(order) * 0.92))
        body_l_px = body_l_px[order[s_idx:e_idx]]
        body_h_px = body_h_px[order[s_idx:e_idx]]

    body_h = _circular_weighted_mean_hue(body_h_px[:, 0], np.maximum(body_h_px[:, 1], 10.0))
    body_s = float(np.median(body_h_px[:, 1]))
    body_v = float(np.median(body_h_px[:, 2]))
    body_l = float(np.median(body_l_px[:, 0]))
    body_a = float(np.median(body_l_px[:, 1]))
    body_b = float(np.median(body_l_px[:, 2]))

    # 3. Bucket full ball surface into White / Black / Chromatic pixels
    # Matte living-room baize (Lab a >= 104) has minimal green bounce onto white balls
    # but strong lamp gradients from bright center (L~155) to shaded rails (L~75):
    # adapt white/black thresholds to the LOCAL baize brightness around each ball!
    if is_matte_baize:
        w_thr_l = max(142.0, min(182.0, ref_l + 44.0))
        w_thr_s = 88.0
        k_thr_l = max(56.0, min(90.0, ref_l - 38.0))
        k_thr_v = max(72.0, min(106.0, ref_l - 22.0))
    else:
        w_thr_l = 152.0
        w_thr_s = 108.0
        k_thr_l = 60.0
        k_thr_v = 76.0

    # White: bright and low-to-moderate saturation; on matte living-room baize, warm LED ivory
    # white on striped balls (like 13 Orange (H)) reaches L>202 with S<114 while solids keep S>165!
    if is_matte_baize:
        w_mask = (
            ((pl[:, 0] > w_thr_l) & (ph[:, 1] < w_thr_s))
            | ((pl[:, 0] > 202.0) & (ph[:, 1] < 114.0))
            | ((pl[:, 0] > max(155.0, ref_l + 82.0)) & (ph[:, 1] < 112.0) & (pl[:, 1] < 146.0))
        )
    else:
        w_mask = (pl[:, 0] > w_thr_l) & (ph[:, 1] < w_thr_s)
    # Black: very dark pixels (ignores specular highlight & white number circle on 8-ball)
    k_mask = (~w_mask) & (
        ((pl[:, 0] < 60.0) & (ph[:, 2] < 76.0))
        | ((pl[:, 0] < k_thr_l) & (ph[:, 2] < k_thr_v) & (ph[:, 1] < 92.0))
    )
    # Chromatic: non-white, non-black colored stripe/solid pixels
    c_mask = (~w_mask) & (~k_mask) & (ph[:, 1] >= 55.0) & (pl[:, 0] >= 36.0)

    white_ratio = float(np.mean(w_mask))
    black_ratio = float(np.mean(k_mask))
    color_ratio = float(np.mean(c_mask))

    if int(np.sum(c_mask)) >= 5:
        cp_l = pl[c_mask]
        cp_h = ph[c_mask]

        # On striped balls over VIBRANT green broadcast cloth (a < 104), green-baize reflection
        # on the white side can sneak into c_mask. On matte neutral cloth (a >= 104) there is no
        # emerald cloth bounce, so keep vibrant green stripe pixels (14 Grün) intact!
        if not is_matte_baize:
            is_greenish_bounce = (cp_h[:, 0] >= 46.0) & (cp_h[:, 0] <= 86.0) & (cp_l[:, 1] < 116.0)
            non_green_count = int(np.sum(~is_greenish_bounce))
            if white_ratio >= 0.16 and non_green_count >= max(4, int(len(cp_l) * 0.18)):
                cp_l = cp_l[~is_greenish_bounce]
                cp_h = cp_h[~is_greenish_bounce]

        # Take top 60% most saturated chromatic pixels so shadow transition edges don't muddy the hue
        if len(cp_h) >= 8:
            sat_thr = float(np.percentile(cp_h[:, 1], 40))
            top = cp_h[:, 1] >= sat_thr
            if int(np.sum(top)) >= 4:
                cp_l = cp_l[top]
                cp_h = cp_h[top]

        color_h = _circular_weighted_mean_hue(cp_h[:, 0], np.maximum(cp_h[:, 1], 15.0))
        color_s = float(np.median(cp_h[:, 1]))
        color_v = float(np.median(cp_h[:, 2]))
        color_l = float(np.median(cp_l[:, 0]))
        color_a = float(np.median(cp_l[:, 1]))
        color_b = float(np.median(cp_l[:, 2]))
    else:
        color_h, color_s, color_v = body_h, body_s, body_v
        color_l, color_a, color_b = body_l, body_a, body_b

    return BallAppearance(
        white_ratio=round(white_ratio, 3),
        black_ratio=round(black_ratio, 3),
        color_ratio=round(color_ratio, 3),
        color_h=color_h,
        color_s=color_s,
        color_v=color_v,
        color_l=color_l,
        color_a=color_a,
        color_b=color_b,
        body_h=body_h,
        body_s=body_s,
        body_v=body_v,
        body_l=body_l,
        body_a=body_a,
        body_b=body_b,
        is_yolo_cueball=is_yolo_cueball,
        det_conf=det_conf,
    )


def _normalize_probs(scores: Dict[str, float], temperature: float = 1.0) -> Dict[str, float]:
    keys = list(scores.keys())
    vals = np.array([scores[k] / max(temperature, 1e-4) for k in keys], dtype=np.float64)
    vals -= np.max(vals)
    exps = np.exp(vals)
    total = float(np.sum(exps)) + 1e-12
    return {k: round(float(e / total), 5) for k, e in zip(keys, exps)}


def score_snooker_probs(
    app: BallAppearance, config: CalibrationConfig
) -> Dict[str, float]:
    """Computes normalized probability distribution over all 8 Snooker ball identities."""
    # If user calibrated custom colors (via 1-click pipette or FullHD table calibration),
    # score directly in CIE-Lab space with stronger chroma (a, b) weighting so even bright
    # overexposed pastel Yellow/Pink stay cleanly separated from pure White and Red/Brown!
    if config.custom_colors:
        logits: Dict[str, float] = {}
        for cname, proto in config.ball_colors.items():
            dl = app.body_l - proto.l
            da = app.body_a - proto.a
            db = app.body_b - proto.b
            # Stronger chroma (a, b) than lightness (L) weight so brightness gradients across the
            # table never confuse pastel Pink (a>131), Yellow (a<126, b>136), White (a~128, b~129), or Red/Brown!
            d = math.sqrt(0.35 * dl * dl + 2.8 * da * da + 2.4 * db * db)
            logits[cname] = -d / 8.0
        if (app.white_ratio >= 0.72 and app.color_ratio <= 0.20) or (
            app.white_ratio >= 0.85 and app.body_s < 10.0 and app.body_l > 240.0
        ):
            logits["white"] = logits.get("white", 0.0) + 2.5
        if app.black_ratio >= 0.70 and app.color_ratio <= 0.20:
            logits["black"] = logits.get("black", 0.0) + 2.5
        return _normalize_probs(logits)

    l_norm = app.body_l + (140.0 - config.baize_lab.l) * 0.65
    h = app.body_h
    s = app.body_s
    v = app.body_v
    a = app.body_a
    b = app.body_b

    logits = {k: -6.0 for k in ("white", "red", "yellow", "green", "brown", "blue", "pink", "black")}

    # White
    if app.white_ratio >= 0.52 or (app.body_l > 185.0 and s < 118.0 and v > 180.0):
        logits["white"] = 4.0 + app.white_ratio * 2.5 + (0.9 if app.is_yolo_cueball else 0.0)
    else:
        logits["white"] = -4.5 + app.white_ratio * 3.0

    # Black
    if app.black_ratio >= 0.55 or (app.body_l < 48.0 and v < 60.0):
        logits["black"] = 4.5 + app.black_ratio * 2.5
    else:
        logits["black"] = -4.0 + app.black_ratio * 3.5

    # Blue
    d_blue = _circular_hue_diff(h, 108.0)
    logits["blue"] = 3.2 - (d_blue / 14.0) - max(0.0, (b - 118.0) / 14.0)

    # Green (emerald snooker ball)
    d_green = _circular_hue_diff(h, 74.0)
    logits["green"] = 3.0 - (d_green / 14.0) - (2.5 if app.white_ratio > 0.45 else 0.0) - (2.5 if app.black_ratio > 0.55 else 0.0)

    # Yellow
    d_yel = _circular_hue_diff(h, 26.0)
    logits["yellow"] = 3.2 - (d_yel / 11.0) - max(0.0, (165.0 - l_norm) / 22.0) - max(0.0, (130.0 - s) / 35.0)

    # Brown (ochre/orange-brown, darker than yellow, less crimson than red)
    d_brn = _circular_hue_diff(h, 16.0)
    logits["brown"] = (
        2.85
        - (d_brn / 9.5)
        - max(0.0, (l_norm - 148.0) / 18.0)
        - max(0.0, (a - 151.0) / 7.5)
        - (2.0 if app.black_ratio > 0.65 else 0.0)
    )

    # Pink (either magenta H~155..170 OR pastel bright red-pink with lower saturation & higher lightness than red)
    if 138.0 <= h <= 172.0:
        logits["pink"] = 3.4 - (_circular_hue_diff(h, 160.0) / 16.0)
    else:
        d_pink_r = _circular_hue_diff(h, 8.0)
        logits["pink"] = (
            2.9
            - (d_pink_r / 12.0)
            - max(0.0, (s - 190.0) / 16.0)
            - max(0.0, (132.0 - l_norm) / 18.0)
        )

    # Red (deep saturated crimson)
    d_red = _circular_hue_diff(h, 4.0)
    logits["red"] = (
        3.4
        - (d_red / 6.5)
        - max(0.0, (151.0 - a) / 6.0)
        - max(0.0, (185.0 - s) / 22.0)
        - max(0.0, (l_norm - 152.0) / 20.0)
    )

    return _normalize_probs(logits)


def score_8ball_probs(
    app: BallAppearance, config: CalibrationConfig
) -> Dict[str, float]:
    """
    Computes normalized probability distribution over all 16 unique 8-Ball Pool balls
    using the White/Black/Chromatic pixel splitter:
      - white (cue ball)
      - solid_1..solid_7 (Volle: Gelb, Blau, Rot, Lila, Orange, Grün, Braun)
      - eight_8 (8 Schwarz)
      - stripe_9..stripe_15 (Halbe: Gelb, Blau, Rot, Lila, Orange, Grün, Braun)
    """
    logits: Dict[str, float] = {}
    wr = app.white_ratio
    kr = app.black_ratio
    cr = app.color_ratio

    # 1. White cue ball (dominant white, minimal real color, strong cueball prior)
    # Note: vibrant broadcast green felt (a < 104) can create small greenish C bounce on the cue ball;
    # on matte neutral cloth (a >= 104), genuine green pixels next to white belong to 14 Grün (H)!
    is_matte_baize = float(config.baize_lab.a) >= 104.0
    is_greenish_only = (not is_matte_baize) and (48.0 <= app.color_h <= 86.0) and (app.color_a < 108.0)
    eff_cr = cr * 0.25 if (is_greenish_only and wr >= 0.62) else cr
    white_score = (
        -3.5
        + 8.5 * wr
        - 5.0 * eff_cr
        - 6.0 * kr
        + (1.2 if app.is_yolo_cueball and wr >= 0.55 else 0.0)
    )
    logits["white"] = white_score

    # 2. 8-Ball Black (high black_ratio, low chromatic ratio, small white number circle allowed;
    # also boost matte dark balls well below baize brightness under bright overhead LEDs,
    # even when the white '8' number circle faces straight up at the ceiling camera -> wr up to 0.42!)
    is_achromatic_dark = abs(app.color_a - 128.0) < 12.0 and app.body_s < 90.0
    matte_dark_bonus = (
        2.6
        if (
            (app.body_l < float(config.baize_lab.l) - 34.0 or kr >= 0.30)
            and is_achromatic_dark
            and wr < 0.42
        )
        else 0.0
    )
    eight_score = (
        -2.5
        + 9.5 * kr
        + matte_dark_bonus
        - 4.5 * max(0.0, cr - 0.34)
        - 4.0 * max(0.0, wr - 0.42)
    )
    logits["eight_8"] = eight_score

    # 3. Solid vs Stripe log-priors from white_ratio (smooth so exclusion can resolve borderline angles!)
    # Solid balls have W <= 0.16 (or up to ~0.20 with overhead number dot facing straight up);
    # Striped balls typically have W in [0.22..0.78].
    if wr <= 0.16:
        solid_prior = 1.65
        stripe_prior = -0.95
    elif wr <= 0.24:
        # Transition zone (could be solid with overhead number circle, OR stripe showing mostly color)
        t = (wr - 0.16) / 0.08
        solid_prior = 1.65 * (1.0 - t) - 0.35 * t
        stripe_prior = -0.95 * (1.0 - t) + 0.95 * t
    elif wr <= 0.68:
        solid_prior = -1.6
        stripe_prior = 1.8
    else:
        # Very high white (>0.68): likely cue ball, or stripe facing white cap up (exclusion resolves!)
        solid_prior = -3.2
        stripe_prior = 0.6

    # Penalize both solid/stripe if overwhelmingly black (8-ball) or pure white (cueball)
    obj_penalty = -3.8 * max(0.0, kr - 0.42) - 4.5 * max(0.0, wr - 0.72)

    # 4. Base color log-likelihoods on the PURE CHROMATIC pixels (white stripe already excluded!)
    l_norm = app.color_l + (140.0 - config.baize_lab.l) * 0.55
    h = app.color_h
    s = app.color_s
    v = app.color_v
    a = app.color_a
    b = app.color_b

    base_scores: Dict[str, float] = {}

    # Yellow (1 / 9): H ~ 20..36, high b (>160), bright L/V (even in shadow, V>120 & b>165!)
    # Guard: a dark shadowed stripe with >= 14% black pixels or almost no chromatic pixels is NEVER yellow!
    d_yel = _circular_hue_diff(h, 25.0)
    base_scores["yellow"] = (
        3.4
        - (d_yel / 9.5)
        - max(0.0, (162.0 - b) / 14.0)
        - max(0.0, (118.0 - l_norm) / 22.0)
        - max(0.0, (kr - 0.14) * 14.0)
        - (2.5 if cr < 0.06 else 0.0)
    )

    # Blue (2 / 10): H ~ 94..126, low b (<122)
    d_blue = _circular_hue_diff(h, 106.0)
    base_scores["blue"] = (
        3.4
        - (d_blue / 14.0)
        - max(0.0, (b - 122.0) / 12.0)
    )

    # Red (3 / 11): H ~ 170..179 or 0..6, strong positive a (>155), rich saturation
    d_red = _circular_hue_diff(h, 178.0)
    base_scores["red"] = (
        3.3
        - (d_red / 8.5)
        - max(0.0, (152.0 - a) / 12.0)
        - max(0.0, (120.0 - s) / 25.0)
    )

    # Purple (4 / 12): H ~ 125..168, low-to-mid b (<134), darker/cooler than red/orange
    d_purp = _circular_hue_diff(h, 142.0)
    base_scores["purple"] = (
        3.0
        - (d_purp / 16.0)
        - max(0.0, (b - 136.0) / 12.0)
    )

    # Orange (5 / 13): H ~ 7..18, brighter V (>145) & warmer b (>155) than red/brown
    d_org = _circular_hue_diff(h, 11.5)
    base_scores["orange"] = (
        3.3
        - (d_org / 6.5)
        - max(0.0, (145.0 - v) / 20.0)
        - max(0.0, (148.0 - a) / 14.0)
        - max(0.0, (154.0 - b) / 14.0)
    )

    # Green (6 / 14): H ~ 55..90, strong emerald saturation (only penalize green bounce on vibrant broadcast cloth!)
    d_grn = _circular_hue_diff(h, 74.0)
    green_bounce_pen = 2.6 if ((not is_matte_baize) and wr >= 0.35 and s < 165.0 and h < 70.0) else 0.0
    base_scores["green"] = (
        3.2
        - (d_grn / 13.0)
        - max(0.0, (105.0 - s) / 25.0)
        - green_bounce_pen
    )

    # Brown / Maroon (7 / 15): H ~ 168..179 or 0..24, DARKER (L < 112, V < 142), lower sat than bright red/orange
    # Also captures dark maroon stripes whose color pixels sit near L=60..105!
    d_brn = min(_circular_hue_diff(h, 10.0), _circular_hue_diff(h, 174.0))
    # If stripe has very high white (e.g. 15 brown-white showing mostly white + faint dark rim),
    # require genuine warm/reddish-brown chroma (a >= 134) so achromatic black 8-balls never steal 15 Braun!
    dark_brown_bonus = 1.0 if (v < 125.0 and l_norm < 112.0 and a >= 134.0) else 0.0
    base_scores["brown"] = (
        2.7
        + dark_brown_bonus
        - (d_brn / 12.0)
        - max(0.0, (l_norm - 118.0) / 16.0)
        - max(0.0, (v - 148.0) / 18.0)
        - max(0.0, (120.0 - a) / 12.0)
    )

    color_to_pair = [
        ("yellow", "solid_1", "stripe_9"),
        ("blue", "solid_2", "stripe_10"),
        ("red", "solid_3", "stripe_11"),
        ("purple", "solid_4", "stripe_12"),
        ("orange", "solid_5", "stripe_13"),
        ("green", "solid_6", "stripe_14"),
        ("brown", "solid_7", "stripe_15"),
    ]
    for base_col, solid_key, stripe_key in color_to_pair:
        bs = base_scores[base_col]
        logits[solid_key] = bs + solid_prior + obj_penalty
        logits[stripe_key] = bs + stripe_prior + obj_penalty

    return _normalize_probs(logits)


def score_pyramid_probs(
    app: BallAppearance, config: CalibrationConfig
) -> Dict[str, float]:
    """Russian Pyramid: 15 white object balls (+1) and 1 colored (yellow/red) cue ball."""
    is_greenish_only = (48.0 <= app.color_h <= 86.0) and (app.color_a < 108.0)
    eff_cr = app.color_ratio * 0.2 if (is_greenish_only and app.white_ratio >= 0.45) else app.color_ratio
    white_logit = 2.0 + 6.5 * app.white_ratio - 5.5 * eff_cr
    cue_logit = 1.0 + 6.5 * eff_cr - 4.5 * app.white_ratio
    return _normalize_probs({"pyramid_white": white_logit, "pyramid_cue": cue_logit})


def score_ball_probs(
    app: BallAppearance, game_mode: GameMode, config: CalibrationConfig
) -> Dict[str, float]:
    if game_mode == "8ball":
        return score_8ball_probs(app, config)
    if game_mode == "pyramid":
        return score_pyramid_probs(app, config)
    return score_snooker_probs(app, config)


def auto_detect_game_mode(
    appearances: List[BallAppearance], config: CalibrationConfig
) -> GameModeReport:
    """
    Automatically identifies Snooker vs 8-Ball Pool vs Russian Pyramid from the balls on the table
    using multi-indicator fingerprints (not just a single naive color check).
    """
    n_total = len(appearances)
    if n_total < 3:
        return GameModeReport(
            selected="auto",
            active="snooker",
            auto_detected=False,
            confidence=0.0,
            reason="Kein Spiel erkannt – Kugeln aufbauen oder Modus wählen",
        )

    n_pure_white = 0
    n_stripes = 0
    n_deep_reds = 0
    n_solid_reds = 0
    n_pool_exclusive = 0  # orange or purple
    n_snooker_pink = 0

    for app in appearances:
        is_green_bounce = (48.0 <= app.color_h <= 86.0) and (app.color_a < 108.0)
        eff_cr = app.color_ratio * 0.25 if (is_green_bounce and app.white_ratio >= 0.55) else app.color_ratio

        is_warm_ivory_white = (
            app.white_ratio >= 0.62
            and app.body_l >= 200.0
            and app.body_s <= 105.0
            and app.color_s <= 165.0
            and app.black_ratio < 0.20
        )
        if (app.white_ratio >= 0.60 and eff_cr < 0.20 and app.black_ratio < 0.30) or is_warm_ivory_white:
            n_pure_white += 1
            continue

        # Glare on pink and yellow can resemble stripes. Pool has only one
        # solid red and one maroon, so repeated saturated reds carry more weight.
        if (app.white_ratio < .15 and app.color_ratio >= .40 and app.color_s >= 95
                and (app.color_h <= 5 or app.color_h >= 175)):
            n_deep_reds += 1

        # True striped pool ball: significant white area AND significant non-black color area
        if 0.17 <= app.white_ratio <= 0.72 and app.color_ratio >= 0.28 and app.black_ratio < 0.35:
            n_stripes += 1

        # Solid Snooker red & pink check (Pink is a strong Snooker-exclusive fingerprint!)
        sn_probs = score_snooker_probs(app, config)
        top_sn = max(sn_probs, key=sn_probs.get)  # type: ignore[arg-type]
        if top_sn == "red" and app.white_ratio < 0.15:
            n_solid_reds += 1
        elif top_sn == "pink" and app.white_ratio < 0.18 and (
            sn_probs.get("pink", 0.0) >= 0.65 or app.color_s < 195
        ):
            n_snooker_pink += 1

        # Pool-exclusive colors (vivid orange or deep purple)
        if 7.5 <= app.color_h <= 17.5 and app.color_v > 155 and app.color_a > 152 and app.color_b > 158:
            n_pool_exclusive += 1
        elif 125.0 <= app.color_h <= 155.0 and app.color_b < 126:
            n_pool_exclusive += 1

    # 1. Russian Pyramid: >= 5 pure white balls (impossible in Snooker or 8-Ball!)
    if n_pure_white >= 5 and n_stripes <= 1:
        conf = min(0.99, 0.75 + 0.03 * n_pure_white)
        return GameModeReport(
            selected="auto",
            active="pyramid",
            auto_detected=True,
            confidence=round(conf, 2),
            reason=f"Russische Pyramide erkannt ({n_pure_white} weiße Kugeln)",
        )

    # 2. Snooker: > 16 balls OR >= 3 solid reds with almost no stripes
    if (n_total > 16 or (n_solid_reds >= 3 and n_stripes <= 1)
            or (n_deep_reds >= 4 and n_stripes <= 2)):
        n_solid_reds = max(n_solid_reds, n_deep_reds)
        conf = min(0.99, 0.80 + 0.03 * n_solid_reds)
        return GameModeReport(
            selected="auto",
            active="snooker",
            auto_detected=True,
            confidence=round(conf, 2),
            reason="Snooker erkannt",
        )

    # 3. 8-Ball Pool: >= 2 striped balls OR >= 2 pool-exclusive colors (orange/purple) with few reds
    if n_stripes >= 2 or (n_pool_exclusive >= 2 and n_solid_reds <= 2):
        conf = min(0.98, 0.72 + 0.05 * n_stripes + 0.04 * n_pool_exclusive)
        return GameModeReport(
            selected="auto",
            active="8ball",
            auto_detected=True,
            confidence=round(conf, 2),
            reason=f"8-Ball Pool erkannt ({n_stripes} Halbe, Pool-Farben)",
        )

    # 4. Secondary Snooker cue (pink + 0 stripes — works even in Snooker endgame with 0 reds!)
    if n_snooker_pink >= 1 and n_stripes == 0:
        return GameModeReport(
            selected="auto",
            active="snooker",
            auto_detected=True,
            confidence=0.90,
            reason="Snooker erkannt (Pink)",
        )

    # 5. Best-guess ("am ehesten") when a cue ball + at least 3 object balls are visible
    if n_total >= 4 and n_pure_white >= 1:
        if n_stripes >= 1 or n_pool_exclusive >= 2:
            return GameModeReport(
                selected="auto",
                active="8ball",
                auto_detected=True,
                confidence=0.68,
                reason=f"8-Ball Pool erkannt (am ehesten · {n_total} Kugeln)",
            )
        if n_solid_reds >= 1 or n_stripes == 0:
            return GameModeReport(
                selected="auto",
                active="snooker",
                auto_detected=True,
                confidence=0.70,
                reason=f"Snooker erkannt (am ehesten · {n_total} Kugeln, 0 Halbe)",
            )

    return GameModeReport(
        selected="auto",
        active="snooker",
        auto_detected=False,
        confidence=0.0,
        reason=f"Kein Spiel erkannt ({n_total} Kugeln) – Kugeln aufbauen oder Modus wählen",
    )


class GlobalBallAssigner:
    """
    Implements the Exclusion Principle (Ausschlussprinzip) via Global Bipartite Assignment
    (scipy.optimize.linear_sum_assignment) over the remaining balls on the table.
    - Enforces exact game inventory (e.g. max 1x white, max 1x each 8-Ball 1..15, max 1x each Snooker color).
    - Removes potted balls from the available pool so excluded balls cannot be reassigned!
    """

    def __init__(self, game_mode: GameMode = "snooker") -> None:
        self.game_mode: GameMode = game_mode
        self.remaining: Dict[str, int] = dict(GAME_INVENTORIES[game_mode])
        self.potted: List[str] = []
        self.locked = False

    def lock(self, counts: Dict[str, int]) -> None:
        maximum = GAME_INVENTORIES[self.game_mode]
        if not counts or any(k not in maximum or type(v) is not int or not 0 <= v <= maximum[k]
                             for k, v in counts.items()):
            raise ValueError("Ungültiger Kugelbestand")
        self.remaining = {k: counts.get(k, 0) for k in maximum}
        self.locked = True


    def reset(self, game_mode: Optional[GameMode] = None) -> None:
        if game_mode is not None:
            self.game_mode = game_mode
        self.remaining = dict(GAME_INVENTORIES[self.game_mode])
        self.potted.clear()
        self.locked = False

    def mark_potted(self, ball_id: str, reds_on_table: Optional[int] = None) -> None:
        # Cue ball respots in Snooker & 8-Ball, so keep cue slot available!
        if ball_id in ("white", "pyramid_cue"):
            return
        # In Snooker, colored balls (yellow..black) are respotted whenever reds remain on the table!
        # Keep their inventory slot available so respotting now or even 3 shots later works cleanly.
        if self.game_mode == "snooker" and ball_id in (
            "yellow",
            "green",
            "brown",
            "blue",
            "pink",
            "black",
        ):
            has_reds = (
                (reds_on_table > 0)
                if reds_on_table is not None
                else (self.remaining.get("red", 0) > 0)
            )
            if has_reds:
                return
        if self.remaining.get(ball_id, 0) > 0:
            self.remaining[ball_id] -= 1
            self.potted.append(ball_id)

    def restore_potted(self, ball_id: str) -> None:
        max_allowed = GAME_INVENTORIES[self.game_mode].get(ball_id, 1)
        if self.remaining.get(ball_id, 0) < max_allowed:
            self.remaining[ball_id] = self.remaining.get(ball_id, 0) + 1
        if ball_id in self.potted:
            self.potted.remove(ball_id)

    def assign(
        self,
        track_beliefs: Dict[int, Dict[str, float]],
        temporarily_excluded: Optional[Dict[str, int]] = None,
        min_slot_prob: Optional[float] = None,
        previous_assignments: Optional[Dict[int, Tuple[str, float]]] = None,
    ) -> Dict[int, Tuple[str, float]]:
        """
        Globally assigns each track_id a unique remaining ball identity maximizing
        total log-likelihood across all tracks simultaneously.
        - `temporarily_excluded` reserves slots for balls currently disappearing into
          pockets mid-shot so leftover noisy tracks cannot steal their identity before
          the shot settles.
        - `previous_assignments` maps `track_id -> (prev_ball_id, stickiness_bonus)` to
          add hysteresis inertia, eliminating stationary domino-flips and locking
          identities while balls are rolling.
        - In 8-Ball (16 unique classes), strict bijection is enforced (`min_slot_prob=0.0`)
          so the Exclusion Principle resolves even shadowed balls uniquely without duplicates.
        - In Snooker/Pyramid, a small `min_slot_prob` (0.08) prevents an extra noisy detection
          from hijacking an unrelated unique color slot (e.g. pink/brown) with near-zero prob.
        """
        if not track_beliefs:
            return {}

        track_ids = list(track_beliefs.keys())

        # Expand remaining inventory into concrete assignable slots (minus in-flight disappearances)
        avail = dict(self.remaining)
        if temporarily_excluded:
            for ball_id, cnt in temporarily_excluded.items():
                if ball_id in avail:
                    avail[ball_id] = max(0, avail[ball_id] - max(0, cnt))

        slots: List[str] = []
        for ball_id, count in avail.items():
            slots.extend([ball_id] * max(0, count))

        n_tracks = len(track_ids)
        n_slots = len(slots)

        eps = 1e-4
        eff_min_prob = (
            (0.0 if self.game_mode == "8ball" else 0.08)
            if min_slot_prob is None
            else min_slot_prob
        )
        reject_cost = -math.log(max(eps, eff_min_prob))
        cost = np.full((n_tracks, n_slots + n_tracks), reject_cost, dtype=np.float64)
        for i, tid in enumerate(track_ids):
            belief = track_beliefs[tid]
            prev_info = previous_assignments.get(tid) if previous_assignments else None
            prev_id = prev_info[0] if prev_info else None
            sticky_bonus = prev_info[1] if prev_info else 0.0
            prev_cat = BALL_CATEGORIES.get(prev_id, "") if prev_id else ""

            for j, slot_id in enumerate(slots):
                p = max(eps, float(belief.get(slot_id, eps)))
                c_val = -math.log(p)
                if prev_id is not None and sticky_bonus > 0.0:
                    if slot_id == prev_id:
                        c_val -= sticky_bonus
                    elif (
                        self.game_mode == "8ball"
                        and prev_cat in ("solid", "stripe")
                        and BALL_CATEGORIES.get(slot_id, "") == prev_cat
                    ):
                        # Keep Voll vs. Halb category stable even if a shadowed hue shifts slightly
                        c_val -= min(0.55, sticky_bonus * 0.35)
                cost[i, j] = c_val

        row_ind, col_ind = linear_sum_assignment(cost)
        assignments: Dict[int, Tuple[str, float]] = {}
        # A reject column is a real outcome. Never recycle a potted slot or
        # force a shadow into a remaining colour just to label every box.
        for r, c in zip(row_ind, col_ind):
            if c >= n_slots or cost[r, c] >= reject_cost:
                continue
            tid = track_ids[r]
            chosen = slots[c]
            prob = track_beliefs[tid].get(chosen, 0.0)
            assignments[tid] = (chosen, round(float(prob), 3))
        return assignments


def label_and_category(ball_id: str) -> Tuple[str, str]:
    return BALL_LABELS_DE.get(ball_id, ball_id), BALL_CATEGORIES.get(ball_id, "snooker")
