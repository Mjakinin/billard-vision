from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

GameMode = Literal["snooker", "8ball", "pyramid"]
GameModeSelection = Literal["auto", "snooker", "8ball", "pyramid"]
DetectorBackend = Literal["yolo", "yolo_snooker", "opencv_raw"]

BallColor = str  # Supports Snooker ("red".."black"), 8-Ball ("solid_1".."stripe_15","eight_8"), Pyramid ("pyramid_white","pyramid_cue"), "white"

PocketId = Literal[
    "top_left",
    "top_middle",
    "top_right",
    "bottom_left",
    "bottom_middle",
    "bottom_right",
]

# --- Snooker Definitions ---
SNOOKER_POINTS: Dict[str, int] = {
    "white": 0,
    "red": 1,
    "yellow": 2,
    "green": 3,
    "brown": 4,
    "blue": 5,
    "pink": 6,
    "black": 7,
}

SNOOKER_INVENTORY: Dict[str, int] = {
    "white": 1,
    "red": 15,
    "yellow": 1,
    "green": 1,
    "brown": 1,
    "blue": 1,
    "pink": 1,
    "black": 1,
}

# --- 8-Ball Pool Definitions (16 unique balls: 1-7 Solid, 8 Black, 9-15 Stripe, White Cue) ---
EIGHTBALL_INVENTORY: Dict[str, int] = {
    "white": 1,
    "solid_1": 1,
    "solid_2": 1,
    "solid_3": 1,
    "solid_4": 1,
    "solid_5": 1,
    "solid_6": 1,
    "solid_7": 1,
    "eight_8": 1,
    "stripe_9": 1,
    "stripe_10": 1,
    "stripe_11": 1,
    "stripe_12": 1,
    "stripe_13": 1,
    "stripe_14": 1,
    "stripe_15": 1,
}

# --- Russian Pyramid Definitions (15 white object balls + 1 colored cue ball) ---
PYRAMID_INVENTORY: Dict[str, int] = {
    "pyramid_cue": 1,
    "pyramid_white": 15,
}

GAME_INVENTORIES: Dict[GameMode, Dict[str, int]] = {
    "snooker": SNOOKER_INVENTORY,
    "8ball": EIGHTBALL_INVENTORY,
    "pyramid": PYRAMID_INVENTORY,
}

BALL_LABELS_DE: Dict[str, str] = {
    # Snooker + shared cue
    "white": "Weiß",
    "red": "Rot",
    "yellow": "Gelb",
    "green": "Grün",
    "brown": "Braun",
    "blue": "Blau",
    "pink": "Pink",
    "black": "Schwarz",
    # 8-Ball Solid (Volle 1-7)
    "solid_1": "1 Gelb (V)",
    "solid_2": "2 Blau (V)",
    "solid_3": "3 Rot (V)",
    "solid_4": "4 Lila (V)",
    "solid_5": "5 Orange (V)",
    "solid_6": "6 Grün (V)",
    "solid_7": "7 Braun (V)",
    # 8-Ball Black (8)
    "eight_8": "8 Schwarz",
    # 8-Ball Stripe (Halbe 9-15)
    "stripe_9": "9 Gelb (H)",
    "stripe_10": "10 Blau (H)",
    "stripe_11": "11 Rot (H)",
    "stripe_12": "12 Lila (H)",
    "stripe_13": "13 Orange (H)",
    "stripe_14": "14 Grün (H)",
    "stripe_15": "15 Braun (H)",
    # Russian Pyramid
    "pyramid_white": "Weiß (+1)",
    "pyramid_cue": "Spielball",
}

BALL_CATEGORIES: Dict[str, str] = {
    "white": "cue",
    "red": "snooker",
    "yellow": "snooker",
    "green": "snooker",
    "brown": "snooker",
    "blue": "snooker",
    "pink": "snooker",
    "black": "snooker",
    "solid_1": "solid",
    "solid_2": "solid",
    "solid_3": "solid",
    "solid_4": "solid",
    "solid_5": "solid",
    "solid_6": "solid",
    "solid_7": "solid",
    "eight_8": "eight",
    "stripe_9": "stripe",
    "stripe_10": "stripe",
    "stripe_11": "stripe",
    "stripe_12": "stripe",
    "stripe_13": "stripe",
    "stripe_14": "stripe",
    "stripe_15": "stripe",
    "pyramid_white": "pyramid_object",
    "pyramid_cue": "pyramid_cue",
}

BALL_POINTS: Dict[str, int] = {
    **SNOOKER_POINTS,
    "solid_1": 1,
    "solid_2": 1,
    "solid_3": 1,
    "solid_4": 1,
    "solid_5": 1,
    "solid_6": 1,
    "solid_7": 1,
    "eight_8": 8,
    "stripe_9": 1,
    "stripe_10": 1,
    "stripe_11": 1,
    "stripe_12": 1,
    "stripe_13": 1,
    "stripe_14": 1,
    "stripe_15": 1,
    "pyramid_white": 1,
    "pyramid_cue": 1,
}

POCKET_LABELS_DE: Dict[str, str] = {
    "top_left": "Oben Links",
    "top_middle": "Oben Mitte",
    "top_right": "Oben Rechts",
    "bottom_left": "Unten Links",
    "bottom_middle": "Unten Mitte",
    "bottom_right": "Unten Rechts",
}

# BGR display colors for debug overlay rendering
BALL_BGR_DISPLAY: Dict[str, tuple[int, int, int]] = {
    "white": (245, 245, 245),
    "red": (45, 45, 225),
    "yellow": (30, 220, 245),
    "green": (55, 175, 50),
    "brown": (42, 85, 145),
    "blue": (225, 115, 35),
    "pink": (185, 135, 245),
    "black": (240, 240, 240),
    "solid_1": (30, 220, 245),
    "solid_2": (225, 115, 35),
    "solid_3": (45, 45, 225),
    "solid_4": (195, 70, 175),
    "solid_5": (30, 135, 245),
    "solid_6": (55, 175, 50),
    "solid_7": (42, 85, 145),
    "eight_8": (240, 240, 240),
    "stripe_9": (70, 230, 250),
    "stripe_10": (235, 145, 75),
    "stripe_11": (85, 85, 240),
    "stripe_12": (215, 115, 200),
    "stripe_13": (75, 165, 250),
    "stripe_14": (95, 200, 95),
    "stripe_15": (85, 125, 175),
    "pyramid_white": (245, 245, 245),
    "pyramid_cue": (30, 220, 245),
}

GAME_MODE_LABELS_DE: Dict[str, str] = {
    "snooker": "Snooker",
    "8ball": "8-Ball Pool",
    "pyramid": "Russische Pyramide",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "evt") -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


class Point2D(BaseModel):
    x: float
    y: float


class PocketZone(BaseModel):
    id: PocketId
    label: str
    x: float
    y: float
    radius: float = 36.0


class ColorPrototype(BaseModel):
    """CIE-Lab color in OpenCV uint8 scale (L: 0-255, a: 0-255, b: 0-255)."""

    l: float
    a: float
    b: float


class CalibrationConfig(BaseModel):
    source_shape: Optional[List[int]] = None
    corners: List[Point2D]
    warped_width: int = 1000
    warped_height: int = 520
    margin: int = 45
    rotate_portrait: bool = False
    pockets: List[PocketZone]
    baize_lab: ColorPrototype
    ball_colors: Dict[str, ColorPrototype]
    custom_colors: List[str] = Field(default_factory=list)
    ball_radius_px: float = 15.0


class DetectedBall(BaseModel):
    track_id: int = -1
    color: str
    label: str = ""
    category: str = "snooker"
    confidence: float
    x: float
    y: float
    radius: float
    raw_x: float = 0.0
    raw_y: float = 0.0
    raw_radius: float = 12.0
    vx: float = 0.0
    vy: float = 0.0
    white_ratio: float = 0.0
    is_yolo_cueball: bool = False
    class_probs: Dict[str, float] = Field(default_factory=dict)


class AutoDetectReport(BaseModel):
    success: bool
    status: Literal["ok", "warning", "error"]
    message: str
    corners_found: int
    pockets_visible: int
    missing_pockets: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    corners: List[Point2D] = Field(default_factory=list)


class GameModeReport(BaseModel):
    selected: GameModeSelection = "auto"
    active: GameMode = "snooker"
    auto_detected: bool = False
    confidence: float = 0.0
    reason: str = "Standardmodus: Snooker"


class TableHealth(BaseModel):
    level: Literal["ok", "warning", "error"] = "ok"
    message: str = "Tisch & 6/6 Taschen OK"
    visible_pockets: int = 6
    missing_pockets: List[str] = Field(default_factory=list)
    obstructed: bool = False
    hand_detected: bool = False
    baize_coverage: float = 1.0


class VisionEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: new_id("evt"))
    type: Literal[
        "shot_started",
        "shot_cancelled",
        "ball_potted",
        "shot_ended",
        "ball_respotted",
        "game_mode",
        "pause_state",
        "health",
        "status",
        "baseline_reset",
        "play_signal",
    ]
    signal: Optional[Literal["go", "stop", "wait", "hold"]] = None
    game_mode: Optional[GameMode] = None
    shot_id: Optional[str] = None
    ball: Optional[str] = None
    ball_label: Optional[str] = None
    ball_category: Optional[str] = None
    points: Optional[int] = None
    is_foul: bool = False
    needs_respot: bool = False
    reds_remaining: Optional[int] = None
    pocket: Optional[PocketId] = None
    pocket_label: Optional[str] = None
    potted_count: int = 0
    foul_occurred: bool = False
    switch_turn: bool = False
    health: Optional[TableHealth] = None
    message: Optional[str] = None
    timestamp: str = Field(default_factory=utc_now_iso)
    source: str = "camera"
    requires_review: bool = False
