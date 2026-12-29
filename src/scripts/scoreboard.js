const MAX_PLAYERS = 20;
const SORT_DELAY_MS = 2000;
const SORT_TICK_MS = 100;
const STORAGE_KEY = "snooker_scoreboard_state_v3";

const SNOOKER_COLORS = ["yellow", "green", "brown", "blue", "pink", "black"];
const ENDGAME_ORDER = ["yellow", "green", "brown", "blue", "pink", "black"];

const SOLID_BALLS = [
  { key: "solid_1", num: "1", color: "#e8c83c", text: "#141414" },
  { key: "solid_2", num: "2", color: "#2169d8", text: "#ffffff" },
  { key: "solid_3", num: "3", color: "#cb1c30", text: "#ffffff" },
  { key: "solid_4", num: "4", color: "#6c36b5", text: "#ffffff" },
  { key: "solid_5", num: "5", color: "#ea6d1f", text: "#ffffff" },
  { key: "solid_6", num: "6", color: "#15884a", text: "#ffffff" },
  { key: "solid_7", num: "7", color: "#7b3922", text: "#ffffff" },
];

const STRIPE_BALLS = [
  { key: "stripe_9", num: "9", color: "#e8c83c" },
  { key: "stripe_10", num: "10", color: "#2169d8" },
  { key: "stripe_11", num: "11", color: "#cb1c30" },
  { key: "stripe_12", num: "12", color: "#6c36b5" },
  { key: "stripe_13", num: "13", color: "#ea6d1f" },
  { key: "stripe_14", num: "14", color: "#15884a" },
  { key: "stripe_15", num: "15", color: "#7b3922" },
];

const BALL_META = {
  // Snooker
  red: { label: "Rot", points: 1, className: "ball-red" },
  yellow: { label: "Gelb", points: 2, className: "ball-yellow" },
  green: { label: "Gruen", points: 3, className: "ball-green" },
  brown: { label: "Braun", points: 4, className: "ball-brown" },
  blue: { label: "Blau", points: 5, className: "ball-blue" },
  pink: { label: "Pink", points: 6, className: "ball-pink" },
  black: { label: "Schwarz", points: 7, className: "ball-black" },
  white: { label: "Weiss (Foul)", points: 0, className: "ball-penalty" },
  // 8-Ball Pool
  solid_1: { label: "1 Gelb (V)", points: 1, className: "ball-yellow" },
  solid_2: { label: "2 Blau (V)", points: 1, className: "ball-blue" },
  solid_3: { label: "3 Rot (V)", points: 1, className: "ball-red" },
  solid_4: { label: "4 Lila (V)", points: 1, className: "ball-pink" },
  solid_5: { label: "5 Orange (V)", points: 1, className: "ball-brown" },
  solid_6: { label: "6 Gruen (V)", points: 1, className: "ball-green" },
  solid_7: { label: "7 Braun (V)", points: 1, className: "ball-brown" },
  eight_8: { label: "8 Schwarz", points: 8, className: "ball-black" },
  stripe_9: { label: "9 Gelb (H)", points: 1, className: "ball-yellow" },
  stripe_10: { label: "10 Blau (H)", points: 1, className: "ball-blue" },
  stripe_11: { label: "11 Rot (H)", points: 1, className: "ball-red" },
  stripe_12: { label: "12 Lila (H)", points: 1, className: "ball-pink" },
  stripe_13: { label: "13 Orange (H)", points: 1, className: "ball-brown" },
  stripe_14: { label: "14 Gruen (H)", points: 1, className: "ball-green" },
  stripe_15: { label: "15 Braun (H)", points: 1, className: "ball-brown" },
  // Russische Pyramide
  pyramid_white: { label: "Weiss (+1)", points: 1, className: "ball-yellow" },
  pyramid_cue: { label: "Spielball (+1)", points: 1, className: "ball-yellow" },
};

const POT_BALL_KEYS = ["red", "yellow", "green", "brown", "blue", "pink", "black"];

const POCKET_LABELS = {
  top_left: "Oben Links",
  top_middle: "Oben Mitte",
  top_right: "Oben Rechts",
  bottom_left: "Unten Links",
  bottom_middle: "Unten Mitte",
  bottom_right: "Unten Rechts",
};

const FOUL_VALUES = {
  easy: -1,
  hard: -4,
};

// DOM references
const layoutEl = document.querySelector("[data-scoreboard-layout]");
const sidebarToggleBtn = document.querySelector("[data-sidebar-toggle]");
const sidebarToggleIcon = document.querySelector("[data-sidebar-toggle-icon]");
const sidebarToggleLabel = document.querySelector("[data-sidebar-toggle-label]");
const sidebarCollapseBtn = document.querySelector("[data-sidebar-collapse]");
const quickModeToggleBtn = document.querySelector("[data-quick-mode-toggle]");
const gameModeBtns = document.querySelectorAll("[data-game-mode-btn]");
const camModeBtns = document.querySelectorAll("[data-cam-mode-btn]");
const viewerIdleScreenEl = document.querySelector("[data-viewer-idle-screen]");

const headerEyebrowEl = document.querySelector("[data-header-eyebrow]");
const headerTitleEl = document.querySelector("[data-header-title]");
const headerLeadEl = document.querySelector("[data-header-lead]");
const sidebarHeadingEl = document.querySelector("[data-sidebar-heading]");

const singlePlayerControlsEl = document.querySelector("[data-single-player-controls]");
const teamControlsEl = document.querySelector("[data-team-controls]");
const teamNameInputs = document.querySelectorAll("[data-team-name-input]");
const snookerFoulSectionEl = document.querySelector("[data-snooker-foul-section]");
const scoreGuideEl = document.querySelector("[data-score-guide]");

const tableModeLabelEl = document.querySelector("[data-table-mode-label]");
const mainHeadingEl = document.querySelector("[data-main-heading]");
const snookerTargetPillEl = document.querySelector("[data-snooker-target-pill]");
const snookerTargetDotEl = document.querySelector("[data-snooker-target-dot]");
const snookerTargetTextEl = document.querySelector("[data-snooker-target-text]");

const respotBannerEl = document.querySelector("[data-respot-banner]");
const respotTextEl = document.querySelector("[data-respot-text]");
const respotDismissBtn = document.querySelector("[data-respot-dismiss]");

const winnerBannerEl = document.querySelector("[data-winner-banner]");
const winnerTitleEl = document.querySelector("[data-winner-title]");
const winnerReasonEl = document.querySelector("[data-winner-reason]");
const winnerReplayBtn = document.querySelector("[data-winner-replay]");
const winnerNextBtn = document.querySelector("[data-winner-next]");

const championOverlayEl = document.querySelector("[data-champion-overlay]");
const championTrophyEl = document.querySelector("[data-champion-trophy]");
const championEyebrowEl = document.querySelector("[data-champion-eyebrow]");
const championNameEl = document.querySelector("[data-champion-name]");
const championSubtitleEl = document.querySelector("[data-champion-subtitle]");
const championPodiumEl = document.querySelector("[data-champion-podium]");
const championStatsEl = document.querySelector("[data-champion-stats]");
const championNewGameBtn = document.querySelector("[data-champion-new-game]");
const championCloseEls = document.querySelectorAll("[data-champion-close]");

const singlePlayerBoardEl = document.querySelector("[data-single-player-board]");
const pool8BoardEl = document.querySelector("[data-pool8-board]");
const pool8TeamsEl = document.querySelector("[data-pool8-teams]");
const pool8SeriesT1El = document.querySelector("[data-pool8-series-t1]");
const pool8SeriesT2El = document.querySelector("[data-pool8-series-t2]");
const pool8SeriesScoreEl = document.querySelector("[data-pool8-series-score]");

const form = document.querySelector("[data-player-form]");
const input = document.querySelector("[data-player-input]");
const errorEl = document.querySelector("[data-form-error]");
const countEl = document.querySelector("[data-player-count]");
const listEl = document.querySelector("[data-player-list]");
const emptyStateEl = document.querySelector("[data-empty-state]");
const sortStatusEl = document.querySelector("[data-sort-status]");
const liveToastEl = document.querySelector("[data-live-toast]");

const modeButtons = document.querySelectorAll("[data-foul-mode]");
const modeHintEl = document.querySelector("[data-mode-hint]");
const foulGuideEl = document.querySelector("[data-foul-guide]");

const turnBannerEl = document.querySelector("[data-turn-banner]");
const turnEyebrowEl = document.querySelector("[data-turn-eyebrow]");
const activePlayerNameEl = document.querySelector("[data-active-player-name]");
const turnBreakPillEl = document.querySelector("[data-turn-break-pill]");
const playSignalEl = document.querySelector("[data-play-signal]");
const playSignalText = playSignalEl.querySelector("span");
const shotIndicatorEl = document.querySelector("[data-shot-indicator]");
const pauseCameraBtn = document.querySelector("[data-pause-camera]");
const undoTurnBtn = document.querySelector("[data-undo-turn]");
const nextPlayerBtn = document.querySelector("[data-next-player]");
const soundToggleBtn = document.querySelector("[data-sound-toggle]");
const confettiLayerEl = document.querySelector("[data-confetti-layer]");
const rackVisualEl = document.querySelector("[data-rack-visual]");

const logListEl = document.querySelector("[data-log-list]");
const logEmptyEl = document.querySelector("[data-log-empty]");
const resetMatchBtn = document.querySelector("[data-reset-match]");

const visionUrlInput = document.querySelector("[data-vision-url]");
const visionToggleBtn = document.querySelector("[data-vision-toggle]");
const syncBadgeEl = document.querySelector("[data-sync-badge]");
const visionHintEl = document.querySelector("[data-vision-hint]");
const visionHealthPill = document.querySelector("[data-vision-health-pill]");
const visionHealthText = document.querySelector("[data-vision-health-text]");

const previewToggleBtn = document.querySelector("[data-preview-toggle]");
const previewViewToggleBtn = document.querySelector("[data-preview-view-toggle]");
const previewFullscreenBtn = document.querySelector("[data-preview-fullscreen]");
const previewBodyEl = document.querySelector("[data-preview-body]");
const previewFrameEl = document.querySelector("[data-preview-frame]");
const previewImgEl = document.querySelector("[data-preview-img]");
const previewOfflineEl = document.querySelector("[data-preview-offline]");
const previewCaptionEl = document.querySelector("[data-preview-caption]");
const previewAutoDetectBtn = document.querySelector("[data-preview-autodetect]");
const logSubtitleEl = document.querySelector("[data-log-subtitle]");

const viewerBadgeEl = document.querySelector("[data-viewer-badge]");
const viewerBadgeTextEl = document.querySelector("[data-viewer-badge-text]");
const viewerCountPillEl = document.querySelector("[data-viewer-count-pill]");
const viewerCountEl = document.querySelector("[data-viewer-count]");
const viewerCountLabelEl = document.querySelector("[data-viewer-count-label]");

const camFullscreenEl = document.querySelector("[data-cam-fullscreen]");
const fsImgEl = document.querySelector("[data-fs-img]");
const fsStatusEl = document.querySelector("[data-fs-status]");
const fsViewToggleBtn = document.querySelector("[data-fs-view-toggle]");
const fsCloseBtn = document.querySelector("[data-fs-close]");
const fsScorebugEl = document.querySelector("[data-fs-scorebug]");

function defaultSnookerState() {
  return {
    expected: "red", // "red" | "color" | "endgame"
    endgameIdx: 0,
    redsRemaining: 15,
    pendingRespots: [],
  };
}

function defaultPool8State(keepTeams = null) {
  return {
    teams: keepTeams
      ? keepTeams.map((t, idx) => ({
          id: idx,
          name: t.name || `Team ${idx + 1}`,
          group: null,
          wins: typeof t.wins === "number" ? t.wins : 0,
        }))
      : [
          { id: 0, name: "Team 1", group: null, wins: 0 },
          { id: 1, name: "Team 2", group: null, wins: 0 },
        ],
    activeTeamIdx: 0,
    pottedBalls: [],
    winnerTeamIdx: null,
    loserTeamIdx: null,
    lossType: "",
    winReason: "",
  };
}

// Event-sourced + Multi-Game State
let gameMode = "snooker"; // "snooker" | "8ball" | "pyramid"
let players = [];
let events = [];
let turnHistory = [];
let displayOrder = [];

let nextPlayerId = 1;
let nextTurnOrder = 1;
let activePlayerId = null;
let foulMode = "easy"; // "easy" (-1) | "hard" (-4)
let snookerState = defaultSnookerState();
let pool8State = defaultPool8State();

let editingEventId = null;
let sidebarCollapsed = false;
let previewOpen = false;
let previewView = "raw";
let userExplicitlyDisconnected = false;

let sortTimer = null;
let sortTargetTime = 0;
let toastTimer = null;

// WebSocket Vision Sync state
let socket = null;
let socketConnected = false;
let shouldAutoReconnect = false;
let reconnectTimer = null;
let pingTimer = null;

let visionBackendLabel = "";
let cameraPaused = false;
let cameraEnabled = true;
let viewerMatchLive = false;
let viewerCount = 0;
let camFullscreenOpen = false;
let resolvedViewerBase = null;
let endpointPollTimer = null;
const clientId = `cli_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

const VIEWER_LIVE_STORAGE_KEY = "snooker_live_viewer_url_v1";

function getUrlParam(name) {
  try {
    return new URLSearchParams(window.location.search).get(name);
  } catch {
    return null;
  }
}

function isLocalEnvironment() {
  const host = window.location.hostname || "";
  if (!host) return false;
  return (
    host === "localhost" ||
    host === "127.0.0.1" ||
    host === "::1" ||
    host.startsWith("192.168.") ||
    host.startsWith("10.") ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(host) ||
    host.endsWith(".local") ||
    !host.includes(".")
  );
}

function detectReadOnlyViewerMode() {
  const viewerFlag = getUrlParam("viewer") || getUrlParam("spectator");
  if (viewerFlag === "1" || viewerFlag === "true") return true;
  if (getUrlParam("live")) return true;
  // Any public internet domain (e.g. https://snooker.maxim.tk) runs strictly as Read-Only Spectator!
  return !isLocalEnvironment();
}

const isViewerMode = detectReadOnlyViewerMode();

function getExplicitViewerHttpBase() {
  const fromQuery = (getUrlParam("live") || "").trim();
  if (fromQuery) {
    const normalized = /^https?:\/\//i.test(fromQuery) ? fromQuery : `https://${fromQuery}`;
    try {
      const u = new URL(normalized);
      sessionStorage.setItem(VIEWER_LIVE_STORAGE_KEY, u.origin);
      return u.origin;
    } catch {
      // Ignore malformed query param
    }
  }
  if (isLocalEnvironment()) {
    const host = window.location.hostname || "localhost";
    return `http://${host}:8766`;
  }
  return null;
}

function getViewerHttpBase() {
  return getExplicitViewerHttpBase() || resolvedViewerBase || "";
}

function getDefaultVisionWsUrl() {
  if (isViewerMode) {
    const base = getViewerHttpBase();
    if (!base) return "";
    const u = new URL(base);
    const wsProto = u.protocol === "https:" ? "wss:" : "ws:";
    return `${wsProto}//${u.host}/ws/viewer`;
  }
  const host = window.location.hostname;
  if (!host || host === "localhost" || host === "127.0.0.1") {
    return "ws://localhost:8765/ws";
  }
  if (isLocalEnvironment()) {
    return `ws://${host}:8765/ws`;
  }
  return "ws://localhost:8765/ws";
}

function getVisionHttpBase() {
  if (isViewerMode) {
    return getViewerHttpBase();
  }
  const raw = (visionUrlInput?.value || getDefaultVisionWsUrl()).trim();
  try {
    const parsed = new URL(raw);
    const proto = parsed.protocol === "wss:" ? "https:" : "http:";
    return `${proto}//${parsed.host}`;
  } catch {
    return "http://localhost:8765";
  }
}

function getStreamUrl(viewName = previewView) {
  const base = getVisionHttpBase();
  if (isViewerMode) {
    const v = viewName === "warped" ? "warped" : "raw";
    return `${base}/stream/viewer?view=${v}&t=${Date.now()}`;
  }
  return `${base}/stream/${viewName}?t=${Date.now()}`;
}

function renderCameraModeSwitch() {
  document.body.classList.toggle("is-manual-mode", !cameraEnabled);
  camModeBtns.forEach((btn) => {
    const wantCam = btn.dataset.camModeBtn === "camera";
    const active = wantCam === cameraEnabled;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

function renderViewerModeState() {
  if (!isViewerMode) return;
  const isLiveNow = Boolean(socketConnected && viewerMatchLive);
  const showCam = isLiveNow && cameraEnabled;
  document.body.classList.toggle("is-viewer-idle", !isLiveNow);
  document.body.classList.toggle("is-viewer-no-cam", isLiveNow && !cameraEnabled);
  if (viewerIdleScreenEl) viewerIdleScreenEl.hidden = isLiveNow;
  if (!showCam && camFullscreenOpen) closeCamFullscreen();
}

function renderViewerBadges() {
  renderCameraModeSwitch();
  renderViewerModeState();
  const isLiveNow = isViewerMode ? Boolean(socketConnected && viewerMatchLive) : socketConnected;
  if (!isLiveNow || !cameraEnabled) clearPlaySignal();
  if (viewerBadgeEl) {
    viewerBadgeEl.hidden = !isViewerMode;
    if (viewerBadgeTextEl) {
      if (!isLiveNow) {
        viewerBadgeTextEl.textContent = "KEIN SPIEL AKTIV";
      } else {
        viewerBadgeTextEl.textContent = cameraEnabled ? "LIVE ZUSCHAUER" : "LIVE · MANUELL";
      }
    }
  }
  if (viewerCountPillEl && viewerCountEl) {
    viewerCountPillEl.hidden = viewerCount <= 0 || (isViewerMode && !isLiveNow);
    viewerCountEl.textContent = String(viewerCount);
    if (viewerCountLabelEl) {
      viewerCountLabelEl.textContent = "Zuschauer";
    }
  }
  if (fsStatusEl) {
    const vTxt = viewerCount > 0 ? ` · 👁️ ${viewerCount} Zuschauer` : "";
    fsStatusEl.textContent = isLiveNow ? `LIVE${vTxt}` : "OFFLINE";
  }
}

function setCameraEnabledMode(enabled) {
  if (isViewerMode) return;
  const next = Boolean(enabled);
  if (next === cameraEnabled && (!socketConnected || !socket)) {
    renderCameraModeSwitch();
    return;
  }
  cameraEnabled = next;
  if (!cameraEnabled) {
    if (camFullscreenOpen) closeCamFullscreen();
    if (previewOpen) {
      previewOpen = false;
      updatePreviewStream();
    }
    setVisionHealth("ok", "Manueller Modus (Online-Sync aktiv)");
    showLiveToast("✍️ Manueller Modus aktiv – Spielmodus frei waehlbar, Punkte weiter online synchron!", "ok");
  } else {
    if (socketConnected) setVisionHealth("ok", "Kamera-Modus aktiviert");
    showLiveToast("📷 Kamera-Modus aktiv – automatische Erkennung laeuft!", "ok");
  }
  saveState();
  renderCameraModeSwitch();
  render();
  if (socket && socketConnected && socket.readyState === WebSocket.OPEN) {
    try {
      socket.send(JSON.stringify({ action: "set_camera_enabled", enabled: cameraEnabled }));
    } catch {
      // Ignore transient send errors
    }
  }
}

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function makeId(prefix) {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

function showLiveToast(message, tone = "ok") {
  if (!liveToastEl) return;
  clearTimeout(toastTimer);
  liveToastEl.hidden = false;
  liveToastEl.dataset.tone = tone;
  liveToastEl.textContent = message;
  toastTimer = setTimeout(() => {
    liveToastEl.hidden = true;
  }, 4500);
}

function getFoulPenalty() {
  return FOUL_VALUES[foulMode] ?? -1;
}

function getEventPoints(ev) {
  if (ev.gameMode && ev.gameMode !== gameMode) return 0;
  if (gameMode === "snooker") {
    if (foulMode === "hard" && typeof ev.pointsHard === "number") return ev.pointsHard;
    if (foulMode !== "hard" && typeof ev.pointsEasy === "number") return ev.pointsEasy;
  }
  if (ev.type === "foul") {
    return gameMode === "snooker" ? getFoulPenalty() : 0;
  }
  if (ev.type === "pot") {
    if (gameMode === "pyramid") return 1;
    return BALL_META[ev.ball]?.points ?? 0;
  }
  return 0;
}

function computeScores() {
  const scores = new Map();
  players.forEach((p) => scores.set(p.id, 0));
  events.forEach((ev) => {
    if (ev.gameMode && ev.gameMode !== gameMode) return;
    if (!scores.has(ev.playerId)) return;
    scores.set(ev.playerId, scores.get(ev.playerId) + getEventPoints(ev));
  });
  return scores;
}

function getOrderedTurnPlayers() {
  return [...players].sort((a, b) => a.turnOrder - b.turnOrder);
}

function getPlayerById(id) {
  return players.find((p) => p.id === id) || null;
}

function getNextTurnPlayerId(currentId) {
  const ordered = getOrderedTurnPlayers();
  if (ordered.length === 0) return null;
  if (ordered.length === 1) return ordered[0].id;
  const idx = ordered.findIndex((p) => p.id === currentId);
  if (idx === -1) return ordered[0].id;
  return ordered[(idx + 1) % ordered.length].id;
}

function getPool8GroupKeys(group) {
  return group === "solid"
    ? SOLID_BALLS.map((b) => b.key)
    : STRIPE_BALLS.map((b) => b.key);
}

function countPool8Remaining(group, pottedList = pool8State.pottedBalls) {
  if (!group) return 7;
  const set = new Set(pottedList);
  return getPool8GroupKeys(group).filter((k) => !set.has(k)).length;
}

// ---------- Persistence & Multi-Device Sync ----------

function getSharedMatchPayload() {
  return {
    gameMode,
    players,
    events,
    turnHistory,
    displayOrder,
    nextPlayerId,
    nextTurnOrder,
    activePlayerId,
    foulMode,
    cameraEnabled,
    snookerState,
    pool8State,
  };
}

let serverRules = false;
let matchVersion = 0;
let lockedRack = null;
let serverReview = "";
let autoModeReport = null;
let soundEnabled = true;
let readySound = true;
let awaitingReady = false;
const readySoundBtn = document.querySelector("[data-ready-sound]");
let audioCtx = null;
let lastCelebratedEventId = null;
let lastCelebratedWinnerKey = null;
let championOverlayOpen = false;

const BALL_PULSE_COLORS = {
  red: "rgba(220, 42, 62, 0.65)",
  yellow: "rgba(238, 198, 44, 0.70)",
  green: "rgba(28, 178, 98, 0.68)",
  brown: "rgba(196, 118, 52, 0.68)",
  blue: "rgba(44, 128, 240, 0.68)",
  pink: "rgba(240, 108, 172, 0.72)",
  black: "rgba(255, 214, 78, 0.80)",
  eight_8: "rgba(255, 214, 78, 0.85)",
  white: "rgba(235, 58, 78, 0.72)",
};

const BALL_DELTA_BG = {
  red: "linear-gradient(135deg, #d82438, #a31424)",
  yellow: "linear-gradient(135deg, #d6a412, #a87b05)",
  green: "linear-gradient(135deg, #169b54, #0c6e38)",
  brown: "linear-gradient(135deg, #a6572a, #743919)",
  blue: "linear-gradient(135deg, #2170e0, #134a9e)",
  pink: "linear-gradient(135deg, #e05a9f, #b03273)",
  black: "linear-gradient(135deg, #1a1f24, #3d4650)",
};

function ensureAudioContext() {
  if (!soundEnabled) return null;
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  if (!audioCtx) audioCtx = new Ctx();
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function playTone(ctx, freq, startOffset, duration, { type = "sine", gain = 0.14, endFreq = null } = {}) {
  const now = ctx.currentTime + startOffset;
  const osc = ctx.createOscillator();
  const amp = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, now);
  if (endFreq) {
    osc.frequency.exponentialRampToValueAtTime(endFreq, now + duration);
  }
  amp.gain.setValueAtTime(0.0001, now);
  amp.gain.linearRampToValueAtTime(gain, now + 0.014);
  amp.gain.exponentialRampToValueAtTime(0.0001, now + duration);
  osc.connect(amp);
  amp.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + duration + 0.02);
}

function playPotChime(points = 1, streakCount = 1) {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  const scale = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5, 1174.66, 1318.51];
  const idx = Math.min(scale.length - 1, Math.max(0, (streakCount - 1) + (points >= 5 ? 2 : 0)));
  const base = scale[idx];
  playTone(ctx, base, 0, 0.24, { type: "sine", gain: 0.20 });
  playTone(ctx, base * 2, 0.015, 0.16, { type: "triangle", gain: 0.07 });
  if (points >= 5) {
    playTone(ctx, base * 1.25, 0.07, 0.26, { type: "sine", gain: 0.14 });
  }
}

function playFoulBuzz() {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  playTone(ctx, 215, 0, 0.16, { type: "triangle", gain: 0.20, endFreq: 185 });
  playTone(ctx, 165, 0.15, 0.28, { type: "triangle", gain: 0.22, endFreq: 120 });
}

function playVictoryChord() {
  // Clean warm celebratory chime chord for Black (+7) or 8-Ball rack win
  const ctx = ensureAudioContext();
  if (!ctx) return;
  [
    [523.25, 0.0, 0.22],
    [659.25, 0.07, 0.25],
    [783.99, 0.14, 0.30],
    [1046.5, 0.21, 0.52],
  ].forEach(([f, t, d]) => {
    playTone(ctx, f, t, d, { type: "sine", gain: 0.16 });
    playTone(ctx, f * 2, t + 0.01, d * 0.6, { type: "triangle", gain: 0.04 });
  });
}

function playMissTap() {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  playTone(ctx, 180, 0, 0.08, { type: "sine", gain: 0.08, endFreq: 110 });
}

function playChampionFanfare() {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  [
    [523.25, 0.0, 0.22, 0.16],
    [659.25, 0.09, 0.24, 0.16],
    [783.99, 0.18, 0.28, 0.18],
    [1046.5, 0.28, 0.56, 0.20],
    [1318.51, 0.36, 0.62, 0.14],
  ].forEach(([f, t, d, g]) => {
    playTone(ctx, f, t, d, { type: "sine", gain: g });
    playTone(ctx, f * 2, t + 0.015, d * 0.55, { type: "triangle", gain: g * 0.24 });
  });
}

function playEarlyEightFailSound() {
  // Playful comedic descending "womp-womp-wooomp" brass/triangle sting for losing on the 8-ball
  const ctx = ensureAudioContext();
  if (!ctx) return;
  playTone(ctx, 392.0, 0.0, 0.24, { type: "triangle", gain: 0.22, endFreq: 378.0 });
  playTone(ctx, 369.99, 0.24, 0.24, { type: "triangle", gain: 0.22, endFreq: 356.0 });
  playTone(ctx, 349.23, 0.48, 0.24, { type: "triangle", gain: 0.22, endFreq: 336.0 });
  playTone(ctx, 311.13, 0.72, 0.72, { type: "sawtooth", gain: 0.11, endFreq: 261.63 });
  playTone(ctx, 155.56, 0.72, 0.72, { type: "triangle", gain: 0.18, endFreq: 130.81 });
}

function triggerChampionConfetti() {
  triggerConfettiBurst(34);
  setTimeout(() => triggerConfettiBurst(26), 280);
  setTimeout(() => triggerConfettiBurst(20), 620);
}

function computeHighestBreak() {
  const chrono = [...events].reverse();
  let curPid = null;
  let curPts = 0;
  let best = { pts: 0, playerId: null };
  for (const ev of chrono) {
    if (ev.gameMode && ev.gameMode !== gameMode) continue;
    if (ev.type === "pot") {
      const add = gameMode === "pyramid" ? 1 : (BALL_META[ev.ball]?.points ?? 0);
      if (ev.playerId === curPid) {
        curPts += add;
      } else {
        curPid = ev.playerId;
        curPts = add;
      }
      if (curPts > best.pts) {
        best = { pts: curPts, playerId: ev.playerId };
      }
    } else {
      curPid = null;
      curPts = 0;
    }
  }
  return best;
}

function getCurrentFrameWinnerInfo() {
  if (gameMode === "snooker" && snookerState.endgameIdx >= ENDGAME_ORDER.length && players.length > 0) {
    const scores = computeScores();
    const ranked = [...players]
      .map((p) => ({ id: p.id, name: p.name, score: scores.get(p.id) ?? 0 }))
      .sort((a, b) => (b.score !== a.score ? b.score - a.score : a.name.localeCompare(b.name, "de")));
    const top = ranked[0];
    const tiedTop = ranked.filter((r) => r.score === top.score);
    const hb = computeHighestBreak();
    const hbName = hb.playerId != null ? getPlayerById(hb.playerId)?.name : null;
    const scoreLine = ranked.map((r) => `${r.name} ${r.score}`).join(" : ");
    const isTie = tiedTop.length > 1;
    return {
      key: `snooker:${lockedRack?.id || "local"}:${events[0]?.id || "end"}:${top.id}:${top.score}`,
      eyebrow: "FRAME BEENDET · SNOOKER",
      championName: isTie ? tiedTop.map((r) => r.name).join(" & ") : top.name,
      bannerTitle: isTie
        ? `🏆 Unentschieden: ${tiedTop.map((r) => r.name).join(" & ")}!`
        : `🏆 ${top.name} gewinnt den Snooker-Frame!`,
      subtitle: isTie
        ? `Alle Kugeln abgeraeumt · Gleichstand (${top.score} Punkte)`
        : players.length > 1
          ? `Endstand: ${scoreLine}`
          : `Frame abgeraeumt mit ${top.score} Punkten!`,
      podium: ranked.slice(0, 4).map((r, i) => ({
        rank: `${i + 1}.`,
        name: r.name,
        scoreText: `${r.score} Pkt`,
        isFirst: r.score === top.score,
      })),
      statsText: hb.pts > 0 && hbName ? `🔥 Hoechstes Break: ${hb.pts} (${hbName})` : "",
    };
  }

  if (gameMode === "8ball" && pool8State.winnerTeamIdx !== null) {
    const wTeam = pool8State.teams[pool8State.winnerTeamIdx];
    const [t1, t2] = pool8State.teams;
    const reasonText = String(pool8State.winReason || "");
    const lowerReason = reasonText.toLowerCase();
    const inferredLoss =
      pool8State.lossType === "early_eight" ||
      pool8State.lossType === "eight_with_white" ||
      typeof pool8State.loserTeamIdx === "number" ||
      lowerReason.includes("zu frueh") ||
      lowerReason.includes("zu früh") ||
      lowerReason.includes("mit weiss") ||
      lowerReason.includes("mit weiß") ||
      lowerReason.includes("verloren");
    const isWhiteWithEight =
      pool8State.lossType === "eight_with_white" ||
      lowerReason.includes("mit weiss") ||
      lowerReason.includes("mit weiß");
    const loserIdx =
      typeof pool8State.loserTeamIdx === "number"
        ? pool8State.loserTeamIdx
        : 1 - pool8State.winnerTeamIdx;
    const lTeam = pool8State.teams[loserIdx];

    if (inferredLoss) {
      return {
        key: `8ball:${lockedRack?.id || "local"}:${events[0]?.id || "end"}:${pool8State.winnerTeamIdx}:loss`,
        variant: "loss",
        trophy: "💀",
        eyebrow: isWhiteWithEight
          ? "8 MIT WEISS · DIREKT VERLOREN"
          : "8 ZU FRÜH · DIREKT VERLOREN",
        championName: `${lTeam?.name || "Team"} verliert!`,
        bannerTitle: isWhiteWithEight
          ? `💀 ${lTeam?.name || "Team"} locht 8 + Weiß – Direkt verloren! (🏆 ${wTeam?.name || "Gegner"} gewinnt)`
          : `💀 ${lTeam?.name || "Team"} locht die 8 zu früh – Direkt verloren! (🏆 ${wTeam?.name || "Gegner"} gewinnt)`,
        subtitle:
          reasonText ||
          (isWhiteWithEight
            ? `${lTeam?.name || "Team"} hat die 8 zusammen mit Weiß gelocht – direkt verloren!`
            : `${lTeam?.name || "Team"} hat die 8 Schwarz zu früh gelocht – direkt verloren!`),
        podium: [t1, t2].map((t, i) => ({
          rank: i === pool8State.winnerTeamIdx ? "🏆" : "💀",
          name: t.name,
          scoreText: `${t.wins} ${t.wins === 1 ? "Sieg" : "Siege"}`,
          isFirst: i === pool8State.winnerTeamIdx,
          isLoser: i === loserIdx,
        })),
        statsText: `🏆 Rack-Sieg geht an ${wTeam?.name || "Team"} · Satzstand ${t1.name} ${t1.wins} : ${t2.wins} ${t2.name}`,
        replayBtnLabel: "💀 Meldung",
      };
    }

    return {
      key: `8ball:${lockedRack?.id || "local"}:${events[0]?.id || "end"}:${pool8State.winnerTeamIdx}`,
      variant: "win",
      trophy: "🏆",
      eyebrow: "RACK BEENDET · 8-BALL POOL",
      championName: wTeam?.name || "Team",
      bannerTitle: `🏆 ${wTeam?.name || "Team"} gewinnt das Rack!`,
      subtitle: reasonText || "8 Schwarz sauber versenkt!",
      podium: [t1, t2].map((t, i) => ({
        rank: i === pool8State.winnerTeamIdx ? "🏆" : "2.",
        name: t.name,
        scoreText: `${t.wins} ${t.wins === 1 ? "Sieg" : "Siege"}`,
        isFirst: i === pool8State.winnerTeamIdx,
      })),
      statsText: `Satzstand: ${t1.name} ${t1.wins} : ${t2.wins} ${t2.name}`,
      replayBtnLabel: "🎉 Pokal",
    };
  }

  if (gameMode === "pyramid" && players.length === 2) {
    const scores = computeScores();
    const ranked = [...players]
      .map((p) => ({ id: p.id, name: p.name, score: scores.get(p.id) ?? 0 }))
      .sort((a, b) => b.score - a.score);
    if (ranked[0].score >= 8) {
      const scoreLine = ranked.map((r) => `${r.name} ${r.score}`).join(" : ");
      return {
        key: `pyramid:${lockedRack?.id || "local"}:${events[0]?.id || "end"}:${ranked[0].id}`,
        eyebrow: "RACK BEENDET · PYRAMIDE",
        championName: ranked[0].name,
        bannerTitle: `🏆 ${ranked[0].name} gewinnt (8 Kugeln)!`,
        subtitle: `Endstand: ${scoreLine}`,
        podium: ranked.map((r, i) => ({
          rank: `${i + 1}.`,
          name: r.name,
          scoreText: `${r.score} Kugeln`,
          isFirst: i === 0,
        })),
        statsText: "",
      };
    }
  }

  return null;
}

function openChampionOverlay(info, { celebrate = true } = {}) {
  if (!championOverlayEl || !info) return;
  const isLoss = info.variant === "loss";
  championOverlayEl.classList.toggle("is-loss", isLoss);
  if (championTrophyEl) championTrophyEl.textContent = info.trophy || (isLoss ? "💀" : "🏆");
  if (championEyebrowEl) championEyebrowEl.textContent = info.eyebrow;
  if (championNameEl) championNameEl.textContent = info.championName;
  if (championSubtitleEl) championSubtitleEl.textContent = info.subtitle;
  if (championPodiumEl) {
    championPodiumEl.replaceChildren();
    info.podium.forEach((row) => {
      const div = document.createElement("div");
      div.className = `champion-podium-row${row.isFirst ? " is-first" : ""}${row.isLoser ? " is-loser" : ""}`;
      div.innerHTML = `<span>${escapeHtml(row.rank)} ${escapeHtml(row.name)}</span><span class="champion-podium-score">${escapeHtml(row.scoreText)}</span>`;
      championPodiumEl.append(div);
    });
  }
  if (championStatsEl) {
    championStatsEl.hidden = !info.statsText;
    championStatsEl.textContent = info.statsText;
  }
  championOverlayOpen = true;
  championOverlayEl.hidden = false;
  if (celebrate) {
    if (isLoss) {
      playEarlyEightFailSound();
    } else {
      playChampionFanfare();
      triggerChampionConfetti();
    }
  }
}

function closeChampionOverlay() {
  if (!championOverlayEl) return;
  championOverlayOpen = false;
  championOverlayEl.hidden = true;
}

function renderSoundButton() {
  if (!soundToggleBtn) return;
  readySoundBtn.classList.toggle("is-muted", !readySound || !soundEnabled);
  readySoundBtn.setAttribute("aria-pressed", String(readySound));
  readySoundBtn.textContent = readySound ? "Frei-Ton an" : "Frei-Ton aus";
  soundToggleBtn.classList.toggle("is-muted", !soundEnabled);
  soundToggleBtn.setAttribute("aria-pressed", String(soundEnabled));
  soundToggleBtn.textContent = soundEnabled ? "🔊 Ton" : "🔇 Stumm";
}

function triggerConfettiBurst(count = 22) {
  if (!confettiLayerEl) return;
  const palette = ["#ffd452", "#31d27c", "#ff5c7a", "#4ca3ff", "#ff9d42", "#ffffff"];
  for (let i = 0; i < count; i += 1) {
    const piece = document.createElement("span");
    piece.className = "confetti-piece";
    const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
    const dist = 90 + Math.random() * 210;
    const cx = Math.cos(angle) * dist;
    const cy = 110 + Math.random() * 210;
    const cr = (Math.random() > 0.5 ? 1 : -1) * (280 + Math.random() * 440);
    piece.style.background = palette[i % palette.length];
    piece.style.setProperty("--cx", `${Math.round(cx)}px`);
    piece.style.setProperty("--cy", `${Math.round(cy)}px`);
    piece.style.setProperty("--cr", `${Math.round(cr)}deg`);
    piece.style.animationDelay = `${Math.round(Math.random() * 140)}ms`;
    confettiLayerEl.append(piece);
    setTimeout(() => piece.remove(), 1800);
  }
}

function computeActiveBreak(playerId) {
  let pts = 0;
  let count = 0;
  for (const ev of events) {
    if (ev.gameMode && ev.gameMode !== gameMode) continue;
    if (ev.playerId !== playerId || ev.type !== "pot") break;
    count += 1;
    pts += gameMode === "pyramid" ? 1 : (BALL_META[ev.ball]?.points ?? 1);
  }
  return { pts, count };
}

function createMiniBallEl(ballKey, { large = false, potted = false, offTable = false, label = "" } = {}) {
  const el = document.createElement("span");
  const isStripe = ballKey.startsWith("stripe_");
  const isSolid = ballKey.startsWith("solid_");
  el.className = `mini-ball${large ? " is-lg" : ""}${potted ? " is-potted" : ""}${offTable ? " is-off-table" : ""}`;
  if (ballKey === "white" || ballKey === "pyramid_white") {
    el.classList.add("is-white-cue");
  } else if (isStripe) {
    const info = STRIPE_BALLS.find((b) => b.key === ballKey);
    el.classList.add("is-stripe");
    if (info) {
      el.style.borderColor = info.color;
      el.textContent = info.num;
    }
  } else if (isSolid) {
    const info = SOLID_BALLS.find((b) => b.key === ballKey);
    if (info) {
      el.style.background = info.color;
      el.style.color = info.text;
      el.textContent = info.num;
    }
  } else if (ballKey === "eight_8") {
    el.classList.add("ball-black");
    el.textContent = "8";
  } else {
    const meta = BALL_META[ballKey];
    if (meta?.className) el.classList.add(meta.className);
    if (label) el.textContent = label;
  }
  el.title = BALL_META[ballKey]?.label || ballKey;
  return el;
}

const rackPanel = document.querySelector("[data-rack-panel]");
function renderRack() {
  if (!rackPanel) return;
  rackPanel.hidden = !serverRules || !socketConnected || (!cameraEnabled && !lockedRack && !serverReview);
  if (rackPanel.hidden) return;
  const infoEl = rackPanel.querySelector("[data-rack-info]");
  const isReview = Boolean(serverReview);
  rackPanel.classList.toggle("is-review-alert", isReview);

  if (rackVisualEl) rackVisualEl.replaceChildren();

  if (isReview) {
    infoEl.textContent = `⚠️ ${serverReview}`;
    return;
  }
  if (lockedRack) {
    const rem = lockedRack.remaining || {};
    const total = Object.values(rem).reduce((a, b) => a + b, 0);
    const offSet = new Set(lockedRack.offTable || []);
    const offNames = [...offSet].map((b) => BALL_META[b]?.label || b);
    const offNote = offNames.length ? ` · noch nicht aufgesetzt: ${offNames.join(", ")}` : "";
    infoEl.textContent = `Aktiv · ${total} ${total === 1 ? "Kugel" : "Kugeln"} im Spiel${offNote}`;

    if (rackVisualEl) {
      if (gameMode === "snooker") {
        const redCount = rem.red ?? 0;
        const redPill = document.createElement("span");
        redPill.className = "mini-ball-group";
        redPill.append(createMiniBallEl("red", { potted: redCount === 0 }), `×${redCount}`);
        rackVisualEl.append(redPill);
        SNOOKER_COLORS.forEach((c) => {
          const left = rem[c] ?? 0;
          rackVisualEl.append(
            createMiniBallEl(c, {
              potted: left <= 0,
              offTable: left > 0 && offSet.has(c),
            })
          );
        });
      } else if (gameMode === "8ball") {
        [...SOLID_BALLS.map((b) => b.key), "eight_8", ...STRIPE_BALLS.map((b) => b.key)].forEach((k) => {
          rackVisualEl.append(createMiniBallEl(k, { potted: (rem[k] ?? 0) <= 0 }));
        });
      } else {
        const wCount = rem.pyramid_white ?? 0;
        const wPill = document.createElement("span");
        wPill.className = "mini-ball-group";
        wPill.append(createMiniBallEl("pyramid_white", { potted: wCount === 0 }), `×${wCount}`);
        rackVisualEl.append(wPill, createMiniBallEl("pyramid_cue", { potted: (rem.pyramid_cue ?? 0) <= 0 }));
      }
    }
    return;
  }
  if (autoModeReport?.auto_detected) {
    infoEl.textContent = "Auto-Erkennung · " + (autoModeReport.reason || "Spiel bereit");
  } else {
    infoEl.textContent =
      autoModeReport?.reason || "Kein Spiel erkannt – Kugeln aufbauen oder Modus oben wählen";
  }
}

function sendCommand(action, fields = {}) {
  if (isViewerMode) return true;
  if (!serverRules || !socketConnected || socket?.readyState !== WebSocket.OPEN) return false;
  socket.send(JSON.stringify({ action, version: matchVersion, ...fields }));
  return true;
}

function pushMatchState({ resetRack = false } = {}) {
  if (isViewerMode) return;
  if (!socket || !socketConnected || socket.readyState !== WebSocket.OPEN) return;
  const payload = getSharedMatchPayload();
  if (lockedRack && !resetRack && cameraEnabled && !lockedRack.manual) {
    delete payload.events;
    delete payload.turnHistory;
    delete payload.snookerState;
  }
  try {
    socket.send(
      JSON.stringify({
        action: "sync_match",
        version: matchVersion,
        sender_id: clientId,
        reset_rack: resetRack,
        state: payload,
      })
    );
  } catch {
    // Ignore transient send errors
  }
}

function applyRemoteMatchState(msg) {
  if (!msg?.state || (!msg.initial && msg.version < matchVersion)) return;
  if (msg.initial) serverRules = Boolean(msg.server_rules);
  matchVersion = msg.version;
  if (lockedRack?.id !== msg.state.rack?.id) cameraNotes = [];
  lockedRack = msg.state.rack || null;
  if (typeof msg.review === "string") serverReview = msg.review;
  if (msg.game_mode_report) autoModeReport = msg.game_mode_report;
  if (typeof msg.camera_enabled === "boolean") {
    cameraEnabled = msg.camera_enabled;
  } else if (typeof msg.state?.cameraEnabled === "boolean") {
    cameraEnabled = msg.state.cameraEnabled;
  }
  if (isViewerMode && typeof msg.match_live === "boolean") {
    viewerMatchLive = msg.match_live;
  }
  if (typeof msg.viewer_count === "number") viewerCount = msg.viewer_count;
  renderViewerBadges();
  updatePreviewStream();
  if (msg.error) showLiveToast(msg.error, "warning");
  const st = msg.state;
  const serverHasData =
    (Array.isArray(st.players) && st.players.length > 0) ||
    (Array.isArray(st.events) && st.events.length > 0) ||
    Boolean(st.pool8State && (st.pool8State.pottedBalls?.length > 0 || st.pool8State.teams?.some((t) => t.wins > 0)));

  if (msg.initial && !serverHasData && !lockedRack) {
    renderRack();
    if (!isViewerMode && (players.length > 0 || events.length > 0)) {
      pushMatchState();
    }
    if (isViewerMode) render();
    return;
  }

  const prevTopEventId = events[0]?.id ?? null;
  const prevEventCount = events.length;
  const mode = lockedRack?.mode ?? st.gameMode;
  if (mode === "snooker" || mode === "8ball" || mode === "pyramid") {
    gameMode = mode;
  }
  if (Array.isArray(st.players)) players = st.players;
  if (Array.isArray(st.events)) {
    events = st.events;
    if (msg.initial) lastCelebratedEventId = events[0]?.id ?? null;
  }
  const eventsChanged = !msg.initial && (events[0]?.id !== prevTopEventId || events.length !== prevEventCount);
  if (Array.isArray(st.turnHistory)) turnHistory = st.turnHistory;
  if (Array.isArray(st.displayOrder) && !eventsChanged && !sortTimer) {
    displayOrder = st.displayOrder;
  }
  if (typeof st.nextPlayerId === "number") nextPlayerId = st.nextPlayerId;
  if (typeof st.nextTurnOrder === "number") nextTurnOrder = st.nextTurnOrder;
  if (st.foulMode === "easy" || st.foulMode === "hard") foulMode = st.foulMode;
  if (st.snookerState && typeof st.snookerState === "object") {
    snookerState = { ...defaultSnookerState(), ...st.snookerState };
  }
  if (st.pool8State && typeof st.pool8State === "object") {
    pool8State = { ...defaultPool8State(), ...st.pool8State };
  }
  activePlayerId =
    st.activePlayerId && getPlayerById(st.activePlayerId)
      ? st.activePlayerId
      : players.length > 0
        ? getOrderedTurnPlayers()[0].id
        : null;

  editingEventId = null;
  if (msg.initial) {
    const initialWinner = getCurrentFrameWinnerInfo();
    lastCelebratedWinnerKey = initialWinner ? initialWinner.key : null;
  }
  if (msg.initial && gameMode !== "8ball" && players.length > 1) {
    sortDisplayByScore();
  }
  saveState();
  render();
  if (eventsChanged && !msg.reset_rack && gameMode !== "8ball" && players.length > 1) {
    scheduleSort();
  }
  if (msg.reset_rack) {
    lastCelebratedWinnerKey = null;
    closeChampionOverlay();
    clearSortTimer();
    sortStatusEl.hidden = true;
    showLiveToast(
      cameraEnabled
        ? "Neues Spiel gestartet – Kamera erkennt Spielmodus automatisch …"
        : "Neues Spiel gestartet (Manueller Modus)",
      "ok"
    );
  }
}

function saveState() {
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        gameMode,
        players,
        events,
        turnHistory,
        displayOrder,
        nextPlayerId,
        nextTurnOrder,
        activePlayerId,
        foulMode,
        cameraEnabled,
        snookerState,
        pool8State,
        sidebarCollapsed,
        previewOpen,
        previewView,
        soundEnabled, readySound,
        userExplicitlyDisconnected,
        visionUrl: visionUrlInput ? visionUrlInput.value : getDefaultVisionWsUrl(),
      })
    );
  } catch {
    // Ignore storage quota errors
  }
}

function loadState() {
  if (visionUrlInput) {
    visionUrlInput.value = getDefaultVisionWsUrl();
  }
  try {
    const raw =
      localStorage.getItem(STORAGE_KEY) ||
      localStorage.getItem("snooker_scoreboard_state_v2");
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (saved.gameMode === "snooker" || saved.gameMode === "8ball" || saved.gameMode === "pyramid") {
      gameMode = saved.gameMode;
    }
    if (Array.isArray(saved.players)) players = saved.players;
    if (Array.isArray(saved.events)) events = saved.events;
    if (Array.isArray(saved.turnHistory)) turnHistory = saved.turnHistory;
    if (Array.isArray(saved.displayOrder)) displayOrder = saved.displayOrder;
    if (typeof saved.nextPlayerId === "number") nextPlayerId = saved.nextPlayerId;
    if (typeof saved.nextTurnOrder === "number") nextTurnOrder = saved.nextTurnOrder;
    if (saved.foulMode === "easy" || saved.foulMode === "hard") foulMode = saved.foulMode;
    if (typeof saved.cameraEnabled === "boolean") cameraEnabled = saved.cameraEnabled;
    if (saved.snookerState && typeof saved.snookerState === "object") {
      snookerState = { ...defaultSnookerState(), ...saved.snookerState };
    }
    if (saved.pool8State && typeof saved.pool8State === "object") {
      pool8State = { ...defaultPool8State(), ...saved.pool8State };
    }
    if (typeof saved.sidebarCollapsed === "boolean") sidebarCollapsed = saved.sidebarCollapsed;
    if (typeof saved.previewOpen === "boolean") previewOpen = saved.previewOpen;
    if (saved.previewView === "warped" || saved.previewView === "raw") previewView = saved.previewView;
    if (typeof saved.readySound === "boolean") readySound = saved.readySound;
    if (typeof saved.soundEnabled === "boolean") soundEnabled = saved.soundEnabled;
    lastCelebratedEventId = events[0]?.id ?? null;
    const savedWinner = getCurrentFrameWinnerInfo();
    lastCelebratedWinnerKey = savedWinner ? savedWinner.key : null;
    if (typeof saved.userExplicitlyDisconnected === "boolean") {
      userExplicitlyDisconnected = saved.userExplicitlyDisconnected;
    }
    if (saved.activePlayerId && getPlayerById(saved.activePlayerId)) {
      activePlayerId = saved.activePlayerId;
    } else if (players.length > 0) {
      activePlayerId = getOrderedTurnPlayers()[0].id;
    }
    if (saved.visionUrl && visionUrlInput) {
      const isRemoteLanHost =
        window.location.hostname &&
        window.location.hostname !== "localhost" &&
        window.location.hostname !== "127.0.0.1";
      const isLoopbackSaved =
        saved.visionUrl.includes("localhost:") || saved.visionUrl.includes("127.0.0.1:");
      const cleaned =
        saved.visionUrl === "ws://localhost:8765/ws" || (isRemoteLanHost && isLoopbackSaved)
          ? getDefaultVisionWsUrl()
          : saved.visionUrl;
      visionUrlInput.value = cleaned;
    }
  } catch {
    // Fallback to clean state
  }
}

// ---------- Game Mode Switching ----------

function setGameMode(mode, { fromCamera = false, reason = "" } = {}) {
  if (isViewerMode && !fromCamera) return;
  if (mode !== "snooker" && mode !== "8ball" && mode !== "pyramid") return;
  const rackBlocksModeSwitch = Boolean(
    lockedRack && socketConnected && mode !== lockedRack.mode && (cameraEnabled || events.length > 0)
  );
  if (rackBlocksModeSwitch) {
    if (!fromCamera) showLiveToast("Vor dem Moduswechsel bitte ein neues Spiel starten", "warning");
    return;
  }
  const changed = gameMode !== mode;
  gameMode = mode;
  saveState();
  render();

  if (!fromCamera) {
    if (socket && socketConnected && socket.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify({ action: "set_game_mode", mode }));
      } catch {
        // Ignore
      }
    } else {
      pushMatchState();
    }
  }

  if (changed) {
    const names = {
      snooker: "Snooker (Einzelspieler · Rot → Farbe)",
      "8ball": "8-Ball Pool (Team 1 vs. Team 2)",
      pyramid: "Russische Pyramide (Einzelspieler)",
    };
    showLiveToast(
      fromCamera
        ? `Auto-Modus: ${names[mode]}${reason ? " · " + reason : ""}`
        : `Modus gewechselt: ${names[mode]}`,
      "ok"
    );
  }
}

// ---------- Layout & Sort Helpers ----------

function setError(message = "") {
  if (errorEl) errorEl.textContent = message;
}

function setSidebarCollapsed(collapsed) {
  sidebarCollapsed = Boolean(collapsed);
  if (layoutEl) layoutEl.dataset.sidebarCollapsed = String(sidebarCollapsed);
  if (sidebarToggleBtn) sidebarToggleBtn.setAttribute("aria-expanded", String(!sidebarCollapsed));
  if (sidebarToggleIcon) sidebarToggleIcon.textContent = sidebarCollapsed ? "»" : "«";
  if (sidebarToggleLabel) {
    sidebarToggleLabel.textContent = sidebarCollapsed ? "Spieler & Setup" : "Panel ausblenden";
  }
  saveState();
}

function syncDisplayOrderIds() {
  const existing = new Set(players.map((p) => p.id));
  displayOrder = displayOrder.filter((id) => existing.has(id));
  players.forEach((p) => {
    if (!displayOrder.includes(p.id)) displayOrder.push(p.id);
  });
}

function sortDisplayByName() {
  displayOrder = [...players]
    .sort((a, b) => a.name.localeCompare(b.name, "de"))
    .map((p) => p.id);
}

function getScoreSortedDisplayOrder() {
  const scores = computeScores();
  return [...players]
    .sort((a, b) => {
      const sa = scores.get(a.id) ?? 0;
      const sb = scores.get(b.id) ?? 0;
      if (sa !== sb) return sb - sa;
      return a.name.localeCompare(b.name, "de");
    })
    .map((p) => p.id);
}

function sortDisplayByScore() {
  displayOrder = getScoreSortedDisplayOrder();
}

function clearSortTimer() {
  if (sortTimer) {
    clearInterval(sortTimer);
    sortTimer = null;
  }
}

function updateSortStatus() {
  const remainingMs = Math.max(0, sortTargetTime - Date.now());
  sortStatusEl.hidden = false;
  sortStatusEl.textContent = `Sortierung in ${(remainingMs / 1000).toFixed(1)} s`;
}

function scheduleSort() {
  if (gameMode === "8ball" || players.length <= 1) return;
  syncDisplayOrderIds();
  const nextOrder = getScoreSortedDisplayOrder();
  const orderChanged =
    nextOrder.length !== displayOrder.length ||
    nextOrder.some((pid, idx) => pid !== displayOrder[idx]);
  if (!orderChanged) {
    clearSortTimer();
    sortStatusEl.hidden = true;
    sortStatusEl.textContent = "";
    return;
  }
  clearSortTimer();
  sortTargetTime = Date.now() + SORT_DELAY_MS;
  updateSortStatus();

  sortTimer = setInterval(() => {
    if (Date.now() >= sortTargetTime) {
      clearSortTimer();
      sortDisplayByScore();
      saveState();
      pushMatchState();
      render();
      sortStatusEl.hidden = true;
      sortStatusEl.textContent = "";
      return;
    }
    updateSortStatus();
  }, SORT_TICK_MS);
}

// ---------- Rule Engines: Snooker, 8-Ball Pool & Russische Pyramide ----------

function getSnookerTargetInfo() {
  if (snookerState.expected === "red") {
    return { label: `Ziel: Rot (${snookerState.redsRemaining} uebrig)`, dotClass: "ball-red" };
  }
  if (snookerState.expected === "color") {
    return { label: "Ziel: Farbe (Gelb–Schwarz)", dotClass: "ball-blue" };
  }
  const idx = Math.min(snookerState.endgameIdx, ENDGAME_ORDER.length - 1);
  const ballKey = ENDGAME_ORDER[idx];
  const meta = BALL_META[ballKey] || BALL_META.yellow;
  if (snookerState.endgameIdx >= ENDGAME_ORDER.length) {
    return { label: "Frame beendet (Alle abgeraeumt)", dotClass: "ball-black" };
  }
  return { label: `Endspiel: ${meta.label} (+${meta.points})`, dotClass: meta.className };
}

function evaluateSnookerShot({ shooterId, turnId, pottedItems, source, redsRemainingFromCam }) {
  const shooter = getPlayerById(shooterId);
  const shooterName = shooter?.name || "Spieler";
  const prevSnooker = deepClone(snookerState);
  const prevActive = shooterId;

  // Non-blocking: starting/finishing a new shot quietly clears forgotten old respot banners
  snookerState.pendingRespots = [];

  if (typeof redsRemainingFromCam === "number") {
    snookerState.redsRemaining = Math.max(0, redsRemainingFromCam);
  }

  const balls = pottedItems.map((it) => it.ball);
  const hasWhite = balls.includes("white");
  const redsPotted = pottedItems.filter((it) => it.ball === "red");
  const colorsPotted = pottedItems.filter((it) => SNOOKER_COLORS.includes(it.ball));

  if (typeof redsRemainingFromCam !== "number" && redsPotted.length > 0) {
    snookerState.redsRemaining = Math.max(0, snookerState.redsRemaining - redsPotted.length);
  }

  // Miss (no balls potted)
  if (pottedItems.length === 0) {
    events.unshift({
      id: makeId("ev"),
      turnId,
      gameMode: "snooker",
      playerId: shooterId,
      type: "miss",
      ball: null,
      pocket: null,
      pocketLabel: null,
      source,
      timestamp: new Date().toISOString(),
    });
    snookerState.expected = snookerState.redsRemaining > 0 ? "red" : "endgame";
    const switchTurn = players.length > 1;
    if (switchTurn) activePlayerId = getNextTurnPlayerId(shooterId);
    turnHistory.push({
      turnId,
      gameMode: "snooker",
      shooterId,
      previousActivePlayerId: prevActive,
      switchedTurn: switchTurn,
      snookerSnapshot: prevSnooker,
    });
    const nextP = getPlayerById(activePlayerId);
    showLiveToast(
      switchTurn && nextP ? `Kein Treffer – ${nextP.name} ist dran` : "Kein Treffer",
      "warning"
    );
    return;
  }

  // Validate Snooker rules (Easy Mode: valid balls count & -1 per wrong ball; Hard Mode: official 0 + -4..-7)
  const phase = snookerState.expected;
  const egIdx = Math.min(snookerState.endgameIdx, ENDGAME_ORDER.length - 1);
  const targetBall = ENDGAME_ORDER[egIdx];
  let foulReason = "";
  if (phase === "red") {
    if (hasWhite && colorsPotted.length > 0) foulReason = "Weisse & Farbe statt Rot";
    else if (hasWhite) foulReason = "Weisse gelocht";
    else if (colorsPotted.length > 0) foulReason = "Farbe statt Rot";
  } else if (phase === "color") {
    if (hasWhite && colorsPotted.length === 1 && redsPotted.length === 0) foulReason = "Weisse gelocht";
    else if (redsPotted.length > 0 && colorsPotted.length > 0) foulReason = "Ungueltig auf Farbe (nur 1 Farbe erlaubt)";
    else if (colorsPotted.length > 1) foulReason = "Mehrere Farben gleichzeitig";
    else if (redsPotted.length > 0) foulReason = "Rot statt Farbe";
    else if (hasWhite) foulReason = "Weisse gelocht";
  } else if (phase === "endgame") {
    if (balls.length > 0 && (balls.length !== 1 || balls[0] !== targetBall)) {
      if (hasWhite && (colorsPotted.length === 0 || (colorsPotted.length === 1 && colorsPotted[0].ball === targetBall)) && redsPotted.length === 0) {
        foulReason = "Weisse gelocht";
      } else {
        foulReason = `Falsche Reihenfolge (${BALL_META[targetBall]?.label || targetBall} war dran)`;
      }
    }
  }

  if (foulReason) {
    const fmtSigned = (v) => (v > 0 ? `+${v}` : String(v));
    const breakdown = (ptsFn) => {
      const order = [];
      const cnt = new Map();
      balls.forEach((b) => {
        if (!cnt.has(b)) order.push(b);
        cnt.set(b, (cnt.get(b) || 0) + 1);
      });
      return order.map((b) => `${cnt.get(b)}× ${formatBallLabelClean(b)} (${fmtSigned(ptsFn(b) * cnt.get(b))})`).join(", ");
    };

    let pointsEasy = -balls.length;
    let easyBreakdown = breakdown(() => -1);
    if (phase === "red") {
      pointsEasy = redsPotted.length - (balls.length - redsPotted.length);
      easyBreakdown = breakdown((b) => (b === "red" ? 1 : -1));
    } else if (phase === "color" && hasWhite && colorsPotted.length === 1 && redsPotted.length === 0) {
      const cPts = BALL_META[colorsPotted[0].ball]?.points ?? 2;
      pointsEasy = cPts - 1;
      easyBreakdown = breakdown((b) => (b === "white" ? -1 : cPts));
    } else if (phase === "endgame" && hasWhite && colorsPotted.length === 1 && colorsPotted[0].ball === targetBall && redsPotted.length === 0) {
      const cPts = BALL_META[targetBall]?.points ?? 2;
      pointsEasy = cPts - 1;
      easyBreakdown = breakdown((b) => (b === targetBall ? cPts : -1));
    }

    const highestBall = balls.reduce(
      (best, b) => ((BALL_META[b]?.points ?? 0) > (BALL_META[best]?.points ?? 0) ? b : best),
      balls[0] || "white"
    );
    const highestVal = BALL_META[highestBall]?.points ?? 0;
    const pointsHard = -Math.max(4, highestVal);
    const hardReason =
      highestVal > 4
        ? `Hard-Foul (${pointsHard}, hoechste Kugel: ${formatBallLabelClean(highestBall)})`
        : `Hard-Foul (${pointsHard})`;

    const easyEndgameValidWhite =
      foulMode !== "hard" &&
      phase === "endgame" &&
      hasWhite &&
      colorsPotted.length === 1 &&
      colorsPotted[0].ball === targetBall &&
      redsPotted.length === 0;

    const respotsHard = [...(hasWhite ? ["white"] : []), ...new Set(colorsPotted.map((c) => c.ball))];
    const respotsEasy =
      phase === "endgame" && hasWhite && colorsPotted.length === 1 && colorsPotted[0].ball === targetBall && redsPotted.length === 0
        ? ["white"]
        : respotsHard;
    const respotTxtEasy = respotsEasy.length ? ` · ${respotsEasy.map(formatBallLabelClean).join(", ")} zuruecklegen` : "";
    const respotTxtHard = respotsHard.length ? ` · ${respotsHard.map(formatBallLabelClean).join(", ")} zuruecklegen` : "";
    const noteEasy = `${easyBreakdown} → ${fmtSigned(pointsEasy)} · ${foulReason}${respotTxtEasy}`;
    const noteHard = `${hardReason} · ${foulReason}${respotTxtHard}`;

    const primaryItem = pottedItems.find((it) => it.ball === "white") || pottedItems[0];
    events.unshift({
      id: primaryItem.event_id || makeId("ev"),
      turnId,
      gameMode: "snooker",
      playerId: shooterId,
      type: "foul",
      ball: hasWhite ? "white" : highestBall,
      pottedBalls: [...balls],
      pointsEasy,
      pointsHard,
      noteEasy,
      noteHard,
      pocket: primaryItem.pocket || null,
      pocketLabel: primaryItem.pocketLabel || null,
      note: foulMode === "hard" ? noteHard : noteEasy,
      source,
      timestamp: primaryItem.timestamp || new Date().toISOString(),
    });

    if (easyEndgameValidWhite) {
      snookerState.endgameIdx = Math.min(ENDGAME_ORDER.length, snookerState.endgameIdx + 1);
      snookerState.pendingRespots = ["white"];
    } else if (respotsHard.length > 0) {
      snookerState.pendingRespots = respotsHard;
    }

    // Final Black foul finishes frame (unless tied -> respot Black)
    if (prevSnooker.expected === "endgame" && prevSnooker.endgameIdx === ENDGAME_ORDER.length - 1) {
      const scoresNow = computeScores();
      const vals = players.map((p) => scoresNow.get(p.id) ?? 0);
      const maxVal = Math.max(...vals);
      const tied = vals.filter((v) => v === maxVal).length > 1;
      snookerState.endgameIdx = tied ? ENDGAME_ORDER.length - 1 : ENDGAME_ORDER.length;
      snookerState.pendingRespots = tied ? (hasWhite ? ["white", "black"] : ["black"]) : [];
    }

    snookerState.expected = snookerState.redsRemaining > 0 ? "red" : "endgame";
    const switchTurn = players.length > 1;
    if (switchTurn) activePlayerId = getNextTurnPlayerId(shooterId);
    turnHistory.push({
      turnId,
      gameMode: "snooker",
      shooterId,
      previousActivePlayerId: prevActive,
      switchedTurn: switchTurn,
      snookerSnapshot: prevSnooker,
    });

    const nextP = getPlayerById(activePlayerId);
    const activePts = foulMode === "hard" ? pointsHard : pointsEasy;
    showLiveToast(
      `${shooterName}: ${foulMode === "hard" ? noteHard : noteEasy}${switchTurn && nextP ? " → " + nextP.name : ""}`,
      activePts >= 0 ? "warning" : "danger"
    );
    return;
  }

  // Valid Snooker pot(s)!
  let gained = 0;
  pottedItems.forEach((item) => {
    gained += BALL_META[item.ball]?.points ?? 1;
    events.unshift({
      id: item.event_id || makeId("ev"),
      turnId,
      gameMode: "snooker",
      playerId: shooterId,
      type: "pot",
      ball: item.ball,
      pocket: item.pocket || null,
      pocketLabel: item.pocketLabel || null,
      source,
      timestamp: item.timestamp || new Date().toISOString(),
    });
  });

  if (snookerState.expected === "red") {
    snookerState.expected = "color";
    showLiveToast(
      `${shooterName}: ${redsPotted.length}× Rot (+${gained}) → jetzt Farbe!`,
      "ok"
    );
  } else if (snookerState.expected === "color") {
    const colBall = colorsPotted[0].ball;
    const colLabel = BALL_META[colBall]?.label || colBall;
    if (snookerState.redsRemaining > 0) {
      snookerState.pendingRespots = [colBall];
      snookerState.expected = "red";
      showLiveToast(
        `${shooterName}: ${colLabel} (+${gained}) · Bitte ${colLabel} zuruecklegen!`,
        "ok"
      );
    } else {
      snookerState.pendingRespots = [colBall];
      snookerState.expected = "endgame";
      snookerState.endgameIdx = 0;
      showLiveToast(
        `${shooterName}: ${colLabel} (+${gained}) · Endspiel startet (Gelb → Schwarz)!`,
        "ok"
      );
    }
  } else {
    const colBall = balls[0];
    const colLabel = BALL_META[colBall]?.label || colBall;
    const wasFinalBlack = snookerState.endgameIdx === ENDGAME_ORDER.length - 1;
    let isTiedBlack = false;
    if (wasFinalBlack && players.length > 1) {
      const scoresNow = computeScores();
      const vals = players.map((p) => scoresNow.get(p.id) ?? 0);
      const maxVal = Math.max(...vals);
      isTiedBlack = vals.filter((v) => v === maxVal).length > 1;
    }
    if (isTiedBlack) {
      snookerState.endgameIdx = ENDGAME_ORDER.length - 1;
      snookerState.pendingRespots = ["black"];
      showLiveToast(`Gleichstand nach Schwarz – Schwarz nochmal aufsetzen!`, "warning");
    } else {
      snookerState.endgameIdx = Math.min(ENDGAME_ORDER.length, snookerState.endgameIdx + 1);
      const nextTarget =
        snookerState.endgameIdx < ENDGAME_ORDER.length
          ? BALL_META[ENDGAME_ORDER[snookerState.endgameIdx]].label
          : "🏆 Frame beendet!";
      showLiveToast(`${shooterName}: ${colLabel} (+${gained}) → ${nextTarget}`, "ok");
    }
  }

  turnHistory.push({
    turnId,
    gameMode: "snooker",
    shooterId,
    previousActivePlayerId: prevActive,
    switchedTurn: false,
    snookerSnapshot: prevSnooker,
  });
}

function evaluatePool8Shot({ turnId, pottedItems, source }) {
  if (pool8State.winnerTeamIdx !== null) return;

  const prevPool8 = deepClone(pool8State);
  const curIdx = pool8State.activeTeamIdx;
  const oppIdx = 1 - curIdx;
  const curTeam = pool8State.teams[curIdx];
  const oppTeam = pool8State.teams[oppIdx];

  const balls = pottedItems.map((it) => it.ball);
  const hasWhite = balls.includes("white");
  const hasEight = balls.includes("eight_8");
  const solids = balls.filter((b) => b.startsWith("solid_"));
  const stripes = balls.filter((b) => b.startsWith("stripe_"));

  const ownRemainingBefore = curTeam.group ? countPool8Remaining(curTeam.group) : 7;

  // Record all non-white potted balls on the table
  balls.forEach((b) => {
    if (b !== "white" && !pool8State.pottedBalls.includes(b)) {
      pool8State.pottedBalls.push(b);
    }
  });

  // 1. 8-Ball Black potted -> Instant Win OR Instant Loss!
  if (hasEight) {
    const item = pottedItems.find((it) => it.ball === "eight_8") || pottedItems[0];
    let winnerIdx;
    let loserIdx = null;
    let lossType = "";
    let reason;
    if (ownRemainingBefore > 0) {
      winnerIdx = oppIdx;
      loserIdx = curIdx;
      lossType = "early_eight";
      reason = `${curTeam.name} hat die 8 Schwarz zu früh gelocht (${ownRemainingBefore} eigene übrig) – direkt verloren! Sieg geht an ${oppTeam.name}.`;
    } else if (hasWhite) {
      winnerIdx = oppIdx;
      loserIdx = curIdx;
      lossType = "eight_with_white";
      reason = `${curTeam.name} hat die 8 zusammen mit Weiß gelocht – direkt verloren! Sieg geht an ${oppTeam.name}.`;
    } else {
      winnerIdx = curIdx;
      reason = `${curTeam.name} locht die 8 Schwarz sauber ein und gewinnt das Rack!`;
    }

    pool8State.winnerTeamIdx = winnerIdx;
    pool8State.loserTeamIdx = loserIdx;
    pool8State.lossType = lossType;
    pool8State.winReason = reason;
    pool8State.teams[winnerIdx].wins += 1;

    events.unshift({
      id: item.event_id || makeId("ev"),
      turnId,
      gameMode: "8ball",
      playerId: curIdx,
      teamName: curTeam.name,
      type: winnerIdx === curIdx ? "pot" : "foul",
      ball: "eight_8",
      pocket: item.pocket || null,
      pocketLabel: item.pocketLabel || null,
      note: reason,
      source,
      timestamp: item.timestamp || new Date().toISOString(),
    });

    turnHistory.push({
      turnId,
      gameMode: "8ball",
      shooterId: curIdx,
      previousActivePlayerId: curIdx,
      switchedTurn: false,
      pool8Snapshot: prevPool8,
    });

    showLiveToast(
      lossType
        ? `💀 ${curTeam.name}: ${lossType === "eight_with_white" ? "8 + Weiß" : "8 zu früh"} – verloren! 🏆 ${oppTeam.name} gewinnt`
        : `🏆 ${pool8State.teams[winnerIdx].name} gewinnt!`,
      winnerIdx === curIdx ? "ok" : "danger"
    );
    return;
  }

  // 2. White cue-ball foul -> Instant turnover ("Ball in Hand")
  if (hasWhite) {
    const first = pottedItems.find((it) => it.ball === "white") || pottedItems[0];
    events.unshift({
      id: first.event_id || makeId("ev"),
      turnId,
      gameMode: "8ball",
      playerId: curIdx,
      teamName: curTeam.name,
      type: "foul",
      ball: "white",
      pocket: first.pocket || null,
      pocketLabel: first.pocketLabel || null,
      note: `Ball in Hand fuer ${oppTeam.name}`,
      source,
      timestamp: first.timestamp || new Date().toISOString(),
    });
    pool8State.activeTeamIdx = oppIdx;
    turnHistory.push({
      turnId,
      gameMode: "8ball",
      shooterId: curIdx,
      previousActivePlayerId: curIdx,
      switchedTurn: true,
      pool8Snapshot: prevPool8,
    });
    showLiveToast(`Foul (Weiss) – ${oppTeam.name} ist dran (Ball in Hand)`, "danger");
    return;
  }

  // 3. Miss (no balls potted) -> Turnover
  if (solids.length === 0 && stripes.length === 0) {
    events.unshift({
      id: makeId("ev"),
      turnId,
      gameMode: "8ball",
      playerId: curIdx,
      teamName: curTeam.name,
      type: "miss",
      ball: null,
      pocket: null,
      pocketLabel: null,
      source,
      timestamp: new Date().toISOString(),
    });
    pool8State.activeTeamIdx = oppIdx;
    turnHistory.push({
      turnId,
      gameMode: "8ball",
      shooterId: curIdx,
      previousActivePlayerId: curIdx,
      switchedTurn: true,
      pool8Snapshot: prevPool8,
    });
    showLiveToast(`Kein Treffer – ${oppTeam.name} ist dran`, "warning");
    return;
  }

  // 4. Open Table (no group assigned yet)
  if (!curTeam.group) {
    if (solids.length > 0 && stripes.length === 0) {
      curTeam.group = "solid";
      oppTeam.group = "stripe";
      pottedItems.forEach((it) => {
        events.unshift({
          id: it.event_id || makeId("ev"),
          turnId,
          gameMode: "8ball",
          playerId: curIdx,
          teamName: curTeam.name,
          type: "pot",
          ball: it.ball,
          pocket: it.pocket || null,
          pocketLabel: it.pocketLabel || null,
          note: `${curTeam.name} spielt VOLLE`,
          source,
          timestamp: it.timestamp || new Date().toISOString(),
        });
      });
      turnHistory.push({
        turnId,
        gameMode: "8ball",
        shooterId: curIdx,
        previousActivePlayerId: curIdx,
        switchedTurn: false,
        pool8Snapshot: prevPool8,
      });
      showLiveToast(`${curTeam.name} hat VOLLE (1–7) · bleibt dran!`, "ok");
      return;
    }

    if (stripes.length > 0 && solids.length === 0) {
      curTeam.group = "stripe";
      oppTeam.group = "solid";
      pottedItems.forEach((it) => {
        events.unshift({
          id: it.event_id || makeId("ev"),
          turnId,
          gameMode: "8ball",
          playerId: curIdx,
          teamName: curTeam.name,
          type: "pot",
          ball: it.ball,
          pocket: it.pocket || null,
          pocketLabel: it.pocketLabel || null,
          note: `${curTeam.name} spielt HALBE`,
          source,
          timestamp: it.timestamp || new Date().toISOString(),
        });
      });
      turnHistory.push({
        turnId,
        gameMode: "8ball",
        shooterId: curIdx,
        previousActivePlayerId: curIdx,
        switchedTurn: false,
        pool8Snapshot: prevPool8,
      });
      showLiveToast(`${curTeam.name} hat HALBE (9–15) · bleibt dran!`, "ok");
      return;
    }

    // Both solid & stripe fell on an open table -> table stays open, current team stays
    pottedItems.forEach((it) => {
      events.unshift({
        id: it.event_id || makeId("ev"),
        turnId,
        gameMode: "8ball",
        playerId: curIdx,
        teamName: curTeam.name,
        type: "pot",
        ball: it.ball,
        pocket: it.pocket || null,
        pocketLabel: it.pocketLabel || null,
        note: "Tisch bleibt offen",
        source,
        timestamp: it.timestamp || new Date().toISOString(),
      });
    });
    turnHistory.push({
      turnId,
      gameMode: "8ball",
      shooterId: curIdx,
      previousActivePlayerId: curIdx,
      switchedTurn: false,
      pool8Snapshot: prevPool8,
    });
    showLiveToast(`Beide Gruppen gefallen – Tisch bleibt offen (${curTeam.name} bleibt dran)`, "warning");
    return;
  }

  // 5. Groups already assigned -> STRICT USER RULE:
  // ANY opponent ball potted (alone OR together with own ball!) = verkackt -> instant turnover!
  const ownPots = curTeam.group === "solid" ? solids : stripes;
  const oppPots = curTeam.group === "solid" ? stripes : solids;

  if (oppPots.length > 0) {
    const wrongItem = pottedItems.find((it) => oppPots.includes(it.ball)) || pottedItems[0];
    events.unshift({
      id: wrongItem.event_id || makeId("ev"),
      turnId,
      gameMode: "8ball",
      playerId: curIdx,
      teamName: curTeam.name,
      type: "foul",
      ball: wrongItem.ball,
      pocket: wrongItem.pocket || null,
      pocketLabel: wrongItem.pocketLabel || null,
      note: `Falsche Kugel (${BALL_META[wrongItem.ball]?.label || wrongItem.ball}) → ${oppTeam.name} dran!`,
      source,
      timestamp: wrongItem.timestamp || new Date().toISOString(),
    });
    pool8State.activeTeamIdx = oppIdx;
    turnHistory.push({
      turnId,
      gameMode: "8ball",
      shooterId: curIdx,
      previousActivePlayerId: curIdx,
      switchedTurn: true,
      pool8Snapshot: prevPool8,
    });
    showLiveToast(
      `Falsche Kugel gelocht (${BALL_META[wrongItem.ball]?.label || "Gegner"}) – ${oppTeam.name} ist dran!`,
      "danger"
    );
    return;
  }

  // Clean own ball(s) potted!
  pottedItems.forEach((it) => {
    events.unshift({
      id: it.event_id || makeId("ev"),
      turnId,
      gameMode: "8ball",
      playerId: curIdx,
      teamName: curTeam.name,
      type: "pot",
      ball: it.ball,
      pocket: it.pocket || null,
      pocketLabel: it.pocketLabel || null,
      source,
      timestamp: it.timestamp || new Date().toISOString(),
    });
  });

  turnHistory.push({
    turnId,
    gameMode: "8ball",
    shooterId: curIdx,
    previousActivePlayerId: curIdx,
    switchedTurn: false,
    pool8Snapshot: prevPool8,
  });

  const leftNow = countPool8Remaining(curTeam.group);
  if (leftNow === 0) {
    showLiveToast(`${curTeam.name}: Alle eigenen weg – jetzt auf die 8 Schwarz!`, "ok");
  } else {
    const names = ownPots.map((k) => BALL_META[k]?.label || k).join(", ");
    showLiveToast(`${curTeam.name}: ${names} gelocht (${leftNow} uebrig) · bleibt dran!`, "ok");
  }
}

function evaluatePyramidShot({ shooterId, turnId, pottedItems, source }) {
  const shooter = getPlayerById(shooterId);
  const shooterName = shooter?.name || "Spieler";

  if (pottedItems.length === 0) {
    events.unshift({
      id: makeId("ev"),
      turnId,
      gameMode: "pyramid",
      playerId: shooterId,
      type: "miss",
      ball: null,
      pocket: null,
      pocketLabel: null,
      source,
      timestamp: new Date().toISOString(),
    });
    const switchTurn = players.length > 1;
    if (switchTurn) activePlayerId = getNextTurnPlayerId(shooterId);
    turnHistory.push({
      turnId,
      gameMode: "pyramid",
      shooterId,
      previousActivePlayerId: shooterId,
      switchedTurn: switchTurn,
    });
    const nextP = getPlayerById(activePlayerId);
    showLiveToast(
      switchTurn && nextP ? `Kein Treffer – ${nextP.name} ist dran` : "Kein Treffer",
      "warning"
    );
    return;
  }

  pottedItems.forEach((it) => {
    const bKey = it.ball === "pyramid_cue" ? "pyramid_cue" : "pyramid_white";
    events.unshift({
      id: it.event_id || makeId("ev"),
      turnId,
      gameMode: "pyramid",
      playerId: shooterId,
      type: "pot",
      ball: bKey,
      pocket: it.pocket || null,
      pocketLabel: it.pocketLabel || null,
      source,
      timestamp: it.timestamp || new Date().toISOString(),
    });
  });

  turnHistory.push({
    turnId,
    gameMode: "pyramid",
    shooterId,
    previousActivePlayerId: shooterId,
    switchedTurn: false,
  });

  showLiveToast(`${shooterName}: +${pottedItems.length} Kugel(n) · bleibt dran!`, "ok");
}

// ---------- User Actions ----------

function setActivePlayer(playerId) {
  if (isViewerMode) return;
  if (!getPlayerById(playerId)) return;
  activePlayerId = playerId;
  saveState();
  pushMatchState();
  render();
}

function setActivePool8Team(teamIdx) {
  if (isViewerMode) return;
  if (teamIdx !== 0 && teamIdx !== 1) return;
  pool8State.activeTeamIdx = teamIdx;
  saveState();
  pushMatchState();
  render();
}

function advanceTurn(recordManual = false) {
  ensureAudioContext();
  if (recordManual && sendCommand("manual_shot")) return;
  if (gameMode === "8ball") {
    const prevPool8 = deepClone(pool8State);
    const prevIdx = pool8State.activeTeamIdx;
    pool8State.activeTeamIdx = 1 - prevIdx;
    if (recordManual) {
      turnHistory.push({
        turnId: makeId("turn"),
        gameMode: "8ball",
        shooterId: prevIdx,
        previousActivePlayerId: prevIdx,
        switchedTurn: true,
        pool8Snapshot: prevPool8,
      });
    }
    saveState();
    pushMatchState();
    render();
    return;
  }

  if (players.length === 0) return;
  const prevId = activePlayerId;
  const nextId = getNextTurnPlayerId(prevId);
  const prevSnooker = gameMode === "snooker" ? deepClone(snookerState) : null;
  if (gameMode === "snooker") {
    snookerState.expected = snookerState.redsRemaining > 0 ? "red" : "endgame";
    snookerState.pendingRespots = [];
  }
  if (recordManual && prevId !== null) {
    turnHistory.push({
      turnId: makeId("turn"),
      gameMode,
      shooterId: prevId,
      previousActivePlayerId: prevId,
      switchedTurn: true,
      snookerSnapshot: prevSnooker,
    });
  }
  activePlayerId = nextId;
  saveState();
  pushMatchState();
  render();
}

function recordManualAction(playerId, type, ball) {
  ensureAudioContext();
  const picked = gameMode === "pyramid" ? (type === "foul" ? null : "pyramid_white")
    : (type === "foul" ? "white" : ball);
  if (sendCommand("manual_shot", { shooter: playerId, ball: picked })) return;
  const turnId = makeId("turn");
  if (activePlayerId === null) activePlayerId = playerId;

  if (gameMode === "snooker") {
    const ballKey = type === "foul" ? "white" : ball;
    evaluateSnookerShot({
      shooterId: playerId,
      turnId,
      pottedItems: [{ ball: ballKey, timestamp: new Date().toISOString() }],
      source: "manual",
    });
  } else if (gameMode === "pyramid") {
    evaluatePyramidShot({
      shooterId: playerId,
      turnId,
      pottedItems: type === "foul" ? [] : [{ ball: "pyramid_white", timestamp: new Date().toISOString() }],
      source: "manual",
    });
  }

  saveState();
  pushMatchState();
  render();
  scheduleSort();
}

function recordManualPool8Ball(teamIdx, ballKey) {
  ensureAudioContext();
  if (sendCommand("manual_shot", { shooter: teamIdx, ball: ballKey })) return;
  if (pool8State.winnerTeamIdx !== null) return;
  pool8State.activeTeamIdx = teamIdx;
  evaluatePool8Shot({
    turnId: makeId("turn"),
    pottedItems: [{ ball: ballKey, timestamp: new Date().toISOString() }],
    source: "manual",
  });
  saveState();
  pushMatchState();
  render();
}

function undoLastTurn() {
  if (isViewerMode) return;
  if (lockedRack && sendCommand("undo_turn")) return;
  if (turnHistory.length === 0 && events.length === 0) return;

  if (turnHistory.length > 0) {
    const lastTurn = turnHistory.pop();
    events = events.filter((ev) => ev.turnId !== lastTurn.turnId);
    if (lastTurn.snookerSnapshot) {
      snookerState = { ...defaultSnookerState(), ...lastTurn.snookerSnapshot };
    }
    if (lastTurn.pool8Snapshot) {
      pool8State = { ...defaultPool8State(), ...lastTurn.pool8Snapshot };
    }
    if (lastTurn.gameMode !== "8ball") {
      if (lastTurn.previousActivePlayerId && getPlayerById(lastTurn.previousActivePlayerId)) {
        activePlayerId = lastTurn.previousActivePlayerId;
      } else if (lastTurn.shooterId && getPlayerById(lastTurn.shooterId)) {
        activePlayerId = lastTurn.shooterId;
      }
    }
  } else {
    events.shift();
  }

  editingEventId = null;
  if (socket && socketConnected) {
    try {
      socket.send(JSON.stringify({ action: "reset_baseline" }));
    } catch {
      // Ignore
    }
  }

  const who =
    gameMode === "8ball"
      ? pool8State.teams[pool8State.activeTeamIdx]?.name || "Team"
      : getPlayerById(activePlayerId)?.name || "Spieler";
  showLiveToast(`↺ Letzter Stoss rueckgaengig – ${who} ist wieder dran`, "warning");
  if (gameMode !== "8ball") sortDisplayByScore();
  saveState();
  pushMatchState();
  render();
}

function setFoulMode(mode) {
  if (isViewerMode) return;
  if (mode !== "easy" && mode !== "hard") return;
  foulMode = mode;
  if (gameMode !== "8ball") sortDisplayByScore();
  saveState();
  pushMatchState();
  render();
}

function addPlayer(name) {
  if (isViewerMode) return;
  const id = nextPlayerId;
  nextPlayerId += 1;
  const player = { id, name, turnOrder: nextTurnOrder };
  nextTurnOrder += 1;
  players.push(player);
  if (activePlayerId === null) activePlayerId = id;
  if (events.length === 0) {
    sortDisplayByName();
  } else {
    syncDisplayOrderIds();
    sortDisplayByScore();
  }
  saveState();
  pushMatchState();
  render();
  return player;
}

function deletePlayer(id) {
  if (isViewerMode) return;
  players = players.filter((p) => p.id !== id);
  events = events.filter((ev) => ev.playerId !== id || ev.gameMode === "8ball");
  displayOrder = displayOrder.filter((pid) => pid !== id);
  if (activePlayerId === id) {
    const ordered = getOrderedTurnPlayers();
    activePlayerId = ordered.length > 0 ? ordered[0].id : null;
  }
  saveState();
  pushMatchState();
  render();
  input?.focus();
}

function resetFrame() {
  if (isViewerMode) return;
  events = [];
  turnHistory = [];
  editingEventId = null;
  lockedRack = null;
  serverReview = "";
  autoModeReport = null;
  cameraPaused = false;
  lastCelebratedEventId = null;
  lastCelebratedWinnerKey = null;
  closeChampionOverlay();

  pool8State = defaultPool8State(pool8State.teams);
  snookerState = defaultSnookerState();
  const ordered = getOrderedTurnPlayers();
  activePlayerId = ordered.length > 0 ? ordered[0].id : null;
  sortDisplayByName();

  saveState();
  pushMatchState({ resetRack: true });
  render();
  showLiveToast("Neues Spiel gestartet – Kamera erkennt Spielmodus automatisch …", "ok");
}

// ---------- Rendering ----------

function renderGameModeChrome() {
  gameModeBtns.forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.gameModeBtn === gameMode);
  });

  const is8Ball = gameMode === "8ball";
  const isSnooker = gameMode === "snooker";

  if (quickModeToggleBtn) quickModeToggleBtn.hidden = !isSnooker;
  if (snookerFoulSectionEl) snookerFoulSectionEl.hidden = !isSnooker;
  if (scoreGuideEl) scoreGuideEl.hidden = !isSnooker;
  if (singlePlayerControlsEl) singlePlayerControlsEl.hidden = is8Ball;
  if (teamControlsEl) teamControlsEl.hidden = !is8Ball;
  if (singlePlayerBoardEl) singlePlayerBoardEl.hidden = is8Ball;
  if (pool8BoardEl) pool8BoardEl.hidden = !is8Ball;

  if (sidebarHeadingEl) {
    sidebarHeadingEl.textContent = is8Ball ? "Teams (8-Ball)" : "Spieler";
  }

  if (isSnooker) {
    if (headerTitleEl) headerTitleEl.textContent = "Snooker Scoreboard";
    if (headerEyebrowEl) headerEyebrowEl.textContent = "Snooker · Live Vision Sync";
    if (tableModeLabelEl) tableModeLabelEl.textContent = "Snooker · Rot → Farbe → Endspiel";
    if (mainHeadingEl) mainHeadingEl.textContent = "Rangliste";
  } else if (is8Ball) {
    if (headerTitleEl) headerTitleEl.textContent = "8-Ball Pool";
    if (headerEyebrowEl) headerEyebrowEl.textContent = "Team 1 vs. Team 2 · Live Vision Sync";
    if (tableModeLabelEl) tableModeLabelEl.textContent = "8-Ball Pool · Volle vs. Halbe";
    if (mainHeadingEl) mainHeadingEl.textContent = "Team-Match";
  } else {
    if (headerTitleEl) headerTitleEl.textContent = "Russische Pyramide";
    if (headerEyebrowEl) headerEyebrowEl.textContent = "Freie Pyramide · Ziel: 8 Kugeln";
    if (tableModeLabelEl) tableModeLabelEl.textContent = "Pyramide · Jede Kugel +1";
    if (mainHeadingEl) mainHeadingEl.textContent = "Rangliste";
  }

  // Sync team name inputs in sidebar
  teamNameInputs.forEach((inp) => {
    const idx = Number(inp.dataset.teamNameInput);
    const t = pool8State.teams[idx];
    if (t && document.activeElement !== inp) {
      inp.value = t.name;
    }
  });

  // Snooker Target Pill
  if (snookerTargetPillEl) {
    if (isSnooker) {
      snookerTargetPillEl.hidden = false;
      const info = getSnookerTargetInfo();
      snookerTargetDotEl.className = `target-dot ${info.dotClass}`;
      snookerTargetTextEl.textContent = info.label;
      snookerTargetPillEl.title =
        snookerState.expected === "endgame" && !(socketConnected && lockedRack)
          ? "Klicken, falls diese Kugel fehlt und uebersprungen werden soll"
          : "Aktuell erwartete Snooker-Kugel";
    } else if (is8Ball) {
      snookerTargetPillEl.hidden = false;
      const t = pool8State.teams[pool8State.activeTeamIdx];
      if (!t?.group) {
        snookerTargetDotEl.className = "target-dot ball-yellow";
        snookerTargetTextEl.textContent = "Tisch offen (Voll oder Halb)";
      } else {
        const left = countPool8Remaining(t.group);
        snookerTargetDotEl.className = left === 0 ? "target-dot ball-black" : "target-dot ball-blue";
        snookerTargetTextEl.textContent =
          left === 0
            ? `${t.name}: JETZT DIE 8 SCHWARZ!`
            : `${t.name}: ${t.group === "solid" ? "Volle (1–7)" : "Halbe (9–15)"} · ${left} uebrig`;
      }
    } else {
      snookerTargetPillEl.hidden = true;
    }
  }

  // Helpful Respot Reminder for White cue ball (Snooker & 8-Ball), colored balls (Snooker), and Pyramid fouls
  if (respotBannerEl) {
    const isPyramid = gameMode === "pyramid";
    const pendingList = [
      ...new Set([
        ...(Array.isArray(lockedRack?.pending) ? lockedRack.pending : []),
        ...(isSnooker && Array.isArray(snookerState.pendingRespots) ? snookerState.pendingRespots : []),
      ]),
    ].filter((b) => (isSnooker || isPyramid ? true : b === "white"));

    if (pendingList.length > 0) {
      const labelFor = (b) =>
        b === "white"
          ? "Weisse"
          : b === "pyramid_white"
            ? "1 weisse Kugel"
            : b === "pyramid_cue"
              ? "Spielball (Gelb)"
              : BALL_META[b]?.label || b;
      const names = pendingList.map(labelFor).join(" & ");
      const onlyWhite = pendingList.length === 1 && pendingList[0] === "white";
      respotTextEl.replaceChildren();
      const iconSpan = document.createElement("span");
      iconSpan.textContent = "♻️";
      respotTextEl.append(iconSpan);
      pendingList.forEach((b) => {
        respotTextEl.append(createMiniBallEl(b, { large: true }));
      });
      const txt = document.createElement("span");
      if (isPyramid) {
        txt.textContent = `Foul (kein Kontakt) – Bitte ${names} wieder auf den Tisch legen!`;
      } else if (onlyWhite) {
        txt.textContent = is8Ball
          ? "Bitte Weisse wieder auf den Tisch legen (Ball in Hand)!"
          : "Bitte Weisse wieder auf den Tisch legen!";
      } else if (pendingList.includes("white")) {
        txt.textContent = `Bitte ${names} wieder auf den Tisch / Spot zuruecklegen!`;
      } else {
        txt.textContent = `Bitte ${names} wieder auf den Spot zuruecklegen! (Falls vergessen: einfach weiterspielen)`;
      }
      respotTextEl.append(txt);
      respotBannerEl.hidden = false;
    } else {
      respotBannerEl.hidden = true;
    }
  }

  // Winner / Early-8 Loser Banner & Overlay (Snooker Frame End, 8-Ball & 2-Player Pyramid)
  const winnerInfo = getCurrentFrameWinnerInfo();
  if (winnerBannerEl) {
    if (winnerInfo) {
      const isLoss = winnerInfo.variant === "loss";
      winnerBannerEl.classList.toggle("is-loss", isLoss);
      winnerTitleEl.textContent = winnerInfo.bannerTitle;
      const parts = [winnerInfo.subtitle, winnerInfo.statsText].filter(Boolean);
      winnerReasonEl.textContent = parts.join(" · ");
      if (winnerReplayBtn) {
        winnerReplayBtn.textContent = winnerInfo.replayBtnLabel || (isLoss ? "💀 Meldung" : "🎉 Pokal");
      }
      winnerBannerEl.hidden = false;
    } else {
      winnerBannerEl.classList.remove("is-loss");
      winnerBannerEl.hidden = true;
      if (championOverlayOpen) closeChampionOverlay();
    }
  }
  if (winnerInfo && winnerInfo.key !== lastCelebratedWinnerKey) {
    lastCelebratedWinnerKey = winnerInfo.key;
    openChampionOverlay(winnerInfo, { celebrate: true });
  }
}

function renderModeControls() {
  modeButtons.forEach((btn) => {
    const active = btn.dataset.foulMode === foulMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  if (quickModeToggleBtn) {
    quickModeToggleBtn.textContent = foulMode === "easy" ? "Easy (-1)" : "Hard (-4..-7)";
    quickModeToggleBtn.dataset.mode = foulMode;
  }

  if (foulMode === "easy") {
    modeHintEl.textContent =
      "Easy Mode: Gueltige Kugeln zaehlen, jede falsche Kugel gibt -1 (Mehrfach-Foul auf Farbe = -1 je Kugel).";
    foulGuideEl.textContent = "Aktives Foul: -1 je falsche Kugel (Easy Mode).";
  } else {
    modeHintEl.textContent =
      "Hard Mode (Offiziell): 0 Pluspunkte bei Foul, Strafe -4 bis -7 je nach hoechster beteiligter Kugel.";
    foulGuideEl.textContent = "Aktives Foul: -4 bis -7 offiziell, 0 Pluspunkte (Hard Mode).";
  }
}

function renderPauseButton() {
  if (!pauseCameraBtn) return;
  pauseCameraBtn.classList.toggle("is-paused", cameraPaused);
  pauseCameraBtn.setAttribute("aria-pressed", String(cameraPaused));
  pauseCameraBtn.textContent = cameraPaused ? "▶ Pause beenden" : "✋ Pause (Hand)";
}

function toggleCameraPause() {
  const next = !cameraPaused;
  cameraPaused = next;
  renderPauseButton();
  if (socket && socketConnected && socket.readyState === WebSocket.OPEN) {
    try {
      socket.send(JSON.stringify({ action: "set_paused", paused: next }));
    } catch {
      // Ignore
    }
  }
  showLiveToast(
    next
      ? "✋ Kamera pausiert – ihr koennt Kugeln frei umlegen (Ball in Hand / Strafball)"
      : "▶ Kamera wieder aktiv – neue Tischposition uebernommen!",
    next ? "warning" : "ok"
  );
}

function renderTurnBanner() {
  renderPauseButton();
  renderSoundButton();
  if (gameMode === "8ball") {
    turnBannerEl.hidden = false;
    if (turnEyebrowEl) turnEyebrowEl.textContent = "Am Tisch / Team dran";
    const activeTeam = pool8State.teams[pool8State.activeTeamIdx];
    activePlayerNameEl.textContent = activeTeam ? activeTeam.name : "Team 1";
    if (turnBreakPillEl) {
      const br = computeActiveBreak(pool8State.activeTeamIdx);
      turnBreakPillEl.hidden = br.count < 2;
      turnBreakPillEl.classList.toggle("is-hot", br.count >= 4);
      turnBreakPillEl.textContent = `🔥 Serie: ${br.count}`;
    }
    undoTurnBtn.disabled = turnHistory.length === 0 && events.length === 0;
    nextPlayerBtn.disabled = false;
    nextPlayerBtn.textContent = "Next →";
    return;
  }

  if (players.length === 0) {
    turnBannerEl.hidden = true;
    return;
  }
  turnBannerEl.hidden = false;
  if (turnEyebrowEl) turnEyebrowEl.textContent = "Am Tisch / Dran";
  const active = getPlayerById(activePlayerId) || getOrderedTurnPlayers()[0];
  if (active && activePlayerId !== active.id) activePlayerId = active.id;
  activePlayerNameEl.textContent = active ? active.name : "—";
  if (turnBreakPillEl) {
    const br = active ? computeActiveBreak(active.id) : { pts: 0, count: 0 };
    const show = gameMode === "snooker" ? br.pts >= 2 : br.count >= 2;
    turnBreakPillEl.hidden = !show;
    turnBreakPillEl.classList.toggle("is-hot", gameMode === "snooker" ? br.pts >= 15 : br.count >= 4);
    turnBreakPillEl.textContent = gameMode === "snooker" ? `🔥 Break: ${br.pts}` : `🔥 Serie: ${br.count}`;
  }
  undoTurnBtn.disabled = turnHistory.length === 0 && events.length === 0;
  nextPlayerBtn.disabled = players.length <= 1;
  nextPlayerBtn.textContent = "Next →";
}

function renderPool8Board() {
  if (gameMode !== "8ball" || !pool8TeamsEl) return;

  const [t1, t2] = pool8State.teams;
  if (pool8SeriesT1El) pool8SeriesT1El.textContent = t1.name;
  if (pool8SeriesT2El) pool8SeriesT2El.textContent = t2.name;
  if (pool8SeriesScoreEl) pool8SeriesScoreEl.textContent = `${t1.wins} : ${t2.wins}`;

  pool8TeamsEl.replaceChildren();
  const pottedSet = new Set(pool8State.pottedBalls);

  pool8State.teams.forEach((team, idx) => {
    const isActive = pool8State.activeTeamIdx === idx && pool8State.winnerTeamIdx === null;
    const isWinner = pool8State.winnerTeamIdx === idx;
    const card = document.createElement("article");
    card.className = `pool8-team-card${isActive ? " is-active-turn" : ""}${isWinner ? " is-winner" : ""}`;
    card.dataset.teamIdx = String(idx);

    const top = document.createElement("div");
    top.className = "pool8-team-top";

    const title = document.createElement("h3");
    title.className = "pool8-team-name";
    title.textContent = team.name;
    title.title = "Klicken, um dieses Team als aktiv zu setzen";
    title.style.cursor = "pointer";
    title.addEventListener("click", () => setActivePool8Team(idx));
    top.append(title);

    if (isWinner) {
      const tag = document.createElement("span");
      tag.className = "pool8-turn-tag";
      tag.textContent = "🏆 SIEGER";
      top.append(tag);
    } else if (isActive) {
      const br = computeActiveBreak(idx);
      if (br.count >= 2) {
        const streak = document.createElement("span");
        streak.className = `break-streak-pill${br.count >= 4 ? " is-hot" : ""}`;
        streak.textContent = `🔥 Serie: ${br.count}`;
        top.append(streak);
      }
      const tag = document.createElement("span");
      tag.className = "pool8-turn-tag";
      tag.textContent = "● AM TISCH";
      top.append(tag);
    } else {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "set-turn-chip";
      btn.textContent = "Dran setzen";
      btn.addEventListener("click", () => setActivePool8Team(idx));
      top.append(btn);
    }

    const groupBadge = document.createElement("div");
    const left = countPool8Remaining(team.group);
    const eightReady = team.group !== null && left === 0;
    groupBadge.className = `pool8-group-badge${eightReady ? " is-eight-ready" : ""}`;
    if (!team.group) {
      groupBadge.innerHTML = `<span>Tisch noch offen</span><span>7 Kugeln</span>`;
    } else if (eightReady) {
      groupBadge.innerHTML = `<span>🎱 JETZT DIE 8 SCHWARZ!</span><span>0 uebrig</span>`;
    } else {
      const grpName = team.group === "solid" ? "VOLLE (1–7)" : "HALBE (9–15)";
      groupBadge.innerHTML = `<span>${grpName}</span><span>${left} uebrig</span>`;
    }

    const ballsRow = document.createElement("div");
    ballsRow.className = "pool8-balls-row";
    const listToShow =
      team.group === "stripe"
        ? STRIPE_BALLS
        : team.group === "solid"
          ? SOLID_BALLS
          : idx === 0
            ? SOLID_BALLS
            : STRIPE_BALLS;

    listToShow.forEach((b) => {
      const chip = document.createElement("button");
      chip.type = "button";
      const isStripe = b.key.startsWith("stripe_");
      const isPotted = pottedSet.has(b.key);
      chip.className = `pool8-ball-chip${isStripe ? " is-stripe" : ""}${isPotted ? " is-potted" : ""}`;
      if (isStripe) {
        chip.style.borderColor = b.color;
      } else {
        chip.style.background = b.color;
        chip.style.color = b.text;
      }
      chip.textContent = b.num;
      chip.disabled = isPotted || pool8State.winnerTeamIdx !== null;
      chip.title = isPotted
        ? `${BALL_META[b.key].label} bereits gelocht`
        : `${BALL_META[b.key].label} manuell fuer aktives Team buchen`;
      chip.addEventListener("click", () => {
        if (!isPotted) recordManualPool8Ball(pool8State.activeTeamIdx, b.key);
      });
      ballsRow.append(chip);
    });

    const manualRow = document.createElement("div");
    manualRow.className = "pool8-manual-actions";

    const eightBtn = document.createElement("button");
    eightBtn.type = "button";
    eightBtn.className = "pool8-action-btn is-eight";
    eightBtn.textContent = "🎱 8 gelocht";
    eightBtn.title = `8 Schwarz fuer ${team.name} buchen`;
    eightBtn.addEventListener("click", () => recordManualPool8Ball(idx, "eight_8"));

    const foulBtn = document.createElement("button");
    foulBtn.type = "button";
    foulBtn.className = "pool8-action-btn is-foul";
    foulBtn.textContent = "Weiss (Foul)";
    foulBtn.title = `Weisse Kugel Foul fuer ${team.name} buchen`;
    foulBtn.addEventListener("click", () => recordManualPool8Ball(idx, "white"));

    manualRow.append(eightBtn, foulBtn);

    card.append(top, groupBadge, ballsRow, manualRow);
    pool8TeamsEl.append(card);
  });
}

function createScoreButton(label, className, ariaLabel, onClick) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = `score-button ${className}`;
  button.textContent = label;
  button.setAttribute("aria-label", ariaLabel);
  button.addEventListener("click", onClick);
  return button;
}

function renderPlayerCard(player, rankIndex, scoreValue) {
  const isActive = player.id === activePlayerId;
  const card = document.createElement("article");
  card.className = `player-card${isActive ? " is-active-turn" : ""}`;
  card.dataset.playerId = String(player.id);

  const main = document.createElement("div");
  main.className = "player-main";

  const rankRow = document.createElement("div");
  rankRow.className = "player-rank-row";

  const rank = document.createElement("span");
  rank.className = "player-rank";
  if (rankIndex === 0) {
    const crown = document.createElement("img");
    crown.className = "crown";
    crown.src = "/crown.svg";
    crown.alt = "";
    crown.setAttribute("aria-hidden", "true");
    rank.append(crown);
  }
  rank.append(`${rankIndex + 1}. Platz`);
  rankRow.append(rank);

  if (isActive) {
    const badge = document.createElement("span");
    badge.className = "active-turn-badge";
    badge.textContent = "● DRAN";
    rankRow.append(badge);
    const br = computeActiveBreak(player.id);
    if ((gameMode === "snooker" && br.pts >= 2) || (gameMode === "pyramid" && br.count >= 2)) {
      const streak = document.createElement("span");
      streak.className = `break-streak-pill${(gameMode === "snooker" ? br.pts >= 15 : br.count >= 4) ? " is-hot" : ""}`;
      streak.textContent = gameMode === "snooker" ? `🔥 Break: ${br.pts}` : `🔥 Serie: ${br.count}`;
      rankRow.append(streak);
    }
  } else {
    const setTurnBtn = document.createElement("button");
    setTurnBtn.type = "button";
    setTurnBtn.className = "set-turn-chip";
    setTurnBtn.textContent = "Dran setzen";
    setTurnBtn.addEventListener("click", () => setActivePlayer(player.id));
    rankRow.append(setTurnBtn);
  }

  const name = document.createElement("h3");
  name.className = "player-name";
  name.textContent = player.name;
  name.title = "Klicken, um Spieler als aktiv zu setzen";
  name.addEventListener("click", () => setActivePlayer(player.id));

  const controls = document.createElement("div");
  controls.className = "score-controls";

  const delBtn = document.createElement("button");
  delBtn.type = "button";
  delBtn.className = "delete-button";
  delBtn.textContent = "x";
  delBtn.setAttribute("aria-label", `${player.name} loeschen`);
  delBtn.addEventListener("click", () => deletePlayer(player.id));
  controls.append(delBtn);

  if (gameMode === "pyramid") {
    controls.append(
      createScoreButton("+1", "ball-yellow", `Kugel (+1) fuer ${player.name}`, () =>
        recordManualAction(player.id, "pot", "pyramid_white")
      )
    );
  } else {
    const foulPts = getFoulPenalty();
    controls.append(
      createScoreButton(
        `${foulPts}`,
        "ball-penalty",
        `Foul (${foulPts}) fuer ${player.name}`,
        () => recordManualAction(player.id, "foul", "white")
      )
    );
    POT_BALL_KEYS.forEach((ballKey) => {
      const meta = BALL_META[ballKey];
      controls.append(
        createScoreButton(
          `+${meta.points}`,
          meta.className,
          `${meta.label} (+${meta.points}) fuer ${player.name}`,
          () => recordManualAction(player.id, "pot", ballKey)
        )
      );
    });
  }

  main.append(rankRow, name, controls);

  const scoreBox = document.createElement("div");
  scoreBox.className = "player-score";

  const scoreNum = document.createElement("span");
  scoreNum.className = "score-value";
  scoreNum.textContent = String(scoreValue);

  const scoreLabel = document.createElement("span");
  scoreLabel.className = "score-label";
  scoreLabel.textContent = gameMode === "pyramid" ? "Kugeln" : "Punkte";

  scoreBox.append(scoreNum, scoreLabel);
  card.append(main, scoreBox);
  return card;
}

function formatTime(iso) {
  try {
    return new Date(iso).toLocaleTimeString("de-DE", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return "";
  }
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function formatBallLabelClean(ballKey) {
  if (ballKey === "white") return "Weiss";
  if (ballKey === "pyramid_white") return "Weiss";
  if (ballKey === "pyramid_cue") return "Spielball";
  return BALL_META[ballKey]?.label || ballKey;
}

function formatTurnBallsSummary(ballKeys) {
  const counts = new Map();
  ballKeys.forEach((k) => {
    if (!k) return;
    counts.set(k, (counts.get(k) || 0) + 1);
  });
  return [...counts.entries()]
    .map(([k, n]) => `${n}× ${formatBallLabelClean(k)}`)
    .join(", ");
}

function groupEventsByTurn(modeEvents) {
  const groups = [];
  const byTurn = new Map();
  modeEvents.forEach((ev) => {
    const key = ev.turnId ? `turn:${ev.turnId}` : `single:${ev.id}`;
    if (byTurn.has(key)) {
      byTurn.get(key).push(ev);
    } else {
      const arr = [ev];
      byTurn.set(key, arr);
      groups.push(arr);
    }
  });
  return groups;
}

let cameraNotes = [];
function renderEventLog() {
  logListEl.replaceChildren();
  for (const note of cameraNotes) {
    const row = document.createElement("li");
    row.className = "log-item";
    row.textContent = note;
    logListEl.append(row);
  }
  const modeEvents = events.filter((ev) => !ev.gameMode || ev.gameMode === gameMode);
  const turnGroups = groupEventsByTurn(modeEvents);
  logEmptyEl.hidden = turnGroups.length > 0 || cameraNotes.length > 0;

  turnGroups.slice(0, 60).forEach((group) => {
    const primary = group[0];
    const hasFoul = group.some((e) => e.type === "foul");
    const hasPot = group.some((e) => e.type === "pot");
    const itemType = hasFoul ? "foul" : hasPot ? "pot" : "miss";
    const actorName =
      primary.gameMode === "8ball"
        ? primary.teamName || pool8State.teams[primary.playerId]?.name || `Team ${Number(primary.playerId) + 1}`
        : getPlayerById(primary.playerId)?.name || "Spieler";

    // Full list of balls potted on this turn (e.g. ["red", "red", "white"] -> "2× Rot, 1× Weiss")
    const fullFromEvent = group.find((e) => Array.isArray(e.pottedBalls) && e.pottedBalls.length > 0)?.pottedBalls;
    const turnBalls = fullFromEvent
      ? [...fullFromEvent]
      : [...group].reverse().filter((e) => e.type !== "miss" && e.ball).map((e) => e.ball);

    const item = document.createElement("article");
    item.className = `log-item is-${itemType}`;

    const topRow = document.createElement("div");
    topRow.className = "log-item-top";

    const left = document.createElement("div");
    left.className = "log-item-title";

    if (turnBalls.length > 0) {
      const ballStrip = document.createElement("span");
      ballStrip.className = "log-balls-strip";
      turnBalls.slice(0, 6).forEach((b) => {
        ballStrip.append(createMiniBallEl(b));
      });
      left.append(ballStrip);

      const summaryTxt = formatTurnBallsSummary(turnBalls);
      const foulEv = group.find((e) => e.type === "foul");
      const modeDetailNote =
        gameMode === "snooker" && foulEv
          ? (foulMode === "hard" ? foulEv.noteHard : foulEv.noteEasy) || foulEv.note || ""
          : foulEv?.note || group.find((e) => e.note)?.note || "";
      const txt = document.createElement("span");

      if (primary.gameMode === "8ball") {
        const extra = modeDetailNote ? ` · ${escapeHtml(modeDetailNote)}` : hasFoul ? " · Foul (Wechsel)" : "";
        txt.innerHTML = `<strong>${escapeHtml(actorName)}</strong> · ${escapeHtml(summaryTxt)}${extra}`;
      } else {
        const netPts = group.reduce((acc, e) => acc + getEventPoints(e), 0);
        const netStr = netPts > 0 ? `+${netPts}` : String(netPts);
        const netCls = netPts > 0 ? "is-pos" : netPts < 0 ? "is-neg" : "is-zero";
        const shortFoul = hasFoul && !modeDetailNote ? ` <span class="log-foul-note">(Foul)</span>` : "";
        txt.innerHTML = `<strong>${escapeHtml(actorName)}</strong> · ${escapeHtml(summaryTxt)} <span class="log-delta-pill ${netCls}">${netStr}</span>${shortFoul}`;
      }
      left.append(txt);
      if (modeDetailNote && primary.gameMode !== "8ball") {
        item.dataset.detailNote = modeDetailNote;
      }
    } else {
      const txt = document.createElement("span");
      txt.innerHTML = `<strong>${escapeHtml(actorName)}</strong> · Fehlstoss <span class="log-foul-note">(0 Kugeln · Wechsel)</span>`;
      left.append(txt);
    }

    const actions = document.createElement("div");
    actions.className = "log-item-actions";

    const singleEditable = group.length === 1 && primary.type !== "miss" && primary.gameMode !== "8ball";
    if (singleEditable) {
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "log-icon-btn";
      editBtn.textContent = "✎";
      editBtn.title = "Eintrag korrigieren";
      editBtn.addEventListener("click", () => {
        editingEventId = editingEventId === primary.id ? null : primary.id;
        renderEventLog();
      });
      actions.append(editBtn);
    }

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "log-icon-btn";
    removeBtn.textContent = "×";
    removeBtn.title = "Zug loeschen";
    removeBtn.addEventListener("click", () => {
      const idsToDrop = new Set(group.map((e) => e.id));
      events = events.filter((candidate) => !idsToDrop.has(candidate.id));
      if (editingEventId && idsToDrop.has(editingEventId)) editingEventId = null;
      if (gameMode !== "8ball") sortDisplayByScore();
      saveState();
      pushMatchState();
      render();
    });
    actions.append(removeBtn);

    // A camera-locked match is edited by undo + replay; in Manual Mode inline log edits stay enabled!
    if (socketConnected && lockedRack && cameraEnabled && !lockedRack.manual) actions.replaceChildren();
    topRow.append(left, actions);

    const metaRow = document.createElement("div");
    metaRow.className = "log-item-meta";
    const parts = [formatTime(primary.timestamp)];
    const pockets = [...new Set(group.map((e) => e.pocketLabel).filter(Boolean))];
    if (pockets.length > 0) parts.push(pockets.join(", "));
    if (group.some((e) => e.source === "camera")) parts.push("CAM");
    metaRow.textContent = parts.join(" · ");

    item.append(topRow);
    if (item.dataset.detailNote) {
      const detailEl = document.createElement("div");
      detailEl.className = "log-item-detail";
      detailEl.textContent = item.dataset.detailNote;
      item.append(detailEl);
    }
    item.append(metaRow);

    if (singleEditable && editingEventId === primary.id && primary.gameMode !== "8ball") {
      const ev = primary;
      const editor = document.createElement("div");
      editor.className = "log-inline-editor";

      const playerSelect = document.createElement("select");
      playerSelect.className = "log-select";
      getOrderedTurnPlayers().forEach((p) => {
        const opt = document.createElement("option");
        opt.value = String(p.id);
        opt.textContent = p.name;
        if (p.id === ev.playerId) opt.selected = true;
        playerSelect.append(opt);
      });

      const ballSelect = document.createElement("select");
      ballSelect.className = "log-select";
      const foulOpt = document.createElement("option");
      foulOpt.value = "foul:white";
      foulOpt.textContent = `Foul (${getFoulPenalty()})`;
      if (ev.type === "foul") foulOpt.selected = true;
      ballSelect.append(foulOpt);

      const editBallKeys = [...POT_BALL_KEYS];
      if (ev.type === "pot" && ev.ball && BALL_META[ev.ball] && !editBallKeys.includes(ev.ball)) {
        editBallKeys.unshift(ev.ball);
      }
      editBallKeys.forEach((key) => {
        const m = BALL_META[key];
        const opt = document.createElement("option");
        opt.value = `pot:${key}`;
        opt.textContent = `${m.label} (+${m.points})`;
        if (ev.type === "pot" && ev.ball === key) opt.selected = true;
        ballSelect.append(opt);
      });

      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "log-save-btn";
      saveBtn.textContent = "OK";
      saveBtn.addEventListener("click", () => {
        const [newType, newBall] = ballSelect.value.split(":");
        ev.playerId = Number(playerSelect.value);
        ev.type = newType;
        ev.ball = newBall;
        ev.pottedBalls = newBall ? [newBall] : [];
        editingEventId = null;
        sortDisplayByScore();
        saveState();
        pushMatchState();
        render();
      });

      editor.append(playerSelect, ballSelect, saveBtn);
      item.append(editor);
    }

    logListEl.append(item);
  });
}

function updateLimitState() {
  const atLimit = players.length >= MAX_PLAYERS;
  input.disabled = atLimit;
  form.querySelector("button[type='submit']").disabled = atLimit;
  input.placeholder = atLimit ? "Maximal 20 Spieler erreicht" : "Spielername";
  countEl.textContent = `${players.length}/${MAX_PLAYERS}`;
}

function maybeCelebrateNewEvent() {
  const latest = events[0];
  if (!latest || !latest.id || latest.id === lastCelebratedEventId) return;
  lastCelebratedEventId = latest.id;

  const is8Ball = (latest.gameMode || gameMode) === "8ball";
  const targetCard = is8Ball
    ? pool8TeamsEl?.querySelector(`[data-team-idx="${latest.playerId}"]`)
    : listEl?.querySelector(`[data-player-id="${latest.playerId}"]`);

  const ballKey = latest.ball || "";
  const meta = BALL_META[ballKey];
  const br = computeActiveBreak(latest.playerId);

  if (latest.type === "pot") {
    const isSnookerBlack = !is8Ball && ballKey === "black";
    const isPool8Win = is8Ball && ballKey === "eight_8" && pool8State.winnerTeamIdx === latest.playerId;
    const isBigBreak = gameMode === "snooker" && br.pts >= 15 && br.pts - (meta?.points ?? 1) < 15;

    if (isSnookerBlack || isPool8Win || isBigBreak) {
      playVictoryChord();
      triggerConfettiBurst(20);
    } else {
      playPotChime(meta?.points ?? 1, br.count);
    }

    if (targetCard) {
      const pulse = BALL_PULSE_COLORS[ballKey] || "rgba(49, 210, 124, 0.65)";
      targetCard.style.setProperty("--pulse-color", pulse);
      targetCard.classList.add("is-event-pulse");
      const scoreVal = targetCard.querySelector(".score-value");
      if (scoreVal) scoreVal.classList.add("is-score-pop");

      const delta = document.createElement("span");
      delta.className = `floating-delta${ballKey === "black" || ballKey === "eight_8" ? " is-black" : ""}`;
      if (BALL_DELTA_BG[ballKey]) delta.style.setProperty("--delta-bg", BALL_DELTA_BG[ballKey]);
      delta.textContent = is8Ball
        ? `${meta?.label || ballKey}`
        : `+${gameMode === "pyramid" ? 1 : (meta?.points ?? 1)} ${meta?.label || ""}`.trim();
      targetCard.append(delta);
      setTimeout(() => delta.remove(), 1450);
    }
  } else if (latest.type === "foul") {
    playFoulBuzz();
    if (targetCard) {
      targetCard.style.setProperty("--pulse-color", BALL_PULSE_COLORS.white);
      targetCard.classList.add("is-event-pulse");
      const delta = document.createElement("span");
      delta.className = "floating-delta is-foul";
      const foulPts = getEventPoints(latest);
      delta.textContent = is8Ball
        ? "FOUL!"
        : foulPts >= 0
          ? `${foulPts > 0 ? "+" : ""}${foulPts} (Foul)`
          : `FOUL ${foulPts}`;
      targetCard.append(delta);
      setTimeout(() => delta.remove(), 1450);
    }
  } else if (latest.type === "miss") {
    playMissTap();
  }
}

function renderFullscreenScorebug() {
  if (!camFullscreenOpen || !fsScorebugEl) return;
  fsScorebugEl.replaceChildren();
  const modePill = document.createElement("span");
  modePill.className = "fs-bug-mode";
  modePill.textContent = gameMode === "8ball" ? "8-BALL" : gameMode === "pyramid" ? "PYRAMIDE" : "SNOOKER";
  fsScorebugEl.append(modePill);

  if (gameMode === "8ball") {
    pool8State.teams.forEach((team, idx) => {
      const chip = document.createElement("span");
      const isAct = pool8State.activeTeamIdx === idx && pool8State.winnerTeamIdx === null;
      chip.className = `fs-bug-player${isAct ? " is-active" : ""}`;
      const left = team.group ? `${countPool8Remaining(team.group)} uebrig` : "offen";
      chip.innerHTML = `${isAct ? "● " : ""}${escapeHtml(team.name)} <span class="fs-bug-score">${team.wins}</span> <span class="fs-bug-break">(${left})</span>`;
      fsScorebugEl.append(chip);
    });
    return;
  }

  const scores = computeScores();
  const ordered = displayOrder.map((pid) => getPlayerById(pid)).filter(Boolean);
  const shown = ordered.slice(0, 3);
  if (activePlayerId && !shown.some((p) => p.id === activePlayerId)) {
    const act = getPlayerById(activePlayerId);
    if (act) shown.push(act);
  }
  shown.forEach((p) => {
    const isAct = p.id === activePlayerId;
    const chip = document.createElement("span");
    chip.className = `fs-bug-player${isAct ? " is-active" : ""}`;
    const br = isAct ? computeActiveBreak(p.id) : { pts: 0, count: 0 };
    const brHtml =
      isAct && ((gameMode === "snooker" && br.pts >= 2) || (gameMode === "pyramid" && br.count >= 2))
        ? ` <span class="fs-bug-break">🔥 ${gameMode === "snooker" ? br.pts : br.count}</span>`
        : "";
    chip.innerHTML = `${isAct ? "● " : ""}${escapeHtml(p.name)} <span class="fs-bug-score">${scores.get(p.id) ?? 0}</span>${brHtml}`;
    fsScorebugEl.append(chip);
  });
  if (gameMode === "snooker") {
    const target = getSnookerTargetInfo();
    const tgtEl = document.createElement("span");
    tgtEl.className = "fs-bug-break";
    tgtEl.textContent = `· ${target.label}`;
    fsScorebugEl.append(tgtEl);
  }
}

function openCamFullscreen() {
  if (!camFullscreenEl || !fsImgEl) return;
  camFullscreenOpen = true;
  camFullscreenEl.hidden = false;
  fsImgEl.src = getStreamUrl(previewView);
  if (fsViewToggleBtn) {
    fsViewToggleBtn.textContent = previewView === "warped" ? "Kamerabild" : "Draufsicht";
  }
  renderViewerBadges();
  renderFullscreenScorebug();
  if (camFullscreenEl.requestFullscreen) {
    camFullscreenEl.requestFullscreen().catch(() => {});
  }
}

function closeCamFullscreen() {
  if (!camFullscreenEl) return;
  camFullscreenOpen = false;
  camFullscreenEl.hidden = true;
  if (fsImgEl) fsImgEl.removeAttribute("src");
  if (document.fullscreenElement === camFullscreenEl && document.exitFullscreen) {
    document.exitFullscreen().catch(() => {});
  }
}

function render() {
  renderViewerBadges();
  renderRack();
  renderGameModeChrome();
  renderModeControls();
  renderTurnBanner();

  if (gameMode === "8ball") {
    renderPool8Board();
  } else {
    syncDisplayOrderIds();
    // FLIP animation: measure previous vertical positions before DOM reorder
    const prevTops = new Map();
    listEl.querySelectorAll("[data-player-id]").forEach((el) => {
      prevTops.set(el.dataset.playerId, el.getBoundingClientRect().top);
    });

    const scores = computeScores();
    listEl.replaceChildren();
    displayOrder.forEach((pid, index) => {
      const player = getPlayerById(pid);
      if (!player) return;
      listEl.append(renderPlayerCard(player, index, scores.get(pid) ?? 0));
    });

    if (prevTops.size > 0) {
      listEl.querySelectorAll("[data-player-id]").forEach((el) => {
        const oldTop = prevTops.get(el.dataset.playerId);
        if (oldTop === undefined) return;
        const newTop = el.getBoundingClientRect().top;
        const dy = oldTop - newTop;
        if (Math.abs(dy) > 2) {
          el.style.transition = "none";
          el.style.transform = `translateY(${dy}px)`;
          if (dy > 6) el.classList.add("is-overtaking");
          requestAnimationFrame(() => {
            el.style.transition = "transform 460ms cubic-bezier(0.22, 1, 0.36, 1)";
            el.style.transform = "translateY(0)";
          });
          setTimeout(() => {
            el.style.transition = "";
            el.style.transform = "";
            el.classList.remove("is-overtaking");
          }, 560);
        }
      });
    }

    emptyStateEl.hidden = players.length > 0;
    updateLimitState();
  }

  renderEventLog();
  renderFullscreenScorebug();
  maybeCelebrateNewEvent();
}

// ---------- Vision WebSocket Sync ----------

function setVisionHealth(level, message) {
  visionHealthPill.dataset.level = level;
  visionHealthText.textContent = message;
}

function updateSyncUi() {
  renderRack();
  if (socketConnected) {
    syncBadgeEl.textContent = visionBackendLabel ? `Live · ${visionBackendLabel}` : "Live";
    syncBadgeEl.className = "sync-badge is-live";
    visionToggleBtn.textContent = "Trennen";
    visionHintEl.textContent = visionBackendLabel
      ? `Verbunden (${visionBackendLabel})! Spielmodus, Kugeln & Team/Spielerwechsel laufen live.`
      : "Verbunden! Spielmodus, Kugeln & Wechsel werden live gebucht.";
  } else {
    visionBackendLabel = "";
    syncBadgeEl.textContent = shouldAutoReconnect ? "Verbinde …" : "Aus";
    syncBadgeEl.className = "sync-badge";
    visionToggleBtn.textContent = shouldAutoReconnect ? "Abbrechen" : "Verbinden";
    if (!shouldAutoReconnect) {
      setVisionHealth("idle", "Kamera getrennt (Manuell)");
      visionHintEl.textContent =
        "Verbindet lokal automatisch mit dem Vision-Tracker fuer automatische Punktebuchung.";
    }
  }
}

async function fetchVisionDetectorInfo() {
  if (isViewerMode) {
    const base = getViewerHttpBase();
    if (!base) return;
    try {
      const res = await fetch(`${base}/api/viewer/state`, { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      if (typeof data?.viewers === "number") viewerCount = data.viewers;
      if (typeof data?.match_live === "boolean") viewerMatchLive = data.match_live;
      if (typeof data?.camera_enabled === "boolean") cameraEnabled = data.camera_enabled;
      if (data?.game_mode) autoModeReport = data.game_mode;
      if (typeof data?.paused === "boolean") cameraPaused = data.paused;
      renderViewerBadges();
      updatePreviewStream();
      renderRack();
    } catch {
      // Offline in viewer mode
    }
    return;
  }
  try {
    const res = await fetch(`${getVisionHttpBase()}/api/state`);
    if (!res.ok) return;
    const data = await res.json();
    const backend = data?.detector?.backend || "";
    const gm = data?.game_mode?.active || "";
    const detName = backend.startsWith("yolo") ? "YOLO" : backend ? "OpenCV" : "";
    const gmMap = { snooker: "Snooker", "8ball": "8-Ball", pyramid: "Pyramide" };
    visionBackendLabel = [detName, gmMap[gm]].filter(Boolean).join(" · ");
    if (typeof data?.paused === "boolean") {
      cameraPaused = data.paused;
      renderPauseButton();
    }
    if (data?.game_mode) {
      autoModeReport = data.game_mode;
      renderRack();
    }
    if (typeof data?.review === "string") {
      serverReview = data.review;
      renderRack();
    }
    updateSyncUi();
  } catch {
    // Ignore optional metadata errors
  }
}

let autoCamWasLive = false;
async function autoShowLiveCamera() {
  if (isViewerMode) return;
  try {
    const res = await fetch(`${getVisionHttpBase()}/api/state`, { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    const live = data?.mode === "stream" && !data?.last_error && data?.camera_enabled !== false;
    if (live && !autoCamWasLive) {
      cameraEnabled = true;
      previewOpen = true;
      renderCameraModeSwitch();
      updatePreviewStream();
    }
    autoCamWasLive = live;
  } catch {
    autoCamWasLive = false;
  }
}
if (typeof window !== "undefined") {
  setTimeout(autoShowLiveCamera, 1500);
  setInterval(autoShowLiveCamera, 4000);
}

let signalTimer;
function clearPlaySignal() {
  awaitingReady = false;
  clearTimeout(signalTimer);
  playSignalEl.hidden = true;
}

function showPlaySignal(signal, message) {
  clearTimeout(signalTimer);
  if (!socketConnected || !cameraEnabled || (isViewerMode && !viewerMatchLive)) return clearPlaySignal();
  if (!["stop", "wait", "hold", "go"].includes(signal)) return;
  if (signal === "go") {
    if (awaitingReady && readySound) {
      const ctx = ensureAudioContext();
      if (ctx) {
        playTone(ctx, 660, 0, .11, { gain: .09 });
        playTone(ctx, 880, .10, .15, { gain: .09 });
      }
    }
    awaitingReady = false;
    const player = activePlayerNameEl.textContent.trim();
    message = player && player !== "—" ? `Frei · ${player}` : "Frei";
  }
  playSignalEl.dataset.signal = signal;
  if (playSignalText.textContent !== message) playSignalText.textContent = message;
  playSignalEl.hidden = false;
  signalTimer = setTimeout(() => {
    playSignalEl.dataset.signal = "stop";
    awaitingReady = false;
    playSignalText.textContent = "Kein aktuelles Kamerabild";
  }, 2200);
}

const recordStatus = document.querySelector("[data-record-status]");
let recordTimer;
function showRecording(msg) {
  if (!recordStatus || isViewerMode) return;
  clearTimeout(recordTimer);
  const s = msg.seconds || 0;
  const duration = Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
  const active = msg.state === "recording";
  recordStatus.hidden = false;
  recordStatus.dataset.state = msg.state;
  recordStatus.textContent = [
    active ? "REC " + duration : msg.message,
    msg.frames && !active ? duration : "",
    msg.photos ? msg.photos + " Fotos" : "",
    msg.warning,
  ].filter(Boolean).join(" · ");
  if (["done", "warning", "error"].includes(msg.state)) {
    recordTimer = setTimeout(() => { recordStatus.hidden = true; }, msg.state === "done" ? 8000 : 30000);
  } else {
    recordTimer = setTimeout(() => {
      recordStatus.dataset.state = "error";
      recordStatus.textContent = "Aufnahmestatus fehlt · am PC prüfen";
    }, 5500);
  }
}

function handleVisionEvent(msg) {
  if (msg.type === "recording") return showRecording(msg);
  if (msg?.type === "play_signal") {
    showPlaySignal(msg.signal, msg.message);
    return;
  }
  if (!msg || !msg.type || msg.type === "pong") return;

  if (msg.type === "viewer_count" && typeof msg.count === "number") {
    viewerCount = msg.count;
    renderViewerBadges();
    return;
  }

  if (msg.type === "live_status") {
    if (isViewerMode) {
      viewerMatchLive = Boolean(msg.match_live);
      if (typeof msg.camera_enabled === "boolean") cameraEnabled = msg.camera_enabled;
      if (typeof msg.viewer_count === "number") viewerCount = msg.viewer_count;
      setVisionHealth(
        viewerMatchLive ? "ok" : "idle",
        viewerMatchLive
          ? cameraEnabled
            ? "Live verbunden (Nur Ansicht)"
            : "Live verbunden (Manuell · ohne Kamera)"
          : "Aktuell laeuft kein Spiel"
      );
      renderViewerBadges();
      updatePreviewStream();
    }
    return;
  }

  if (msg.type === "viewer_rejected") return;

  if (msg.type === "match_state") {
    applyRemoteMatchState(msg);
    return;
  }

  if (msg.type === "pause_state") {
    if (msg.is_foul) {
      shotIndicatorEl.hidden = true;
      if (!playSignalEl.hidden) showPlaySignal("hold", "Pause");
    }
    cameraPaused = Boolean(msg.is_foul);
    if (!cameraPaused) serverReview = "";
    renderPauseButton();
    renderRack();
    return;
  }

  if (msg.type === "game_mode" && msg.game_mode) {
    autoModeReport = { selected: "auto", active: msg.game_mode, auto_detected: true, reason: msg.message || "" };
    setGameMode(msg.game_mode, { fromCamera: true, reason: msg.message || "" });
    fetchVisionDetectorInfo();
    return;
  }

  if (msg.type === "health" && msg.health) {
    if (!isViewerMode && !cameraEnabled) {
      setVisionHealth("ok", "Manueller Modus (Online-Sync aktiv)");
    } else {
      setVisionHealth(msg.health.level || "ok", msg.health.message || "Kamera aktiv");
    }
    return;
  }

  if (msg.type === "status" && msg.message) {
    visionHintEl.textContent = msg.message;
    if (!lockedRack && msg.message.includes("Kein Spiel erkannt")) {
      autoModeReport = { selected: "auto", active: gameMode, auto_detected: false, reason: msg.message };
      renderRack();
    }
    return;
  }

  // Scoring belongs to the server. Vision events are only UI feedback.
  if (msg.type === "shot_started") {
    if (playSignalEl.hidden) shotIndicatorEl.hidden = false;
    else showPlaySignal("stop", "Kugeln ausrollen lassen");
  }
  if (msg.type === "shot_ended" || msg.type === "shot_cancelled") {
    shotIndicatorEl.hidden = true;
    awaitingReady = msg.type === "shot_ended";
    if (msg.requires_review) {
      cameraNotes.unshift(new Date().toLocaleTimeString("de-DE") + " · " + msg.message);
      cameraNotes.length = Math.min(cameraNotes.length, 3);
      renderEventLog();
    }
    const tone = msg.type === "shot_cancelled" ? "warning" : msg.foul_occurred ? "danger" : "ok";
    showLiveToast(msg.message, tone);
    scheduleSort();
  }
  if (msg.type === "ball_respotted") showLiveToast(msg.message, "ok");
}

function stopPingTimer() {
  if (pingTimer) {
    clearInterval(pingTimer);
    pingTimer = null;
  }
}

async function resolveViewerEndpointAndConnect(silent = false) {
  clearTimeout(endpointPollTimer);
  const explicit = getExplicitViewerHttpBase();
  if (explicit) {
    resolvedViewerBase = explicit;
    connectVisionSocket(silent);
    return;
  }

  try {
    const res = await fetch("/api/live-endpoint", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      if (data?.online && typeof data?.url === "string" && data.url.startsWith("https://")) {
        resolvedViewerBase = data.url.replace(/\/+$/, "");
        connectVisionSocket(silent);
        return;
      }
    }
  } catch {
    // Endpoint offline or unreachable
  }

  resolvedViewerBase = null;
  socketConnected = false;
  viewerMatchLive = false;
  setVisionHealth("idle", "Aktuell laeuft kein Spiel");
  renderViewerBadges();
  updatePreviewStream();
  if (shouldAutoReconnect) {
    endpointPollTimer = setTimeout(() => resolveViewerEndpointAndConnect(true), 6000);
  }
}

function connectVisionSocket(silent = false) {
  clearTimeout(reconnectTimer);
  clearTimeout(endpointPollTimer);
  stopPingTimer();
  if (socket) {
    try {
      socket.close();
    } catch {
      // Ignore
    }
    socket = null;
  }

  const url = isViewerMode
    ? getDefaultVisionWsUrl()
    : (visionUrlInput?.value || getDefaultVisionWsUrl()).trim();
  if (isViewerMode && !url) {
    resolveViewerEndpointAndConnect(silent);
    return;
  }
  if (!isViewerMode) saveState();

  try {
    socket = new WebSocket(url);
  } catch {
    if (!silent) setVisionHealth("error", "Ungueltige WebSocket-URL");
    return;
  }

  if (!silent) setVisionHealth("warning", isViewerMode ? "Pruefe Live-Status …" : "Verbinde mit Vision-Tracker …");
  updateSyncUi();

  socket.addEventListener("open", () => {
    socketConnected = true;
    if (!isViewerMode && !cameraEnabled) {
      setVisionHealth("ok", "Manueller Modus (Online-Sync aktiv)");
    } else {
      setVisionHealth("ok", isViewerMode ? "Verbunden (Nur Ansicht)" : "Kamera-Sync verbunden");
    }
    renderViewerBadges();
    updateSyncUi();
    fetchVisionDetectorInfo();
    if (previewOpen) updatePreviewStream();

    stopPingTimer();
    pingTimer = setInterval(() => {
      if (socket && socket.readyState === WebSocket.OPEN) {
        try {
          socket.send(JSON.stringify({ action: "ping" }));
        } catch {
          // Ignore
        }
      }
    }, 15000);
  });

  socket.addEventListener("message", (event) => {
    try {
      const parsed = JSON.parse(event.data);
      handleVisionEvent(parsed);
    } catch {
      // Ignore
    }
  });

  socket.addEventListener("close", () => {
    socketConnected = false;
    if (isViewerMode) viewerMatchLive = false;
    stopPingTimer();
    shotIndicatorEl.hidden = true;
    renderViewerBadges();
    updateSyncUi();
    if (isViewerMode && previewOpen) updatePreviewStream();
    if (shouldAutoReconnect) {
      if (!silent) {
        setVisionHealth(
          isViewerMode ? "idle" : "warning",
          isViewerMode ? "Aktuell laeuft kein Spiel" : "Verbindung getrennt – verbinde neu …"
        );
      }
      if (isViewerMode) {
        reconnectTimer = setTimeout(() => resolveViewerEndpointAndConnect(true), 5000);
      } else {
        reconnectTimer = setTimeout(() => connectVisionSocket(silent), 2500);
      }
    }
  });

  socket.addEventListener("error", () => {
    socketConnected = false;
    if (isViewerMode) viewerMatchLive = false;
    renderViewerBadges();
    if (!silent) {
      setVisionHealth(
        isViewerMode ? "idle" : "error",
        isViewerMode ? "Aktuell laeuft kein Spiel" : "Vision-Server nicht erreichbar"
      );
    }
  });
}

function disconnectVisionSocket() {
  shouldAutoReconnect = false;
  userExplicitlyDisconnected = true;
  clearTimeout(reconnectTimer);
  stopPingTimer();
  if (socket) {
    try {
      socket.close();
    } catch {
      // Ignore
    }
    socket = null;
  }
  socketConnected = false;
  shotIndicatorEl.hidden = true;
  saveState();
  updateSyncUi();
}

function updatePreviewStream() {
  if (!previewBodyEl || !previewImgEl || !previewToggleBtn) return;
  const allowCameraStream = cameraEnabled && (!isViewerMode || (socketConnected && viewerMatchLive));
  previewBodyEl.hidden = !previewOpen;
  previewToggleBtn.textContent = previewOpen ? "Ausblenden" : "Einblenden";
  previewToggleBtn.setAttribute("aria-expanded", String(previewOpen));
  if (previewViewToggleBtn) {
    previewViewToggleBtn.hidden = !previewOpen || !allowCameraStream;
    previewViewToggleBtn.textContent = previewView === "warped" ? "Kamerabild" : "Draufsicht";
  }
  if (previewFullscreenBtn) {
    previewFullscreenBtn.hidden = !previewOpen || !allowCameraStream;
  }

  const showOffline = isViewerMode && !allowCameraStream;
  if (previewOfflineEl) previewOfflineEl.hidden = !showOffline;

  if (previewOpen && allowCameraStream) {
    const streamUrl = getStreamUrl(previewView);
    previewImgEl.hidden = false;
    previewImgEl.src = streamUrl;
    if (camFullscreenOpen && fsImgEl) {
      fsImgEl.src = streamUrl;
    }
    if (previewCaptionEl) {
      previewCaptionEl.textContent =
        previewView === "warped"
          ? "2D-Draufsicht mit Kugelerkennung & Taschen (Klick = Vollbild)"
          : "Live-Kamerabild (Tisch-Crop · Klick = Vollbild)";
    }
  } else {
    previewImgEl.hidden = showOffline;
    previewImgEl.removeAttribute("src");
  }
}

// ---------- Event Listeners ----------

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const name = input.value.trim();

  if (!name) {
    setError("Bitte gib einen Spielernamen ein.");
    input.focus();
    return;
  }

  if (players.length >= MAX_PLAYERS) {
    setError("Es koennen maximal 20 Spieler teilnehmen.");
    return;
  }

  setError();
  addPlayer(name);
  input.value = "";
  input.focus();
});

gameModeBtns.forEach((btn) => {
  btn.addEventListener("click", () => setGameMode(btn.dataset.gameModeBtn));
});

camModeBtns.forEach((btn) => {
  btn.addEventListener("click", () => setCameraEnabledMode(btn.dataset.camModeBtn === "camera"));
});

teamNameInputs.forEach((inp) => {
  inp.addEventListener("change", () => {
    const idx = Number(inp.dataset.teamNameInput);
    const val = inp.value.trim() || `Team ${idx + 1}`;
    inp.value = val;
    if (pool8State.teams[idx]) {
      pool8State.teams[idx].name = val;
      saveState();
      pushMatchState();
      render();
    }
  });
});

respotDismissBtn?.addEventListener("click", () => {
  snookerState.pendingRespots = [];
  if (lockedRack && socketConnected) {
    sendCommand("respot_confirm");
    render();
    return;
  }
  saveState();
  pushMatchState();
  render();
});

snookerTargetPillEl?.addEventListener("click", () => {
  if (lockedRack && socketConnected) return;
  if (gameMode === "snooker" && snookerState.expected === "endgame" && snookerState.endgameIdx < ENDGAME_ORDER.length - 1) {
    snookerState.endgameIdx += 1;
    saveState();
    pushMatchState();
    render();
    const nextLbl = BALL_META[ENDGAME_ORDER[snookerState.endgameIdx]]?.label || "";
    showLiveToast(`Endspiel-Ziel weiter auf ${nextLbl} gesetzt`, "warning");
  }
});

winnerReplayBtn?.addEventListener("click", () => {
  const info = getCurrentFrameWinnerInfo();
  if (info) openChampionOverlay(info, { celebrate: true });
});
winnerNextBtn?.addEventListener("click", resetFrame);
championNewGameBtn?.addEventListener("click", resetFrame);
championCloseEls.forEach((el) => {
  el.addEventListener("click", closeChampionOverlay);
});

pool8SeriesScoreEl?.addEventListener("click", () => {
  if (isViewerMode || gameMode !== "8ball") return;
  const [t1, t2] = pool8State.teams;
  if (t1.wins === 0 && t2.wins === 0) return;
  t1.wins = 0;
  t2.wins = 0;
  saveState();
  pushMatchState();
  render();
  showLiveToast("8-Ball Satzstand auf 0 : 0 zurueckgesetzt", "warning");
});
if (pool8SeriesScoreEl) {
  pool8SeriesScoreEl.style.cursor = "pointer";
  pool8SeriesScoreEl.title = "Klicken, um Satzstand auf 0 : 0 zurueckzusetzen";
}

sidebarToggleBtn?.addEventListener("click", () => setSidebarCollapsed(!sidebarCollapsed));
sidebarCollapseBtn?.addEventListener("click", () => setSidebarCollapsed(true));

quickModeToggleBtn?.addEventListener("click", () => {
  setFoulMode(foulMode === "easy" ? "hard" : "easy");
});

modeButtons.forEach((btn) => {
  btn.addEventListener("click", () => setFoulMode(btn.dataset.foulMode));
});

pauseCameraBtn?.addEventListener("click", toggleCameraPause);
readySoundBtn.addEventListener("click", () => {
  readySound = !readySound;
  saveState();
  renderSoundButton();
});
soundToggleBtn?.addEventListener("click", () => {
  soundEnabled = !soundEnabled;
  saveState();
  renderSoundButton();
  if (soundEnabled) playPotChime(5, 2);
});
window.addEventListener("pointerdown", () => {
  ensureAudioContext();
}, { passive: true });
undoTurnBtn.addEventListener("click", undoLastTurn);
nextPlayerBtn.addEventListener("click", () => advanceTurn(true));
resetMatchBtn.addEventListener("click", resetFrame);

visionToggleBtn.addEventListener("click", () => {
  if (socketConnected || shouldAutoReconnect) {
    disconnectVisionSocket();
  } else {
    userExplicitlyDisconnected = false;
    shouldAutoReconnect = true;
    saveState();
    connectVisionSocket(false);
  }
});

previewToggleBtn?.addEventListener("click", () => {
  previewOpen = !previewOpen;
  saveState();
  updatePreviewStream();
});

previewViewToggleBtn?.addEventListener("click", () => {
  previewView = previewView === "warped" ? "raw" : "warped";
  if (!isViewerMode) saveState();
  updatePreviewStream();
  if (fsViewToggleBtn) {
    fsViewToggleBtn.textContent = previewView === "warped" ? "Kamerabild" : "Draufsicht";
  }
});

previewFullscreenBtn?.addEventListener("click", openCamFullscreen);
previewFrameEl?.addEventListener("click", () => {
  if (previewOpen && cameraEnabled && (!isViewerMode || (socketConnected && viewerMatchLive))) {
    openCamFullscreen();
  }
});
fsCloseBtn?.addEventListener("click", closeCamFullscreen);
fsViewToggleBtn?.addEventListener("click", () => {
  previewView = previewView === "warped" ? "raw" : "warped";
  if (!isViewerMode) saveState();
  updatePreviewStream();
  fsViewToggleBtn.textContent = previewView === "warped" ? "Kamerabild" : "Draufsicht";
});
document.addEventListener("fullscreenchange", () => {
  if (camFullscreenOpen && !document.fullscreenElement && camFullscreenEl && !camFullscreenEl.hidden) {
    closeCamFullscreen();
  }
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") {
    if (camFullscreenOpen) closeCamFullscreen();
    if (championOverlayOpen) closeChampionOverlay();
  }
});

previewAutoDetectBtn?.addEventListener("click", async () => {
  if (isViewerMode) return;
  const base = getVisionHttpBase();
  try {
    const res = await fetch(`${base}/api/auto-detect`, { method: "POST" });
    const report = await res.json();
    showLiveToast(report.detail || report.message || "Auto-Detect abgeschlossen", report.status === "ok" ? "ok" : "warning");
  } catch {
    showLiveToast("Vision-Server nicht erreichbar fuer Auto-Detect", "danger");
  }
});

// Initialize
if (isViewerMode) {
  document.body.classList.add("is-viewer-mode", "is-viewer-idle");
  previewOpen = true;
  if (logSubtitleEl) logSubtitleEl.textContent = "Live-Spielverlauf direkt vom Tisch (Zuschauer-Ansicht).";
  if (headerLeadEl) {
    headerLeadEl.textContent = "Live-Zuschaueransicht direkt aus dem Wohnzimmer – Punktestand, Break & Kamera in Echtzeit.";
  }
  renderViewerBadges();
  render();
  updateSyncUi();
  updatePreviewStream();
  shouldAutoReconnect = true;
  resolveViewerEndpointAndConnect(false);
} else {
  loadState();
  setSidebarCollapsed(sidebarCollapsed);
  renderViewerBadges();
  render();
  updateSyncUi();
  updatePreviewStream();

  if (isLocalEnvironment() && !userExplicitlyDisconnected) {
    shouldAutoReconnect = true;
    connectVisionSocket(true);
  }
}
