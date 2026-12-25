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
const winnerNextBtn = document.querySelector("[data-winner-next]");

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
const shotIndicatorEl = document.querySelector("[data-shot-indicator]");
const pauseCameraBtn = document.querySelector("[data-pause-camera]");
const undoTurnBtn = document.querySelector("[data-undo-turn]");
const nextPlayerBtn = document.querySelector("[data-next-player]");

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
const previewBodyEl = document.querySelector("[data-preview-body]");
const previewImgEl = document.querySelector("[data-preview-img]");
const previewCaptionEl = document.querySelector("[data-preview-caption]");
const previewAutoDetectBtn = document.querySelector("[data-preview-autodetect]");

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
let activeCameraShot = null; // { shotId, turnId, shooterId, prevActivePlayerId, potted: [...] }
let visionBackendLabel = "";
let cameraPaused = false;
const clientId = `cli_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function makeId(prefix) {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

function isLocalEnvironment() {
  const host = window.location.hostname || "";
  if (!host) return false;
  return (
    host === "localhost" ||
    host === "127.0.0.1" ||
    host.startsWith("192.168.") ||
    host.startsWith("10.") ||
    host.endsWith(".local") ||
    !host.includes(".")
  );
}

function getDefaultVisionWsUrl() {
  const host = window.location.hostname;
  if (!host || host === "localhost" || host === "127.0.0.1") {
    return "ws://127.0.0.1:8765/ws";
  }
  if (isLocalEnvironment()) {
    return `ws://${host}:8765/ws`;
  }
  return "ws://127.0.0.1:8765/ws";
}

function getVisionHttpBase() {
  const raw = (visionUrlInput?.value || getDefaultVisionWsUrl()).trim();
  try {
    const parsed = new URL(raw);
    const proto = parsed.protocol === "wss:" ? "https:" : "http:";
    return `${proto}//${parsed.host}`;
  } catch {
    return "http://127.0.0.1:8765";
  }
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
    snookerState,
    pool8State,
  };
}

function pushMatchState({ resetRack = false, shotId = null } = {}) {
  if (!socket || !socketConnected || socket.readyState !== WebSocket.OPEN) return;
  try {
    socket.send(
      JSON.stringify({
        action: "sync_match",
        sender_id: clientId,
        reset_rack: resetRack,
        shot_id: shotId,
        state: getSharedMatchPayload(),
      })
    );
  } catch {
    // Ignore transient send errors
  }
}

function applyRemoteMatchState(msg) {
  if (!msg || !msg.state || msg.sender_id === clientId) return;
  const st = msg.state;
  const serverHasData =
    (Array.isArray(st.players) && st.players.length > 0) ||
    (Array.isArray(st.events) && st.events.length > 0) ||
    Boolean(st.pool8State && (st.pool8State.pottedBalls?.length > 0 || st.pool8State.teams?.some((t) => t.wins > 0)));

  if (msg.initial && !serverHasData) {
    if (players.length > 0 || events.length > 0) {
      pushMatchState();
    }
    return;
  }

  if (st.gameMode === "snooker" || st.gameMode === "8ball" || st.gameMode === "pyramid") {
    gameMode = st.gameMode;
  }
  if (Array.isArray(st.players)) players = st.players;
  if (Array.isArray(st.events)) events = st.events;
  if (Array.isArray(st.turnHistory)) turnHistory = st.turnHistory;
  if (Array.isArray(st.displayOrder)) displayOrder = st.displayOrder;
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
  saveState();
  render();
  if (msg.reset_rack) {
    showLiveToast("Neues Spiel gestartet – Punkte & Kamera-Rack zurueckgesetzt", "ok");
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
        snookerState,
        pool8State,
        sidebarCollapsed,
        previewOpen,
        previewView,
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
    if (saved.snookerState && typeof saved.snookerState === "object") {
      snookerState = { ...defaultSnookerState(), ...saved.snookerState };
    }
    if (saved.pool8State && typeof saved.pool8State === "object") {
      pool8State = { ...defaultPool8State(), ...saved.pool8State };
    }
    if (typeof saved.sidebarCollapsed === "boolean") sidebarCollapsed = saved.sidebarCollapsed;
    if (typeof saved.previewOpen === "boolean") previewOpen = saved.previewOpen;
    if (saved.previewView === "warped" || saved.previewView === "raw") previewView = saved.previewView;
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
  if (mode !== "snooker" && mode !== "8ball" && mode !== "pyramid") return;
  const changed = gameMode !== mode;
  gameMode = mode;
  activeCameraShot = null;
  saveState();
  render();

  if (!fromCamera) {
    if (socket && socketConnected && socket.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify({ action: "set_game_mode", mode }));
      } catch {
        // Ignore
      }
    }
    pushMatchState();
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

function sortDisplayByScore() {
  const scores = computeScores();
  displayOrder = [...players]
    .sort((a, b) => {
      const sa = scores.get(a.id) ?? 0;
      const sb = scores.get(b.id) ?? 0;
      if (sa !== sb) return sb - sa;
      return a.name.localeCompare(b.name, "de");
    })
    .map((p) => p.id);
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
  clearSortTimer();
  sortTargetTime = Date.now() + SORT_DELAY_MS;
  updateSortStatus();

  sortTimer = setInterval(() => {
    if (Date.now() >= sortTargetTime) {
      clearSortTimer();
      sortDisplayByScore();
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

  // Validate strict Snooker sequence (applies identically in Easy & Hard; only penalty -1 vs -4 differs)
  let foulReason = "";
  if (hasWhite) {
    foulReason = "Weiss gelocht";
  } else if (snookerState.expected === "red") {
    if (colorsPotted.length > 0) {
      foulReason = `Falsche Kugel (${BALL_META[colorsPotted[0].ball]?.label || "Farbe"} statt Rot)`;
    }
  } else if (snookerState.expected === "color") {
    if (redsPotted.length > 0) {
      foulReason = "Falsche Kugel (Rot statt Farbe)";
    } else if (colorsPotted.length > 1) {
      foulReason = "Mehrere Farben gleichzeitig gelocht";
    }
  } else if (snookerState.expected === "endgame") {
    const targetBall = ENDGAME_ORDER[Math.min(snookerState.endgameIdx, ENDGAME_ORDER.length - 1)];
    if (pottedItems.length > 1 || balls[0] !== targetBall) {
      foulReason = `Endspiel-Foul (erwartet: ${BALL_META[targetBall]?.label || targetBall})`;
    }
  }

  if (foulReason) {
    const first = pottedItems[0];
    events.unshift({
      id: first.event_id || makeId("ev"),
      turnId,
      gameMode: "snooker",
      playerId: shooterId,
      type: "foul",
      ball: hasWhite ? "white" : first.ball,
      pocket: first.pocket || null,
      pocketLabel: first.pocketLabel || null,
      note: foulReason,
      source,
      timestamp: first.timestamp || new Date().toISOString(),
    });

    // If a colored ball fell illegally while reds remain, remind players to respot it!
    if (snookerState.redsRemaining > 0 && colorsPotted.length > 0) {
      snookerState.pendingRespots = [...new Set(colorsPotted.map((c) => c.ball))];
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
    showLiveToast(
      `Foul (${getFoulPenalty()}): ${shooterName} · ${foulReason}${switchTurn && nextP ? " → " + nextP.name : ""}`,
      "danger"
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
    snookerState.endgameIdx = Math.min(ENDGAME_ORDER.length, snookerState.endgameIdx + 1);
    const nextTarget =
      snookerState.endgameIdx < ENDGAME_ORDER.length
        ? BALL_META[ENDGAME_ORDER[snookerState.endgameIdx]].label
        : "Frame abgeraeumt!";
    showLiveToast(`${shooterName}: ${colLabel} (+${gained}) → ${nextTarget}`, "ok");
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
    let reason;
    if (ownRemainingBefore > 0) {
      winnerIdx = oppIdx;
      reason = `${curTeam.name} hat die 8 Schwarz zu frueh gelocht (${ownRemainingBefore} eigene uebrig) – direkt verloren!`;
    } else if (hasWhite) {
      winnerIdx = oppIdx;
      reason = `${curTeam.name} hat die 8 zusammen mit Weiss gelocht – direkt verloren!`;
    } else {
      winnerIdx = curIdx;
      reason = `${curTeam.name} locht die 8 Schwarz sauber ein und gewinnt das Rack!`;
    }

    pool8State.winnerTeamIdx = winnerIdx;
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

    showLiveToast(`🏆 ${pool8State.teams[winnerIdx].name} gewinnt!`, winnerIdx === curIdx ? "ok" : "danger");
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
  if (!getPlayerById(playerId)) return;
  activePlayerId = playerId;
  saveState();
  pushMatchState();
  render();
}

function setActivePool8Team(teamIdx) {
  if (teamIdx !== 0 && teamIdx !== 1) return;
  pool8State.activeTeamIdx = teamIdx;
  saveState();
  pushMatchState();
  render();
}

function advanceTurn(recordManual = false) {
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
  if (mode !== "easy" && mode !== "hard") return;
  foulMode = mode;
  if (gameMode !== "8ball") sortDisplayByScore();
  saveState();
  pushMatchState();
  render();
}

function addPlayer(name) {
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
  events = events.filter((ev) => ev.gameMode && ev.gameMode !== gameMode);
  turnHistory = turnHistory.filter((th) => th.gameMode && th.gameMode !== gameMode);
  editingEventId = null;

  if (gameMode === "8ball") {
    pool8State = defaultPool8State(pool8State.teams);
  } else if (gameMode === "snooker") {
    snookerState = defaultSnookerState();
    const ordered = getOrderedTurnPlayers();
    activePlayerId = ordered.length > 0 ? ordered[0].id : null;
    sortDisplayByName();
  } else {
    const ordered = getOrderedTurnPlayers();
    activePlayerId = ordered.length > 0 ? ordered[0].id : null;
    sortDisplayByName();
  }

  saveState();
  pushMatchState({ resetRack: true });
  render();
  showLiveToast("Neues Spiel gestartet – Punkte & Kamera-Rack zurueckgesetzt", "ok");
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
        snookerState.expected === "endgame"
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

  // Snooker Respot Reminder Banner (non-blocking!)
  if (respotBannerEl) {
    if (isSnooker && snookerState.pendingRespots.length > 0) {
      const names = snookerState.pendingRespots.map((b) => BALL_META[b]?.label || b).join(" & ");
      respotTextEl.textContent = `♻️ Bitte ${names} wieder auf den Spot zuruecklegen! (Falls vergessen: einfach weiterspielen)`;
      respotBannerEl.hidden = false;
    } else {
      respotBannerEl.hidden = true;
    }
  }

  // Winner Banner (8-Ball OR 2-Player Pyramid >= 8)
  if (winnerBannerEl) {
    if (is8Ball && pool8State.winnerTeamIdx !== null) {
      const wTeam = pool8State.teams[pool8State.winnerTeamIdx];
      winnerTitleEl.textContent = `🏆 ${wTeam?.name || "Team"} gewinnt das Rack!`;
      winnerReasonEl.textContent = pool8State.winReason || "";
      winnerBannerEl.hidden = false;
    } else if (gameMode === "pyramid" && players.length === 2) {
      const scores = computeScores();
      const winner = players.find((p) => (scores.get(p.id) ?? 0) >= 8);
      if (winner) {
        winnerTitleEl.textContent = `🏆 ${winner.name} gewinnt (8 Kugeln)!`;
        winnerReasonEl.textContent = "Klassisches Pyramide-Rack bei 8 Punkten entschieden.";
        winnerBannerEl.hidden = false;
      } else {
        winnerBannerEl.hidden = true;
      }
    } else {
      winnerBannerEl.hidden = true;
    }
  }
}

function renderModeControls() {
  modeButtons.forEach((btn) => {
    const active = btn.dataset.foulMode === foulMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  if (quickModeToggleBtn) {
    quickModeToggleBtn.textContent = foulMode === "easy" ? "Easy (-1)" : "Hard (-4)";
    quickModeToggleBtn.dataset.mode = foulMode;
  }

  if (foulMode === "easy") {
    modeHintEl.textContent = "Easy Mode: Jedes Foul (Weiss oder falsche Kugel) zaehlt -1.";
    foulGuideEl.textContent = "Aktives Foul: -1 Punkt (Easy Mode).";
  } else {
    modeHintEl.textContent = "Hard Mode: Jedes Foul (Weiss oder falsche Kugel) zaehlt -4.";
    foulGuideEl.textContent = "Aktives Foul: -4 Punkte (Hard Mode).";
  }
}

function renderPauseButton() {
  if (!pauseCameraBtn) return;
  pauseCameraBtn.classList.toggle("is-paused", cameraPaused);
  pauseCameraBtn.setAttribute("aria-pressed", String(cameraPaused));
  pauseCameraBtn.textContent = cameraPaused ? "▶ Weiter (Aktivieren)" : "✋ Pause (Hand)";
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
  if (gameMode === "8ball") {
    turnBannerEl.hidden = false;
    if (turnEyebrowEl) turnEyebrowEl.textContent = "Am Tisch / Team dran";
    const activeTeam = pool8State.teams[pool8State.activeTeamIdx];
    activePlayerNameEl.textContent = activeTeam ? activeTeam.name : "Team 1";
    undoTurnBtn.disabled = turnHistory.length === 0 && events.length === 0;
    nextPlayerBtn.disabled = false;
    nextPlayerBtn.textContent = "Naechstes Team →";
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
  undoTurnBtn.disabled = turnHistory.length === 0 && events.length === 0;
  nextPlayerBtn.disabled = players.length <= 1;
  nextPlayerBtn.textContent = "Naechster →";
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

function renderEventLog() {
  logListEl.replaceChildren();
  const modeEvents = events.filter((ev) => !ev.gameMode || ev.gameMode === gameMode);
  logEmptyEl.hidden = modeEvents.length > 0;

  modeEvents.slice(0, 60).forEach((ev) => {
    const actorName =
      ev.gameMode === "8ball"
        ? ev.teamName || pool8State.teams[ev.playerId]?.name || `Team ${Number(ev.playerId) + 1}`
        : getPlayerById(ev.playerId)?.name || "Spieler";
    const item = document.createElement("article");
    item.className = `log-item is-${ev.type}`;

    const topRow = document.createElement("div");
    topRow.className = "log-item-top";

    const left = document.createElement("div");
    left.className = "log-item-title";

    if (ev.type === "pot") {
      const meta = BALL_META[ev.ball] || BALL_META.red;
      const dot = document.createElement("span");
      dot.className = `log-ball-dot ${meta.className}`;
      const txt = document.createElement("span");
      const suffix =
        ev.gameMode === "8ball"
          ? ev.note
            ? ` · ${escapeHtml(ev.note)}`
            : ""
          : ` <strong>+${gameMode === "pyramid" ? 1 : meta.points}</strong>`;
      txt.innerHTML = `<strong>${escapeHtml(actorName)}</strong> · ${escapeHtml(meta.label)}${suffix}`;
      left.append(dot, txt);
    } else if (ev.type === "foul") {
      const dot = document.createElement("span");
      dot.className = "log-ball-dot ball-penalty";
      const txt = document.createElement("span");
      if (ev.gameMode === "8ball") {
        txt.innerHTML = `<strong>${escapeHtml(actorName)}</strong> · ${escapeHtml(ev.note || "Foul (Wechsel)")}`;
      } else {
        const pts = getFoulPenalty();
        txt.innerHTML = `<strong>${escapeHtml(actorName)}</strong> · Foul <strong>${pts}</strong>${ev.note ? " (" + escapeHtml(ev.note) + ")" : ""}`;
      }
      left.append(dot, txt);
    } else {
      const txt = document.createElement("span");
      txt.innerHTML = `<strong>${escapeHtml(actorName)}</strong> · Fehlstoss (Wechsel)`;
      left.append(txt);
    }

    const actions = document.createElement("div");
    actions.className = "log-item-actions";

    if (ev.type !== "miss" && ev.gameMode !== "8ball") {
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "log-icon-btn";
      editBtn.textContent = "✎";
      editBtn.title = "Eintrag korrigieren";
      editBtn.addEventListener("click", () => {
        editingEventId = editingEventId === ev.id ? null : ev.id;
        renderEventLog();
      });
      actions.append(editBtn);
    }

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "log-icon-btn";
    removeBtn.textContent = "×";
    removeBtn.title = "Eintrag loeschen";
    removeBtn.addEventListener("click", () => {
      events = events.filter((candidate) => candidate.id !== ev.id);
      if (editingEventId === ev.id) editingEventId = null;
      if (gameMode !== "8ball") sortDisplayByScore();
      saveState();
      pushMatchState();
      render();
    });
    actions.append(removeBtn);

    topRow.append(left, actions);

    const metaRow = document.createElement("div");
    metaRow.className = "log-item-meta";
    const parts = [formatTime(ev.timestamp)];
    if (ev.pocketLabel) parts.push(ev.pocketLabel);
    if (ev.source === "camera") parts.push("CAM");
    metaRow.textContent = parts.join(" · ");

    item.append(topRow, metaRow);

    if (editingEventId === ev.id && ev.gameMode !== "8ball") {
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

function render() {
  renderGameModeChrome();
  renderModeControls();
  renderTurnBanner();

  if (gameMode === "8ball") {
    renderPool8Board();
  } else {
    syncDisplayOrderIds();
    const scores = computeScores();
    listEl.replaceChildren();
    displayOrder.forEach((pid, index) => {
      const player = getPlayerById(pid);
      if (!player) return;
      listEl.append(renderPlayerCard(player, index, scores.get(pid) ?? 0));
    });
    emptyStateEl.hidden = players.length > 0;
    updateLimitState();
  }

  renderEventLog();
}

// ---------- Vision WebSocket Sync ----------

function setVisionHealth(level, message) {
  visionHealthPill.dataset.level = level;
  visionHealthText.textContent = message;
}

function updateSyncUi() {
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
    updateSyncUi();
  } catch {
    // Ignore optional metadata errors
  }
}

function ensureShooterForCamera() {
  if (players.length === 0) {
    const created = addPlayer("Spieler 1");
    showLiveToast("Spieler 1 automatisch angelegt (Kamera-Treffer erkannt)", "warning");
    return created.id;
  }
  return activePlayerId ?? getOrderedTurnPlayers()[0].id;
}

function handleVisionEvent(msg) {
  if (!msg || !msg.type || msg.type === "pong") return;

  if (msg.type === "match_state") {
    applyRemoteMatchState(msg);
    return;
  }

  if (msg.type === "pause_state") {
    cameraPaused = Boolean(msg.is_foul);
    renderPauseButton();
    return;
  }

  if (msg.type === "game_mode" && msg.game_mode) {
    setGameMode(msg.game_mode, { fromCamera: true, reason: msg.message || "" });
    fetchVisionDetectorInfo();
    return;
  }

  if (msg.type === "health" && msg.health) {
    setVisionHealth(msg.health.level || "ok", msg.health.message || "Kamera aktiv");
    return;
  }

  if (msg.type === "status" && msg.message) {
    visionHintEl.textContent = msg.message;
    return;
  }

  if (msg.type === "ball_respotted" && msg.ball) {
    if (snookerState.pendingRespots.includes(msg.ball)) {
      snookerState.pendingRespots = snookerState.pendingRespots.filter((b) => b !== msg.ball);
      const lbl = BALL_META[msg.ball]?.label || msg.ball;
      showLiveToast(`✓ ${lbl} wieder auf dem Tisch erkannt`, "ok");
      saveState();
      render();
    }
    return;
  }

  if (msg.type === "shot_started") {
    shotIndicatorEl.hidden = false;
    // Non-blocking: if players forgot to respot an earlier color and started shooting, clear banner smoothly
    if (gameMode === "snooker" && snookerState.pendingRespots.length > 0) {
      snookerState.pendingRespots = [];
      render();
    }
    const shooterId =
      gameMode === "8ball"
        ? pool8State.activeTeamIdx
        : players.length > 0
          ? activePlayerId ?? getOrderedTurnPlayers()[0].id
          : null;
    activeCameraShot = {
      shotId: msg.shot_id || makeId("shot"),
      turnId: makeId("turn"),
      shooterId,
      potted: [],
    };
    return;
  }

  if (msg.type === "shot_cancelled") {
    shotIndicatorEl.hidden = true;
    activeCameraShot = null;
    return;
  }

  if (msg.type === "ball_potted") {
    if (msg.event_id && events.some((ev) => ev.id === msg.event_id)) return;
    if (!activeCameraShot) {
      activeCameraShot = {
        shotId: msg.shot_id || makeId("shot"),
        turnId: makeId("turn"),
        shooterId: gameMode === "8ball" ? pool8State.activeTeamIdx : ensureShooterForCamera(),
        potted: [],
      };
    }
    activeCameraShot.potted.push({
      event_id: msg.event_id || makeId("ev"),
      ball: msg.ball || (msg.is_foul ? "white" : "red"),
      pocket: msg.pocket || null,
      pocketLabel: msg.pocket_label || POCKET_LABELS[msg.pocket] || null,
      needs_respot: Boolean(msg.needs_respot),
      reds_remaining: msg.reds_remaining,
      timestamp: msg.timestamp || new Date().toISOString(),
    });
    return;
  }

  if (msg.type === "shot_ended") {
    shotIndicatorEl.hidden = true;
    const shot = activeCameraShot || {
      shotId: msg.shot_id || makeId("shot"),
      turnId: makeId("turn"),
      shooterId: gameMode === "8ball" ? pool8State.activeTeamIdx : null,
      potted: [],
    };
    activeCameraShot = null;

    const effectiveMode = msg.game_mode || gameMode;
    if (effectiveMode !== gameMode) {
      gameMode = effectiveMode;
    }

    if (gameMode === "8ball") {
      evaluatePool8Shot({
        turnId: shot.turnId,
        pottedItems: shot.potted,
        source: "camera",
      });
    } else {
      if (players.length === 0 && shot.potted.length === 0) return;
      const shooterId = shot.shooterId ?? ensureShooterForCamera();
      if (gameMode === "snooker") {
        evaluateSnookerShot({
          shooterId,
          turnId: shot.turnId,
          pottedItems: shot.potted,
          source: "camera",
          redsRemainingFromCam: msg.reds_remaining,
        });
      } else {
        evaluatePyramidShot({
          shooterId,
          turnId: shot.turnId,
          pottedItems: shot.potted,
          source: "camera",
        });
      }
      scheduleSort();
    }

    saveState();
    pushMatchState({ shotId: shot.shotId });
    render();
  }
}

function stopPingTimer() {
  if (pingTimer) {
    clearInterval(pingTimer);
    pingTimer = null;
  }
}

function connectVisionSocket(silent = false) {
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

  const url = (visionUrlInput?.value || getDefaultVisionWsUrl()).trim();
  saveState();

  try {
    socket = new WebSocket(url);
  } catch {
    if (!silent) setVisionHealth("error", "Ungueltige WebSocket-URL");
    return;
  }

  if (!silent) setVisionHealth("warning", "Verbinde mit Vision-Tracker …");
  updateSyncUi();

  socket.addEventListener("open", () => {
    socketConnected = true;
    setVisionHealth("ok", "Kamera-Sync verbunden");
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
    stopPingTimer();
    shotIndicatorEl.hidden = true;
    updateSyncUi();
    if (shouldAutoReconnect) {
      if (!silent) setVisionHealth("warning", "Verbindung getrennt – verbinde neu …");
      reconnectTimer = setTimeout(() => connectVisionSocket(silent), 2500);
    }
  });

  socket.addEventListener("error", () => {
    socketConnected = false;
    if (!silent) setVisionHealth("error", "Vision-Server nicht erreichbar");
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
  previewBodyEl.hidden = !previewOpen;
  previewToggleBtn.textContent = previewOpen ? "Ausblenden" : "Einblenden";
  previewToggleBtn.setAttribute("aria-expanded", String(previewOpen));
  if (previewViewToggleBtn) {
    previewViewToggleBtn.hidden = !previewOpen;
    previewViewToggleBtn.textContent = previewView === "warped" ? "Kamerabild" : "Draufsicht";
  }

  if (previewOpen) {
    const base = getVisionHttpBase();
    previewImgEl.src = `${base}/stream/${previewView}?t=${Date.now()}`;
    if (previewCaptionEl) {
      previewCaptionEl.textContent =
        previewView === "warped"
          ? "2D-Draufsicht mit Kugelerkennung & Taschen"
          : "Live-Kamerabild (Tisch-Crop)";
    }
  } else {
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
  saveState();
  pushMatchState();
  render();
});

snookerTargetPillEl?.addEventListener("click", () => {
  if (gameMode === "snooker" && snookerState.expected === "endgame" && snookerState.endgameIdx < ENDGAME_ORDER.length - 1) {
    snookerState.endgameIdx += 1;
    saveState();
    pushMatchState();
    render();
    const nextLbl = BALL_META[ENDGAME_ORDER[snookerState.endgameIdx]]?.label || "";
    showLiveToast(`Endspiel-Ziel weiter auf ${nextLbl} gesetzt`, "warning");
  }
});

winnerNextBtn?.addEventListener("click", resetFrame);

pool8SeriesScoreEl?.addEventListener("click", () => {
  if (gameMode !== "8ball") return;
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
  saveState();
  updatePreviewStream();
});

previewAutoDetectBtn?.addEventListener("click", async () => {
  const base = getVisionHttpBase();
  try {
    const res = await fetch(`${base}/api/auto-detect`, { method: "POST" });
    const report = await res.json();
    showLiveToast(report.message || "Auto-Detect abgeschlossen", report.status === "ok" ? "ok" : "warning");
  } catch {
    showLiveToast("Vision-Server nicht erreichbar fuer Auto-Detect", "danger");
  }
});

// Initialize
loadState();
setSidebarCollapsed(sidebarCollapsed);
render();
updateSyncUi();
updatePreviewStream();

if (isLocalEnvironment() && !userExplicitlyDisconnected) {
  shouldAutoReconnect = true;
  connectVisionSocket(true);
}
