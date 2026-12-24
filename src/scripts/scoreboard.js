const MAX_PLAYERS = 20;
const SORT_DELAY_MS = 2000;
const SORT_TICK_MS = 100;
const STORAGE_KEY = "snooker_scoreboard_state_v2";

const BALL_META = {
  red: { label: "Rot", points: 1, className: "ball-red" },
  yellow: { label: "Gelb", points: 2, className: "ball-yellow" },
  green: { label: "Gruen", points: 3, className: "ball-green" },
  brown: { label: "Braun", points: 4, className: "ball-brown" },
  blue: { label: "Blau", points: 5, className: "ball-blue" },
  pink: { label: "Pink", points: 6, className: "ball-pink" },
  black: { label: "Schwarz", points: 7, className: "ball-black" },
  white: { label: "Weiss (Foul)", points: 0, className: "ball-penalty" },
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
const activePlayerNameEl = document.querySelector("[data-active-player-name]");
const shotIndicatorEl = document.querySelector("[data-shot-indicator]");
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

// Event-sourced state
let players = []; // { id, name, turnOrder }
let events = []; // { id, turnId, playerId, type: 'pot'|'foul'|'miss', ball, pocket, pocketLabel, source, timestamp }
let turnHistory = []; // { turnId, shooterId, previousActivePlayerId, switchedTurn }
let displayOrder = [];

let nextPlayerId = 1;
let nextTurnOrder = 1;
let activePlayerId = null;
let foulMode = "easy"; // "easy" (-1) | "hard" (-4)
let editingEventId = null;
let sidebarCollapsed = false;
let previewOpen = false;
let previewView = "warped"; // "warped" | "raw"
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
let activeCameraShot = null; // { shotId, shooterId, turnId, prevActivePlayerId }

function isLocalEnvironment() {
  const host = window.location.hostname || "";
  return (
    host === "localhost" ||
    host === "127.0.0.1" ||
    host.startsWith("192.168.") ||
    host.startsWith("10.") ||
    host.endsWith(".local")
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
  }, 4200);
}

function getFoulPenalty() {
  return FOUL_VALUES[foulMode] ?? -1;
}

function getEventPoints(ev) {
  if (ev.type === "foul") {
    return getFoulPenalty();
  }
  if (ev.type === "pot") {
    return BALL_META[ev.ball]?.points ?? 0;
  }
  return 0;
}

function computeScores() {
  const scores = new Map();
  players.forEach((p) => scores.set(p.id, 0));
  events.forEach((ev) => {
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

function saveState() {
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        players,
        events,
        turnHistory,
        displayOrder,
        nextPlayerId,
        nextTurnOrder,
        activePlayerId,
        foulMode,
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
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (Array.isArray(saved.players)) players = saved.players;
    if (Array.isArray(saved.events)) events = saved.events;
    if (Array.isArray(saved.turnHistory)) turnHistory = saved.turnHistory;
    if (Array.isArray(saved.displayOrder)) displayOrder = saved.displayOrder;
    if (typeof saved.nextPlayerId === "number") nextPlayerId = saved.nextPlayerId;
    if (typeof saved.nextTurnOrder === "number") nextTurnOrder = saved.nextTurnOrder;
    if (saved.foulMode === "easy" || saved.foulMode === "hard") foulMode = saved.foulMode;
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
      // Upgrade legacy ws://localhost:8765/ws to 127.0.0.1 on Windows to avoid IPv6 ::1 lookup stalls
      const cleaned = saved.visionUrl === "ws://localhost:8765/ws"
        ? getDefaultVisionWsUrl()
        : saved.visionUrl;
      visionUrlInput.value = cleaned;
    }
  } catch {
    // Fallback to clean state
  }
}

function setError(message = "") {
  errorEl.textContent = message;
}

function setSidebarCollapsed(collapsed) {
  sidebarCollapsed = Boolean(collapsed);
  if (layoutEl) {
    layoutEl.dataset.sidebarCollapsed = String(sidebarCollapsed);
  }
  if (sidebarToggleBtn) {
    sidebarToggleBtn.setAttribute("aria-expanded", String(!sidebarCollapsed));
  }
  if (sidebarToggleIcon) {
    sidebarToggleIcon.textContent = sidebarCollapsed ? "»" : "«";
  }
  if (sidebarToggleLabel) {
    sidebarToggleLabel.textContent = sidebarCollapsed ? "Spieler & Setup" : "Panel ausblenden";
  }
  saveState();
}

function updatePreviewStream() {
  if (!previewBodyEl || !previewImgEl) return;
  previewBodyEl.hidden = !previewOpen;
  if (previewToggleBtn) {
    previewToggleBtn.textContent = previewOpen ? "Ausblenden" : "Einblenden";
    previewToggleBtn.setAttribute("aria-expanded", String(previewOpen));
  }
  if (previewViewToggleBtn) {
    previewViewToggleBtn.hidden = !previewOpen;
    previewViewToggleBtn.textContent = previewView === "warped" ? "Draufsicht" : "Rohbild";
  }
  if (previewOpen) {
    const base = getVisionHttpBase();
    previewImgEl.src = `${base}/stream/${previewView}?t=${Date.now()}`;
    if (previewCaptionEl) {
      previewCaptionEl.textContent = socketConnected
        ? `Live-Stream (${previewView === "warped" ? "Draufsicht + Erkennung" : "Kamerabild + 4 Ecken"})`
        : "Stream aktiv – verbinde Vision-Server falls leer";
    }
  } else {
    previewImgEl.removeAttribute("src");
  }
}

function syncDisplayOrderIds() {
  const existingIds = new Set(players.map((p) => p.id));
  displayOrder = displayOrder.filter((id) => existingIds.has(id));
  players.forEach((p) => {
    if (!displayOrder.includes(p.id)) {
      displayOrder.push(p.id);
    }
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
  if (players.length <= 1) return;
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

function setActivePlayer(playerId) {
  if (!getPlayerById(playerId)) return;
  activePlayerId = playerId;
  saveState();
  render();
}

function advanceTurn(recordManual = false) {
  if (players.length === 0) return;
  const prevId = activePlayerId;
  const nextId = getNextTurnPlayerId(prevId);
  if (recordManual && prevId !== null) {
    turnHistory.push({
      turnId: makeId("turn"),
      shooterId: prevId,
      previousActivePlayerId: prevId,
      switchedTurn: true,
    });
  }
  activePlayerId = nextId;
  saveState();
  render();
}

function recordManualAction(playerId, type, ball) {
  const turnId = makeId("turn");
  const prevActive = activePlayerId;
  if (activePlayerId === null) {
    activePlayerId = playerId;
  }

  events.unshift({
    id: makeId("ev"),
    turnId,
    playerId,
    type,
    ball,
    pocket: null,
    pocketLabel: null,
    source: "manual",
    timestamp: new Date().toISOString(),
  });

  turnHistory.push({
    turnId,
    shooterId: playerId,
    previousActivePlayerId: prevActive ?? playerId,
    switchedTurn: false,
  });

  saveState();
  render();
  scheduleSort();
}

function undoLastTurn() {
  if (turnHistory.length === 0 && events.length === 0) return;

  if (turnHistory.length > 0) {
    const lastTurn = turnHistory.pop();
    events = events.filter((ev) => ev.turnId !== lastTurn.turnId);
    if (lastTurn.previousActivePlayerId && getPlayerById(lastTurn.previousActivePlayerId)) {
      activePlayerId = lastTurn.previousActivePlayerId;
    } else if (lastTurn.shooterId && getPlayerById(lastTurn.shooterId)) {
      activePlayerId = lastTurn.shooterId;
    }
  } else {
    events.shift();
  }

  editingEventId = null;
  if (socket && socketConnected) {
    try {
      socket.send(JSON.stringify({ action: "reset_baseline" }));
    } catch {
      // Ignore send errors
    }
  }

  const active = getPlayerById(activePlayerId);
  showLiveToast(`↺ Letzter Stoss rueckgaengig – ${active ? active.name : "Spieler"} ist wieder dran`, "warning");
  sortDisplayByScore();
  saveState();
  render();
}

function setFoulMode(mode) {
  if (mode !== "easy" && mode !== "hard") return;
  foulMode = mode;
  sortDisplayByScore();
  saveState();
  render();
}

function addPlayer(name) {
  const id = nextPlayerId;
  nextPlayerId += 1;
  const player = { id, name, turnOrder: nextTurnOrder };
  nextTurnOrder += 1;
  players.push(player);
  if (activePlayerId === null) {
    activePlayerId = id;
  }
  if (events.length === 0) {
    sortDisplayByName();
  } else {
    syncDisplayOrderIds();
    sortDisplayByScore();
  }
  saveState();
  render();
  return player;
}

function deletePlayer(id) {
  players = players.filter((p) => p.id !== id);
  events = events.filter((ev) => ev.playerId !== id);
  displayOrder = displayOrder.filter((pid) => pid !== id);
  if (activePlayerId === id) {
    const ordered = getOrderedTurnPlayers();
    activePlayerId = ordered.length > 0 ? ordered[0].id : null;
  }
  saveState();
  render();
  input?.focus();
}

function resetFrame() {
  if (events.length === 0 && turnHistory.length === 0) return;
  events = [];
  turnHistory = [];
  editingEventId = null;
  const ordered = getOrderedTurnPlayers();
  activePlayerId = ordered.length > 0 ? ordered[0].id : null;
  sortDisplayByName();
  if (socket && socketConnected) {
    try {
      socket.send(JSON.stringify({ action: "reset_baseline" }));
    } catch {
      // Ignore
    }
  }
  saveState();
  render();
}

// ---------- Rendering ----------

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
    modeHintEl.textContent = "Easy Mode aktiv: Jedes geloggte Foul zaehlt -1 (jederzeit live wechselbar).";
    foulGuideEl.textContent = "Aktives Foul: -1 Punkt (Easy Mode).";
  } else {
    modeHintEl.textContent = "Hard Mode aktiv: Jedes geloggte Foul zaehlt -4 (rueckwirkend fuer alle Fouls).";
    foulGuideEl.textContent = "Aktives Foul: -4 Punkte (Hard Mode).";
  }
}

function renderTurnBanner() {
  if (players.length === 0) {
    turnBannerEl.hidden = true;
    return;
  }
  turnBannerEl.hidden = false;
  const active = getPlayerById(activePlayerId) || getOrderedTurnPlayers()[0];
  if (active && activePlayerId !== active.id) {
    activePlayerId = active.id;
  }
  activePlayerNameEl.textContent = active ? active.name : "—";
  undoTurnBtn.disabled = turnHistory.length === 0 && events.length === 0;
  nextPlayerBtn.disabled = players.length <= 1;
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

  main.append(rankRow, name, controls);

  const scoreBox = document.createElement("div");
  scoreBox.className = "player-score";

  const scoreNum = document.createElement("span");
  scoreNum.className = "score-value";
  scoreNum.textContent = String(scoreValue);

  const scoreLabel = document.createElement("span");
  scoreLabel.className = "score-label";
  scoreLabel.textContent = "Punkte";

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
  logEmptyEl.hidden = events.length > 0;
  resetMatchBtn.disabled = events.length === 0 && turnHistory.length === 0;

  events.slice(0, 60).forEach((ev) => {
    const player = getPlayerById(ev.playerId);
    const playerName = player ? player.name : "Spieler";
    const item = document.createElement("article");
    item.className = `log-item log-type-${ev.type}`;

    const topRow = document.createElement("div");
    topRow.className = "log-item-top";

    const left = document.createElement("div");
    left.className = "log-item-title";

    if (ev.type === "pot") {
      const meta = BALL_META[ev.ball] || BALL_META.red;
      const dot = document.createElement("span");
      dot.className = `log-ball-dot ${meta.className}`;
      left.append(dot);
      const txt = document.createElement("span");
      txt.innerHTML = `<strong>${escapeHtml(playerName)}</strong> · ${meta.label} <strong>+${meta.points}</strong>`;
      left.append(txt);
    } else if (ev.type === "foul") {
      const dot = document.createElement("span");
      dot.className = "log-ball-dot ball-penalty";
      left.append(dot);
      const pts = getFoulPenalty();
      const txt = document.createElement("span");
      txt.innerHTML = `<strong>${escapeHtml(playerName)}</strong> · Foul <strong>${pts}</strong>`;
      left.append(txt);
    } else {
      const txt = document.createElement("span");
      txt.innerHTML = `<strong>${escapeHtml(playerName)}</strong> · Fehlstoss (Wechsel)`;
      left.append(txt);
    }

    const actions = document.createElement("div");
    actions.className = "log-item-actions";

    if (ev.type !== "miss") {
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
      sortDisplayByScore();
      saveState();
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

    if (editingEventId === ev.id) {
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

      POT_BALL_KEYS.forEach((key) => {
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
  renderModeControls();
  renderTurnBanner();
  renderEventLog();
}

// ---------- Vision WebSocket Sync ----------

function setVisionHealth(level, message) {
  visionHealthPill.dataset.level = level;
  visionHealthText.textContent = message;
}

function updateSyncUi() {
  if (socketConnected) {
    syncBadgeEl.textContent = "Live";
    syncBadgeEl.className = "sync-badge is-live";
    visionToggleBtn.textContent = "Trennen";
    visionHintEl.textContent = "Verbunden! Kugeln, Fouls & Spielerwechsel werden live gebucht.";
  } else {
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

  if (msg.type === "health" && msg.health) {
    setVisionHealth(msg.health.level || "ok", msg.health.message || "Kamera aktiv");
    return;
  }

  if (msg.type === "status" && msg.message) {
    visionHintEl.textContent = msg.message;
    return;
  }

  if (msg.type === "shot_started") {
    shotIndicatorEl.hidden = false;
    const shooterId = players.length > 0
      ? (activePlayerId ?? getOrderedTurnPlayers()[0].id)
      : null;
    activeCameraShot = {
      shotId: msg.shot_id || makeId("shot"),
      turnId: makeId("turn"),
      shooterId,
      prevActivePlayerId: shooterId,
    };
    return;
  }

  if (msg.type === "ball_potted") {
    const shooterId = activeCameraShot?.shooterId ?? ensureShooterForCamera();
    const turnId = activeCameraShot?.turnId ?? makeId("turn");
    if (!activeCameraShot || activeCameraShot.shooterId === null) {
      activeCameraShot = {
        shotId: msg.shot_id || makeId("shot"),
        turnId,
        shooterId,
        prevActivePlayerId: shooterId,
      };
    }

    const isFoul = Boolean(msg.is_foul || msg.ball === "white");
    const ballKey = msg.ball || (isFoul ? "white" : "red");
    const pocketLabel = msg.pocket_label || POCKET_LABELS[msg.pocket] || null;

    events.unshift({
      id: msg.event_id || makeId("ev"),
      turnId,
      playerId: shooterId,
      type: isFoul ? "foul" : "pot",
      ball: ballKey,
      pocket: msg.pocket || null,
      pocketLabel,
      source: "camera",
      timestamp: msg.timestamp || new Date().toISOString(),
    });

    const shooter = getPlayerById(shooterId);
    const meta = BALL_META[ballKey] || BALL_META.red;
    if (isFoul) {
      showLiveToast(
        `CAM Foul: ${shooter?.name || "Spieler"} (${getFoulPenalty()})${pocketLabel ? " · " + pocketLabel : ""}`,
        "danger"
      );
    } else {
      showLiveToast(
        `CAM Treffer: ${shooter?.name || "Spieler"} · ${meta.label} (+${meta.points})${pocketLabel ? " · " + pocketLabel : ""}`,
        "ok"
      );
    }

    saveState();
    render();
    scheduleSort();
    return;
  }

  if (msg.type === "shot_ended") {
    shotIndicatorEl.hidden = true;
    if (players.length === 0) {
      activeCameraShot = null;
      return;
    }

    const shooterId =
      activeCameraShot?.shooterId ?? activePlayerId ?? getOrderedTurnPlayers()[0].id;
    const turnId = activeCameraShot?.turnId ?? makeId("turn");
    const prevActive = activeCameraShot?.prevActivePlayerId ?? shooterId;

    if (msg.potted_count === 0 && !msg.foul_occurred) {
      events.unshift({
        id: msg.event_id || makeId("ev"),
        turnId,
        playerId: shooterId,
        type: "miss",
        ball: null,
        pocket: null,
        pocketLabel: null,
        source: "camera",
        timestamp: msg.timestamp || new Date().toISOString(),
      });
    }

    turnHistory.push({
      turnId,
      shooterId,
      previousActivePlayerId: prevActive,
      switchedTurn: Boolean(msg.switch_turn),
    });

    if (msg.switch_turn && players.length > 1) {
      activePlayerId = getNextTurnPlayerId(shooterId);
      const nextP = getPlayerById(activePlayerId);
      if (msg.potted_count === 0 && !msg.foul_occurred && nextP) {
        showLiveToast(`Kein Treffer – ${nextP.name} ist dran`, "warning");
      }
    }

    activeCameraShot = null;
    saveState();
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

  if (!silent) {
    setVisionHealth("warning", "Verbinde mit Vision-Tracker …");
  }
  updateSyncUi();

  socket.addEventListener("open", () => {
    socketConnected = true;
    setVisionHealth("ok", "Kamera-Sync verbunden");
    updateSyncUi();
    if (previewOpen) updatePreviewStream();

    // 15s keepalive ping so background tabs never drop the WebSocket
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
      // Ignore non-JSON frames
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

sidebarToggleBtn?.addEventListener("click", () => setSidebarCollapsed(!sidebarCollapsed));
sidebarCollapseBtn?.addEventListener("click", () => setSidebarCollapsed(true));

quickModeToggleBtn?.addEventListener("click", () => {
  setFoulMode(foulMode === "easy" ? "hard" : "easy");
});

modeButtons.forEach((btn) => {
  btn.addEventListener("click", () => setFoulMode(btn.dataset.foulMode));
});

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

// Auto-connect smoothly in local/LAN environments unless user manually disconnected
if (isLocalEnvironment() && !userExplicitlyDisconnected) {
  shouldAutoReconnect = true;
  connectVisionSocket(true);
}
