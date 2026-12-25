"""One transition per completed stroke. Decisions consume facts, never camera counts."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from app.models import BALL_POINTS, GAME_INVENTORIES, new_id, utc_now_iso

COLOURS = ("yellow", "green", "brown", "blue", "pink", "black")


@dataclass(frozen=True)
class Decision:
    switch: bool
    foul: str = ""
    message: str = ""


def snooker(state, balls, remaining, shooter):
    sn = state["snookerState"]
    phase = sn["expected"]
    idx = sn["endgameIdx"]
    if idx >= len(COLOURS):
        raise ValueError("Frame beendet")
    colours = [b for b in balls if b in COLOURS]
    reds = balls.count("red")
    foul = ""
    if "white" in balls:
        foul = "Weiße gelocht"
    elif phase == "red" and colours:
        foul = "Farbe statt Rot"
    elif phase == "color" and (reds or len(colours) > 1):
        foul = "Genau eine Farbe erforderlich"
    elif phase == "endgame" and balls and balls != [COLOURS[idx]]:
        foul = "Falsche Farbe im Endspiel"

    remaining["red"] -= reds
    sn["redsRemaining"] = remaining["red"]
    # The colour after the last red is still a free choice and is respotted.
    if phase != "endgame" or foul:
        sn["pendingRespots"] = sorted(set(sn["pendingRespots"]) | set(colours))
    elif colours:
        remaining[colours[0]] -= 1
        sn["endgameIdx"] = next((i for i in range(idx + 1, len(COLOURS))
                                 if remaining[COLOURS[i]]), len(COLOURS))
    sn["expected"] = "color" if reds and not foul else ("red" if remaining["red"] else "endgame")
    return Decision(bool(foul or not balls), foul)


def pool(state, balls, remaining, shooter):
    board = state["pool8State"]
    if board["winnerTeamIdx"] is not None:
        raise ValueError("Rack beendet")
    teams = board["teams"]
    group = teams[shooter]["group"]
    left = sum(n for k, n in remaining.items() if group and k.startswith(group + "_"))
    groups = {b.split("_")[0] for b in balls if b.startswith(("solid_", "stripe_"))}
    for b in balls:
        if b != "white":
            remaining[b] -= 1
            board["pottedBalls"].append(b)
    if "eight_8" in balls:
        lost = not group or left > 0 or "white" in balls
        winner = 1 - shooter if lost else shooter
        board["winnerTeamIdx"] = winner
        teams[winner]["wins"] += 1
        board["winReason"] = teams[winner]["name"] + " gewinnt das Rack"
        return Decision(False, "Schwarz zu früh oder mit Weiß" if lost else "", board["winReason"])
    foul = "Ball in Hand" if "white" in balls else ""
    if not foul and group and groups - {group}:
        foul = "Gegnerische Kugel gelocht"
    if not foul and not group and len(groups) == 1:
        teams[shooter]["group"] = next(iter(groups))
        teams[1 - shooter]["group"] = "stripe" if "solid" in groups else "solid"
    switch = bool(foul or not balls)
    board["activeTeamIdx"] = 1 - shooter if switch else shooter
    return Decision(switch, foul)


def pyramid(state, balls, remaining, shooter):
    for ball in balls:
        remaining[ball] -= 1
    return Decision(not balls)


def start_rack(state, mode, counts):
    cap = GAME_INVENTORIES[mode]
    if not counts or any(k not in cap or type(n) is not int or not 0 <= n <= cap[k]
                         for k, n in counts.items()):
        raise ValueError("Ungültige Startaufstellung")
    remaining = {k: counts.get(k, 0) for k in cap}
    state["gameMode"] = mode
    state["rack"] = dict(id=new_id("rack"), mode=mode, start=remaining.copy(),
                         remaining=remaining, pending=[], potted=[], positions=[])
    if mode == "snooker":
        idx = next((i for i, c in enumerate(COLOURS) if remaining[c]), len(COLOURS))
        state["snookerState"] = dict(expected="red" if remaining["red"] else "endgame",
                                     endgameIdx=0 if remaining["red"] else idx,
                                     redsRemaining=remaining["red"], pendingRespots=[])
    elif mode == "8ball":
        previous = (state.get("pool8State") or {}).get("teams", [])
        teams = [dict(id=i, name=t.get("name", f"Team {i+1}"), group=None, wins=t.get("wins", 0))
                 for i, t in enumerate(previous or [{}, {}])]
        state["pool8State"] = dict(teams=teams, activeTeamIdx=0, winnerTeamIdx=None,
                                   winReason="", pottedBalls=[k for k in cap if not remaining[k] and k != "white"])


def points(state, player):
    penalty = -4 if state["foulMode"] == "hard" else -1
    return sum(penalty if e["type"] == "foul" else BALL_POINTS.get(e.get("ball"), 0)
               for e in state["events"] if e.get("gameMode") == "snooker" and e["playerId"] == player)


def apply_shot(previous, shot_id, items, *, source="camera", shooter=None, before=None, after=None):
    """Return a new state. Rejected/duplicate inputs cannot mutate the previous one."""
    state = deepcopy(previous)
    rack = state["rack"]
    mode = rack["mode"]
    remaining = rack["remaining"]
    balls = [item["ball"] for item in items]
    if any(not isinstance(k, str) for k in balls):
        raise ValueError("Ungültige Kugel")
    if any(n > remaining.get(k, 0) or k in rack["pending"] for k, n in Counter(balls).items()):
        raise ValueError("Kugel fehlt im Bestand oder wartet auf Wiedereinsetzen")
    if any(t["turnId"] == shot_id for t in state["turnHistory"]):
        raise ValueError("Stoß bereits gewertet")
    if source == "camera" and rack["pending"]:
        raise ValueError("Wiedereinsetzen noch nicht bestätigt")
    if mode == "8ball":
        if shooter is None:
            shooter = state["pool8State"]["activeTeamIdx"]
        if shooter not in (0, 1):
            raise ValueError("Unbekanntes Team")
    else:
        if not state["players"]:
            state["players"] = [dict(id=1, name="Spieler 1", turnOrder=1)]
            state.update(displayOrder=[1], activePlayerId=1, nextPlayerId=2, nextTurnOrder=2)
        order = [p["id"] for p in sorted(state["players"], key=lambda p: p["turnOrder"])]
        if shooter is None:
            shooter = state["activePlayerId"] or order[0]
        if shooter not in order:
            raise ValueError("Unbekannter Spieler")
    snapshot = deepcopy(rack)
    if before is not None:
        snapshot["positions"] = before
    turn = dict(turnId=shot_id, gameMode=mode, shooterId=shooter, previousActivePlayerId=state["activePlayerId"],
                rackSnapshot=snapshot, snookerSnapshot=deepcopy(state.get("snookerState")),
                pool8Snapshot=deepcopy(state.get("pool8State")), balls=balls, source=source)
    decision = {"snooker": snooker, "8ball": pool, "pyramid": pyramid}[mode](state, balls, remaining, shooter)
    if mode == "snooker":
        rack["pending"] = list(state["snookerState"]["pendingRespots"])
    if "white" in balls and "white" not in rack["pending"]:
        rack["pending"].append("white")
    if mode != "8ball":
        idx = order.index(shooter)
        state["activePlayerId"] = order[(idx + int(decision.switch)) % len(order)]
    kind = "foul" if decision.foul else ("pot" if balls else "miss")
    logged = items or [{}]
    if decision.foul:
        logged = [next((it for it in items if it["ball"] == "white"), items[0])]
    for it in logged:
        state["events"].insert(0, dict(id=it.get("event_id") or new_id("ev"), turnId=shot_id,
            gameMode=mode, playerId=shooter, type=kind, ball=it.get("ball"), pocket=it.get("pocket"),
            pocketLabel=it.get("pocket_label"), source=source, timestamp=it.get("timestamp") or utc_now_iso(),
            note=decision.foul or decision.message, teamName=state["pool8State"]["teams"][shooter]["name"]
            if mode == "8ball" else None))
    if mode == "snooker":
        sn = state["snookerState"]
        if turn["snookerSnapshot"]["endgameIdx"] == 5 and (balls == ["black"] or decision.foul):
            scores = [points(state, p) for p in order]
            tied = scores.count(max(scores)) > 1
            remaining["black"] = int(tied)
            sn["endgameIdx"] = 5 if tied else 6
            sn["pendingRespots"] = ["black"] if tied else []
            rack["pending"] = list(sn["pendingRespots"]) + (["white"] if tied and "white" in balls else [])
            decision = Decision(tied, decision.foul, "Gleichstand – Schwarz aufsetzen, Startspieler wählen" if tied else "Frame beendet")
    rack["potted"] = [k for k in remaining for _ in range(rack["start"][k] - remaining[k])]
    rack["positions"] = after or []
    turn.update(switchedTurn=decision.switch, positionsAfter=after or [], remainingAfter=remaining.copy())
    state["turnHistory"].append(turn)
    return state, decision


def undo(previous):
    state = deepcopy(previous)
    if not state["turnHistory"] or "rackSnapshot" not in state["turnHistory"][-1]:
        raise ValueError("Kein gespeicherter Stoß zum Zurücknehmen")
    turn = state["turnHistory"].pop()
    if turn["rackSnapshot"]["id"] != state["rack"]["id"]:
        raise ValueError("Stoß gehört zu einem anderen Rack")
    state.update(rack=turn["rackSnapshot"], snookerState=turn["snookerSnapshot"],
                 pool8State=turn["pool8Snapshot"], activePlayerId=turn["previousActivePlayerId"])
    state["events"] = [e for e in state["events"] if e["turnId"] != turn["turnId"]]
    return state
