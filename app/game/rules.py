"""One transition per completed stroke. Decisions consume facts, never camera counts."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from app.models import BALL_LABELS_DE, BALL_POINTS, GAME_INVENTORIES, new_id, utc_now_iso

COLOURS = ("yellow", "green", "brown", "blue", "pink", "black")


def _ball_de(ball: str) -> str:
    if ball == "white":
        return "Weiß"
    return BALL_LABELS_DE.get(ball, ball)


def _fmt_signed(val: int) -> str:
    return f"+{val}" if val > 0 else str(val)


def _format_ball_breakdown(balls: list[str], pts_fn) -> str:
    order: list[str] = []
    counts: Counter = Counter()
    for b in balls:
        if b not in counts:
            order.append(b)
        counts[b] += 1
    parts = []
    for b in order:
        n = counts[b]
        delta = pts_fn(b) * n
        parts.append(f"{n}× {_ball_de(b)} ({_fmt_signed(delta)})")
    return ", ".join(parts)


@dataclass(frozen=True)
class Decision:
    switch: bool
    foul: str = ""
    message: str = ""
    points_easy: int | None = None
    points_hard: int | None = None
    note_easy: str = ""
    note_hard: str = ""


def snooker(state, balls, remaining, shooter):
    sn = state["snookerState"]
    phase = sn["expected"]
    idx = sn["endgameIdx"]
    foul_mode = state.get("foulMode", "easy")
    if idx >= len(COLOURS):
        raise ValueError("Frame beendet")
    colours = [b for b in balls if b in COLOURS]
    reds = balls.count("red")
    has_white = "white" in balls
    foul = ""
    if phase == "red":
        if has_white and colours:
            foul = "Weiße & Farbe statt Rot"
        elif has_white:
            foul = "Weiße gelocht"
        elif colours:
            foul = "Farbe statt Rot"
    elif phase == "color":
        if has_white and len(colours) == 1 and reds == 0:
            foul = "Weiße gelocht"
        elif reds and colours:
            foul = "Ungültig auf Farbe (nur 1 Farbe erlaubt)"
        elif len(colours) > 1:
            foul = "Mehrere Farben gleichzeitig"
        elif reds:
            foul = "Rot statt Farbe"
        elif has_white:
            foul = "Weiße gelocht"
    elif phase == "endgame":
        target = COLOURS[idx]
        if balls and balls != [target]:
            if has_white and (colours == [target] or not colours) and reds == 0:
                foul = "Weiße gelocht"
            else:
                foul = f"Falsche Reihenfolge ({_ball_de(target)} war dran)"

    remaining["red"] -= reds
    sn["redsRemaining"] = remaining["red"]

    easy_endgame_target_with_white = (
        foul_mode != "hard"
        and phase == "endgame"
        and has_white
        and colours == [COLOURS[idx]]
        and reds == 0
    )

    # The colour after the last red is still a free choice and is respotted.
    if easy_endgame_target_with_white:
        remaining[colours[0]] -= 1
        sn["endgameIdx"] = next((i for i in range(idx + 1, len(COLOURS))
                                 if remaining[COLOURS[i]]), len(COLOURS))
        sn["pendingRespots"] = ["white"]
    elif phase != "endgame" or foul:
        sn["pendingRespots"] = sorted(set(sn["pendingRespots"]) | set(colours))
    elif colours:
        remaining[colours[0]] -= 1
        sn["endgameIdx"] = next((i for i in range(idx + 1, len(COLOURS))
                                 if remaining[COLOURS[i]]), len(COLOURS))
    if has_white and "white" not in sn["pendingRespots"]:
        sn["pendingRespots"].insert(0, "white")
    sn["expected"] = "color" if reds and not foul else ("red" if remaining["red"] else "endgame")

    if not foul:
        return Decision(not balls)

    # Easy Mode vs Hard Mode (WPBSA official, minus points for shooter)
    if phase == "red":
        easy_pts = reds - (len(balls) - reds)
        easy_breakdown = _format_ball_breakdown(balls, lambda b: 1 if b == "red" else -1)
    elif phase == "color":
        if has_white and len(colours) == 1 and reds == 0:
            easy_pts = BALL_POINTS[colours[0]] - 1
            easy_breakdown = _format_ball_breakdown(balls, lambda b: BALL_POINTS[b] if b != "white" else -1)
        else:
            easy_pts = -len(balls)
            easy_breakdown = _format_ball_breakdown(balls, lambda _b: -1)
    else:  # endgame
        target = COLOURS[idx]
        if has_white and colours == [target] and reds == 0:
            easy_pts = BALL_POINTS[target] - 1
            easy_breakdown = _format_ball_breakdown(balls, lambda b: BALL_POINTS[b] if b == target else -1)
        else:
            easy_pts = -len(balls)
            easy_breakdown = _format_ball_breakdown(balls, lambda _b: -1)

    highest_ball = max(balls, key=lambda b: BALL_POINTS.get(b, 0)) if balls else "white"
    highest_val = BALL_POINTS.get(highest_ball, 0)
    hard_pts = -max(4, highest_val)
    hard_reason = (
        f"Hard-Foul ({hard_pts}, höchste Kugel: {_ball_de(highest_ball)})"
        if highest_val > 4
        else f"Hard-Foul ({hard_pts})"
    )

    respots_hard = (["white"] if has_white else []) + sorted(set(colours))
    respots_easy = (
        ["white"]
        if (phase == "endgame" and has_white and colours == [COLOURS[idx]] and reds == 0)
        else respots_hard
    )
    respot_txt_easy = (
        f" · {', '.join(_ball_de(b) for b in respots_easy)} zurücklegen" if respots_easy else ""
    )
    respot_txt_hard = (
        f" · {', '.join(_ball_de(b) for b in respots_hard)} zurücklegen" if respots_hard else ""
    )
    note_easy = f"{easy_breakdown} → {_fmt_signed(easy_pts)} · {foul}{respot_txt_easy}"
    note_hard = f"{hard_reason} · {foul}{respot_txt_hard}"
    msg = note_hard if foul_mode == "hard" else note_easy
    return Decision(
        True,
        foul,
        msg,
        points_easy=easy_pts,
        points_hard=hard_pts,
        note_easy=note_easy,
        note_hard=note_hard,
    )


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
        own_remaining = left if group else 7
        lost_early = (not group) or (left > 0)
        lost_with_white = "white" in balls
        lost = lost_early or lost_with_white
        winner = 1 - shooter if lost else shooter
        loser_name = teams[shooter]["name"]
        winner_name = teams[winner]["name"]
        board["winnerTeamIdx"] = winner
        teams[winner]["wins"] += 1
        if lost_early:
            board["loserTeamIdx"] = shooter
            board["lossType"] = "early_eight"
            board["winReason"] = (
                f"{loser_name} hat die 8 Schwarz zu früh gelocht "
                f"({own_remaining} eigene übrig) – direkt verloren! Sieg geht an {winner_name}."
            )
            foul_txt = f"8 zu früh gelocht ({own_remaining} eigene übrig) – direkt verloren"
        elif lost_with_white:
            board["loserTeamIdx"] = shooter
            board["lossType"] = "eight_with_white"
            board["winReason"] = (
                f"{loser_name} hat die 8 zusammen mit Weiß gelocht – direkt verloren! "
                f"Sieg geht an {winner_name}."
            )
            foul_txt = "8 mit Weiß gelocht – direkt verloren"
        else:
            board["loserTeamIdx"] = None
            board["lossType"] = ""
            board["winReason"] = f"{winner_name} locht die 8 Schwarz sauber ein und gewinnt das Rack!"
            foul_txt = ""
        return Decision(False, foul_txt, board["winReason"])
    foul = "Ball in Hand" if "white" in balls else ""
    if not foul and group and groups - {group}:
        foul = "Gegnerische Kugel gelocht"
    if not foul and not group and len(groups) == 1:
        teams[shooter]["group"] = next(iter(groups))
        teams[1 - shooter]["group"] = "stripe" if "solid" in groups else "solid"
    switch = bool(foul or not balls)
    board["activeTeamIdx"] = 1 - shooter if switch else shooter
    return Decision(switch, foul)


def pyramid(state, balls, remaining, shooter, *, no_contact_foul: bool = False):
    if no_contact_foul and balls:
        # House rule: direct pot without touching another ball -> 0 pts, put 1 ball back on table + turn switch!
        return Decision(
            True,
            foul="Kein Kugelkontakt – 1 Kugel zurücklegen · Wechsel",
            message="Foul (kein Kontakt) – 1 Kugel zurücklegen · Wechsel",
        )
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
                         remaining=remaining, pending=[], offTable=[], potted=[], positions=[])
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
                                   loserTeamIdx=None, lossType="", winReason="",
                                   pottedBalls=[k for k in cap if not remaining[k] and k != "white"])


def event_points(event: dict, foul_mode: str = "easy") -> int:
    if foul_mode == "hard" and event.get("pointsHard") is not None:
        return int(event["pointsHard"])
    if foul_mode != "hard" and event.get("pointsEasy") is not None:
        return int(event["pointsEasy"])
    if event.get("type") == "foul":
        return -4 if foul_mode == "hard" else -1
    if event.get("type") == "pot":
        return BALL_POINTS.get(event.get("ball"), 0)
    return 0


def points(state, player):
    foul_mode = state.get("foulMode", "easy")
    return sum(
        event_points(e, foul_mode)
        for e in state["events"]
        if e.get("gameMode") == "snooker" and e["playerId"] == player
    )


def apply_shot(previous, shot_id, items, *, source="camera", shooter=None, before=None, after=None):
    """Return a new state. Rejected/duplicate inputs cannot mutate the previous one."""
    state = deepcopy(previous)
    rack = state["rack"]
    rack.setdefault("offTable", [])
    mode = rack["mode"]
    remaining = rack["remaining"]
    balls = [item["ball"] for item in items]
    if any(not isinstance(k, str) for k in balls):
        raise ValueError("Ungültige Kugel")
    if any(n > remaining.get(k, 0) for k, n in Counter(balls).items()):
        raise ValueError("Kugel fehlt im Bestand")
    if any(t["turnId"] == shot_id for t in state["turnHistory"]):
        raise ValueError("Stoß bereits gewertet")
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
    # Non-blocking respots: starting a new stroke clears old reminder banners automatically.
    # If players forgot to respot a Snooker colour, session.score() tracks it in rack["offTable"]
    # so play continues seamlessly and late respots are welcomed back without error.
    if mode == "snooker":
        state["snookerState"]["pendingRespots"] = []
    rack["offTable"] = [c for c in rack.get("offTable", []) if c not in balls]
    if mode == "pyramid":
        no_contact_foul = any(bool(it.get("is_foul")) for it in items)
        decision = pyramid(state, balls, remaining, shooter, no_contact_foul=no_contact_foul)
    else:
        decision = {"snooker": snooker, "8ball": pool}[mode](state, balls, remaining, shooter)
    if mode == "snooker":
        rack["pending"] = list(state["snookerState"]["pendingRespots"])
    elif mode == "pyramid" and decision.foul and balls:
        rack["pending"] = list(dict.fromkeys(balls))
    else:
        rack["pending"] = []
    if "white" in balls and "white" not in rack["pending"]:
        rack["pending"].append("white")
    if mode != "8ball":
        idx = order.index(shooter)
        state["activePlayerId"] = order[(idx + int(decision.switch)) % len(order)]
    kind = "foul" if decision.foul else ("pot" if balls else "miss")
    if decision.foul and mode == "snooker" and items:
        primary = next(
            (it for it in items if it.get("ball") == "white"),
            max(items, key=lambda it: BALL_POINTS.get(it.get("ball"), 0)),
        )
        pocket_labels = list(dict.fromkeys(it.get("pocket_label") for it in items if it.get("pocket_label")))
        active_note = (
            decision.note_hard if state.get("foulMode") == "hard" else decision.note_easy
        ) or decision.foul
        state["events"].insert(0, dict(
            id=primary.get("event_id") or new_id("ev"),
            turnId=shot_id,
            gameMode=mode,
            playerId=shooter,
            type="foul",
            ball=primary.get("ball"),
            pocket=primary.get("pocket"),
            pocketLabel=", ".join(pocket_labels) if pocket_labels else primary.get("pocket_label"),
            pottedBalls=list(balls),
            pointsEasy=decision.points_easy,
            pointsHard=decision.points_hard,
            noteEasy=decision.note_easy,
            noteHard=decision.note_hard,
            source=source,
            timestamp=primary.get("timestamp") or utc_now_iso(),
            note=active_note,
            teamName=None,
        ))
    else:
        logged = items or [{}]
        if decision.foul:
            logged = [next((it for it in items if it["ball"] == "white"), items[0])]
        for it in logged:
            state["events"].insert(0, dict(id=it.get("event_id") or new_id("ev"), turnId=shot_id,
                gameMode=mode, playerId=shooter, type=kind, ball=it.get("ball"), pocket=it.get("pocket"),
                pocketLabel=it.get("pocket_label"), pottedBalls=list(balls), source=source,
                timestamp=it.get("timestamp") or utc_now_iso(),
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
            end_msg = (
                "Gleichstand – Schwarz aufsetzen, Startspieler wählen"
                if tied
                else (f"Frame beendet · {decision.message}" if decision.foul and decision.message else "Frame beendet")
            )
            decision = Decision(
                tied,
                decision.foul,
                end_msg,
                points_easy=decision.points_easy,
                points_hard=decision.points_hard,
                note_easy=decision.note_easy,
                note_hard=decision.note_hard,
            )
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
