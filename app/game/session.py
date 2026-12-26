"""Bridge physical observations and durable rules. Called under pipeline.frame_lock."""
from collections import Counter
from copy import deepcopy

from app.game.rules import COLOURS, apply_shot, start_rack, undo
from app.models import GAME_INVENTORIES, VisionEvent


def _playable_start_rack(mode: str, counts: dict) -> bool:
    if not counts:
        return False
    cap = GAME_INVENTORIES.get(mode, {})
    if any(k not in cap or n < 0 or n > cap[k] for k, n in counts.items()):
        return False
    total = sum(counts.values())
    if mode == "snooker":
        return counts.get("white", 0) == 1 and total >= 4
    if mode == "8ball":
        return counts.get("white", 0) == 1 and counts.get("eight_8", 0) == 1 and total >= 4
    if mode == "pyramid":
        return (
            (counts.get("pyramid_cue", 0) == 1 and counts.get("pyramid_white", 0) >= 2)
            or counts.get("pyramid_white", 0) >= 4
        )
    return False


class GameSession:
    def __init__(self, pipeline, store, notify):
        self.pipe = pipeline
        self.store = store
        self.notify = notify
        self.tracker = pipeline.tracker
        pipeline.session = self
        self.tracker.external_rules = True
        self.review = ""

    @property
    def rack(self):
        return self.store.state.get("rack")

    def restore(self, reset=False):
        rack = self.rack
        if not rack:
            return
        tr = self.tracker
        if tr.game_mode != rack["mode"] or self.pipe.game_mode_selection != rack["mode"]:
            self.pipe.set_game_mode(rack["mode"])
        if reset:
            tr.reset_baseline()
        tr.assigner.lock(rack["remaining"])
        tr.assigner.potted = list(rack["potted"])
        tr._pending_respots = set(rack.get("pending", [])) | set(rack.get("offTable", []))
        self.pipe._needs_game_mode_detect = False

    def commit(self, state, *, reset=False):
        self.store.commit(state)
        self.restore(reset)
        self.review = ""
        self.notify()

    def lock(self, counts):
        state = deepcopy(self.store.state)
        mode = self.tracker.game_mode
        if self.rack:
            raise ValueError("Für einen neuen Bestand zuerst Neues Spiel wählen")
        # On migration, preserve whose turn it is and the colour after a red.
        previous = state.get("snookerState")
        start_rack(state, mode, counts)
        if (mode == "snooker" and previous and previous.get("redsRemaining") == counts.get("red", 0)
                and previous.get("expected") == "color"):
            state["snookerState"]["expected"] = "color"
        state["rack"]["positions"] = self.tracker._current_positions()
        state["rack"]["live"] = self.pipe.source.mode == "stream"
        self.commit(state)

    def _mode_known(self) -> bool:
        return self.pipe.game_mode_selection != "auto" or bool(self.pipe.game_mode_report.auto_detected)

    def auto_lock(self, counts):
        if not self.pipe.camera_enabled:
            return
        if self.pipe.source.mode != "stream" or self.rack or self.review:
            return
        if not self._mode_known():
            return
        mode = self.tracker.game_mode
        if counts == GAME_INVENTORIES[mode] and self.pipe._stable_rack >= 18:
            self.lock(counts)
        elif _playable_start_rack(mode, counts) and self.pipe._stable_rack >= 30:
            self.lock(counts)

    def undo(self):
        self.commit(undo(self.store.state), reset=True)

    def score(self, shot_id, items, source="manual", shooter=None):
        state = self.store.state
        camera = source == "camera"
        tr = self.tracker
        if not self.rack:
            mode = tr.game_mode
            if camera and self.pipe.source.mode == "stream" and not self._mode_known():
                raise ValueError("Kein Spiel erkannt – Kugeln aufbauen oder Modus wählen")
            state = deepcopy(state)
            counts = dict(GAME_INVENTORIES[mode])
            if camera:
                base = dict(tr._baseline_counts)
                if self.pipe.source.mode == "stream":
                    if not _playable_start_rack(mode, base):
                        raise ValueError("Kein Spiel erkannt – Kugeln aufbauen oder Modus wählen")
                    counts = base
                else:
                    counts.update(base)
                    for item in items:
                        if item["ball"] == "red":
                            counts["red"] = min(15, base.get("red", 0) +
                                                sum(it["ball"] == "red" for it in items))
            else:
                if self.pipe.camera_enabled:
                    cur = tr._current_stable_counts()
                    if _playable_start_rack(mode, cur):
                        counts = cur
            start_rack(state, mode, counts)
            state["rack"]["live"] = bool(self.pipe.camera_enabled and self.pipe.source.mode == "stream")
            state["rack"]["manual"] = not self.pipe.camera_enabled
        if state["rack"]["mode"] != tr.game_mode:
            raise ValueError("Spielmodus und Rack stimmen nicht überein")
        after = tr._current_positions() if camera else None
        still_off_table = list(state["rack"].get("offTable", []))
        if camera and tr.require_cue:
            rack = state["rack"]
            visible = Counter(c for c, x, y in after)
            # Non-blocking respots (Snooker colours & Pyramid no-contact respot):
            # any pending or previously forgotten ball may legitimately still be off-table
            # OR already back on the table without pausing play!
            respot_pool = COLOURS if rack["mode"] == "snooker" else (
                ("pyramid_white", "pyramid_cue") if rack["mode"] == "pyramid" else ()
            )
            deferred = Counter(c for c in rack.get("offTable", []) if c in respot_pool)
            for c in rack.get("pending", []):
                if c in respot_pool:
                    if c == "pyramid_white":
                        deferred[c] += 1
                    else:
                        deferred[c] = max(deferred[c], 1)
            potted_counts = Counter(it["ball"] for it in items)
            still_off_table = []
            for c, off_n in sorted(deferred.items()):
                if c == "pyramid_white":
                    missing_off = max(
                        0,
                        rack["remaining"].get(c, 0) - (visible.get(c, 0) + potted_counts.get(c, 0)),
                    )
                    still_off_table.extend([c] * min(off_n, missing_off))
                elif not (visible.get(c, 0) >= 1 or potted_counts.get(c, 0) >= 1):
                    still_off_table.append(c)
            expected = Counter(rack["remaining"])
            expected.subtract(it["ball"] for it in items)
            for c in still_off_table:
                expected[c] = max(0, expected[c] - 1)
            expected = Counter({k: v for k, v in expected.items() if v > 0})
            visible = Counter({k: v for k, v in visible.items() if v > 0})
            if expected != visible:
                raise ValueError("Bestand unklar – Tisch prüfen, dann manuell werten oder fortsetzen")
        new, decision = apply_shot(state, shot_id, items, source=source, shooter=shooter,
                                   before=tr._shot_start_positions if camera else None, after=after)
        if camera and tr.require_cue:
            if new["rack"]["mode"] == "pyramid":
                new["rack"]["offTable"] = list(still_off_table)
            else:
                new["rack"]["offTable"] = [c for c in still_off_table if c not in new["rack"]["pending"]]
        self.commit(new, reset=not camera)
        if not camera and self.pipe.paused:
            self.pipe.set_paused(False)
        return decision

    def observe(self, events):
        if not self.pipe.camera_enabled:
            return []
        if self.pipe.source.mode == "file":
            return events  # Offline replay never books real points.
        if self.pipe.source.mode == "simulator" and self.rack and self.rack.get("live"):
            return []
        for e in events:
            if e.requires_review:
                self.review = e.message
                self.pipe.set_paused(True)
                self.notify()
                return [e]
            if e.type == "ball_respotted" and self.rack:
                pending = self.rack.get("pending", [])
                off_table = self.rack.get("offTable", [])
                if e.ball in pending or e.ball in off_table:
                    state = deepcopy(self.store.state)
                    if e.ball in state["rack"].get("pending", []):
                        state["rack"]["pending"].remove(e.ball)
                    if e.ball in state["rack"].get("offTable", []):
                        state["rack"]["offTable"].remove(e.ball)
                    if state["gameMode"] == "snooker":
                        state["snookerState"]["pendingRespots"] = list(state["rack"]["pending"])
                    self.commit(state)
        end = next((e for e in events if e.type == "shot_ended"), None)
        if not end:
            return events
        pots = [e for e in events if e.type == "ball_potted"]
        try:
            decision = self.score(end.shot_id, [e.model_dump() for e in pots], "camera")
        except ValueError as exc:
            self.review = str(exc)
            self.pipe.set_paused(True)
            self.notify()
            return [VisionEvent(type="shot_cancelled", shot_id=end.shot_id, message=self.review, requires_review=True)]
        end.switch_turn = decision.switch
        end.foul_occurred = bool(decision.foul)
        if self.rack["mode"] == "snooker":
            end.reds_remaining = self.rack["remaining"]["red"]
        end.message = decision.message or decision.foul or ("Spielerwechsel" if decision.switch else "Treffer")
        for e in pots:
            e.needs_respot = e.ball in self.rack["pending"]
            e.is_foul = bool(decision.foul)
            e.reds_remaining = end.reds_remaining
        return events
