"""Bridge physical observations and durable rules. Called under pipeline.frame_lock."""
from collections import Counter
from copy import deepcopy

from app.game.rules import apply_shot, start_rack, undo
from app.models import GAME_INVENTORIES, VisionEvent


class GameSession:
    def __init__(self, pipeline, store, notify):
        self.pipe = pipeline
        self.store = store
        self.notify = notify
        self.tracker = pipeline.tracker
        pipeline.on_ready = self.auto_lock
        pipeline.on_evidence = self.observe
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
        if tr.game_mode != rack["mode"] or self.pipe.game_mode_selection == "auto" and not tr.assigner.locked:
            self.pipe.set_game_mode(rack["mode"])
        if reset:
            tr.reset_baseline()
        tr.assigner.lock(rack["remaining"])
        tr.assigner.potted = list(rack["potted"])
        tr._pending_respots = set(rack["pending"])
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

    def auto_lock(self, counts):
        if self.pipe.source.mode != "stream" or self.rack or self.review:
            return
        if counts == GAME_INVENTORIES[self.tracker.game_mode] and self.pipe._stable_rack >= 35:
            self.lock(counts)

    def undo(self):
        self.commit(undo(self.store.state), reset=True)

    def score(self, shot_id, items, source="manual", shooter=None):
        state = self.store.state
        if not self.rack:
            if self.pipe.source.mode == "stream":
                raise ValueError("Zuerst Startaufstellung bestätigen")
            state = deepcopy(state)
            mode = self.tracker.game_mode
            counts = dict(GAME_INVENTORIES[mode])
            if source == "camera":
                counts.update(self.tracker._baseline_counts)
                for item in items:
                    if item["ball"] == "red":
                        counts["red"] = min(15, self.tracker._baseline_counts.get("red", 0) +
                                            sum(it["ball"] == "red" for it in items))
            start_rack(state, mode, counts)
            state["rack"]["live"] = self.pipe.source.mode == "stream"
        if state["rack"]["mode"] != self.tracker.game_mode:
            raise ValueError("Spielmodus und Rack stimmen nicht überein")
        camera = source == "camera"
        tr = self.tracker
        after = tr._current_positions() if camera else None
        if camera and tr.require_cue:
            expected = Counter(state["rack"]["remaining"])
            expected.subtract(it["ball"] for it in items)
            visible = Counter(c for c, x, y in after)
            if expected != visible:
                raise ValueError("Bestand unklar – Tisch prüfen, dann manuell werten oder fortsetzen")
        new, decision = apply_shot(state, shot_id, items, source=source, shooter=shooter,
                                   before=tr._shot_start_positions if camera else None, after=after)
        self.commit(new, reset=not camera)
        return decision

    def observe(self, events):
        if self.pipe.source.mode == "file":
            return events  # Offline replay never books real points.
        if self.pipe.source.mode == "simulator" and self.rack and self.rack.get("live"):
            return []
        for e in events:
            if e.requires_review:
                self.review = e.message
                self.pipe.set_paused(True)
                return [e]
            if e.type == "ball_respotted" and self.rack and e.ball in self.rack["pending"]:
                state = deepcopy(self.store.state)
                state["rack"]["pending"].remove(e.ball)
                if state["gameMode"] == "snooker":
                    state["snookerState"]["pendingRespots"] = [c for c in state["rack"]["pending"] if c != "white"]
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
