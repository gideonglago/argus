"""
StubQueryAgent — a deterministic, dependency-free query backend.

Exists so the whole query layer (context assembly, TOON rendering, REPL wiring)
can be developed, demoed, and unit-tested without a model, a key, or a network.
It intent-matches a handful of common question shapes — counts, presence,
activity, zones/breaches, "what's happening", recent events — directly against
the `SceneContext` and returns a templated answer. Anything it doesn't recognize
falls back to a compact scene summary.

It is not meant to be smart; it is meant to be predictable. The real reasoning
lives in `MlxQueryAgent` / `GeminiQueryAgent`, which share the exact same
interface and context.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from streaming.query.agent import QueryAgent, QueryAnswer
from streaming.query.context import SceneContext

# A few natural-language plurals/synonyms that map onto detector (COCO) labels.
_LABEL_ALIASES = {
    "people": "person",
    "person": "person",
    "someone": "person",
    "somebody": "person",
    "anyone": "person",
    "anybody": "person",
    "cars": "car",
    "car": "car",
    "vehicles": "car",
    "dogs": "dog",
    "dog": "dog",
    "cats": "cat",
    "cat": "cat",
}


def _entities(ctx: SceneContext) -> List[dict]:
    if not ctx.snapshot:
        return []
    return ctx.snapshot.get("entities") or []


def _counts(entities: List[dict]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for e in entities:
        lbl = e.get("label", "object")
        counts[lbl] = counts.get(lbl, 0) + 1
    return counts


def _referenced_label(q: str, present: Dict[str, int]) -> Optional[str]:
    """Which entity label (if any) the question is asking about."""
    for word, label in _LABEL_ALIASES.items():
        if word in q:
            return label
    # Fall back to any present label mentioned verbatim (with a naive plural).
    for label in present:
        if label in q or (label + "s") in q:
            return label
    return None


def _summarize(counts: Dict[str, int]) -> str:
    if not counts:
        return "nothing"
    return ", ".join(f"{n} {lbl}{'s' if n != 1 else ''}" for lbl, n in sorted(counts.items()))


class StubQueryAgent(QueryAgent):
    def __init__(self, latency_s: float = 0.0, fail: bool = False) -> None:
        self.latency_s = latency_s
        self.fail = fail
        self.calls = 0
        self.last_question: Optional[str] = None

    @property
    def name(self) -> str:
        return "stub"

    def ask(self, question: str, context: SceneContext) -> QueryAnswer:
        self.calls += 1
        self.last_question = question
        if self.latency_s:
            time.sleep(self.latency_s)
        if self.fail:
            return QueryAnswer.failure("stub forced failure", source="stub")

        t0 = time.monotonic()
        text = self._answer(question.lower().strip(), context)
        return QueryAnswer(
            text=text,
            source="stub",
            latency_ms=(time.monotonic() - t0) * 1000.0,
        )

    # -- intent matching (deterministic) ----------------------------------
    def _answer(self, q: str, ctx: SceneContext) -> str:
        if ctx.is_empty():
            return "I don't have any scene data yet."

        entities = _entities(ctx)
        counts = _counts(entities)
        snap = ctx.snapshot or {}

        # recent events — "what happened", "what just", "recent", "any events"
        if any(k in q for k in ("what happened", "what just", "recent", "any event", "events")):
            evs = ctx.events[-5:]
            if not evs:
                return "No events recorded yet."
            lines = "; ".join(e.get("message", e.get("type", "?")) for e in evs)
            return f"Recent events: {lines}."

        # zones / breaches — "breach", "restricted", "who is in <zone>"
        if any(k in q for k in ("breach", "restricted", "trespass", "intrud")):
            breaches = [e for e in ctx.events if e.get("type") == "zone_breach"]
            if breaches:
                return f"Yes — {len(breaches)} zone breach event(s). Latest: {breaches[-1].get('message')}."
            return "No restricted-zone breaches recorded."
        occ = {k: v for k, v in (snap.get("zone_occupancy") or {}).items() if v}
        if "zone" in q or "in the " in q:
            if not occ:
                return "No zones are currently occupied."
            parts = ", ".join(f"{k}: {len(v)} entity(ies)" for k, v in sorted(occ.items()))
            return f"Zone occupancy — {parts}."

        # activity — "how busy", "activity", "how active"
        if any(k in q for k in ("busy", "activity", "active", "how much movement")):
            act = snap.get("activity") or {}
            return f"Activity is {act.get('label', 'unknown')} (level {act.get('level', 0)})."

        # what's happening / describe — defer to the semantic note
        if any(k in q for k in ("happening", "going on", "describe", "what do you see", "what's the scene")):
            sem = (snap.get("semantic") or {})
            if sem.get("text"):
                stale = " (note may be stale)" if sem.get("stale") else ""
                return f"{sem['text']}{stale}"
            return f"I currently see {_summarize(counts)}."

        # count — "how many", "number of", "count"
        if any(k in q for k in ("how many", "number of", "count", "how much")):
            label = _referenced_label(q, counts)
            if label is not None:
                return f"{counts.get(label, 0)} {label}(s) currently in view."
            total = sum(counts.values())
            return f"{total} tracked object(s) in view: {_summarize(counts)}."

        # presence — "is there", "are there", "do you see", "anyone"
        if any(k in q for k in ("is there", "are there", "do you see", "any ", "anyone", "anybody")):
            label = _referenced_label(q, counts)
            if label is not None:
                n = counts.get(label, 0)
                return f"{'Yes' if n else 'No'} — {n} {label}(s) in view." if n else \
                    f"No {label}(s) in view right now."
            return f"I currently see {_summarize(counts)}."

        # fallback — compact scene summary
        act = snap.get("activity") or {}
        return (
            f"I currently see {_summarize(counts)}; activity is "
            f"{act.get('label', 'unknown')}."
        )
