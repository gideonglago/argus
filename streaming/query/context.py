"""
Context assembly — turn the live+historical store into a compact grounding block.

This is the *retrieval* half of the query layer, and it is deliberately pure (no
LLM, no I/O beyond the in-memory store): given a `HistoryStore` and a question, it
gathers the current snapshot plus the relevant slice of the event log into a
`SceneContext`, and renders it to the prompt string every backend shares.

Rendering uses TOON (`streaming.query.toon`) for the uniform arrays and compact
scalars for the rest — the token win lives here, at the model boundary. A `json`
format is kept for A/B comparison and as a fallback.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import List, Optional

from streaming.query import toon
from streaming.query.history import HistoryStore

# Words that suggest the question is about the past, not the live frame — when
# present we widen the event window so "what happened earlier?" has something to
# reason over.
_HISTORICAL_HINTS = (
    "ago",
    "earlier",
    "before",
    "happened",
    "was there",
    "were there",
    "did ",
    "has ",
    "have ",
    "history",
    "minute",
    "hour",
    "recently",
    "last ",
    "past ",
)


def looks_historical(question: Optional[str]) -> bool:
    if not question:
        return False
    q = question.lower()
    return any(h in q for h in _HISTORICAL_HINTS)


@dataclass(slots=True)
class SceneContext:
    """The grounding handed to a QueryAgent: current snapshot + relevant events."""

    snapshot: Optional[dict]
    events: List[dict] = field(default_factory=list)
    question: Optional[str] = None
    historical: bool = False
    generated_at: float = field(default_factory=time.time)

    def is_empty(self) -> bool:
        return not self.snapshot and not self.events

    def to_prompt(self, fmt: str = "toon") -> str:
        """Render the grounding block. `fmt` is "toon" (default) or "json"."""
        if self.is_empty():
            return "scene: (no scene data yet — the stream has not produced a frame)"
        if fmt == "json":
            return json.dumps(
                {"scene": self.snapshot, "events": self.events},
                separators=(",", ":"),
                default=str,
            )
        return toon.encode_snapshot(self.snapshot or {}, self.events)


def build_context(
    store: HistoryStore,
    *,
    question: Optional[str] = None,
    max_events: int = 30,
    history_events: int = 200,
) -> SceneContext:
    """Assemble a `SceneContext` from the store (pure; no model, no network).

    "Now" questions get the latest snapshot + the last `max_events` events; a
    question that looks historical widens the event window to `history_events`.
    """
    snapshot = store.latest_snapshot()
    historical = looks_historical(question)
    n = history_events if historical else max_events
    events = store.recent_events(n=n)
    return SceneContext(
        snapshot=snapshot,
        events=events,
        question=question,
        historical=historical,
    )
