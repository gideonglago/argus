"""
Tier 6 — the query layer's contract.

A `QueryAgent` answers a natural-language question about the scene, grounded in a
`SceneContext` (current snapshot + relevant events). It is the exact analogue of
Tier 2's `SceneUnderstander`: one swappable interface, several backends (a
deterministic stub, a local on-device LLM, a cloud LLM), and a hard rule that
`ask()` MUST NOT raise — a model/network/key failure comes back as
`QueryAnswer.failure()` so the chat degrades gracefully instead of crashing.

The system prompt is shared by every backend and is deliberately anti-
hallucination: the model answers *only* from the provided state and says so when
the state does not support an answer, rather than inventing detail.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from streaming.query.context import SceneContext


@dataclass(slots=True)
class QueryAnswer:
    """One answer to a scene question."""

    text: str
    ok: bool = True                 # False if the backend failed (text is the reason)
    latency_ms: float = 0.0
    source: str = "query"           # backend / model identifier

    @classmethod
    def failure(cls, reason: str, source: str = "query") -> "QueryAnswer":
        return cls(text=reason, ok=False, source=source)


SYSTEM_PROMPT = (
    "You are Argus, a real-time camera analyst. You answer questions about what a "
    "live camera currently sees, using ONLY the structured scene state provided.\n"
    "The state is given in TOON (a compact table format): a header line "
    "'entities[N]{col,...}:' names the columns, then one row per tracked entity; "
    "an 'events[N]{...}:' table lists recent derived events, oldest first.\n"
    "Rules:\n"
    "- Answer strictly from the given state. Do NOT invent entities, counts, or "
    "events that are not present.\n"
    "- If the state does not contain the answer, say so plainly (e.g. \"I don't "
    "see that in the current view\").\n"
    "- Be concise and concrete. Prefer specifics from the state — labels, counts, "
    "zone names, how long something has been present, the latest semantic note.\n"
    "- 'entities' are what the detector is tracking right now; 'events' are things "
    "that already happened (entered/exited/zone breach/activity change)."
)


def build_prompt(question: str, context: SceneContext, *, fmt: str = "toon") -> str:
    """Compose the full user-turn text: grounding block + the question."""
    grounding = context.to_prompt(fmt=fmt)
    return f"{grounding}\n\nQuestion: {question.strip()}\nAnswer:"


class QueryAgent(ABC):
    """A swappable natural-language backend over scene state."""

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def ask(self, question: str, context: SceneContext) -> QueryAnswer:
        """Answer `question` grounded in `context`.

        Implementations MUST NOT raise — wrap any failure in
        `QueryAnswer.failure()` so a model/network hiccup degrades gracefully.
        """
        raise NotImplementedError
