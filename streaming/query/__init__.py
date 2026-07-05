"""
Tier 6 — the query layer. Conversational Q&A over live + historical scene state.

A `QueryAgent` (swappable: stub / local MLX / cloud Gemini) answers natural-
language questions grounded in a `SceneContext` built from an
`InMemoryHistoryStore` — the thread-safe read source fed through the Tier-4
`StateSink` seam, so chat never races Tier 1. Scene state is rendered to the model
in TOON at the boundary for a measured token saving (see `benchmark_tokens`).

    from streaming.query import (
        InMemoryHistoryStore, build_context, StubQueryAgent, MlxQueryAgent,
    )
"""

from streaming.query.agent import QueryAgent, QueryAnswer, build_prompt
from streaming.query.context import SceneContext, build_context, looks_historical
from streaming.query.history import HistoryStore, InMemoryHistoryStore
from streaming.query.stub import StubQueryAgent
from streaming.query.toon import encode_snapshot, to_toon

__all__ = [
    "QueryAgent",
    "QueryAnswer",
    "build_prompt",
    "SceneContext",
    "build_context",
    "looks_historical",
    "HistoryStore",
    "InMemoryHistoryStore",
    "StubQueryAgent",
    "to_toon",
    "encode_snapshot",
]


# Heavy/optional backends are import-on-demand so the package (and tests) stay
# importable without mlx_lm / google-genai present.
def make_agent(kind: str, **kwargs) -> QueryAgent:
    """Factory: 'stub' | 'mlx' | 'gemini' -> a QueryAgent (lazy backend imports)."""
    kind = kind.lower()
    if kind == "stub":
        return StubQueryAgent(**kwargs)
    if kind == "mlx":
        from streaming.query.mlx_agent import MlxQueryAgent

        return MlxQueryAgent(**kwargs)
    if kind == "gemini":
        from streaming.query.gemini import GeminiQueryAgent

        return GeminiQueryAgent(**kwargs)
    raise ValueError(f"unknown query backend: {kind!r} (want stub|mlx|gemini)")
