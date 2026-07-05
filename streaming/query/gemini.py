"""
GeminiQueryAgent — the query layer backed by Google Gemini (cloud).

The swappable *cloud* alternate to the on-device `MlxQueryAgent`: fastest and
highest-quality answers, at the cost of shipping the scene-state text off-device
and needing an API key. It is the "cloud fallback" seam from the pivot.

Uses the unified `google-genai` SDK, imported lazily so this module stays
importable without it installed. The client is built on first `ask()` from
`GEMINI_API_KEY` (or `GOOGLE_API_KEY`). Everything is wrapped: a missing package,
a missing key, or an API error becomes `QueryAnswer.failure()` — the chat degrades
instead of crashing.

Enable it with:
    ./.venv/bin/pip install google-genai
    export GEMINI_API_KEY=…

Only the scene state (TOON text) is sent — never image frames (grounded-image
chat is a future seam that depends on a FrameStore we have not built yet).
Optional `grounding=True` turns on Google Search grounding, like the original
per-video chat; off by default so answers stay strictly about the scene.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from streaming.query.agent import SYSTEM_PROMPT, QueryAgent, QueryAnswer, build_prompt
from streaming.query.context import SceneContext

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gemini-2.5-flash"


class GeminiQueryAgent(QueryAgent):
    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        *,
        api_key: Optional[str] = None,
        grounding: bool = False,
        temperature: float = 0.2,
    ) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self._grounding = grounding
        self._temperature = temperature
        self._client = None

    @property
    def name(self) -> str:
        return f"gemini:{self._model}"

    # -- lazy client -------------------------------------------------------
    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise RuntimeError("no API key (set GEMINI_API_KEY or pass api_key=)")
        from google import genai  # type: ignore

        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _config(self):
        from google.genai import types  # type: ignore

        tools = None
        if self._grounding:
            tools = [types.Tool(google_search=types.GoogleSearch())]
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self._temperature,
            tools=tools,
        )

    # -- QueryAgent --------------------------------------------------------
    def ask(self, question: str, context: SceneContext) -> QueryAnswer:
        t0 = time.monotonic()
        try:
            client = self._ensure_client()
            user = build_prompt(question, context)
            resp = client.models.generate_content(
                model=self._model,
                contents=user,
                config=self._config(),
            )
            text = (getattr(resp, "text", None) or "").strip()
            if not text:
                return QueryAnswer.failure("gemini returned no text", source=self.name)
            return QueryAnswer(
                text=text,
                source=self.name,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001 — never take down the caller
            logger.warning("Gemini query failed: %s", exc)
            return QueryAnswer.failure(f"gemini error: {exc}", source=self.name)
