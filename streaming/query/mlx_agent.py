"""
MlxQueryAgent — the query layer backed by a local text LLM on MLX (Apple Silicon).

This is the on-device default: it keeps the conversational layer consistent with
the Tier-2 pivot (everything runs on the M-series GPU, no frames or state leave
the box, no API key). It reuses `mlx_lm` — already present from the Tier-2 stack —
so it adds no new dependency; the model weights download to the HF cache on first
use, exactly like FastVLM.

`mlx_lm` is imported lazily on first `ask()`, so this module stays importable
(and the test suite runs against the stub) on any machine without MLX. `ask()`
never raises: a missing module, a failed download, or a generation error comes
back as `QueryAnswer.failure()` and the chat says so.

Default weights: mlx-community/Qwen2.5-3B-Instruct-4bit (~1.8GB, strong
instruction following at real-time-friendly speed on an M3). Swap via `model=`.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from streaming.query.agent import (
    SYSTEM_PROMPT,
    QueryAgent,
    QueryAnswer,
    build_prompt,
)
from streaming.query.context import SceneContext

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"


class MlxQueryAgent(QueryAgent):
    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        *,
        max_tokens: int = 220,
    ) -> None:
        self._model_id = model
        self._max_tokens = max_tokens
        self._model = None
        self._tokenizer = None

    @property
    def name(self) -> str:
        return f"mlx:{self._model_id}"

    # -- lazy load ---------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from mlx_lm import load  # type: ignore

        logger.info("loading query LLM %s via MLX…", self._model_id)
        self._model, self._tokenizer = load(self._model_id)

    def _format_prompt(self, question: str, context: SceneContext) -> str:
        """Apply the model's chat template; fall back to a plain prompt."""
        user = build_prompt(question, context)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        try:
            return self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        except Exception:  # noqa: BLE001 — tokenizer without a chat template
            return f"{SYSTEM_PROMPT}\n\n{user}"

    def _generate(self, prompt: str) -> str:
        """Call mlx_lm.generate across known kwarg variants, return text."""
        from mlx_lm import generate  # type: ignore

        attempts = (
            lambda: generate(self._model, self._tokenizer, prompt=prompt,
                             max_tokens=self._max_tokens, verbose=False),
            lambda: generate(self._model, self._tokenizer, prompt,
                             max_tokens=self._max_tokens, verbose=False),
            lambda: generate(self._model, self._tokenizer, prompt=prompt,
                             max_tokens=self._max_tokens),
        )
        last_err: Optional[Exception] = None
        for call in attempts:
            try:
                return call()
            except TypeError as exc:  # signature drift — try the next variant
                last_err = exc
                continue
        raise last_err if last_err else RuntimeError("mlx_lm.generate failed")

    # -- QueryAgent --------------------------------------------------------
    def ask(self, question: str, context: SceneContext) -> QueryAnswer:
        t0 = time.monotonic()
        try:
            self._ensure_loaded()
            prompt = self._format_prompt(question, context)
            text = self._generate(prompt).strip()
            return QueryAnswer(
                text=text,
                source=self.name,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001 — never take down the caller
            logger.warning("MLX query failed: %s", exc)
            return QueryAnswer.failure(f"mlx error: {exc}", source=self.name)
