"""
JSON-vs-TOON token benchmark — adopt TOON on measured numbers, not blog claims.

TOON (see `streaming.query.toon`) is only worth applying at the LLM boundary if it
actually saves tokens on *our* shapes. This measures that: it renders a
representative scene snapshot + event log both as compact JSON and as TOON, counts
tokens each way, and reports the saving.

Token counting prefers a real subword tokenizer (a Hugging Face tokenizer for the
query model — `transformers` is already installed) so the number matches what the
model sees; if none is available offline it falls back to a word/punctuation
heuristic, which still demonstrates the structural win.

    ./.venv/bin/python -m streaming.query.benchmark_tokens
    ./.venv/bin/python -m streaming.query.benchmark_tokens --entities 12 --tokenizer mlx-community/Qwen2.5-3B-Instruct-4bit
"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Callable, List, Optional, Tuple

from streaming.query.toon import encode_snapshot

_WORD_RE = re.compile(r"\w+|[^\w\s]")


def heuristic_tokens(text: str) -> int:
    """Word + punctuation count — a decent stand-in for subword tokens, no deps."""
    return len(_WORD_RE.findall(text))


def load_tokenizer(model_id: str) -> Optional[Callable[[str], int]]:
    """Return a token-counter backed by a real HF tokenizer, or None if offline."""
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(model_id)
        return lambda text: len(tok.encode(text))
    except Exception:  # noqa: BLE001 — no transformers / no network / unknown model
        return None


def count_tokens(text: str, counter: Optional[Callable[[str], int]] = None) -> int:
    return counter(text) if counter is not None else heuristic_tokens(text)


def sample_scene(n_entities: int = 4, n_events: int = 6) -> Tuple[dict, List[dict]]:
    """Build a representative snapshot + event log from the real dataclasses."""
    from streaming.scene.events import EventLog, EventType
    from streaming.scene.state import Entity, EntityStatus, SceneState

    now = time.monotonic()
    wall = time.time()
    st = SceneState(source_id="cam1", frame_width=1280, frame_height=720, frame_seq=1837)
    st.last_update_monotonic = now
    for i in range(n_entities):
        e = Entity(
            track_id=i + 1,
            label="person" if i % 2 == 0 else "chair",
            class_id=0 if i % 2 == 0 else 56,
            confidence=round(0.92 - 0.03 * i, 3),
            bbox=(100.0 + i * 40, 120.0, 240.0 + i * 40, 600.0),
            status=EntityStatus.CONFIRMED,
            first_seen_monotonic=now - 10 - i,
            last_seen_monotonic=now,
            first_seen_wall=wall - 10 - i,
            zones={"lobby"} if i == 0 else set(),
            speed=round(0.02 * i, 4),
        )
        st.entities[e.track_id] = e
    st.zone_occupancy = {"lobby": {1}}
    st.activity_level = 0.124
    st.activity_label = "low"
    st.semantic.text = "A person is walking through the lobby toward the reception desk."
    st.semantic.ts_monotonic = now - 2
    st.semantic.source = "fastvlm"
    snapshot = st.snapshot()

    log = EventLog()
    kinds = [
        (EventType.ENTITY_ENTERED, "person#1 entered", {}),
        (EventType.ZONE_ENTERED, "person#1 entered lobby", {"zone": "lobby"}),
        (EventType.ACTIVITY_CHANGE, "activity → low", {"from": "idle", "to": "low"}),
        (EventType.SEMANTIC_NOTE, "semantic refreshed", {}),
        (EventType.ENTITY_ENTERED, "person#3 entered", {}),
        (EventType.ZONE_BREACH, "person#3 breached vault", {"zone": "vault"}),
    ]
    for i in range(min(n_events, len(kinds))):
        typ, msg, data = kinds[i]
        log.emit(typ, now - 10 + i, "cam1", msg, data)
    events = [e.to_dict() for e in log.recent()]
    return snapshot, events


def benchmark(
    snapshot: dict,
    events: List[dict],
    counter: Optional[Callable[[str], int]] = None,
) -> dict:
    """Render the same data as JSON and TOON; return token counts + saving."""
    json_text = json.dumps({"scene": snapshot, "events": events}, separators=(",", ":"))
    toon_text = encode_snapshot(snapshot, events, full=True)
    json_tokens = count_tokens(json_text, counter)
    toon_tokens = count_tokens(toon_text, counter)
    saved = json_tokens - toon_tokens
    saved_pct = (saved / json_tokens * 100.0) if json_tokens else 0.0
    return {
        "json_chars": len(json_text),
        "toon_chars": len(toon_text),
        "json_tokens": json_tokens,
        "toon_tokens": toon_tokens,
        "saved_tokens": saved,
        "saved_pct": round(saved_pct, 1),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="JSON vs TOON token benchmark")
    p.add_argument("--entities", type=int, default=4)
    p.add_argument("--events", type=int, default=6)
    p.add_argument("--tokenizer", type=str, default="mlx-community/Qwen2.5-3B-Instruct-4bit",
                   help="HF model id for a real token count (falls back to heuristic offline)")
    p.add_argument("--show", action="store_true", help="print both renderings")
    args = p.parse_args(argv)

    snapshot, events = sample_scene(args.entities, args.events)
    counter = load_tokenizer(args.tokenizer)
    kind = f"real ({args.tokenizer})" if counter else "heuristic (word+punct)"
    res = benchmark(snapshot, events, counter)

    if args.show:
        print("=== JSON ===")
        print(json.dumps({"scene": snapshot, "events": events}, separators=(",", ":")))
        print("\n=== TOON ===")
        print(encode_snapshot(snapshot, events, full=True))
        print()

    print(f"tokenizer:     {kind}")
    print(f"entities={args.entities} events={args.events}")
    print(f"{'':12s} {'chars':>8s} {'tokens':>8s}")
    print(f"{'JSON':12s} {res['json_chars']:8d} {res['json_tokens']:8d}")
    print(f"{'TOON':12s} {res['toon_chars']:8d} {res['toon_tokens']:8d}")
    print(f"saved:         {res['saved_tokens']:8d} tokens  ({res['saved_pct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
