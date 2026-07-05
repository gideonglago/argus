"""
TOON — Token-Oriented Object Notation, applied *only at the LLM boundary*.

The scene snapshot and event log are **uniform arrays** (`entities[]`, events all
share the same keys). Serialized as JSON, every row repeats every key — pure
token overhead. TOON encodes a uniform array as a single header naming the
columns once, then one compact comma-separated row per item:

    entities[2]{track_id,label,confidence,zones,speed,age_seconds}:
      1,person,0.91,[vault],0.02,12.3
      2,person,0.88,[],0.0,5.1

That is ~40% fewer tokens on our shapes (measured — see
`streaming.query.benchmark_tokens`) with equal or better parse accuracy for an
LLM, which is why it is worth doing where scene state is fed to a model.

Scope & tradeoff (deliberate): this is a *minimal* encoder for the subset TOON we
actually emit — uniform arrays of flat-ish dicts, with nested scalar arrays
(`bbox`, `zones`) and small dicts (`data`) rendered inline. We do NOT depend on
the external `toon-format` library: our shapes are fixed and this stays zero-dep,
fully tested, and trivially reversible if we later adopt the lib. Encoding is
one-directional (state → prompt); there is no parser here by design.

Nothing below Tier 6 uses this — `SceneState.snapshot()` stays pure JSON so the
PowerSync/DB/dashboard payloads are unaffected.
"""

from __future__ import annotations

import json
from typing import Any, List, Optional, Sequence


def _fmt_float(v: float) -> str:
    # Values are already rounded upstream (snapshot()/to_dict()); `g` trims the
    # trailing zeros JSON would keep ("12.30" -> "12.3", "0.0" -> "0").
    return f"{v:g}"


def _cell(v: Any) -> str:
    """Render one value as a single TOON cell (no bare field delimiters)."""
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, float):
        return _fmt_float(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, (list, tuple)):
        # Nested scalar array (bbox, zones) — space-delimited so inner values
        # never collide with the comma column delimiter. Empty -> "[]".
        return "[" + " ".join(_cell(x) for x in v) + "]"
    if isinstance(v, dict):
        # Small nested object (event `data`) — compact JSON, quoted if it would
        # otherwise break the row.
        return _quote_if_needed(json.dumps(v, separators=(",", ":"), sort_keys=True))
    return _quote_if_needed(str(v))


def _quote_if_needed(s: str) -> str:
    if any(c in s for c in (",", '"', "\n")):
        return '"' + s.replace('"', '\\"') + '"'
    return s


def to_toon(
    rows: Sequence[dict],
    name: str,
    *,
    columns: Optional[Sequence[str]] = None,
) -> str:
    """Encode a uniform array of dicts as a TOON table.

    `columns` fixes the column order (and which keys to emit); by default the keys
    of the first row are used. Rows missing a column render `null` for it. An
    empty array collapses to a single ``name[0]:`` line.
    """
    rows = list(rows)
    if not rows:
        return f"{name}[0]:"
    cols: List[str] = list(columns) if columns is not None else list(rows[0].keys())
    header = f"{name}[{len(rows)}]{{{','.join(cols)}}}:"
    lines = [header]
    for row in rows:
        lines.append("  " + ",".join(_cell(row.get(c)) for c in cols))
    return "\n".join(lines)


# Chat-useful column order for the entity table. `snapshot()` emits more fields
# (bbox, first_seen_wall, status); the full set is available by passing
# columns=None, but this compact view is what the prompt actually needs.
ENTITY_COLUMNS = (
    "track_id",
    "label",
    "confidence",
    "zones",
    "speed",
    "age_seconds",
)
EVENT_COLUMNS = ("seq", "type", "ts_wall", "message")


def encode_snapshot(
    snapshot: dict,
    events: Optional[Sequence[dict]] = None,
    *,
    entity_columns: Optional[Sequence[str]] = ENTITY_COLUMNS,
    event_columns: Optional[Sequence[str]] = EVENT_COLUMNS,
    full: bool = False,
) -> str:
    """Hybrid encode a scene snapshot (+ optional events) for a prompt.

    Scalars and small nested objects (source, activity, semantic, zones) go on
    compact scalar lines; the uniform arrays (`entities`, `events`) become TOON
    tables. `full=True` emits every entity/event field (used by the token
    benchmark for an apples-to-apples JSON-vs-TOON comparison).
    """
    ent_cols = None if full else entity_columns
    ev_cols = None if full else event_columns

    lines: List[str] = ["scene:"]
    fw, fh = (snapshot.get("frame_size") or [0, 0])[:2]
    act = snapshot.get("activity") or {}
    lines.append(
        f"  source={snapshot.get('source_id')} frame_seq={snapshot.get('frame_seq')} "
        f"size={fw}x{fh} entities={snapshot.get('entity_count')} "
        f"activity={act.get('label')}({_cell(act.get('level'))})"
    )
    sem = snapshot.get("semantic") or {}
    if sem.get("text"):
        stale = " (stale)" if sem.get("stale") else ""
        age = sem.get("age_seconds")
        age_s = f" [{_cell(age)}s ago]" if age is not None else ""
        lines.append(f"  semantic={_quote_if_needed(sem['text'])}{age_s}{stale}")
    occ = {k: v for k, v in (snapshot.get("zone_occupancy") or {}).items() if v}
    if occ:
        lines.append("  zones=" + json.dumps(occ, separators=(",", ":"), sort_keys=True))

    lines.append(to_toon(snapshot.get("entities") or [], "entities", columns=ent_cols))
    if events is not None:
        lines.append(to_toon(list(events), "events", columns=ev_cols))
    return "\n".join(lines)
