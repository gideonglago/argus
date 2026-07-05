"""
Tier 6 (query layer) tests — fully offline: no model, no key, no network.

Covers the TOON encoder, the JSON-vs-TOON token benchmark, the thread-safe
InMemoryHistoryStore, context assembly + prompt rendering, the deterministic
StubQueryAgent's intents, and the fail-soft paths of the real backends (which must
degrade to QueryAnswer.failure() rather than raise or reach out).
"""

from __future__ import annotations

import threading
import time

import pytest

from streaming.query import (
    InMemoryHistoryStore,
    StubQueryAgent,
    build_context,
    make_agent,
    to_toon,
)
from streaming.query.agent import QueryAgent, QueryAnswer, build_prompt
from streaming.query.benchmark_tokens import benchmark, sample_scene
from streaming.query.context import SceneContext, looks_historical
from streaming.query.toon import encode_snapshot
from streaming.scene.events import Event, EventLog, EventType


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _events_as_objects():
    """Real Event objects (a breach among them) for feeding a store."""
    log = EventLog()
    now = time.monotonic()
    log.emit(EventType.ENTITY_ENTERED, now - 10, "cam1", "person#1 entered")
    log.emit(EventType.ZONE_ENTERED, now - 8, "cam1", "person#1 entered lobby", {"zone": "lobby"})
    log.emit(EventType.ACTIVITY_CHANGE, now - 5, "cam1", "activity idle → low")
    log.emit(EventType.ENTITY_ENTERED, now - 3, "cam1", "person#3 entered")
    log.emit(EventType.ZONE_BREACH, now - 1, "cam1", "person#3 breached vault", {"zone": "vault"})
    return log.recent()


def _populated_store() -> InMemoryHistoryStore:
    store = InMemoryHistoryStore()
    snap, _ = sample_scene(n_entities=4, n_events=6)   # 2 person + 2 chair
    store.on_snapshot(snap)
    for ev in _events_as_objects():
        store.on_event(ev)
    return store


# --------------------------------------------------------------------------- #
# TOON encoder
# --------------------------------------------------------------------------- #
def test_to_toon_header_and_rows():
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    out = to_toon(rows, "things")
    lines = out.splitlines()
    assert lines[0] == "things[2]{a,b}:"
    assert lines[1] == "  1,x"
    assert lines[2] == "  2,y"


def test_to_toon_empty():
    assert to_toon([], "things") == "things[0]:"


def test_to_toon_nested_values_are_comma_safe():
    rows = [{"id": 1, "bbox": [1.0, 2.5, 3.0, 4.0], "zones": ["vault", "lobby"]}]
    out = to_toon(rows, "e")
    # nested arrays render space-delimited inside brackets, so the single data row
    # still has exactly one comma-per-column boundary between top-level cells.
    row = out.splitlines()[1]
    assert "[1 2.5 3 4]" in row
    assert "[vault lobby]" in row


def test_to_toon_dict_cell_is_quoted():
    rows = [{"type": "zone_breach", "data": {"zone": "vault", "n": 2}}]
    out = to_toon(rows, "ev")
    row = out.splitlines()[1]
    # the nested object becomes a quoted compact-json cell (it contains a comma,
    # so it is wrapped and its inner quotes escaped)
    assert row.startswith("  zone_breach,")
    assert "zone" in row and "vault" in row
    assert row.count('"') >= 2


def test_encode_snapshot_has_tables_and_semantic():
    snap, events = sample_scene()
    out = encode_snapshot(snap, events)
    assert "entities[" in out
    assert "events[" in out
    assert "reception desk" in out          # semantic note carried through
    assert "person" in out


# --------------------------------------------------------------------------- #
# token benchmark
# --------------------------------------------------------------------------- #
def test_benchmark_toon_saves_tokens():
    snap, events = sample_scene(n_entities=6, n_events=6)
    res = benchmark(snap, events)            # heuristic counter (offline)
    assert res["toon_tokens"] < res["json_tokens"]
    assert res["saved_pct"] > 0


# --------------------------------------------------------------------------- #
# InMemoryHistoryStore
# --------------------------------------------------------------------------- #
def test_history_buffers_latest_and_events():
    store = _populated_store()
    assert store.latest_snapshot() is not None
    assert store.latest_snapshot()["source_id"] == "cam1"
    evs = store.recent_events()
    assert len(evs) == 5
    assert evs[-1]["type"] == "zone_breach"


def test_history_recent_filter_and_count():
    store = _populated_store()
    breaches = store.recent_events(types=["zone_breach"])
    assert len(breaches) == 1
    assert store.recent_events(n=2)[-1]["type"] == "zone_breach"


def test_history_snapshot_drop_stale():
    store = InMemoryHistoryStore()
    store.on_snapshot({"source_id": "a", "frame_seq": 1})
    store.on_snapshot({"source_id": "a", "frame_seq": 2})
    assert store.latest_snapshot()["frame_seq"] == 2     # latest wins


def test_history_events_between():
    store = InMemoryHistoryStore()
    base = time.time()
    for i in range(5):
        store.on_event(Event(seq=i, type=EventType.ENTITY_ENTERED, ts_monotonic=0.0,
                             ts_wall=base + i, source_id="c", message=f"e{i}"))
    window = store.events_between(base + 1, base + 3)
    assert [e["message"] for e in window] == ["e1", "e2", "e3"]


def test_history_bounded_ring():
    store = InMemoryHistoryStore(max_events=10)
    for i in range(50):
        store.on_event(Event(seq=i, type=EventType.ENTITY_ENTERED, ts_monotonic=0.0,
                             ts_wall=0.0, source_id="c", message=f"e{i}"))
    assert len(store.recent_events()) == 10          # ring bounded
    assert store.events_seen == 50                   # but total is counted


def test_history_thread_safe_concurrent_write_read():
    store = InMemoryHistoryStore(max_events=5000)
    errors = []

    def writer():
        try:
            for i in range(1000):
                store.on_event(Event(seq=i, type=EventType.ENTITY_ENTERED, ts_monotonic=0.0,
                                     ts_wall=0.0, source_id="c", message=f"e{i}"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def reader():
        try:
            for _ in range(1000):
                store.recent_events(n=20)
                store.latest_snapshot()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert store.events_seen == 1000


# --------------------------------------------------------------------------- #
# context assembly
# --------------------------------------------------------------------------- #
def test_build_context_now():
    store = _populated_store()
    ctx = build_context(store, question="how many people?")
    assert ctx.snapshot is not None
    assert ctx.events
    assert ctx.historical is False


def test_build_context_historical_widens():
    assert looks_historical("what happened a minute ago?") is True
    assert looks_historical("how many people?") is False
    store = _populated_store()
    ctx = build_context(store, question="what happened earlier?")
    assert ctx.historical is True


def test_to_prompt_contains_scene_data():
    store = _populated_store()
    ctx = build_context(store, question="status?")
    prompt = ctx.to_prompt()
    assert "entities[" in prompt
    assert "person" in prompt
    full = build_prompt("status?", ctx)
    assert "Question: status?" in full


def test_empty_context():
    ctx = SceneContext(snapshot=None, events=[])
    assert ctx.is_empty()
    assert "no scene data" in ctx.to_prompt()


# --------------------------------------------------------------------------- #
# StubQueryAgent intents
# --------------------------------------------------------------------------- #
def _ctx():
    return build_context(_populated_store(), question=None)


def test_stub_count_people():
    ans = StubQueryAgent().ask("how many people are there?", _ctx())
    assert ans.ok
    assert "2 person" in ans.text


def test_stub_presence_absent():
    ans = StubQueryAgent().ask("is there a dog?", _ctx())
    assert "No" in ans.text


def test_stub_activity():
    ans = StubQueryAgent().ask("how busy is it?", _ctx())
    assert "low" in ans.text


def test_stub_breach():
    ans = StubQueryAgent().ask("was there any breach?", _ctx())
    assert "breach" in ans.text.lower()
    assert "vault" in ans.text


def test_stub_semantic():
    ans = StubQueryAgent().ask("what's happening?", _ctx())
    assert "reception desk" in ans.text


def test_stub_recent_events():
    ans = StubQueryAgent().ask("what just happened?", _ctx())
    assert "person#3" in ans.text or "breached" in ans.text


def test_stub_forced_failure_and_never_raises():
    ans = StubQueryAgent(fail=True).ask("anything", _ctx())
    assert ans.ok is False
    # empty scene must not crash
    empty = StubQueryAgent().ask("hello?", SceneContext(snapshot=None, events=[]))
    assert "don't have any scene data" in empty.text


# --------------------------------------------------------------------------- #
# real backends — fail-soft only (no deps / no env / no network)
# --------------------------------------------------------------------------- #
def test_make_agent_factory():
    assert isinstance(make_agent("stub"), StubQueryAgent)
    with pytest.raises(ValueError):
        make_agent("nope")


def test_gemini_missing_key_fails_soft(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from streaming.query.gemini import GeminiQueryAgent

    ans = GeminiQueryAgent(api_key=None).ask("hi", _ctx())
    assert ans.ok is False
    assert "api key" in ans.text.lower()


def test_mlx_load_failure_fails_soft(monkeypatch):
    from streaming.query.mlx_agent import MlxQueryAgent

    agent = MlxQueryAgent()

    def boom():
        raise RuntimeError("no mlx here")

    monkeypatch.setattr(agent, "_ensure_loaded", boom)
    ans = agent.ask("hi", _ctx())
    assert ans.ok is False
    assert "mlx error" in ans.text


def test_query_agents_are_subclasses():
    assert issubclass(StubQueryAgent, QueryAgent)
    assert isinstance(QueryAnswer.failure("x"), QueryAnswer)


# --------------------------------------------------------------------------- #
# dashboard chat integration (no HTTP server — the answer() path only)
# --------------------------------------------------------------------------- #
def test_dashboard_answer_enabled():
    from streaming.sync import LiveDashboard

    dash = LiveDashboard(query_agent=StubQueryAgent(), history=_populated_store())
    assert dash.chat_enabled is True
    res = dash.answer("how many people are there?")
    assert res["ok"] is True
    assert "2 person" in res["text"]
    assert res["source"] == "stub"


def test_dashboard_answer_disabled_without_agent():
    from streaming.sync import LiveDashboard

    dash = LiveDashboard()
    assert dash.chat_enabled is False
    res = dash.answer("hello?")
    assert res["ok"] is False
    assert "not enabled" in res["text"]


def test_dashboard_answer_empty_question():
    from streaming.sync import LiveDashboard

    dash = LiveDashboard(query_agent=StubQueryAgent(), history=_populated_store())
    res = dash.answer("   ")
    assert res["ok"] is False
    assert "empty" in res["text"]


def test_dashboard_video_encode_and_offer():
    pytest.importorskip("cv2")
    import numpy as np

    from streaming.frame import Frame
    from streaming.sync import LiveDashboard

    dash = LiveDashboard()
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    jpg = dash._encode(rgb)
    assert jpg is not None and jpg[:2] == b"\xff\xd8"  # JPEG start-of-image marker

    dash.offer_frame(Frame(data=rgb, seq=1, ts_monotonic=0.0, source_id="t"))
    with dash._frame_lock:
        assert dash._latest_jpeg is not None
