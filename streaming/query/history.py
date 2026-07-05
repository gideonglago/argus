"""
History store — the thread-safe read source the chat/query layer sees.

The query layer runs *off* the pipeline thread (a REPL, an HTTP handler). Per the
threading doctrine in `streaming/sync/sink.py`, it must NEVER touch the live,
mutable `SceneState`/`Entity` objects while Tier 1 is mutating them. So instead of
reading the tracker directly, chat reads from a `HistoryStore` that is fed through
the ordinary `StateSink` seam — `on_snapshot`/`on_event` fire on the pipeline
thread and drop already-serialized dicts into bounded buffers.

`InMemoryHistoryStore` IS a `StateSink`: plug it into the `SinkHub` alongside the
dashboard / PowerSync sink and it captures both the live snapshot (drop-stale,
size-1) and a bounded rolling window of recent snapshots + events — enough to
answer "what's happening now" and "what happened a minute ago" with zero infra.

A Postgres-backed `PgHistoryStore` (reading the `scene_state`/`scene_events`
tables `PowerSyncSink` already writes) is the natural durable implementation of
the same read contract — parked until there is a DB to point at.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Deque, Iterable, List, Optional, Tuple

from streaming.scene.events import Event
from streaming.sync.sink import StateSink


class HistoryStore(ABC):
    """Read contract for live + historical scene state. Thread-safe for readers."""

    @abstractmethod
    def latest_snapshot(self) -> Optional[dict]:
        """The most recent full scene snapshot (JSON-ready dict), or None."""

    @abstractmethod
    def recent_events(
        self, n: Optional[int] = None, types: Optional[Iterable[str]] = None
    ) -> List[dict]:
        """Most-recent-last event dicts, optionally filtered by type and count."""

    @abstractmethod
    def events_between(self, t0: float, t1: float) -> List[dict]:
        """Event dicts whose wall time falls in [t0, t1]."""

    @abstractmethod
    def snapshots_between(self, t0: float, t1: float) -> List[dict]:
        """Snapshot dicts captured in [t0, t1] (wall time)."""


class InMemoryHistoryStore(StateSink, HistoryStore):
    """A `StateSink` that doubles as an in-memory `HistoryStore`.

    Writer side (`on_event`/`on_snapshot`) runs on the pipeline thread and must be
    cheap + non-blocking — it only appends to bounded deques under a short lock.
    Reader side (the query methods) copies out under the same lock, so the chat
    thread never observes a torn structure.
    """

    def __init__(self, *, max_snapshots: int = 900, max_events: int = 4000) -> None:
        self._lock = threading.Lock()
        self._latest: Optional[dict] = None
        # (ts_wall, snapshot) — tagged at receipt so time queries work even though
        # the snapshot dict itself carries no wall clock.
        self._snapshots: Deque[Tuple[float, dict]] = deque(maxlen=max_snapshots)
        self._events: Deque[dict] = deque(maxlen=max_events)
        self.snapshots_seen = 0
        self.events_seen = 0

    # -- StateSink (pipeline thread; cheap, non-blocking) -----------------
    def on_snapshot(self, snapshot: dict) -> None:
        now = time.time()
        with self._lock:
            self._latest = snapshot          # drop-stale: latest always wins
            self._snapshots.append((now, snapshot))
            self.snapshots_seen += 1

    def on_event(self, event: Event) -> None:
        d = event.to_dict()
        with self._lock:
            self._events.append(d)
            self.events_seen += 1

    def close(self) -> None:  # nothing to release
        pass

    # -- HistoryStore (reader thread; copies out under lock) --------------
    def latest_snapshot(self) -> Optional[dict]:
        with self._lock:
            return self._latest

    def recent_events(
        self, n: Optional[int] = None, types: Optional[Iterable[str]] = None
    ) -> List[dict]:
        with self._lock:
            evs = list(self._events)
        if types is not None:
            wanted = set(types)
            evs = [e for e in evs if e.get("type") in wanted]
        if n is not None:
            evs = evs[-n:]
        return evs

    def events_between(self, t0: float, t1: float) -> List[dict]:
        lo, hi = (t0, t1) if t0 <= t1 else (t1, t0)
        with self._lock:
            evs = list(self._events)
        return [e for e in evs if lo <= e.get("ts_wall", 0.0) <= hi]

    def snapshots_between(self, t0: float, t1: float) -> List[dict]:
        lo, hi = (t0, t1) if t0 <= t1 else (t1, t0)
        with self._lock:
            snaps = list(self._snapshots)
        return [snap for (ts, snap) in snaps if lo <= ts <= hi]

    def snapshot_at(self, t: float) -> Optional[dict]:
        """The most recent snapshot captured at or before wall time `t`."""
        with self._lock:
            snaps = list(self._snapshots)
        best: Optional[dict] = None
        for ts, snap in snaps:
            if ts <= t:
                best = snap
            else:
                break
        return best
