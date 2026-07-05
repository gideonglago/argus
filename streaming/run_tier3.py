"""
Phase 3 — Tier 3 runner: source → Tier 1 (YOLO+track) → SceneTracker → live
scene state + derived event log.

This is the first time the three layers run together. Tier 1 produces
DetectionResults; the SceneTracker folds them into SceneState and emits events;
we print a compact live readout and stream events as they fire. Events are also
echoed through a subscriber to demonstrate the PowerSync-push seam (Tier 4).

Examples (from the repo root, with the streaming venv):

  # Sample clip with people — best first test, no camera needed:
  ./.venv/bin/python -m streaming.run_tier3 --video stock-footage-lab-*.webm --seconds 15

  # With a restricted zone over the right third of the frame:
  ./.venv/bin/python -m streaming.run_tier3 --video stock-footage-lab-*.webm \
      --zone "vault:restricted:0.66,0,1,1" --seconds 15

  # Live camera / iPhone Continuity:
  ./.venv/bin/python -m streaming.run_tier3 --device 0

  # With Tier 2 semantic understanding (stub = no model; fastvlm = real, on-device):
  ./.venv/bin/python -m streaming.run_tier3 --video stock-footage-lab-*.webm --vlm stub
  ./.venv/bin/python -m streaming.run_tier3 --device 0 --vlm fastvlm   # needs: pip install mlx-vlm pillow

  # Live browser dashboard (open http://127.0.0.1:8800):
  ./.venv/bin/python -m streaming.run_tier3 --device 0 --vlm fastvlm --dashboard
  # Persist to Postgres for PowerSync (needs DATABASE_URL + psycopg):
  ./.venv/bin/python -m streaming.run_tier3 --device 0 --powersync

  # Tier 6 — ask questions in the terminal about the live scene:
  ./.venv/bin/python -m streaming.run_tier3 --video stock-footage-lab-*.webm --chat --llm stub
  ./.venv/bin/python -m streaming.run_tier3 --device 0 --vlm fastvlm --chat --llm mlx    # on-device
  # (--llm gemini needs: pip install google-genai + export GEMINI_API_KEY)

Zone syntax (repeatable):  NAME:KIND:x1,y1,x2,y2   (coords normalized 0..1,
KIND = area|restricted). Rectangles only from the CLI; richer polygons go
through the Zone API directly.
"""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time

from streaming.query import InMemoryHistoryStore, build_context, make_agent
from streaming.scene import SceneTracker, Zone, ZoneKind
from streaming.sources.ffmpeg_process import FFmpegProcessSource
from streaming.sources.pyav_source import PyAVSource
from streaming.sync import LiveDashboard, SinkHub, StatePublisher
from streaming.tier1.yolo_detector import YoloDetector
from streaming.tier2 import StubSceneUnderstander, Tier2Controller


def _chat_repl(store, agent, stop) -> None:
    """Read questions from stdin and answer them against the (thread-safe) store.

    Runs in a daemon thread so it never blocks the pipeline. It only ever reads
    the InMemoryHistoryStore — never the live tracker — so there is no race with
    Tier 1. The first question with an mlx/gemini backend triggers a one-time
    model load/download, which stalls only this thread.
    """
    print(f"\n[chat] query layer ready ({agent.name}). Ask a question, or 'quit'.")
    while not stop["v"]:
        try:
            q = input("ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not q:
            continue
        if q.lower() in ("quit", "exit", ":q"):
            return
        ctx = build_context(store, question=q)
        ans = agent.ask(q, ctx)
        tag = "" if ans.ok else " [error]"
        print(f"[chat]{tag} {ans.text}  ({ans.latency_ms:.0f}ms · {ans.source})")


def _build_source(args):
    if args.test:
        return FFmpegProcessSource.test("t3")
    if args.device is not None:
        return FFmpegProcessSource.avfoundation("t3", index=args.device)
    if args.rtsp:
        return PyAVSource.rtsp("t3", url=args.rtsp)
    return FFmpegProcessSource.file("t3", path=args.video)


def _parse_zone(spec: str) -> Zone:
    # NAME:KIND:x1,y1,x2,y2
    name, kind, coords = spec.split(":", 2)
    x1, y1, x2, y2 = (float(v) for v in coords.split(","))
    return Zone.rect(name, x1, y1, x2, y2, kind=ZoneKind(kind))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Tier 3 (scene state) runner")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--device", type=int, help="avfoundation device index")
    g.add_argument("--rtsp", type=str, help="rtsp:// (or any) stream URL")
    g.add_argument("--video", type=str, help="local video file (loops)")
    g.add_argument("--test", action="store_true", help="synthetic source")
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--model", type=str, default="yolo26n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--classes", type=str, default=None, help="comma-separated class ids")
    p.add_argument("--zone", action="append", default=[], help="NAME:KIND:x1,y1,x2,y2")
    p.add_argument("--max-fps", type=float, default=None)
    p.add_argument("--vlm", choices=["none", "stub", "fastvlm"], default="none",
                   help="Tier 2 semantic backend (default none)")
    p.add_argument("--heartbeat", type=float, default=8.0, help="Tier 2 heartbeat seconds")
    p.add_argument("--dashboard", nargs="?", const=8800, type=int, default=None,
                   metavar="PORT", help="serve a live browser dashboard (default port 8800)")
    p.add_argument("--powersync", action="store_true",
                   help="persist state+events to Postgres (needs DATABASE_URL + psycopg)")
    p.add_argument("--chat", action="store_true",
                   help="enable the Tier-6 query layer (ask questions in the terminal)")
    p.add_argument("--llm", choices=["stub", "mlx", "gemini"], default="stub",
                   help="chat backend: stub (offline) | mlx (on-device) | gemini (cloud)")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    classes = [int(c) for c in args.classes.split(",")] if args.classes else None
    detector = YoloDetector(args.model, conf=args.conf, imgsz=args.imgsz, classes=classes)
    zones = [_parse_zone(z) for z in args.zone]
    tracker = SceneTracker("t3", zones=zones)

    # Tier-4 seam: every derived event flows to this sink. Today it just prints;
    # tomorrow it is the PowerSync upsert. Suppressed under --chat so the raw event
    # firehose doesn't fight the REPL prompt (events stay queryable: "what just
    # happened?").
    if not args.chat:
        tracker.events.subscribe(
            lambda e: print(f"  ⚡ EVENT {e.type.value:16s} {e.message}")
        )

    # Tier 2 (optional): gated semantic understanding off the critical path.
    tier2 = None
    if args.vlm != "none":
        if args.vlm == "fastvlm":
            from streaming.tier2 import FastVLMUnderstander
            understander = FastVLMUnderstander()
        else:
            understander = StubSceneUnderstander(latency_s=0.3)
        tier2 = Tier2Controller(tracker, understander, heartbeat_s=args.heartbeat)

    # Tier 4/6 (optional): fan live state + events to a dashboard, Postgres, and/or
    # the in-memory history store the chat layer reads from.
    publisher = None
    dashboard = None
    history = None
    chat_agent = None
    if args.dashboard is not None or args.powersync or args.chat:
        hub = SinkHub()
        if args.chat:
            history = InMemoryHistoryStore()
            hub.add(history)                 # fed on the pipeline thread; chat reads it
            chat_agent = make_agent(args.llm)
        if args.dashboard is not None:
            # Passing the agent + history lights up the in-browser chat box too.
            dashboard = LiveDashboard(port=args.dashboard, query_agent=chat_agent, history=history)
            hub.add(dashboard)
        if args.powersync:
            from streaming.sync.powersync_sink import PowerSyncSink
            hub.add(PowerSyncSink())
        publisher = StatePublisher(tracker, hub, snapshot_interval_s=0.4)

    source = _build_source(args)
    stop = {"v": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(v=True))

    source.start()
    if tier2 is not None:
        tier2.start()
    if dashboard is not None:
        dashboard.start()
        print(f"[tier3] dashboard → http://127.0.0.1:{args.dashboard}")
    print(f"[tier3] source started; loading model + warming up… "
          f"zones={[z.name for z in zones]} vlm={args.vlm}")

    # Warmup (one-time model load / MPS compile / tracker init) — discard timing.
    while not stop["v"]:
        warm = source.read(timeout=2.0)
        if warm is not None:
            detector.detect(warm)
            break

    # Tier 6 (optional): chat REPL in a daemon thread once the pipeline is live.
    if history is not None and chat_agent is not None:
        threading.Thread(
            target=_chat_repl, args=(history, chat_agent, stop), name="chat", daemon=True
        ).start()

    started = time.monotonic()
    last_report = started
    processed = 0
    min_interval = (1.0 / args.max_fps) if args.max_fps else 0.0
    # Quieter live readout when chatting, so it doesn't fight the REPL prompt.
    report_interval = 5.0 if args.chat else 1.0

    try:
        while not stop["v"]:
            if args.seconds is not None and (time.monotonic() - started) >= args.seconds:
                break
            loop_t0 = time.monotonic()
            frame = source.read(timeout=1.0)
            if frame is None:
                print(f"[tier3] no frame (state={source.stats.state.value})")
                continue

            result = detector.detect(frame)
            state = tracker.update(result)
            if tier2 is not None:
                tier2.offer(frame)        # cheap; the worker decides when to look
            if dashboard is not None:
                dashboard.offer_frame(frame)   # cheap + throttled; feeds the /video stream
            if publisher is not None:
                publisher.tick(time.monotonic())   # cheap; snapshots on cadence
            processed += 1

            now = time.monotonic()
            if now - last_report >= report_interval:
                proc_fps = processed / (now - started)
                ents = state.confirmed_entities()
                occ = {k: len(v) for k, v in state.zone_occupancy.items() if v}
                sem = ""
                if tier2 is not None:
                    s = state.semantic
                    flag = "" if not s.is_stale(now, tracker.semantic_ttl_seconds) else " (stale)"
                    sem = f" | 💬 {s.text or '…'}{flag}"
                print(
                    f"[tier3] proc_fps={proc_fps:5.1f} "
                    f"entities={len(ents):2d} "
                    f"activity={state.activity_label:6s}({state.activity_level:.3f}) "
                    f"zones={occ or '-'} "
                    f"events={len(tracker.events)}{sem}"
                )
                last_report = now

            if min_interval:
                spare = min_interval - (time.monotonic() - loop_t0)
                if spare > 0:
                    time.sleep(spare)
    finally:
        if tier2 is not None:
            tier2.stop()
        if publisher is not None:
            publisher.close()
        source.stop()
        import json
        print("\n[tier3] final scene snapshot:")
        print(json.dumps(state.snapshot(), indent=2))
        print(f"\n[tier3] stopped. processed={processed} events={len(tracker.events)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
