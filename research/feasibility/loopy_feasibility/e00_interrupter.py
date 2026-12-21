"""E00 step 4 helper: host-timed interrupts of the next N audible answers, hands-free.

Tails the tracer's live ``app_events.jsonl``. When a new utterance's first audible
``sdk_enqueue`` row appears, it waits until that buffer's predicted audible time plus a
randomized 1.2-2.2 s (so Loopy is clearly mid-answer), then sends the same private-socket
``interrupt`` that ``scripts/loopy_ctl.py interrupt`` sends. The tracer logs the stop
itself (``stop_requested``); this file only adds ``interrupts.jsonl`` saying why it fired.

It never interrupts a reply whose turn has already ended (a ``turn_end`` receipt for that
utterance). On 2026-09-27 an interrupt in the playback tail of "goodnight", after Live's
turnComplete with interactionStatus IN_PROGRESS (a runtime_sleep call still to come),
revoked that call and left the supervisor waiting for a generation end that never came:
fault ``interrupted_generation_did_not_end`` ten seconds later, no tuck, wake not rearmed.

    python research/feasibility/loopy_feasibility/e00_interrupter.py RUN_DIR [--count 5]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
import uuid
from pathlib import Path


async def interrupt(socket) -> dict:
    from loopy.operator.sidechannel import request
    status = await request(socket, {"id": str(uuid.uuid4()), "command": "status"})
    snapshot = status.get("status", status)
    return await request(socket, {"id": str(uuid.uuid4()), "command": "interrupt",
                                  "expected_epoch": snapshot["scope"]["epoch"]})


async def main_async(args) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from loopy.operator.sidechannel import default_socket
    socket = Path(args.socket) if args.socket else default_socket()
    events = args.run_dir / "app_events.jsonl"
    log = (args.log or args.run_dir / "interrupts.jsonl").open("a", encoding="utf-8")
    seen: set[str] = set()
    ended: set[str] = set()
    rng = random.Random(args.seed)
    fired = 0

    def read(stream) -> dict | None:
        line = stream.readline()
        if not line:
            return None
        try:
            row = json.loads(line)
        except ValueError:
            return {}
        row = {**row, **(row.get("payload") or {})}  # EventLog nests the tracer's fields under payload
        if row.get("event_type") == "receipt" and row.get("kind") == "turn_end":
            ended.add(str(row.get("episode_id")))
        return row

    with events.open(encoding="utf-8") as stream:
        stream.seek(0, 2)  # only answers that start after arming
        print(f"armed: interrupting the next {args.count} answers", flush=True)
        while fired < args.count:
            row = read(stream)
            if row is None:
                await asyncio.sleep(0.02)
                continue
            if row.get("event_type") != "sdk_enqueue":
                continue
            utterance = str(row.get("utterance") or row.get("episode_id"))
            if utterance in seen or utterance == "none":
                continue
            seen.add(utterance)
            delay = rng.uniform(args.min_delay, args.max_delay)
            audible_ms = float(row.get("predicted_audible_ms") or row.get("t_ms"))
            deadline = audible_ms / 1000 + delay
            while time.monotonic() < deadline:  # keep reading so a turn_end in the wait is seen
                if read(stream) is None:
                    await asyncio.sleep(0.02)
            if utterance in ended:
                log.write(json.dumps({"skipped": utterance, "reason": "turn_already_ended",
                                      "delay_s": round(delay, 3)}) + "\n")
                log.flush()
                print(f"skipped {utterance}: its turn had already ended", flush=True)
                continue
            sent = time.monotonic()
            try:
                reply = await interrupt(socket)
            except Exception as exc:  # noqa: BLE001 - log and keep going
                reply = {"ok": False, "error": type(exc).__name__}
            fired += 1
            record = {"n": fired, "utterance": utterance, "predicted_audible_ms": audible_ms,
                      "delay_s": round(delay, 3), "sent_ms": round(sent * 1000, 3),
                      "reply_ms": round(time.monotonic() * 1000, 3), "reply": reply}
            log.write(json.dumps(record, default=str) + "\n")
            log.flush()
            print(f"interrupt {fired}/{args.count}: {utterance} after {delay:.2f}s -> "
                  f"{reply.get('ok', reply)}", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="the e00 app-trace run folder being written")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--min-delay", type=float, default=1.2)
    p.add_argument("--max-delay", type=float, default=2.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--socket")
    p.add_argument("--log", type=Path)
    return asyncio.run(main_async(p.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
