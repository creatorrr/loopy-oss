"""Talk to a persona prompt one typed turn at a time, or run a scripted battery.

  chat.py say  --model gpt --prompt prompts/v0.md --session s1 "hello"
  chat.py show --session s1
  chat.py run  --model gpt --prompt prompts/v0.md --battery battery.json --out runs/v0-gpt.json

A prompt file is the whole `instructions` text. An optional sibling
`<prompt>.seed.json` holds exemplar turns [[role, text], ...] that are placed
before the live history (the research note's "exemplar dialogue as real turns").
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from livechat import TURNS  # noqa: E402

HERE = Path(__file__).parent


def load_prompt(path):
    path = Path(path)
    seed = path.with_suffix(".seed.json")
    return path.read_text(), (json.loads(seed.read_text()) if seed.exists() else [])


async def reply(model, instructions, seed, history, tries=3, **kw):
    for attempt in range(tries):
        try:
            text = await TURNS[model](instructions, [tuple(t) for t in seed + history], **kw)
            if text:
                return text
        except Exception as exc:  # noqa: BLE001
            err = f"[error: {type(exc).__name__}: {str(exc)[:160]}]"
            if attempt == tries - 1:
                return err
        await asyncio.sleep(2)
    return "[no reply]"


async def say(args):
    instructions, seed = load_prompt(args.prompt)
    path = HERE / "sessions" / f"{args.session}.json"
    path.parent.mkdir(exist_ok=True)
    history = json.loads(path.read_text()) if path.exists() else []
    spath = path.with_suffix(".state")
    state = json.loads(spath.read_text()) if spath.exists() and history else {}
    history.append(["user", args.text])
    out = await reply(args.model, instructions, seed, history, image=args.image,
                      thinking=args.thinking, state=state)
    spath.write_text(json.dumps(state))
    history.append(["assistant", out])
    path.write_text(json.dumps(history, indent=1, ensure_ascii=False))
    print(out)


async def show(args):
    for role, text in json.loads((HERE / "sessions" / f"{args.session}.json").read_text()):
        print(("> " if role == "user" else "L: ") + text)


async def run(args):
    instructions, seed = load_prompt(args.prompt)
    battery = json.loads(Path(args.battery).read_text())
    gate = asyncio.Semaphore(args.jobs)

    async def one(item):
        history, state = [], {}
        async with gate:
            for line in item["user"]:
                history.append(["user", line])
                history.append(["assistant", await reply(args.model, instructions, seed, history, image=(str((Path(args.battery).parent / item["image"]).resolve()) if item.get("image") else None), thinking=args.thinking, state=state)])
        return {"id": item["id"], "turns": history}

    results = await asyncio.gather(*(one(i) for i in battery if not args.only or i["id"] in args.only))
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False))
    for r in results:
        print(f"\n## {r['id']}")
        for role, text in r["turns"]:
            print(("  > " if role == "user" else "  L: ") + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("say", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--model", choices=list(TURNS), default="gemini")
        sp.add_argument("--thinking", default="MEDIUM")
        sp.add_argument("--prompt", required=True)
    sp = sub.add_parser("show")
    sp.add_argument("--session", required=True)
    sub.choices["say"].add_argument("--session", required=True)
    sub.choices["say"].add_argument("--image")
    sub.choices["say"].add_argument("text")
    sub.choices["run"].add_argument("--battery", default=str(HERE / "battery.json"))
    sub.choices["run"].add_argument("--out", required=True)
    sub.choices["run"].add_argument("--jobs", type=int, default=6)
    sub.choices["run"].add_argument("--only", nargs="*")
    args = ap.parse_args()
    asyncio.run({"say": say, "run": run, "show": show}[args.cmd](args))
