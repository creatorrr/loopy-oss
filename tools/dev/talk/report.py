"""What was said, what the app heard, what the backend asked for, what the app answered, what the body did and what could be heard of Loopy."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import script, voices
from .session import MOVING

LATEST_S = 60.  # what the backend asks for longer after the words has nothing to do with them any more
OUTCOMES = "done", "late", "refused", "wrong", "lost", "unasked"
WORLD = {"said", "noise", "walks", "leaves", "gave up"}


def load(folder):
    return [json.loads(line) for line in (Path(folder) / "events.jsonl").open()]


def short(value, most=230):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= most else text[:most] + "…"


def line(row):
    """One row as a line of text, or nothing if it is of no interest to a reader."""
    r, kind = row, row["kind"]
    told = dict(
        said=lambda: f"{r['who'].upper()}: {r['text']}" + ("  [over Loopy]" if r.get("over") else "") + (f"   => {' & '.join(r['wants']) or 'none'}" if r.get("wants") is not None else ""),
        noise=lambda: f"[{r['what']}]", walks=lambda: f"[{r['who']} walks to {r['to']:g} deg, {r['distance']:g} m]", leaves=lambda: f"[{r['who']} leaves]",
        heard=lambda: f"    app heard      {r['text']!r}", spoke=lambda: f"    LOOPY          {r['text']}" + (f"  [{r['status']}]" if r.get("status") not in ("complete", None) else ""),
        delegated=lambda: f"        delegated  at {r['offset'] / 1000:.2f} of the connection's clock, {r['id'][-5:]}",
        call=lambda: f"        CALL       {r['tool']} {short(r['args'])}  ({(r['delegation'] or 'local')[-5:]})",
        answer=lambda: f"        ANSWER     {r['tool']}: {short(r['output'])}", backend=lambda: f"        backend    {short(r['text'])}  ({r['delegation'][-5:]})",
        thought=lambda: f"        thought    {r['how']}, read {r['read']} ({r['kept']} kept), wrote {r['wrote']}, ${r['usd']}" if r["how"] != "completed" else None,
        body=lambda: f"            body {r['phase']:11s} {r['movement']}" + (f"  ({r['reason']})" if r.get("reason") else "") + (f"  {r['observation']}" if r.get("observation") else ""),
        doing=lambda: f"            body {r['what']:11s} {r['tool']}",
        meant=lambda: f"            meant for  {r['what']} ({r['points']:+.1f}: {r['why']}) {r['who']}/{r['voice']}, since {r['began']}: {r['words']!r}", kept=lambda: "        KEPT BACK",
        error=lambda: f"        ERROR      {short({k: v for k, v in r.items() if k not in ('t', 'kind')})}",
        recalled=lambda: f"        RECALLED   after {r['took']} s: {short(r['question'], 120)} -> {short(r['answer'], 160)}  {r['of']}",
        log=lambda: f"            log  {r['who'].removeprefix('loopy.')}: {short(r['text'], 160)}" if r["who"] in ("loopy.voice", "loopy.outside", "loopy.memory") else None).get(kind, lambda: f"    [{kind}]" + (f" {r['what']}" if "what" in r else ""))()
    return told and f"{r['t']:7.2f}  {told}"


def stands(pose, begin, end):
    """Whether the head and the torso kept within three degrees between two moments."""
    rows = np.array([r[1:5] for r in pose if begin <= r[0] <= end])
    return len(rows) > 3 and float(np.ptp(rows, axis=0).max()) < 3.


def judge(rows, pose=()):
    """For every request what became of it. Calls belong to requests in the order in which both came."""
    said = [r for r in rows if r["kind"] == "said"]
    calls, answers = [r for r in rows if r["kind"] == "call"], {r["id"]: r for r in rows if r["kind"] == "answer"}
    spoke = [r for r in rows if r["kind"] == "spoke"]
    taken, out = set(), []
    asked = [dict(r, parts=script.wanted_of(" & ".join(r["wants"]) or "none")[0]) for r in said if r.get("wants") is not None]
    for soon in (True, False):  # what comes before the next request belongs to this one, and only what nobody else can have asked for comes later
        for i, one in enumerate(asked):
            until = min(asked[i + 1]["end"] + 1 if soon and i + 1 < len(asked) else float("inf"), one["end"] + LATEST_S)
            for want in one["parts"]:
                if want.tools and want.call is None and (soon or not want.free):
                    fits = [c for c in calls if c["id"] not in taken and one["t"] < c["t"] < until and want.fits(c["tool"], c["args"] if isinstance(c["args"], dict) else {})]
                    want.call = next((c for c in fits if answers.get(c["id"], {}).get("output", {}).get("accepted")), fits[0] if fits else None)
                    taken |= {want.call["id"]} if want.call else set()
    for i, one in enumerate(asked):
        following, wants = asked[i + 1]["t"] if i + 1 < len(asked) else float("inf"), one["parts"]
        words = [r["text"] for r in spoke if one["t"] < r["t"] < min(following + 2, one["end"] + 25)]
        here = [c for c in calls if c["tool"] in MOVING and one["t"] < c["t"] < min(following + .5, one["end"] + 12)]
        if not wants:
            unasked = [c for c in here if c["id"] not in taken and answers.get(c["id"], {}).get("output", {}).get("accepted")]
            if unasked:
                taken |= {c["id"] for c in unasked}
                out.append(dict(n=one["n"], want="none", outcome="unasked", why=f"nobody asked for {unasked[0]['tool']} {short(unasked[0]['args'], 90)}", silent=False))
            continue
        for want in wants:
            row = dict(n=one["n"], want=str(want), silent=not words)
            out.append(row)
            if want.does:  # ``manners`` looks at these
                out.pop()
                continue
            if want.still:
                at = next((s for s in np.arange(.5, 12, .25) if stands(pose, one["end"] + s, one["end"] + s + 1.5)), None)
                row.update(outcome="wrong", why="it went on moving") if at is None else row.update(outcome="done" if at <= one["within"] else "late", why="" if at <= one["within"] else f"after {at} s", yes_s=float(at), body=dict(began_s=float(at), how="still", lasted_s=None))
                continue
            if want.says:
                row["outcome"] = "done" if any(script.re.search(want.says, w, script.re.I) for w in words) else "wrong"
                row["why"] = "" if row["outcome"] == "done" else short(" | ".join(words), 120) or "it said nothing"
                continue
            call = want.call
            if call is None and want.free:
                out.pop()  # it could as well be left alone
                continue
            if call is None:
                other = next((c for c in here if c["id"] not in taken and answers.get(c["id"], {}).get("output", {}).get("accepted")), None)
                row.update(outcome="wrong", why=f"{other['tool']} {short(other['args'], 90)}") if other else row.update(outcome="lost", why="no call")
                if other:
                    taken.add(other["id"])
                continue
            answer = answers.get(call["id"])
            row["called_s"] = round(call["t"] - one["end"], 1)
            if answer is None:
                row.update(outcome="lost", why="the call got no answer")
            elif not answer["output"].get("accepted"):
                row.update(outcome="refused", why=str(answer["output"].get("status")) + (f", {answer['output']['reason']}" if answer["output"].get("reason") else ""))
            else:
                row["yes_s"] = round(answer["t"] - one["end"], 1)
                row["outcome"], row["why"] = ("done", "") if row["yes_s"] <= one["within"] else ("late", f"after {row['yes_s']} s")
                row["body"] = moved(rows, call["tool"], answer["t"], one["end"])
    return out


def moved(rows, tool, yes, asked):
    """When the body began after the app said yes, for how long and how it was over. None if nothing began."""
    own = [r for r in rows if r["t"] > yes - .3 and (r["kind"] == "body" and r["source"] != "autonomous" or r["kind"] == "doing" and r["tool"] == tool)]
    begun = next((r for r in own if r["t"] < yes + 25 and r.get("phase", r.get("what")) in ("start", "begins")), None)
    if begun is None:
        return None
    over = next((r for r in own if r["t"] > begun["t"] and r["kind"] == begun["kind"] and r.get("id") == begun.get("id")), None)
    return dict(began_s=round(begun["t"] - asked, 1), how=over and (over.get("phase") or "over"), lasted_s=over and round(over["t"] - begun["t"], 1))


def pieces(x, rate, still=.8):
    """The stretches with sound in them, as seconds from the beginning."""
    n = rate // 20
    loud = np.abs(x[: len(x) // n * n]).reshape(-1, n).max(1) > .01
    out = []
    for i in np.flatnonzero(loud):
        if out and i / 20 - out[-1][1] < still:
            out[-1][1] = (i + 1) / 20
        else:
            out.append([i / 20, (i + 1) / 20])
    return [(a, b) for a, b in out if b - a > .2]


def listen(folder, rows):
    """The witness: what came out of the loudspeaker, and what the microphone heard of each line."""
    kept, about = Path(folder) / "witness.json", json.loads((Path(folder) / "about.json").read_text())
    if kept.exists():
        return json.loads(kept.read_text())
    voices.keys()
    own, room = voices.read(folder / "loopy.wav"), voices.read(folder / "room.wav") if (folder / "room.wav").exists() else np.zeros(1)
    spans = pieces(own, voices.RATE)
    lines = [(r["t"] - .1, r["end"] + .1, r["n"]) for r in rows if r["kind"] == "said"]
    cut = [own[round(a * 16000): round(b * 16000) + 1600] for a, b in spans]
    zero = about["mic_begins"]
    cut += [room[max(0, round((a - zero) * 16000)): max(1, round((b - zero) * 16000))] for a, b, _ in lines]
    cut = [x if len(x) > 1700 else np.zeros(1700, np.float32) for x in cut]
    texts = voices.written_down([(x, voices.RATE) for x in cut]) if cut else []
    found = dict(loopy=[dict(t=round(a, 2), end=round(b, 2), text=t) for (a, b), t in zip(spans, texts, strict=False)],
                 room=[dict(n=n, text=t) for (_, _, n), t in zip(lines, texts[len(spans):], strict=True)])
    kept.write_text(json.dumps(found, indent=1, ensure_ascii=False))
    return found


def make(folder, *, witness=True):
    folder = Path(folder)
    rows, about = load(folder), json.loads((folder / "about.json").read_text())
    heard = listen(folder, rows) if witness else dict(loopy=[], room=[])
    pose = [json.loads(line) for line in (folder / "pose.jsonl").open()] if (folder / "pose.jsonl").exists() else ()
    found = judge(rows, pose)
    (folder / "outcomes.json").write_text(json.dumps(found, indent=1, ensure_ascii=False))
    out = [f"{about['name']}: {about['seconds']} s, cost {about['cost']}" + (f", FAILED {about['failed']}" if about["failed"] else ""), ""]
    by_mic = {r["n"]: r["text"] for r in heard["room"]}
    for one in (r for r in rows if r["kind"] == "said"):
        out.append(f"{one['n']:3d} {one['t']:7.2f}  said     {one['who']}: {one['text']}")
        if one["n"] in by_mic:
            out.append(f"             witness  {by_mic[one['n']]}")
        out.append(f"             app      {' | '.join(r['text'] for r in rows if r['kind'] == 'heard' and one['t'] < r['t'] < one['end'] + 4) or '(nothing by itself)'}")
        for f in (f for f in found if f["n"] == one["n"]):
            body = f.get("body")
            out.append(f"             {f['outcome'].upper():8s} {f['want']}" + (f", yes after {f['yes_s']} s" if "yes_s" in f else "") + (f": {f['why']}" if f["why"] else "")
                       + (f", body after {body['began_s']} s for {body['lasted_s']} s, {body['how']}" if body else ", and nothing moved" if "yes_s" in f and body is None else "")
                       + ("  AND LOOPY SAID NOTHING" if f["silent"] and f["outcome"] in ("lost", "refused") else ""))
    out += ["", "What came out of the loudspeaker, by the witness:", *(f"{r['t']:7.2f}  {r['text']}" for r in heard["loopy"]), "", "Everything in its order:"]
    out += filter(None, map(line, rows))
    (folder / "report.txt").write_text("\n".join(out) + "\n")
    return found


def table(folders):
    """The counts of many conversations."""
    lines, total, silent, usd = [], Counter(), 0, 0.
    for folder in map(Path, folders):
        if not (folder / "outcomes.json").exists():
            lines.append(f"{folder.name[:44]:44s} no report")
            continue
        found, about = json.loads((folder / "outcomes.json").read_text()), json.loads((folder / "about.json").read_text())
        count = Counter(f["outcome"] for f in found)
        quiet = sum(f["silent"] and f["outcome"] in ("lost", "refused") for f in found)
        total, silent, usd = total + count, silent + quiet, usd + sum(v for k, v in about["cost"].items() if k != "thoughts")
        lines.append(f"{folder.name[:44]:44s}" + "".join(f"{count[k]:9d}" for k in OUTCOMES) + f"{quiet:9d}   " + "; ".join(f"{f['n']} {f['outcome']} {f['want']}: {f['why']}" for f in found if f["outcome"] not in ("done", "unasked"))[:400]
                     + (f"  FAILED {about['failed']}" if about["failed"] else ""))
    head = f"{'':44s}" + "".join(f"{k:>9s}" for k in (*OUTCOMES, "silent"))
    return "\n".join([head, *lines, f"{'all':44s}" + "".join(f"{total[k]:9d}" for k in OUTCOMES) + f"{silent:9d}   ${usd:.2f}"])
