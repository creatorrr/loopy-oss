#!/usr/bin/env python3
"""Multi-round cross-reviews by external agent CLIs, from a secret-free workspace.

Encodes what worked on the 2026-09-24 multimodal-fusion review (in git history at 139f75a):

- Reviewers never see the repository. `prepare` copies only the paths you name
  into a workspace under /tmp, refuses credential files, scans for key-shaped
  strings and replaces the repo's absolute path with `<repo>`.
- Every round runs the reviewers in parallel against the same frozen workspace.
  Earlier rounds' reviews are copied into `roundN/` so later rounds can
  cross-review them.
- Reviewer quirks: Muse needs TMPDIR outside its workspace; Grok's bwrap
  sandbox cannot start on this WSL, so it runs with a tool allowlist and MCP
  denied; headless agy auto-denies file and URL reads, so it gets the packet
  inline and may only search; Codex runs read-only.

Usage:
  cross_review.py prepare NAME --include PLAN.md --include research/foo.md \
      [--external /tmp/x/docs:official/docs] [--rename research/plan.md:PLAN.md]
  cross_review.py run NAME --round 1 --brief brief.md [--reviewers muse,codex,agy]
      [--no-web] [--effort high] [--inline 'PLAN.md' --inline 'round*/*.md']
  cross_review.py archive NAME --dest ~/loopy-data/consults/2026-09-24-topic
  cross_review.py run ... --dry-run     # print the commands without launching

State lives in /tmp/cross-review/NAME (override with CROSS_REVIEW_HOME).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("CROSS_REVIEW_HOME", "/tmp/cross-review"))

DEFAULT_MODELS = {
    "muse": "muse-spark-1.3-contributor",
    "codex": "gpt-6-astra",
    "grok": "grok-4.7",
    "agy": "gemini-3.8-flash-high",  # agy encodes effort in the model id
}

# Never copied, whatever --include says.
FORBIDDEN_NAMES = re.compile(
    r"(^|/)(\.env(\..*)?|.*\.pem|.*\.key|id_rsa.*|id_ed25519.*|credentials.*|\.netrc)$")
SKIP_DIRS = {".git", ".venv", ".venv-face", "__pycache__", "node_modules", ".pytest_cache",
             ".ruff_cache", ".uv-cache"}
SECRET_PATTERNS = [
    re.compile(p) for p in (
        r"AIza[0-9A-Za-z_\-]{30,}",             # Google API key
        r"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}",  # OpenAI / Anthropic style
        r"xai-[A-Za-z0-9]{20,}",
        r"gh[pousr]_[A-Za-z0-9]{30,}",
        r"AKIA[0-9A-Z]{16}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"xox[baprs]-[A-Za-z0-9\-]{10,}",
    )
]
TEXT_SUFFIXES = {".md", ".py", ".txt", ".json", ".yaml", ".yml", ".toml", ".sh", ".js",
                 ".ts", ".csv", ".jsonl", ".html", ".css", ".cfg", ".ini"}
# agy takes the packet as one argv string; Linux caps one argument at 128 KiB.
AGY_INLINE_LIMIT_BYTES = 120_000


class ReviewError(RuntimeError):
    pass


# ---------------------------------------------------------------- workspace

def is_forbidden(rel: str) -> bool:
    return bool(FORBIDDEN_NAMES.search(rel))


def find_secrets(text: str) -> list[str]:
    return [p.pattern for p in SECRET_PATTERNS if p.search(text)]


def sanitize_text(text: str, repo: Path = REPO) -> str:
    return text.replace(str(repo), "<repo>")


def _iter_files(src: Path):
    if src.is_file():
        yield src
        return
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            yield Path(root) / name


def copy_into(workspace: Path, src: Path, dest_rel: str) -> list[str]:
    """Copy src (file or directory) to workspace/dest_rel, sanitized. Returns copied rel paths."""
    copied = []
    for path in _iter_files(src):
        rel_inside = "" if src.is_file() else str(path.relative_to(src))
        rel = str(Path(dest_rel) / rel_inside) if rel_inside else dest_rel
        if is_forbidden(rel) or is_forbidden(path.name):
            raise ReviewError(f"refusing credential-like file: {path}")
        out = workspace / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            hits = find_secrets(text)
            if hits:
                raise ReviewError(f"key-shaped string in {path} ({', '.join(hits)}); not copied")
            out.write_text(sanitize_text(text), encoding="utf-8")
        else:
            shutil.copy2(path, out)
        copied.append(rel)
    return copied


def manifest(workspace: Path) -> list[dict]:
    items = []
    for path in sorted(p for p in workspace.rglob("*") if p.is_file()):
        data = path.read_bytes()
        items.append({"path": str(path.relative_to(workspace)),
                      "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    return items


def cmd_prepare(args) -> None:
    state = HOME / args.name
    workspace = state / "workspace"
    if workspace.exists() and not args.force:
        raise ReviewError(f"{workspace} exists; pass --force to rebuild it")
    shutil.rmtree(workspace, ignore_errors=True)
    workspace.mkdir(parents=True)
    renames = dict(spec.split(":", 1) for spec in args.rename)
    copied = []
    for inc in args.include:
        src = (REPO / inc).resolve()
        if REPO not in src.parents and src != REPO:
            raise ReviewError(f"--include must be inside the repo: {inc}")
        if not src.exists():
            raise ReviewError(f"missing: {inc}")
        copied += copy_into(workspace, src, renames.get(inc, inc))
    for spec in args.external:
        src_s, dest = spec.split(":", 1)
        copied += copy_into(workspace, Path(src_s).expanduser().resolve(), dest)
    (state / "manifest.json").write_text(json.dumps(
        {"workspace": str(workspace), "files": manifest(workspace)}, indent=2))
    print(f"prepared {workspace}: {len(copied)} files; secret scan clean")


# ---------------------------------------------------------------- reviewers

@dataclass(frozen=True)
class Launch:
    reviewer: str
    argv: list[str]
    cwd: Path
    env: dict[str, str]
    stdout_is_review: bool  # False when the CLI writes the review to a file itself


def base_prompt(web: bool) -> str:
    web_line = ("Web search is enabled; use it to verify claims and cite URLs."
                if web else "Do not use web search.")
    return ("Read BRIEF.md in the current workspace and follow it exactly. "
            f"{web_line} Your final answer is the review itself, in Markdown.\n")


def agy_packet(workspace: Path, patterns: list[str], web: bool) -> str:
    files = [p for p in sorted(workspace.rglob("*")) if p.is_file()]
    chosen = []
    for pattern in ["BRIEF.md", *patterns]:
        for p in files:
            rel = str(p.relative_to(workspace))
            if fnmatch.fnmatch(rel, pattern) and p not in chosen and p.suffix.lower() in TEXT_SUFFIXES:
                chosen.append(p)
    web_line = ("Use your web search tool to verify claims, but do not open or read URLs and do "
                "not read or write files; cite search-result URLs verbatim and label them "
                "'from search snippet'." if web else "Do not use web search.")
    head = ("You are a reviewer with NO file access: the materials are inline below, delimited by "
            "'===== FILE: <path> ====='. Other reviewers can open more workspace files; when a finding "
            "depends on a file you cannot see, rely on the citing reviewer and mark it unverified by you. "
            f"{web_line} Follow BRIEF.md exactly. Your final answer is the review itself, in Markdown.\n")
    body = "".join(f"\n===== FILE: {p.relative_to(workspace)} =====\n"
                   + p.read_text(encoding="utf-8", errors="replace") for p in chosen)
    packet = head + body
    size = len(packet.encode("utf-8"))
    if size > AGY_INLINE_LIMIT_BYTES:
        raise ReviewError(f"agy packet is {size} bytes (limit {AGY_INLINE_LIMIT_BYTES}); narrow --inline")
    return packet


def build_launch(reviewer: str, *, workspace: Path, out: Path, model: str, effort: str,
                 web: bool, inline: list[str], scratch: Path, timeout: int) -> Launch:
    prompt = base_prompt(web)
    prompt_file = out.parent / f"{reviewer}.prompt.txt"
    env = dict(os.environ)
    if reviewer == "muse":
        prompt_file.write_text(prompt)
        tmp = scratch / "muse-tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(tmp)  # must not sit inside the workspace
        argv = ["muse", "exec", "--model", model, "--reasoning-effort", effort,
                "--workspace", str(workspace), "--disable-write", "--disable-shell",
                "--disable-approval", "--prompt-file", str(prompt_file)]
        if not web:
            argv.append("--disable-web-tools")
        return Launch(reviewer, argv, workspace, env, True)
    if reviewer == "codex":
        argv = ["codex", "exec", "-m", model, "-c", f"model_reasoning_effort={effort}",
                "-c", f'web_search="{"live" if web else "disabled"}"', "--sandbox", "read-only",
                "--skip-git-repo-check", "-o", str(out), prompt]
        return Launch(reviewer, argv, workspace, env, False)
    if reviewer == "grok":
        prompt_file.write_text(prompt)
        tools = "read_file,list_dir,grep" + (",web_search,web_fetch" if web else "")
        argv = ["grok", "-m", model, "--reasoning-effort", effort, "--no-subagents",
                "--tools", tools, "--deny", "mcp__*", "--deny", "run_terminal_command",
                "--deny", "write", "--deny", "search_replace", "--cwd", str(workspace),
                "--prompt-file", str(prompt_file)]
        if not web:
            argv.insert(argv.index("--no-subagents"), "--disable-web-search")
        return Launch(reviewer, argv, workspace, env, True)
    if reviewer == "agy":
        packet = agy_packet(workspace, inline, web)
        prompt_file.write_text(packet)
        empty = scratch / "agy-empty"
        empty.mkdir(parents=True, exist_ok=True)
        argv = ["agy", "--model", model, "--print-timeout", f"{timeout}s", f"-p={packet}"]
        return Launch(reviewer, argv, empty, env, True)
    raise ReviewError(f"unknown reviewer {reviewer!r}")


def strip_preamble(text: str) -> str:
    """Grok prints progress chatter before the first Markdown heading."""
    # The chatter often runs straight into the heading: "...depends on.## Verdict".
    match = re.search(r"(?m)(?:^|(?<=[.!?]))#{1,3} ", text)
    return text[match.start():] if match else text


def sync_prior_rounds(state: Path, workspace: Path, current: int) -> None:
    for k in range(1, current):
        src = state / "rounds" / str(k)
        if not src.is_dir():
            continue
        dest = workspace / f"round{k}"
        dest.mkdir(exist_ok=True)
        for review in src.glob("*.md"):
            shutil.copy2(review, dest / review.name)
        brief = src / "BRIEF.md"
        if brief.exists():
            shutil.copy2(brief, dest / "brief.md")


def cmd_run(args) -> None:
    state = HOME / args.name
    workspace = state / "workspace"
    if not workspace.is_dir():
        raise ReviewError(f"run `prepare {args.name}` first")
    round_dir = state / "rounds" / str(args.round)
    if round_dir.exists() and any(p.name != "BRIEF.md" for p in round_dir.glob("*.md")) and not args.force:
        raise ReviewError(f"{round_dir} already has reviews; pass --force")
    round_dir.mkdir(parents=True, exist_ok=True)
    brief = Path(args.brief).read_text(encoding="utf-8")
    if find_secrets(brief):
        raise ReviewError("brief contains a key-shaped string")
    (workspace / "BRIEF.md").write_text(sanitize_text(brief))
    shutil.copy2(workspace / "BRIEF.md", round_dir / "BRIEF.md")
    sync_prior_rounds(state, workspace, args.round)
    reviewers = [r.strip() for r in args.reviewers.split(",") if r.strip()]
    models = dict(DEFAULT_MODELS)
    for spec in args.model:
        key, value = spec.split("=", 1)
        models[key] = value
    web = not args.no_web
    launches = []
    for reviewer in reviewers:
        out = round_dir / f"{reviewer}.md"
        launches.append((out, build_launch(
            reviewer, workspace=workspace, out=out, model=models[reviewer], effort=args.effort,
            web=web, inline=args.inline, scratch=state / "scratch", timeout=args.timeout)))
    if args.dry_run:
        for out, launch in launches:
            shown = [a if len(a) < 200 else a[:80] + f"...<{len(a)} chars>" for a in launch.argv]
            print(f"[{launch.reviewer}] cwd={launch.cwd} -> {out}\n  " + " ".join(shown))
        return
    procs = []
    for out, launch in launches:
        log = open(round_dir / f"{launch.reviewer}.log", "w")
        stdout = open(out, "w") if launch.stdout_is_review else log
        proc = subprocess.Popen(launch.argv, cwd=launch.cwd, env=launch.env,
                                stdin=subprocess.DEVNULL, stdout=stdout, stderr=log)
        print(f"{launch.reviewer.upper()}_PID={proc.pid}", flush=True)
        procs.append((out, launch, proc, time.monotonic(), stdout, log))
    meta = {"round": args.round, "web": web, "effort": args.effort, "reviewers": {}}
    deadline = time.monotonic() + args.timeout
    finished: dict[str, tuple[object, float]] = {}
    while len(finished) < len(procs):
        for out, launch, proc, started, stdout, log in procs:
            if launch.reviewer in finished:
                continue
            code = proc.poll()
            if code is None and time.monotonic() >= deadline:
                proc.kill()
                proc.wait()
                code = "timeout"
            if code is None:
                continue
            finished[launch.reviewer] = (code, time.monotonic() - started)
            stdout.close()
            if log is not stdout:
                log.close()
            text = out.read_text(encoding="utf-8", errors="replace") if out.exists() else ""
            if launch.reviewer == "grok":
                text = strip_preamble(text)
                out.write_text(text)
            meta["reviewers"][launch.reviewer] = {
                "model": models[launch.reviewer], "exit": code,
                "seconds": round(finished[launch.reviewer][1]), "words": len(text.split())}
            print(f"{launch.reviewer}: exit={code} words={len(text.split())} "
                  f"seconds={round(finished[launch.reviewer][1])}", flush=True)
        time.sleep(0.5)
    (round_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def cmd_archive(args) -> None:
    state = HOME / args.name
    dest = (REPO / args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(state / "manifest.json", dest / "manifest.json")
    rounds = {}
    for round_dir in sorted((state / "rounds").iterdir(), key=lambda p: int(p.name)):
        target = dest / f"round{round_dir.name}"
        target.mkdir(exist_ok=True)
        for name in ("BRIEF.md", "meta.json"):
            if (round_dir / name).exists():
                shutil.copy2(round_dir / name, target / ("brief.md" if name == "BRIEF.md" else name))
        for review in round_dir.glob("*.md"):
            if review.name != "BRIEF.md":
                text = review.read_text(encoding="utf-8", errors="replace")
                if find_secrets(text):
                    raise ReviewError(f"key-shaped string in {review}; not archived")
                shutil.copy2(review, target / review.name)
        meta = round_dir / "meta.json"
        rounds[round_dir.name] = json.loads(meta.read_text()) if meta.exists() else {}
    (dest / "provenance.json").write_text(json.dumps(
        {"rounds": rounds, "reviewers_saw_repo": False,
         "note": "Workspace was a sanitized copy; see manifest.json."}, indent=2))
    print(f"archived {len(rounds)} round(s) to {dest.relative_to(REPO)}; write README.md by hand")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="build the sanitized workspace")
    prep.add_argument("name")
    prep.add_argument("--include", action="append", default=[], help="repo-relative file or dir")
    prep.add_argument("--rename", action="append", default=[], help="repo/path:workspace/path")
    prep.add_argument("--external", action="append", default=[], help="/abs/src:workspace/dest")
    prep.add_argument("--force", action="store_true")
    run = sub.add_parser("run", help="run one review round in parallel")
    run.add_argument("name")
    run.add_argument("--round", type=int, required=True)
    run.add_argument("--brief", required=True)
    run.add_argument("--reviewers", default="muse,codex,agy")
    run.add_argument("--model", action="append", default=[], help="reviewer=model override")
    run.add_argument("--effort", default="high")
    run.add_argument("--no-web", action="store_true")
    run.add_argument("--inline", action="append", default=[],
                     help="workspace glob inlined for agy (BRIEF.md always is)")
    run.add_argument("--timeout", type=int, default=1800, help="seconds for the whole round")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--force", action="store_true")
    arch = sub.add_parser("archive", help="copy rounds into the repo")
    arch.add_argument("name")
    arch.add_argument("--dest", required=True, help="repo-relative consult directory")
    args = parser.parse_args(argv)
    try:
        {"prepare": cmd_prepare, "run": cmd_run, "archive": cmd_archive}[args.command](args)
    except ReviewError as exc:
        print(f"cross_review: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
