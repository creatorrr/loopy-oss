"""Offline tests for research/scripts/cross_review.py; no reviewer CLI is launched."""
import importlib.util
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "cross_review", Path(__file__).resolve().parents[1] / "research/scripts/cross_review.py")
cr = importlib.util.module_from_spec(SPEC)
sys.modules["cross_review"] = cr  # dataclasses resolve the module by name
SPEC.loader.exec_module(cr)

# Built at runtime so this file never contains a key-shaped literal.
FAKE_GOOGLE_KEY = "AI" + "za" + "X" * 35


def test_forbidden_names():
    for name in (".env", "sub/.env", ".env.local", "deploy/key.pem", "credentials.json", ".netrc"):
        assert cr.is_forbidden(name), name
    for name in ("env.py", "README.md", "research/environment.md"):
        assert not cr.is_forbidden(name), name


def test_secret_scan():
    assert cr.find_secrets(f"token = '{FAKE_GOOGLE_KEY}'")
    assert not cr.find_secrets("GEMINI_API_KEY is loaded with load_dotenv")


def test_copy_sanitizes_and_refuses(tmp_path):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "probe.py").write_text(f'load_dotenv("{cr.REPO}/.env")\n')
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "x.pyc").write_bytes(b"\0")
    ws = tmp_path / "ws"
    copied = cr.copy_into(ws, src, "probes")
    assert copied == ["probes/sub/probe.py"]
    assert "<repo>/.env" in (ws / "probes/sub/probe.py").read_text()
    (src / ".env").write_text("X=1\n")
    with pytest.raises(cr.ReviewError, match="credential"):
        cr.copy_into(ws, src, "probes")
    (src / ".env").unlink()
    (src / "leak.md").write_text(FAKE_GOOGLE_KEY)
    with pytest.raises(cr.ReviewError, match="key-shaped"):
        cr.copy_into(ws, src, "probes")


def test_strip_preamble():
    grok = "I'll read the brief.The plan is short.## Verdict\n\nSound.\n\n## Findings\n"
    assert cr.strip_preamble(grok).startswith("## Verdict")
    assert cr.strip_preamble("Reading.\n# Title\nC# is fine").startswith("# Title")
    assert cr.strip_preamble("no headings at all") == "no headings at all"


def _launch(tmp_path, reviewer, web=True, inline=()):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "BRIEF.md").write_text("# Brief\n")
    (ws / "PLAN.md").write_text("# Plan\n")
    out_dir = tmp_path / "round"
    out_dir.mkdir(exist_ok=True)
    return cr.build_launch(reviewer, workspace=ws, out=out_dir / f"{reviewer}.md",
                           model=cr.DEFAULT_MODELS[reviewer], effort="high", web=web,
                           inline=list(inline), scratch=tmp_path / "scratch", timeout=60)


def test_muse_tmpdir_outside_workspace(tmp_path):
    launch = _launch(tmp_path, "muse", web=False)
    assert "--disable-web-tools" in launch.argv and "--disable-shell" in launch.argv
    assert not Path(launch.env["TMPDIR"]).is_relative_to(tmp_path / "ws")
    assert "--disable-web-tools" not in _launch(tmp_path, "muse", web=True).argv


def test_codex_read_only_and_web_flag(tmp_path):
    launch = _launch(tmp_path, "codex", web=False)
    assert launch.argv[launch.argv.index("--sandbox") + 1] == "read-only"
    assert 'web_search="disabled"' in launch.argv
    assert not launch.stdout_is_review
    assert 'web_search="live"' in _launch(tmp_path, "codex", web=True).argv


def test_grok_denies_writes_and_mcp(tmp_path):
    argv = _launch(tmp_path, "grok", web=False).argv
    for rule in ("mcp__*", "run_terminal_command", "write", "search_replace"):
        assert rule in argv
    assert "--disable-web-search" in argv
    assert "web_search" not in argv[argv.index("--tools") + 1]


def test_agy_inlines_packet_from_empty_dir(tmp_path):
    launch = _launch(tmp_path, "agy", inline=["PLAN.md"])
    packet = launch.argv[-1]
    assert "===== FILE: BRIEF.md" in packet and "===== FILE: PLAN.md" in packet
    assert launch.cwd != tmp_path / "ws" and not any(launch.cwd.iterdir())
    (tmp_path / "ws" / "big.md").write_text("word " * 40_000)
    with pytest.raises(cr.ReviewError, match="bytes"):
        _launch(tmp_path, "agy", inline=["big.md"])


def test_prepare_dry_run_and_prior_rounds(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cr, "HOME", tmp_path / "home")
    ext = tmp_path / "docs"
    ext.mkdir()
    (ext / "guide.md").write_text("# Guide\n")
    assert cr.main(["prepare", "t", "--include", "pyproject.toml",
                    "--external", f"{ext}:official/docs"]) == 0
    ws = tmp_path / "home/t/workspace"
    assert (ws / "official/docs/guide.md").exists() and (ws / "pyproject.toml").exists()
    prior = tmp_path / "home/t/rounds/1"
    prior.mkdir(parents=True)
    (prior / "muse.md").write_text("# Muse round one\n")
    (prior / "BRIEF.md").write_text("# Round one brief\n")
    brief = tmp_path / "brief2.md"
    brief.write_text("# Round two\n")
    assert cr.main(["run", "t", "--round", "2", "--brief", str(brief), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "[muse]" in out and "[codex]" in out and "[agy]" in out
    assert (ws / "round1/muse.md").exists() and (ws / "round1/brief.md").exists()
    assert (ws / "BRIEF.md").read_text() == "# Round two\n"
    assert cr.main(["prepare", "t", "--include", "pyproject.toml"]) == 2  # exists, no --force
