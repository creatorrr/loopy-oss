"""Credential boundary for the Pi launcher; never loads real configuration."""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import dotenv


def test_launcher_loads_only_openai_key_from_project_config(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(dotenv, "dotenv_values", lambda _: {
        "OPENAI_API_KEY": "fixture-openai-key", "GEMINI_API_KEY": "fixture-other-key",
    })
    called = []
    monkeypatch.setattr(os, "execvp", lambda binary, args: called.append((binary, args, os.environ.copy())))
    monkeypatch.setattr(sys, "argv", ["loopy_pi.py", "--loopy-no-poll"])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/loopy_pi.py"), run_name="__main__")
    binary, args, env = called[0]
    assert binary == "node"
    assert env["OPENAI_API_KEY"] == "fixture-openai-key"
    assert "GEMINI_API_KEY" not in env
    assert not any("fixture-" in arg for arg in args)
    assert args[-1] == "--loopy-no-poll"
    assert args[args.index("--provider") + 1] == "openai"
    assert args[args.index("--model") + 1] == "gpt-6-astra"
    assert args[args.index("--thinking") + 1] == "low"


def test_launcher_honors_existing_environment_without_reading_dotenv(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-existing")
    def forbidden(_):
        raise AssertionError("Existing environment must not read dotenv")
    monkeypatch.setattr(dotenv, "dotenv_values", forbidden)
    called = []
    monkeypatch.setattr(os, "execvp", lambda binary, args: called.append(args))
    monkeypatch.setattr(sys, "argv", ["loopy_pi.py", "--thinking", "high"])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/loopy_pi.py"), run_name="__main__")
    assert called[0][-2:] == ["--thinking", "high"]
    assert os.environ["OPENAI_API_KEY"] == "fixture-existing"
