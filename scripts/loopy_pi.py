#!/usr/bin/env python3
"""Launch the operator UI using the project's existing OpenAI configuration."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # Same authorized configuration source as loopy_app. Pass only this key to
    # Pi in memory; never print it or put it in command-line arguments.
    if not os.environ.get("OPENAI_API_KEY"):
        from dotenv import dotenv_values

        key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
        if key:
            os.environ["OPENAI_API_KEY"] = key
    coordinator = ROOT / "coordinator"
    os.execvp("node", [
        "node", str(coordinator / "node_modules/@earendil-works/pi-coding-agent/dist/cli.js"),
        "--extension", str(coordinator / "dist/operator/pi-extension.js"),
        "--provider", "openai", "--model", "gpt-6-astra", "--thinking", "low",
        *sys.argv[1:],
    ])


if __name__ == "__main__":
    main()
