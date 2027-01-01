"""Every word of the talks before today and a small picture every few seconds, on this computer alone, to be searched by what they mean.

    python -m loopy.history build           takes in whatever is new, from the recordings that tools/robot/launch.sh has made
    python -m loopy.history search "..."    for whoever stands at the computer
    python -m loopy.history serve           for the app, in a process of its own (``talks.Talks``)

The recordings stay what is true, and the database is made from them: it may be thrown away and built anew. What was closed or forgotten is written down apart from both
(``closed.Closed``), as a time without a word of it, so that no building brings it back.
"""

from importlib.util import find_spec
from pathlib import Path

NEEDED = "closed.json", "lib/duckdb", "models/words/model.onnx", "models/pictures/text.onnx", "history.duckdb"
FIRST = {"build": NEEDED[1:4], "search": NEEDED, "forget": NEEDED[1:2], "status": NEEDED[1:2]}  # what each command can't do without


def place():
    return Path.home() / "loopy-data/history"


def lacks(folder=None, needed=NEEDED):
    """What isn't there yet and how to get it, or "". DuckDB and the two models are not supplied."""
    missing = next((file for name in needed if not (file := Path(folder or place()) / name).exists() and not (name == "lib/duckdb" and find_spec("duckdb"))), None)
    return f"there is no {missing}. loopy history setup, and then loopy history build" if missing else ""
