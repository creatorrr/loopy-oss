"""Generate, score, compare and replay a local Loopy camera dataset."""

import argparse
import fcntl
import functools
import json
import os
import shutil
import tempfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = Path.home() / "loopy-data/experiments/camera-replay-v1"
ARCHIVE = Path.home() / "loopy-model-trials/lingbot-map-20261024"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["generate", "score", "replay", "recorded-views", "check", "clips"],
    )
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--room-root", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--scenes", nargs="+", choices=["desk", "room"], default=["desk", "room"]
    )
    parser.add_argument("--layouts", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()
    out = args.output.resolve()
    root = args.room_root.resolve()
    if out.is_relative_to(HERE.parents[1]):
        parser.error("Choose a dataset directory outside the repository")
    if args.command == "replay":
        if not (out / "dataset.json").is_file():
            parser.error("Generate the dataset first")
        shutil.copyfile(HERE / "replay.html", out / "index.html")
        handler = functools.partial(SimpleHTTPRequestHandler, directory=str(out))
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
        return
    # MuJoCo may create a driver log in its working directory. Keep it private.
    with tempfile.TemporaryDirectory() as scratch:
        previous = Path.cwd()
        os.chdir(scratch)
        try:
            if args.command == "generate":
                from dataset import generate

                out.mkdir(parents=True, exist_ok=True)
                seeds = list(range(args.layouts))
                with (out / ".generate.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    manifest = out / "dataset.json"
                    if manifest.exists():
                        old = json.loads(manifest.read_text())
                        if old["scenes"] != args.scenes or old["seeds"] != seeds:
                            parser.error(
                                "This output already indexes a different set of layouts; choose a fresh directory"
                            )
                    generate(out, root, args.scenes, seeds)
            elif args.command == "score":
                from scoring import score

                score(out)
            elif args.command == "clips":
                from clips import examples

                examples(out, json.loads((out / "scores.json").read_text())["rows"])
            elif args.command == "check":
                from checks import check

                check(out, root)
            else:
                from holdout import assess

                assess(out, root)
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
