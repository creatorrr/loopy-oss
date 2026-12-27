"""One spending ledger for every paid call. Reserve before the call, settle after it."""

import argparse
import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

PATH = Path(os.environ.get("LOOPY_V70_LEDGER", Path.home() / "loopy-gym/ledger.json"))


class OverBudget(RuntimeError):
    pass


@contextmanager
def _locked():
    with open(PATH.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        book = json.loads(PATH.read_text())
        yield book
        temp = PATH.with_suffix(".tmp")
        temp.write_text(json.dumps(book, indent=1))
        temp.replace(PATH)


def spent(book, item=None):
    return sum(e["usd"] for e in book["entries"] if item in (None, e["item"]))


def reserve(item, usd, what):
    """Record the most this batch can cost. Raises before any money moves."""
    with _locked() as book:
        if item in book["locked"]:
            raise OverBudget(f"{item} is locked")
        if item not in book["caps"] or spent(book, item) + usd > book["caps"][item]:
            raise OverBudget(f"{item} cap")
        if spent(book) + usd > book["cap_usd"] - book["caps"]["reserve"]:
            raise OverBudget("total cap")
        key = len(book["entries"])
        book["entries"].append(dict(item=item, usd=round(usd, 4), what=what, at=time.strftime("%FT%T%z"), settled=False))
    return key


def settle(key, usd):
    with _locked() as book:
        book["entries"][key].update(usd=round(usd, 4), settled=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--unlock", choices=("scale",))
    args = p.parse_args()
    with _locked() as book:
        if args.unlock:
            book["locked"].remove(args.unlock)
        for item, cap in book["caps"].items():
            mark = " locked" if item in book["locked"] else ""
            print(f"{item:9s} {spent(book, item):8.2f} / {cap}{mark}")
        print(f"total     {spent(book):8.2f} / {book['cap_usd']}")


if __name__ == "__main__":
    main()
