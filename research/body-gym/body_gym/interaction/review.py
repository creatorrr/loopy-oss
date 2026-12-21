"""Build an offline, single-file blind review from the finished local video."""

import base64
import json
import sys
from pathlib import Path


def build(out):
    timeline = json.loads((out / "timeline.json").read_text())
    data = base64.b64encode((out / "review.mp4").read_bytes()).decode("ascii")
    html = Path(__file__).with_suffix(".html").read_text()
    (out / "review.html").write_text(
        html.replace("TIMELINE", json.dumps(timeline)).replace("VIDEO_DATA", data)
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
