"""Whether somebody looks into Loopy's eyes. Her camera sits between them, so whoever does looks almost into the lens.

    python -m loopy.perception.contact fetch     the network, 11 MB, once on every computer, pinned and checked
    steady = Contact()                           one for every person
    steady(at, chance)                           seconds of unbroken contact by then, 0.0 for none, None for not known

``watching_worker.Gaze`` gives every picture of a face a chance, 0 to 1. One picture is hardly evidence: a glance passes
over her, lids close for a moment, and a blurred eye may look anywhere. So contact begins once about a third of a second
speaks for it, outlasts a blink, and ends only when they have looked elsewhere for longer than that.

A screen just above her head cannot be told from her eyes: from a metre away five centimetres are three degrees, which is
less than any network of today can tell of an eye that is thirty pixels wide.
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

# NITEC (Hempel et al., WACV 2024), a ResNet-18 taught with faces that people had marked as looking at the camera or not.
# The code and the original weights are MIT, this conversion by Arm is Apache-2.0. See NOTICE.md for the pictures it learned from.
MODEL, REVISION = "Arm/nitec-resnet-18-int8-onnx", "12cb65f9696e7ed620e59d38ed7002df99378724"
FILE = "cam_contact_nitec_rs18-a8w8-ort-quantized.onnx"
SHA256 = "eff8cfcce4ebdbdab68ad338c67c5608ffaf856808e5739b4289e5e7ddd7366d"

BEGINS, ENDS = .8, .6  # the smoothed chance at which it begins, and under which it is no more
EASE_S = .1  # over which chances are smoothed
MEETS_S, PARTS_S = .15, .6  # and for so long. A blink takes .1 to .4 seconds
LOST_S = .7  # and without any chance for so long nobody knows


def fetch() -> Path:
    """The network's file in the Hugging Face cache, downloaded once. A file that is not exactly the pinned one is refused."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(MODEL, FILE, revision=REVISION))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the pinned {MODEL}")
    return path


def fetched() -> Path | None:
    """The same file if it is here already. Never downloads."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(MODEL, FILE, revision=REVISION)
    return Path(path) if isinstance(path, str) else None


class Contact:
    """How long one person has been looking into her eyes."""

    def __init__(self):
        self.level, self.at, self.since, self.turned = None, -math.inf, None, None  # and since when the level speaks against how it is

    def __call__(self, at, chance):
        if chance is None or math.isnan(chance):
            if at - self.at > LOST_S:
                self.level = self.since = self.turned = None
            return None if self.level is None else 0. if self.since is None else at - self.since
        gap = at - self.at
        self.level = chance if self.level is None or gap > LOST_S else self.level + (1 - math.exp(-gap / EASE_S)) * (chance - self.level)
        self.at = at
        if (self.level > BEGINS) if self.since is None else (self.level < ENDS):
            self.turned = at if self.turned is None else self.turned
            if at - self.turned >= (MEETS_S if self.since is None else PARTS_S) - 1e-6:
                self.since, self.turned = self.turned if self.since is None else None, None
        else:
            self.turned = None
        return 0. if self.since is None else at - self.since


if __name__ == "__main__":
    if sys.argv[1:] != ["fetch"]:
        sys.exit(__doc__)
    print(fetch())
