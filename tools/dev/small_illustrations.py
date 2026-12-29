"""Run python tools/dev/small_illustrations.py DIR from a checkout.

DIR is loopy-illustrations-webp.zip from release illustrations-1, unpacked.
The site posters use the same moments from the original white MP4s.
"""

import argparse
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import av
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageSequence

ART = Path(__file__).resolve().parents[2] / "docs" / "illustrations"
SMALL = ART / "small"
SIZE = (640, 360)
PAPER = "#f8f6ed"

# Source stem, still in seconds, WebP quality, take every nth frame at 30 fps.
SCENES = [
    ("01 After you", 1.8, 40, 3),
    ("02 Laundry day", 1.4, 34, 3),
    ("03 Copycat", 3.0, 38, 3),
    ("04 Second thoughts", 1.3, 32, 3),
    ("05 Cherry time", 3.2, 40, 3),
    ("06 A beat behind", 5.2, 33, 3),
    ("07 Toast of the town", 3.4, 47, 3),
    ("08 Nose to nose", 4.1, 34, 3),
    ("09 The duck side", 3.8, 34, 3),
    ("10 Sea legs", 2.5, 29, 3),
    ("11 Firefly", 0.8, 44, 3),
    ("12 Still warm", 5.2, 34, 3),
    ("13 Just crumbs", 5.9, 34, 3),
    ("14 This way up", 3.1, 32, 3),
    ("15 A little closer", 3.0, 35, 3),
    ("16 One small solo", 2.8, 29, 3),
    ("17 Suncatcher", 3.6, 34, 3),
    ("18 Stowaway", 5.2, 27, 3),
    ("19 Odd sock", 5.8, 28, 3),
    ("20 Empty nest", 5.4, 34, 3),
    ("21 First light", 3.7, 34, 3),
    ("22 Pear pressure", 3.1, 34, 3),
    ("23 On the one", 4.6, 35, 3),
    ("24 Slow dance", 2.3, 36, 3),
    ("25 Skip", 2.6, 34, 3),
    ("26 Between us", 2.1, 30, 4),
    ("27 Hat trick", 4.6, 34, 3),
    ("28 Right of way", 4.2, 34, 3),
    ("29a Table for three - On the one", 1.5, 26, 4),
]
POSTERS = {"01", "03", "04", "05", "06", "11", "16", "18", "20", "21"}


def corners():
    mask = Image.new("L", (2560, 1440))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, 2559, 1439), radius=96, fill=255)
    return mask.resize(SIZE, Image.Resampling.LANCZOS)


def save_loop(path, frames, delays, quality):
    # Lay down a clean sheet once. Lossy updates to empty paper flicker.
    first = BytesIO()
    frames[0].save(first, "WEBP", quality=72)

    # Use one mask for the whole loop so a moving line can erase its old position.
    # Keep an extra tile around the ink for antialiasing and soft shadows.
    paper = Image.new("RGB", SIZE, PAPER)
    ink = Image.new("L", SIZE)
    for frame in frames:
        diff = ImageChops.difference(frame.convert("RGB"), paper)
        ink = ImageChops.lighter(ink, diff.convert("L"))
    tiles = ink.point(bool, "1").convert("L").resize((80, 45), Image.Resampling.BOX)
    mask = tiles.filter(ImageFilter.MaxFilter(3)).point(bool, "1").resize(SIZE)
    for frame in frames:
        frame.putalpha(mask)

    loop = BytesIO()
    frames[0].save(
        loop,
        "WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=delays,
        loop=0,
        quality=quality,
        method=5,
        minimize_size=True,
    )

    # Pillow doesn't expose WebP's per-frame blend and disposal flags.
    # Replace the first ANMF with the full sheet. Blend later rectangles over
    # it without clearing them. Keep the encoded pixels and delays intact.
    data = loop.getvalue()
    still = first.getvalue()
    pos = data.index(b"ANMF")
    output = bytearray(data[:pos])
    for i in range(len(frames)):
        if data[pos : pos + 4] != b"ANMF":
            raise ValueError(f"Unexpected WebP frame in {path}")
        end = pos + 8 + int.from_bytes(data[pos + 4 : pos + 8], "little")
        header = data[pos + 8 : pos + 23]  # x, y, width, height, duration
        if i == 0:
            canvas = still[24:30]  # Full dimensions from VP8X
            body = (
                bytes(6)
                + canvas
                + header[-3:]
                + b"\x02"
                + still[still.index(b"ALPH") :]
            )
        else:
            body = header + b"\x00" + data[pos + 24 : end]
        output += b"ANMF" + len(body).to_bytes(4, "little") + body
        pos = end
    output[4:8] = (len(output) - 8).to_bytes(4, "little")
    path.write_bytes(output)


def draw(source, name, seconds, quality, step):
    number, title = name.split(" ", 1)
    slug = title.partition(" - ")[0].lower().replace(" ", "-")
    mask = corners()
    frames = []
    with Image.open(source) as clip:
        # The tall exports have extra space above and below the drawing.
        top = 40 if clip.height == 592 else 0
        if number == "11":
            top = 15
        box = (0, top, 864, top + 486)
        if number in {"01", "02", "22", "27"}:
            box = (64, 27, 800, 441)
        moment = round(seconds * 30)
        for i, frame in enumerate(ImageSequence.Iterator(clip)):
            left, upper, right, lower = frame.getbbox()
            if min(left - box[0], upper - box[1], box[2] - right, box[3] - lower) < 10:
                raise ValueError(f"Check the margins of {name} at frame {i}")
            if i % step and i != moment:
                continue
            art = frame.crop(box)
            card = Image.new("RGB", art.size, PAPER)
            card.paste(art, mask=art)
            card = card.resize(SIZE, Image.Resampling.LANCZOS)
            card.putalpha(mask)
            if i == moment:
                card.save(SMALL / f"{slug}-still.webp", quality=92, method=6)
            if i % step == 0:
                frames.append(card)

        # Round timestamps, not individual delays, to keep the original loop length.
        times = [round(i * 1000 / 30) for i in range(0, clip.n_frames, step)]
        times.append(round(clip.n_frames * 1000 / 30))
        delays = [b - a for a, b in pairwise(times)]
        save_loop(SMALL / f"{slug}.webp", frames, delays, quality)

    if number in POSTERS:
        with av.open(str(next(ART.rglob(name + ".mp4")))) as movie:
            still = next(f for f in movie.decode(video=0) if f.time >= seconds)
            still.to_image().resize((864, 486), Image.Resampling.LANCZOS).save(
                ART / "posters" / f"{slug}.webp", quality=90, method=6
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    sources = {p.stem: p for p in args.directory.rglob("*.webp")}
    SMALL.mkdir(exist_ok=True)
    (ART / "posters").mkdir(exist_ok=True)
    for name, seconds, quality, step in SCENES:
        draw(sources[name], name, seconds, quality, step)
    sizes = [p.stat().st_size for p in SMALL.glob("*.webp")]
    print(f"{len(sizes)} files, {sum(sizes):,} bytes, largest {max(sizes):,}")
    if max(sizes) > 350_000 or sum(sizes) > 8_000_000:
        raise SystemExit("The small drawings are over budget.")


if __name__ == "__main__":
    main()
