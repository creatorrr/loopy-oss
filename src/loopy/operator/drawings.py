"""Small flat scenes with Loopy in them, cut from paper: a wall, a table, a shaft of light and one thing. As vector drawings of 480 by 270, for pages that nobody needs a network for."""

from __future__ import annotations

PAPER, SUN, GOLD, RED = "#f8eed6", "#f3deae", "#e6b245", "#c74835"
PALETTE = dict(  # wall, table, ink
    camera=("#a3c4b3", "#53877b", "#234f57"), empty=("#e7cfac", "#a7a37b", "#244fa5"), hat=("#e8ae88", "#cd6952", "#263c76"), sleep=("#30416a", "#202f53", "#172344"))
GRAIN = ('<filter id="grain-{}" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB"><feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="2" seed="7"/>'
         '<feColorMatrix values="1 0 0 0 0  1 0 0 0 0  1 0 0 0 0  0 0 0 0 1"/><feComposite in="SourceGraphic" operator="arithmetic" k2="1" k3=".22" k4="-.11"/></filter>')


def _oval(x, y, rx, ry, fill):
    return f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="{fill}"/>'


def _box(x, y, w, h, r, fill):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'


def _shape(points, fill):
    return f'<polygon points="{points}" fill="{fill}"/>'


def _line(d, colour, wide):
    return f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{wide}" stroke-linecap="round" stroke-linejoin="round"/>'


def loopy(x, y, ink, *, tilt=0, gaze=0, asleep=False, hat=False):
    ears = "".join(_line(f"M{dx} -33L{dx * (1.7 if asleep else 1.3)} {-58 if asleep else -79}", ink, 6) + _oval(dx * (1.7 if asleep else 1.3), -58 if asleep else -79, 6, 6, ink) for dx in (-49, 45))
    eyes = "".join(_line(f"M{dx - 20} 0q20 16 40 0", ink, 6) if asleep else _oval(dx + gaze, 0, 25, 26, ink) + _oval(dx + 2 * gaze - 4, -8, 5, 5, PAPER) for dx in (-30, 40))
    on = (_box(-70, -102, 135, 74, 29, GOLD) + '<rect x="-70" y="-57" width="135" height="20" fill="#244fa5"/>' + _oval(-2, -33, 106, 12, "#bb763d") + _oval(-2, -38, 106, 11.5, "#f1be5b")
          + "".join(_oval(45 + dx, -60 + dy, 8, 8, RED) for dx, dy in ((0, 10), (10, 3), (6, -8), (-6, -8), (-10, 3))) + _oval(45, -60, 5, 5, PAPER)) if hat else ""
    body = "" if asleep else _box(x - 59, 161, 124, 53, 26, "#e7d4b0")
    return f'{_oval(x + 12, 214, 117, 15, ink)}{body}<g transform="translate({x} {y}) rotate({tilt})">{ears}{_box(-82, -53, 167, 107, 45, PAPER)}{eyes}{on}</g>'


def camera(ink):
    """A box camera on the table, pointed at whoever looks."""
    return (_oval(366, 208, 82, 10, ink) + _box(296, 124, 140, 84, 12, RED) + _box(318, 108, 44, 22, 6, ink) + _box(296, 144, 140, 13, 0, "#a63a2b") + _oval(366, 168, 37, 37, ink) + _oval(366, 168, 28, 28, "#59739c")
            + _oval(366, 168, 15, 15, ink) + _oval(357, 159, 6, 6, PAPER) + _box(404, 131, 20, 9, 3, SUN) + _oval(341, 104, 9, 5, GOLD))


def frame_on_the_wall(ink):
    return _box(300, 44, 128, 94, 4, ink) + _box(308, 52, 112, 78, 2, PAPER) + _line("M364 44L364 24", ink, 3)


def scene(name, label="", style="scene"):
    """One of ``PALETTE``."""
    wall, table, ink = PALETTE[name]
    back = f'<rect width="480" height="270" fill="{wall}"/>' + _shape("0,174 480,151 480,270 0,270", table)
    light = _shape("30,0 164,0 253,161 115,170", SUN) + _line("M106 -4L189 166", wall, 6)
    if name == "sleep":
        stars = "".join(_shape(f"{x},{y - r} {x + 2},{y - 2} {x + r},{y} {x + 2},{y + 2} {x},{y + r} {x - 2},{y + 2} {x - r},{y} {x - 2},{y - 2}", PAPER) for x, y, r in ((45, 56, 6), (127, 22, 5), (217, 74, 6), (268, 38, 5), (305, 127, 6), (437, 35, 5)))
        middle = (stars + _oval(356, 74, 42, 42, SUN) + _oval(374, 57, 38, 38, wall) + loopy(157, 162, ink, tilt=-7, asleep=True) + _shape("0,192 52,180 184,206 265,186 340,270 0,270", "#597bb2")
                  + _line("M0 202L50 191L184 217L265 197L338 276", SUN, 5))
    elif name == "hat":
        middle = light + loopy(229, 138, ink, tilt=5, hat=True)
    elif name == "empty":
        middle = light + frame_on_the_wall(ink) + loopy(150, 128, ink, tilt=-7, gaze=11)
    else:
        middle = light + camera(ink) + loopy(152, 128, ink, tilt=-6, gaze=9)
    return f'<svg class="{style}" viewBox="0 0 480 270" role="img" aria-label="{label}"><defs>{GRAIN.format(name)}</defs><g filter="url(#grain-{name})">{back}{middle}</g></svg>'
