"""Drawn pictures for a made-up album, flat shapes with a little grain. Each shows something that neither its line nor its words tell, so that only whoever has seen it can say it."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

WIDE, HIGH = 1280, 720
COLOURS = dict(red="#c74835", yellow="#e6b245", green="#2f7a5c", blue="#244fa5", pink="#d98a9b", white="#f8eed6", black="#26262b", brown="#7a4a2c", purple="#6b4a8c", orange="#dc7a35", grey="#8b8d92")


def bgr(name):
    code = COLOURS.get(name, name).lstrip("#")
    return tuple(int(code[i:i + 2], 16) for i in (4, 2, 0))


def _disc(image, x, y, rx, ry, colour):
    cv2.ellipse(image, (round(x), round(y)), (round(rx), round(ry)), 0, 0, 360, bgr(colour), -1, cv2.LINE_AA)


def _shape(image, points, colour):
    cv2.fillPoly(image, [np.int32(points)], bgr(colour), cv2.LINE_AA)


def person(image, x, shirt, hair, skin="#c98f68", hat=None, glasses=False):
    _disc(image, x, 720, 190, 250, shirt)
    _disc(image, x, 300, 118, 150, hair)
    _disc(image, x, 330, 96, 122, skin)
    for side in (-38, 38):
        _disc(image, x + side, 318, 11, 13, "black")
        if glasses:
            cv2.circle(image, (x + side, 318), 30, bgr("black"), 5, cv2.LINE_AA)
    cv2.ellipse(image, (x, 372), (38, 24), 0, 15, 165, bgr("#7c392f"), 7, cv2.LINE_AA)
    if hat:
        _disc(image, x, 222, 165, 22, hat)
        _shape(image, [(x - 88, 222), (x - 70, 112), (x + 70, 112), (x + 88, 222)], hat)


def thing(image, what, x, y, colour, n=1):
    if what == "boat":
        _shape(image, [(x - 120, y), (x + 120, y), (x + 70, y + 60), (x - 70, y + 60)], colour)
        _shape(image, [(x - 50, y - 4), (x, y - 110), (x + 50, y - 4)], colour)
        cv2.line(image, (x, y - 108), (x, y), bgr("white"), 3, cv2.LINE_AA)
    elif what == "pumpkin":
        for side in (-70, 70, 0):
            _disc(image, x + side, y - 10, 82, 74, colour)
            cv2.ellipse(image, (x + side, y - 10), (82, 74), 0, 0, 360, bgr("brown"), 4, cv2.LINE_AA)
        for i in range(n):
            at = round(x - 90 + 180 * (i + .5) / n)
            cv2.line(image, (at, y - 66), (at, y - 124), bgr("blue"), 10)
            _disc(image, at, y - 138, 8, 14, "orange")
    elif what == "umbrella":
        cv2.ellipse(image, (x, y), (210, 150), 0, 180, 360, bgr(colour), -1, cv2.LINE_AA)
        cv2.line(image, (x, y), (x, y + 250), bgr("black"), 9, cv2.LINE_AA)
    elif what == "trombone":
        for low in (-34, 34):
            cv2.line(image, (x - 170, y + low), (x + 90, y + low), bgr(colour), 13, cv2.LINE_AA)
        cv2.ellipse(image, (x - 170, y), (40, 34), 0, 90, 270, bgr(colour), 13, cv2.LINE_AA)
        _shape(image, [(x + 84, y - 42), (x + 190, y - 96), (x + 190, y + 28), (x + 84, y - 26)], colour)
        for i in range(n):
            _shape(image, [(x - 120 + 70 * i, y + 44), (x - 98 + 70 * i, y + 96), (x - 142 + 70 * i, y + 96)], "white")
    elif what == "goose":
        _disc(image, x, y + 40, 130, 80, colour)
        cv2.line(image, (x + 90, y + 10), (x + 104, y - 120), bgr(colour), 44, cv2.LINE_AA)
        _disc(image, x + 112, y - 140, 44, 34, colour)
        _shape(image, [(x + 146, y - 158), (x + 206, y - 134), (x + 146, y - 118)], "orange")
        _disc(image, x + 118, y - 148, 8, 9, "white")
    elif what == "fern":
        for i in range(n):
            _disc(image, x + 60 * (i - (n - 1) / 2), y - 150 - 20 * (i % 2), 26, 60, "green")
        _shape(image, [(x - 80, y - 90), (x + 80, y - 90), (x + 56, y + 50), (x - 56, y + 50)], colour)
    else:
        raise ValueError(f"nobody has drawn {what}")


def draw(wall="#b1c4c1", people=(), things=(), seed=0):
    image = np.full((HIGH, WIDE, 3), bgr(wall), np.uint8)
    for one in people:
        person(image, **one)
    cv2.rectangle(image, (0, 610), (WIDE, HIGH), bgr("#d48965"), -1)
    for one in things:
        thing(image, **one)
    return np.clip(image + np.random.default_rng(seed).normal(0, 5, (HIGH, WIDE, 1)), 0, 255).astype(np.uint8)


def album_from(path, folder):
    """Put the pictures of a file into the album of a book. Returns it."""
    from loopy.book.album import Album
    from loopy.book.shelf import Shelf

    album = Album(Shelf(Path(folder)))
    for number, row in enumerate(json.loads(Path(path).read_text())):
        jpeg = cv2.imencode(".jpg", draw(**row["drawing"], seed=number), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        taken = album.keep(jpeg, began=time.time() - 86400 * row["days"], who=row.get("who", ()), strangers=row.get("strangers", False), hear=row.get("hear", ("Ada", "Bruno")), words=row.get("words", ()))
        album.says(taken.id, row["line"])
    return album
