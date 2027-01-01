"""Loopy's photo album as one page on this computer: her pictures with her lines under them in her own hand, the newest first.

    loopy album                       write the page and open it
    loopy album --hide m-3            put a picture away: it is not on the page any more, and she doesn't speak of it. --show m-3 brings it back
    loopy album --strike m-3          take it out for good: the file, what she knows of it and, the next time she sleeps, the copy in her store
    loopy album --add FILE --line "Two eyes too many." --who Ada --when "2026-05-04 16:30"      put one in that she has not taken herself

The page has everything in it, pictures too, asks nobody for anything and is for this user alone. What somebody told her in confidence is not on it, since anybody at home may
be looking. When a picture is taken out the page goes as well, and the next ``loopy album`` makes a new one.
"""

from __future__ import annotations

import base64
import html
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from loopy.book.album import Album, and_
from loopy.book.shelf import ANYONE, Shelf, place
from loopy.operator.drawings import scene
from loopy.operator.handwriting import svg

ACROSS = 1200  # pixels of a picture on the page, twice as many as it is wide there
STYLE = """
:root{--paper:#f8f5ed;--ink:#282922;--soft:#66675e;--line:#d9d5c8;--card:#fffdf7;--corner:#214d9a;--accent:#214d9a;--red:#b8412f;--shade:rgba(60,50,30,.13);color-scheme:light dark;
 font:16px/1.5 "Gill Sans","Gill Sans Nova","Avenir Next","Trebuchet MS",system-ui,sans-serif;background:var(--paper);color:var(--ink)}
@media(prefers-color-scheme:dark){:root{--paper:#252724;--ink:#f0e8d9;--soft:#c0bdaf;--line:#4a4b43;--card:#ece4d2;--corner:#8ea8c6;--accent:#b5c6d9;--red:#e1937f;--shade:rgba(0,0,0,.34)}}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0 auto;width:min(88%,1080px);padding:clamp(28px,6vw,72px) 0 140px}
body:before{content:"";position:fixed;inset:0;opacity:.05;pointer-events:none;z-index:5;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='260' height='260'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.8' numOctaves='3'/%3E%3C/filter%3E%3Crect width='260' height='260' filter='url(%23n)'/%3E%3C/svg%3E")}
header{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,4fr);gap:clamp(24px,5vw,64px);align-items:center}
.scene{display:block;width:100%;border-radius:6px}
.night{display:none}
@media(prefers-color-scheme:dark){.day{display:none}.night{display:block}}
h1,h2{margin:0;font-weight:normal;line-height:0}
p{margin:0}.about{color:var(--soft);margin-top:18px;max-width:34ch}
.hand{display:block;overflow:visible;max-width:100%;height:auto;width:calc(var(--w)*var(--pen,1.5px));fill:none;stroke:currentColor;stroke-width:1.55;stroke-linecap:round;stroke-linejoin:round}
h1 .hand{--pen:2.6px;stroke-width:1.7;color:var(--accent)}h2 .hand{--pen:1.7px;color:var(--accent)}
h2{margin:clamp(56px,8vw,96px) 0 12px}
.spread{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:56px clamp(32px,6vw,84px);align-items:start}
figure{margin:0;min-width:0}
figure.first{grid-column:1/-1;width:min(100%,820px);justify-self:center}
.spread figure:not(.first):nth-child(odd){margin-top:44px}
.print{position:relative;background:var(--card);padding:clamp(8px,1.3vw,14px);transform:rotate(var(--turn));box-shadow:0 1px 1px var(--shade),4px 6px 0 -1px var(--shade)}
.print img{display:block;width:100%;height:auto}
.print:after{content:"";position:absolute;inset:-7px;pointer-events:none;--s:26px;
 background:linear-gradient(135deg,var(--corner) 50%,transparent 50.5%) 0 0/var(--s) var(--s),linear-gradient(225deg,var(--corner) 50%,transparent 50.5%) 100% 0/var(--s) var(--s),
 linear-gradient(45deg,var(--corner) 50%,transparent 50.5%) 0 100%/var(--s) var(--s),linear-gradient(315deg,var(--corner) 50%,transparent 50.5%) 100% 100%/var(--s) var(--s);background-repeat:no-repeat}
figcaption{margin:26px 6px 0}
.said{font-family:"Bradley Hand","Segoe Print","Noteworthy",cursive;font-size:23px;line-height:1.35}
.when{color:var(--soft);font-size:15px;margin-top:12px}.when span{display:inline-block;margin-left:16px;color:var(--ink)}
.does{display:flex;gap:18px;margin-top:4px}
button{font:inherit;font-size:15px;color:var(--accent);background:none;border:0;padding:6px 0;cursor:pointer;text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:4px}
button:hover{text-decoration-color:currentColor}:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
button[value=strike]{color:var(--red)}button[aria-pressed=true]{text-decoration-thickness:2px;text-decoration-color:currentColor}
.away .print{opacity:.35}.struck .print img{filter:grayscale(1);opacity:.45}
.struck .print:before{content:"";position:absolute;inset:8% 6%;z-index:1;background:no-repeat center/100% 100% url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100' preserveAspectRatio='none'%3E%3Cpath d='M3 8C30 34 62 60 97 93M95 6C66 38 36 62 4 95' fill='none' stroke='%23b8412f' stroke-width='5' vector-effect='non-scaling-stroke' stroke-linecap='round'/%3E%3C/svg%3E")}
#tray{position:fixed;left:50%;bottom:26px;transform:translateX(-50%);z-index:6;width:max-content;max-width:92vw;display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;background:var(--ink);color:var(--paper);border-radius:8px;padding:12px 18px}
#tray code{font-family:ui-monospace,Menlo,monospace;font-size:14px;overflow-wrap:anywhere;user-select:all}#tray button{color:inherit;text-decoration-color:currentColor}
.empty{margin:72px auto 0;width:min(100%,560px)}.empty .hand{margin:28px auto 0}
footer{margin-top:96px;padding-top:16px;border-top:1px solid var(--line);color:var(--soft);font-size:15px}
@media(max-width:720px){header,.spread{grid-template-columns:minmax(0,1fr)}.spread figure:not(.first):nth-child(odd){margin-top:0}}
@media print{.does,#tray,body:before{display:none}figure{break-inside:avoid}}
@media(prefers-reduced-motion:no-preference){.print{transition:opacity .2s}}
"""
SCRIPT = """
const tray=document.querySelector('#tray'),code=tray.querySelector('code'),copy=tray.querySelector('button');
document.addEventListener('click',e=>{const b=e.target.closest('.does button');if(!b)return;const f=b.closest('figure'),on=b.getAttribute('aria-pressed')!=='true';
 f.querySelectorAll('.does button').forEach(o=>o.setAttribute('aria-pressed',o===b&&on));f.className=(f.classList.contains('first')?'first ':'')+(on?(b.value==='strike'?'struck':'away'):'');
 const of=v=>[...document.querySelectorAll(`.does button[value=${v}][aria-pressed=true]`)].map(o=>o.closest('figure').id),s=of('strike'),h=of('hide');
 tray.hidden=!s.length&&!h.length;code.textContent='loopy album'+(s.length?' --strike '+s.join(' '):'')+(h.length?' --hide '+h.join(' '):'');copy.textContent='Copy'});
copy.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(code.textContent);copy.textContent='Copied'}catch{getSelection().selectAllChildren(code)}});
"""


def _small(data):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("that is no picture")
    if image.shape[1] > ACROSS:
        image = cv2.resize(image, (ACROSS, round(ACROSS * image.shape[0] / image.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes(), image.shape[1::-1]


def _figure(album, moment, first):
    data, (wide, high) = _small(album.file(moment).read_bytes())
    at, who = datetime.fromtimestamp(moment.began), [*moment.who, *["somebody she doesn't know"] * moment.strangers]
    line, of = moment.what.strip(), f"{and_(who)[:1].upper()}{and_(who)[1:]}" if who else ""
    told = (svg(line, 480 if first else 260) or f'<p class="said">{html.escape(line)}</p>') if line else ""
    turn = random.Random(moment.id).choice((-1.3, -.9, -.6, .5, .8, 1.2)) * (.6 if first else 1)
    return (f'<figure id="{html.escape(moment.id)}"{" class=first" if first else ""}><div class="print" style="--turn:{turn:.2f}deg"><img width="{wide}" height="{high}" alt="{html.escape(line or f"A picture of {and_(who) or "something"}", quote=True)}" '
            f'src="data:image/jpeg;base64,{base64.b64encode(data).decode()}"></div><figcaption>{told}<p class="when">{at:%A, %-d %B}, {at:%-I:%M %p}{f"<span>{html.escape(of)}</span>" if of else ""}</p>'
            f'<div class="does"><button type="button" value="hide" aria-pressed="false">Put away</button><button type="button" value="strike" aria-pressed="false">Strike out</button></div></figcaption></figure>')


def shown(album, everything=False):
    """Those that anybody at this computer may see."""
    home = set(album.shelf.book["home"])
    return [m for m in album if (m.hear == ANYONE or home and home <= set(m.hear)) and (everything or not album.hidden(m)) and album.file(m).exists()]


def page(album, everything=False):
    there, months = shown(album, everything), {}
    for moment in there:
        months.setdefault(f"{moment.day:%B %Y}", []).append(moment)
    away = sum(album.hidden(m) for m in album)
    body = "".join(f'<h2>{svg(month, 400)}</h2><section class="spread">{"".join(_figure(album, m, m is there[0]) for m in of)}</section>' for month, of in months.items())
    if not there:
        body = f'<div class="empty">{scene("empty", "Loopy looks at an empty frame on the wall")}{svg("Nothing yet. Somebody has to ask me.", 420)}</div>'
    many = f"{len(there)} pictures, the newest first." if len(there) > 1 else "One picture so far."
    notes = [f"{away} put away. Bring them back with loopy album --all."] * bool(away and not everything) + ["This page lies on this computer alone, with everything in it."]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';img-src data:;style-src 'unsafe-inline';script-src 'unsafe-inline'"><title>Loopy’s album</title><style>{STYLE}</style></head>
<body><header><div>{scene("camera", "Loopy beside a red camera", "scene day")}{scene("sleep", "Loopy asleep under a moon", "scene night")}</div><div><h1>{svg("Loopy’s album", 260)}</h1><p class="about">{many if there else "She keeps the pictures that she takes herself."}</p></div></header>
<main>{body}</main><footer>{html.escape(" ".join(notes))}</footer>
<div id="tray" role="status" hidden><span>Paste this in Terminal while she sleeps:</span><code></code><button type="button">Copy</button></div><script>{SCRIPT}</script></body></html>"""


def write(album, everything=False):
    """The page for this user alone. Returns where it is."""
    file, new = album.page, album.page.with_suffix(".html.new")  # album.new is what album.json is written to, and she may be taking a picture right now
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    new.unlink(missing_ok=True)
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as out:
        out.write(page(album, everything))
    os.replace(new, file)
    return file


def arguments(p):
    p.add_argument("--strike", nargs="+", default=[], metavar="ID", help="Take pictures out for good, also from her store")
    p.add_argument("--hide", nargs="+", default=[], metavar="ID", help="Put pictures away. The files stay")
    p.add_argument("--show", nargs="+", default=[], metavar="ID", help="Bring back what was put away")
    p.add_argument("--all", action="store_true", help="Also those that were put away")
    p.add_argument("--add", type=Path, metavar="FILE", help="Put in a picture that she has not taken herself")
    p.add_argument("--line", default="", help="What stands under it")
    p.add_argument("--words", nargs="+", default=[], help="Words by which she finds it again: hat, frog")
    p.add_argument("--who", nargs="+", default=[], help="Who is in it")
    p.add_argument("--when", type=datetime.fromisoformat, help="When it was taken, as 2026-05-04 16:30. Now by default")
    p.add_argument("--no-open", action="store_true", help="Only write the page")
    p.add_argument("--yes", action="store_true", help="Strike without being asked")
    p.add_argument("--folder", type=Path, help="Another book than hers")


def main(args):
    shelf = Shelf(args.folder or place())
    album, changes = Album(shelf), args.strike or args.hide or args.show or args.add
    if unknown := [i for i in (*args.strike, *args.hide, *args.show) if i not in album.rows]:
        raise SystemExit(f"There is no picture {', '.join(unknown)}")
    if changes:
        with shelf.awake() as free:
            if not free:
                raise SystemExit("She is awake. Let her sleep first")
            if args.strike and not args.yes and input(f"Strike {len(args.strike)} for good? Nobody can bring that back. [y/N] ").strip().casefold() not in ("y", "yes"):
                raise SystemExit("Nothing is changed")
            if args.add:
                import cv2
                import numpy as np
                image = cv2.imdecode(np.frombuffer(args.add.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise SystemExit("That is no picture")
                home = tuple(sorted({*shelf.book["home"], *args.who})) if args.who else ANYONE
                jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()  # anew, so that nothing comes along that a telephone has written into it, such as the place
                one = album.keep(jpeg, began=args.when.timestamp() if args.when else time.time(), who=args.who, hear=home, words=args.words)
                album.says(one.id, args.line) if args.line else None
                print(f"{one.id} is in her album")
            album.take_out(args.strike)
            album.put_away(args.hide)
            album.put_away(args.show, hidden=False)
        album = Album(Shelf(shelf.folder))
    file = write(album, args.all)
    alone = [m.id for m in album if m not in shown(album, True) and album.file(m).exists()]
    if leaves := [i for i, row in album.rows.items() if row.get("asked")]:
        print(f"Somebody in {', '.join(leaves)} has asked Loopy to forget them. She has put that away. To let go of it for good: loopy album --strike {' '.join(leaves)}")
    print(f"{len(shown(album, args.all))} pictures in {file}" + (f". For one person's eyes and not on the page: {', '.join(alone)}" if alone else ""))
    if sys.platform == "darwin" and not args.no_open:
        subprocess.run(["open", str(file)], check=False)
    return 0
