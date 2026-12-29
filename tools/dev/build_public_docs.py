"""Run with the notebooks extra to rebuild the public report and experiment index."""
import json
import re
from pathlib import Path
from urllib.parse import quote, urljoin

import mistune

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
WEB = 'https://github.com/creatorrr/loopy-oss/blob/main/'


def picture(slug, alt):
    return f"""<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/{slug}-still.webp">
    <img src="illustrations/small/{slug}.webp" width="400" alt="{alt}">
  </picture></a>
</p>"""


drawings = {
    "body-gym": ("a-beat-behind", "In the light of a yellow desk lamp, Loopy and her shadow take turns waving an antenna."),
    "camera-replay": ("firefly", "A golden firefly circles over Loopy’s head. Loopy looks towards the light."),
    "lingbot-map": ("this-way-up", "Loopy reads an upside-down map. One gust of wind turns the hills and trees the right way up."),
    "measurements": ("cherry-time", "A cherry hangs from each antenna. Loopy nods twice quickly and then twice slowly. The cherries swing on after she stops."),
    "personality": ("hat-trick", "Loopy tips a red hat. The pompom slides over one lens. A quick double shake flips it back up."),
}

records = []
lines = ['# Research archive', '', '[Search the collection](https://creatorrr.github.io/loopy-oss/#archive) · [Technical report](report.md) · [Cookbook](../notebooks/README.md)', '',
         'These are dated experiments. Older paths, provider settings, references to local artifacts and superseded conclusions are preserved for context. Start new installations with [the public guide](start.md).', '']
previous = None
for file in sorted((ROOT / "research").rglob("*.md")):
    path = file.relative_to(ROOT).as_posix()
    group = path.split('/')[1] if path.count('/') > 1 else 'Overview'
    body = file.read_text()
    heading = re.search(r"^#\s+(.+)$", body, re.M)
    title = heading[1].strip() if heading else file.stem.replace('-', ' ')
    title = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', title).replace('\\', '').replace('[','(').replace(']',')')
    if group != previous:
        lines += ['', '## ' + group, '']
        if group in drawings:
            lines += [picture(*drawings[group]), ""]
        previous = group
    lines.append(f'- [{title}](../{quote(path)})')
    records.append([title, path, ' '.join(re.findall(r'^## (.+)$', body, re.M))[:400]])
(DOCS/'archive.md').write_text('\n'.join(lines)+'\n')
(DOCS/'archive.js').write_text('const papers = '+json.dumps(records,ensure_ascii=False)+';\n')


movies = {}
for movie in sorted((DOCS / "illustrations").rglob("*.mp4")):
    title = movie.stem.split(" ", 1)[1].partition(" - ")[0]
    # The first dance supplies the card for Table for three.
    movies.setdefault(title.lower().replace(" ", "-"), quote(movie.relative_to(DOCS).as_posix()))


class Report(mistune.HTMLRenderer):
    def block_html(self, html):
        card = re.search(r'<img src="illustrations/small/([a-z-]+)\.webp"[^>]* alt="([^"]+)"', html)
        if not card:
            return super().block_html(html)
        slug, alt = card.groups()
        return f"""<div class="artwork">
<video class="drawing" width="1440" height="810" muted playsinline loop preload="none"
  poster="illustrations/posters/{slug}.webp" data-src="{movies[slug]}"
  role="img" aria-label="{alt}"></video>
</div>\n"""


renderer = mistune.create_markdown(renderer=Report(), plugins=['table'])
report=renderer((DOCS/'report.md').read_text())
report=re.sub('href="([^"]+)"',lambda m:'href="'+urljoin(WEB+'docs/report.md',m[1])+'"',report)
(DOCS/'report.html').write_text("""<!doctype html>
<html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Teaching a conversational AI to inhabit a body • Loopy</title>
<link rel=stylesheet href=style.css>
<main class=paper><a href="./">← Loopy / Research</a>"""+report+"""<footer><a href=illustrations/index.html>Drawings</a> by <a href=https://github.com/ijindal1>@ijindal1</a></footer>
</main><script src=drawings.js></script></html>
""")
print(len(records), "indexed documents")
