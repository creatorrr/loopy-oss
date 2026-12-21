"""Run with the notebooks extra to rebuild the public report and experiment index."""
import html
import json
import re
from pathlib import Path
from urllib.parse import quote, urljoin

import mistune

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
WEB = 'https://github.com/creatorrr/loopy-oss/blob/main/'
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
        previous = group
    lines.append(f'- [{title}](../{quote(path)})')
    records.append([title, path, ' '.join(re.findall(r'^## (.+)$', body, re.M))[:400]])
(DOCS/'archive.md').write_text('\n'.join(lines)+'\n')
(DOCS/'archive.js').write_text('const papers = '+json.dumps(records,ensure_ascii=False)+';\n')
renderer=mistune.create_markdown(plugins=['table'])
report=renderer((DOCS/'report.md').read_text())
report=re.sub('href="([^"]+)"',lambda m:'href="'+urljoin(WEB+'docs/report.md',m[1])+'"',report)
(DOCS/'report.html').write_text("""<!doctype html>
<html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Teaching a conversational AI to inhabit a body • Loopy</title>
<link rel=stylesheet href=style.css>
<main class=paper><a href="./">← Loopy / Research</a>"""+report+'</main></html>\n')
print(len(records), "indexed documents")
