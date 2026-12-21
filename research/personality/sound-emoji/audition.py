"""Write audition.html: every emoji on one page, by Plutchik primary, with keep/tweak/drop marks.

  python audition.py    # then open audition.html in any browser (audio is embedded)
"""

import base64
import html
import json
from pathlib import Path

import sys

HERE = Path(__file__).parent
LIB, PAGE = (sys.argv[1:3] + ["library", "audition.html"])[:2] if len(sys.argv) > 2 else ("library", "audition.html")
ORDER = ["joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation"]
HUE = {"joy": "#e8b923", "trust": "#7cb342", "fear": "#2e9e6b", "surprise": "#2a9fc4",
       "sadness": "#4a6fd0", "disgust": "#8e5cc2", "anger": "#d2493f", "anticipation": "#e8843a"}
MILD = {"joy": "serenity", "trust": "acceptance", "fear": "apprehension", "surprise": "distraction",
        "sadness": "pensiveness", "disgust": "boredom", "anger": "annoyance", "anticipation": "interest"}

def uri(name):
    """Embed the audio so the page is one file that can be opened or sent anywhere."""
    return "data:audio/ogg;base64," + base64.b64encode((HERE / LIB / name).read_bytes()).decode()


FINAL = LIB != "library"
TITLE = "Loopy sound emoji: the assembled library (what you picked)" if FINAL else "Loopy sound emoji: draft 1 audition"
INTRO = ("This is the RESULT, not a new round: the 28 sounds you chose across the earlier pages, put together. It reuses the draft-1 page layout, which is why it looks the same; the audio is different. Each card says whether the sound is a generated voice, a real recording, or a synth sound kept from draft 1. Buttons 1\u20133 are the same sound at slightly different pitch and pace. Mark 'tweak' or 'drop' only on things that still bother you." if FINAL else "32 synthesised sounds, four per Plutchik primary. Buttons 1\u20133 are takes of the same sound. Mark each one; marks are kept in this browser.")

items = json.loads((HERE / LIB / "manifest.json").read_text())
cols = []
for prim in ORDER:
    cards = []
    for e in (x for x in items if x["primary"] == prim):
        takes = "".join(f'<button class="play" data-src="{uri(t["ogg"])}">{i + 1}</button>'
                        for i, t in enumerate(e["takes"]))
        origin = e.get("source", "")
        made = ("generated voice" if "ElevenLabs" in origin else "synth (draft 1)" if "synthesised" in origin
                else "real recording" if origin else e["kind"])
        tags = f'<span class="tag">{made}</span>' + ('<span class="tag irony">ironic: self or situation only</span>' if e["ironic"] else "")
        cards.append(f'''<article data-name="{e["name"]}">
  <h3>{html.escape(e["name"])} <small>{html.escape(e["shade"])} · {e["takes"][0]["seconds"]:.2f}s</small></h3>
  <div class="row">{takes}{tags}</div>
  <p><b>Use:</b> {html.escape(e["use"])}</p><p><b>Never:</b> {html.escape(e["never"])}</p>
  <p class="body"><b>Body:</b> {html.escape(e["body"])}</p>
  <div class="row verdict"><label><input type="radio" name="v-{e["name"]}" value="keep">keep</label>
  <label><input type="radio" name="v-{e["name"]}" value="tweak">tweak</label>
  <label><input type="radio" name="v-{e["name"]}" value="drop">drop</label>
  <input type="text" placeholder="note (too long, too sad, more like…)"></div></article>''')
    cols.append(f'<section style="--hue:{HUE[prim]}"><h2>{prim} <small>mild ring: {MILD[prim]}</small></h2>{"".join(cards)}</section>')

page = f'''<!doctype html><meta charset="utf-8"><title>{TITLE}</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;margin:24px;background:#faf8f4;color:#222;max-width:1500px}}
h1{{font-size:20px;margin:0 0 4px}} header p{{margin:2px 0 14px;color:#555;max-width:70ch}}
main{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}}
section{{border-top:4px solid var(--hue);padding-top:6px}} h2{{font-size:15px;margin:4px 0;text-transform:capitalize}}
small{{font-weight:400;color:#777}} article{{background:#fff;border:1px solid #e5e0d8;border-radius:8px;padding:8px 10px;margin:8px 0}}
h3{{font-size:14px;margin:0 0 4px}} p{{margin:3px 0;color:#444}} .body{{color:#777}}
.row{{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:4px 0}}
.play{{border:0;background:var(--hue);color:#fff;border-radius:50%;width:30px;height:30px;font-weight:700;cursor:pointer}}
.play:active{{transform:scale(.93)}} .tag{{font-size:11px;border:1px solid #ccc;border-radius:10px;padding:0 7px;color:#666}}
.irony{{border-color:#c77;color:#a44}} .verdict input[type=text]{{flex:1;min-width:120px;border:1px solid #ddd;border-radius:4px;padding:3px 6px}}
#bar{{position:sticky;top:0;background:#faf8f4;padding:8px 0;z-index:2;display:flex;gap:10px;align-items:center}}
#bar button{{padding:5px 12px}} textarea{{width:100%;height:120px;display:none;margin-top:8px}}
</style>
<header><h1>{TITLE}</h1>
<p>{INTRO}</p></header>
<div id="bar"><button id="all">Play every take 1 in order</button><button id="copy">Copy verdicts</button><span id="count"></span></div>
<textarea id="out" readonly></textarea>
<main>{"".join(cols)}</main>
<script>
const audio = new Audio(); const KEY = "loopy-sound-emoji-verdicts-" + location.pathname.split("/").pop();
const saved = JSON.parse(localStorage.getItem(KEY) || "{{}}");
document.querySelectorAll(".play").forEach(b => b.onclick = () => {{ audio.src = b.dataset.src; audio.play(); }});
function collect() {{
  const out = {{}};
  document.querySelectorAll("article").forEach(a => {{
    const v = a.querySelector("input[type=radio]:checked"), n = a.querySelector("input[type=text]").value;
    if (v || n) out[a.dataset.name] = {{verdict: v ? v.value : null, note: n}};
  }});
  localStorage.setItem(KEY, JSON.stringify(out));
  document.getElementById("count").textContent = Object.keys(out).length + " of {len(items)} marked";
  return out;
}}
document.querySelectorAll("article").forEach(a => {{
  const s = saved[a.dataset.name]; if (!s) return;
  if (s.verdict) a.querySelector(`input[value=${{s.verdict}}]`).checked = true;
  a.querySelector("input[type=text]").value = s.note || "";
}});
document.addEventListener("input", collect); collect();
document.getElementById("copy").onclick = () => {{ const t = document.getElementById("out"); t.style.display = "block";
  t.value = JSON.stringify(collect(), null, 1); t.select(); navigator.clipboard?.writeText(t.value); }};
document.getElementById("all").onclick = async () => {{
  for (const b of document.querySelectorAll("article .play:first-of-type")) {{
    b.scrollIntoView({{block: "center"}}); audio.src = b.dataset.src; await audio.play();
    await new Promise(r => audio.onended = () => setTimeout(r, 700)); }} }};
</script>'''
(HERE / PAGE).write_text(page)
print("wrote", PAGE, "with", len(items), "sounds")
