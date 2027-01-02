"""The screen beside ``ladder.py --downs``: a big A or B while she moves, and then which of the two was calmer.

    python tools/robot/downs.py FOLDER [PORT]       and open http://localhost:PORT

The ladder writes FOLDER/state.json, and FOLDER/answer-N is what was said about pair N. Nothing leaves this computer.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!doctype html><html lang=en><meta charset=utf-8><title>Which was calmer?</title><style>
body{margin:0;height:100vh;display:grid;place-items:center;background:#f6f0e4;color:#2b2620;font:24px/1.4 Palatino,Georgia,serif;text-align:center;transition:background .2s}
body.A{background:#1f47a8;color:#fff}body.B{background:#b4532a;color:#fff}#big{font-size:min(56vh,40vw);line-height:1}#big.small{font-size:3rem;line-height:1.3}#sub{margin-top:1rem;opacity:.8}
button{font:inherit;font-size:2rem;padding:1.2rem 2.4rem;margin:.6rem;border:0;border-radius:.6rem;color:#fff;background:#2b2620;cursor:pointer}#a{background:#1f47a8}#b{background:#b4532a}#ask{display:none}.ask #ask{display:block}
</style><body><main><div id=big class=small>Waiting for Loopy</div><div id=ask><button id=a>A was calmer</button><button id=s>The same</button><button id=b>B was calmer</button></div><div id=sub>Watch her face, not the screen.</div></main><script>
const $=i=>document.getElementById(i);let now={},done={};
const say=v=>{if(now.show!=="?"||done[now.pair])return;done[now.pair]=v;fetch("/answer/"+now.pair+"/"+({"A":"A","B":"B","=":"same"})[v],{method:"POST"});$("big").textContent="Got it";document.body.className=""};
$("a").onclick=()=>say("A");$("b").onclick=()=>say("B");$("s").onclick=()=>say("=");
addEventListener("keydown",e=>{const k=e.key.toLowerCase();if(k==="a")say("A");if(k==="b")say("B");if(k==="s"||k==="=")say("=")});
setInterval(async()=>{try{const s=await(await fetch("/state")).json();if(s.pair===now.pair&&s.show===now.show)return;now=s;const w=s.show,b=$("big");if(s.pair===1&&w==="")done={};
document.body.className=w==="A"||w==="B"?w:w==="?"&&!done[s.pair]?"ask":"";b.className=w==="A"||w==="B"?"":"small";
b.textContent=w==="A"||w==="B"?w:w==="?"?"Which was calmer?":w==="end"?"Done. Thank you.":w===""&&s.pair?"getting ready ...":"Waiting for Loopy";
$("sub").textContent=w==="?"?"Click, or press A, B or S for the same. She waits.":w==="end"?"She goes to bed now.":s.pair?"Pair "+s.pair+" of "+s.of+". Watch her face, not the screen.":"Watch her face, not the screen."}catch(e){}},80)</script></html>"""


def main(folder, port="8791"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    class Screen(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            state = folder / "state.json"
            if self.path == "/state":
                self.reply(state.read_bytes() if state.exists() else b"{}")
            else:
                self.reply(PAGE.encode(), "text/html")

        def do_POST(self):
            _, what, pair, said = (self.path + "///").split("/")[:4]
            if what == "answer" and pair in {str(n) for n in range(1, 7)} and said in ("A", "B", "same"):
                (folder / f"answer-{pair}").write_text("=" if said == "same" else said)
            self.reply(json.dumps(dict(ok=True)).encode())

        def log_message(self, *_):
            pass

    ThreadingHTTPServer(("127.0.0.1", int(port)), Screen).serve_forever()


if __name__ == "__main__":
    main(*sys.argv[1:])
