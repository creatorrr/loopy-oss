
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))
"""The same four-image trial as jobs/09_vision, through llama-server with --mmproj."""
import io, json, os, sys
from PIL import Image
from ar_read import ARReader
tag = sys.argv[1]
IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "personality", "images")
cases = [
    ("walle-anatomy/andrew_stanton_2009_ccbysa.jpg", {"person": True, "subject": "person"}),
    ("hri-robot-personality/kismet_mit_museum_ears_eyebrows.jpg", {"person": False, "subject": "robot"}),
    ("walle-anatomy/binoculars_porro_prism_hinged_halina_ccbysa.jpg", {"person": False, "subject": "object"}),
    ("hri-robot-personality/andrist2014_fig8_results.png", {"person": False, "subject": "chart"}),
]
questions = {
    "person": {"type": "noul", "instructions": "Is a real human being visible in the image?"},
    "subject": {"type": "choice", "instructions": "What is the main subject of the image?",
                "criteria": {"person": "a human", "robot": "a robot or robot head", "object": "an everyday object or tool", "chart": "a chart, graph or diagram"}},
}
r = ARReader(); out = []
for rep in range(2):  # second pass shows what the image cache saves
    for path, want in cases:
        img = Image.open(os.path.join(IMG, path)).convert("RGB"); img.thumbnail((768, 768))
        buf = io.BytesIO(); img.save(buf, format="PNG")
        o = r.read("Answer the questions about this image.", questions, context="The state is an image.", image=buf.getvalue())
        a = o["answers"]; got = {"person": a["person"]["noul"] >= 0.5, "subject": a["subject"]["choice"]}
        row = {"pass": rep, "image": path, "prompt_tokens": o["log"]["prompt_tokens"], "want": want, "got": got, "ok": got == want,
               "p_person": a["person"]["noul"], "subject_probs": a["subject"]["probabilities"],
               "label_mass": [a[k]["label_mass"] for k in a], "wall_ms": round(o["log"]["wall_ms"]),
               "question_ms": [round(x) for x in o["log"]["forward_ms"]], "tokens_processed": o["log"]["tokens_processed"]}
        out.append(row); print(row, flush=True)
json.dump(out, open(f"vision_ar_{tag}.json", "w"), indent=1)
