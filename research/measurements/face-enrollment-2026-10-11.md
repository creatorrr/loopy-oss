# Face enrollment — 2026-10-11

The user requested enrollment using the system camera and confirmed the label
**Diwank**. Windows DirectShow opened the Logitech C920 at 1280x720, 15 FPS.
Guided front, left and right captures each contained one detected face. The
user explicitly requested visual review before finalization.

Visual review rejected the initial front capture because of motion blur and
an oblique pose. A five-frame replacement burst provided a sharp, centered
front view with glasses. The selected side views were clear, with both eyes
visible, without glasses. Face crops use the existing local MediaPipe detector,
bounded padding, and `loopy_identity.face_jpeg` encoding. No camera or face
images are committed to Git.

Reviewed references and gallery manifest:
`~/loopy-data/identity/diwank-20261011/gallery.json`.
Gallery version: `154fc2947bb1486b`. Three references, label `Diwank`.
`enrollment.json` records selection and image hashes. All eight original
captures, including the rejected front and burst sources, are archived in the
private `captures/` directory beside the manifest and are not gallery entries.

The existing local Qwen service compared each selected view against the other
two using the real `Gallery` and `IdentityReader` code and the runtime's five
second request timeout. All three returned `Diwank`; latencies were 1.54, 2.83
and 2.03 seconds. These are same-session, three-view checks, not unfamiliar-face
rejection tests or validation using the robot camera. Concentration values are
not calibrated recognition-accuracy probabilities. Results are saved privately
in `local-check.json` beside the gallery.

The user explicitly approved enabling recognition while retaining Behavior
Shadow and the required `allow_image_contention=true` opt-in. Requested managed
apply changes only the gallery path and that flag, from configuration revision
19 to 20. Apply receipt `9b407a72-f939-420b-9151-575c0a10c584` completed with no
blocked features. Runtime reports `identity=configured`, Behavior Shadow,
the correct gallery path, sharing enabled, no perception/host faults and state
`asleep`. Session: `~/loopy-data/sessions/20261011T125535Z-managed/`.
No wake or motor command was issued. Robot-camera recognition remains an
attended check; loading a gallery is not proof of recognition from that camera.
