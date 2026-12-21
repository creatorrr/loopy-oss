# JPEG Live upload trial — 2026-10-11

User selected JPEG to compare upload latency with PNG. Keep 768x432 and
1 FPS normally / 0.5 FPS while speech is audible. JPEG quality is 90.
Native local captures, recorded JPEGs and explicit HUD exports stay full size.
The compact Live JPEG is prepared from the original camera or rendered HUD
pixels off-loop and passed unchanged to Gemini. A compatibility conversion
path also enforces the same output size and quality.

On one previously recorded frame, PNG level 6 was 271697 bytes, while JPEG
quality 90 was 49783 bytes (81.7% smaller). Sample encode time was about 69 ms
versus 1.8 ms; these are illustrative one-frame measurements, not live network
acceptance. JPEG loses some image detail.

130 focused image, HUD, capture, observation and Gemini tests passed. They
verify JPEG quality 90, 768x432 output, byte-identical delivery of prepared
JPEG frames, native local resolution, and unchanged speech-aware pacing.
Selected Ruff and diff checks passed.

Loaded revision 9 via Apply receipt 3c5715ca-0507-4535-8999-9ba4191ca2d5.
Runtime is asleep, saved/loaded format both jpeg, and startup confirms quality
90 at max 768x432. Recording: ~/loopy-data/sessions/20261011T071614Z-managed/.
Live latency comparison remains for the next awake conversation.

The user chose quality 95 after comparing it with 90. On the same 768x432
frame: Q90 was 49783 bytes / ~0.64 ms, Q95 was 72182 bytes / ~0.69 ms
(seven-run median). Final selected policy is JPEG Q95 at 768x432 and
1 FPS / 0.5 FPS while speaking. Three focused encoder/HUD checks passed.

Q95 loaded via restart 3f165bf4-f12b-4821-9e52-42132041e246; startup confirms
768x432 quality 95 and 1/0.5 FPS. Loopy remains asleep; recording
20261011T072700Z-managed, saved revision 9.
