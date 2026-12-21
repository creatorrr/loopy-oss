# Compact Live PNG frames — 2026-10-11

User-selected policy: 768x432 PNGs at compression level 6; keep 1 FPS normally
and one frame per two seconds during audible Loopy speech. The pacing already
existed and remains covered by the provider test.

A shared off-loop PNG encoder bounds the camera, annotated HUD and compatibility
conversion paths. It preserves aspect ratio and does not upscale smaller inputs.
For the native 1280x720 camera the result is exactly 768x432. Native local frames,
tracking inputs, recorded JPEGs and explicit native HUD exports remain full size.

121 focused camera, PNG, HUD and Gemini tests passed. They check exact resized
pixels, compression level 6, outgoing HUD frame dimensions, native export
resolution, and 1/0.5 FPS behavior driven by audible rather than queued speech.
Ruff and git diff checks passed.

One existing recorded frame shrank from 601575 bytes to 271697 bytes (54.8%).
Encoding took about 51 ms off-loop. At 1 FPS the new frame needs about 2.9 Mbps
for base64 payload alone. This is a one-frame estimate, not a connection test.

Loaded through managed restart ca124c73-f3cb-4faa-90a9-2182447b3a12.
Startup confirms max 768x432, compression 6, and 1/0.5 FPS. Runtime is ASLEEP;
recording: ~/loopy-data/sessions/20261011T070245Z-managed/. Existing settings
remain at revision 8. The next live wake checks upload stability.

## Further compression

The user requested more compression. On the same 768x432 sample, level 6
produced 271697 bytes at about 45 ms, level 7 produced 268329 bytes at 65 ms,
level 8 produced 262551 bytes at 182 ms, and level 9 produced 260417 bytes at
298 ms (three-run median timings). Selected level 8: 3.4% smaller than level 6
and almost all the level-9 size benefit with lower latency. These are one-frame
measurements; scene content changes the tradeoff. Dimensions and 1/0.5 FPS
pacing are unchanged, and encoding remains off the control loop.

Level 8 loaded with managed restart 5ad51a4e-10e5-421f-aae5-7b0577cd0710;
startup confirmed 768x432, compression 8, 1 FPS / 0.5 FPS speaking. Five focused
PNG/video checks passed. Loopy is asleep in 20261011T070349Z-managed.

The user selected level 6 again: the extra ~3.4% size reduction at level 8
is not worth roughly 3–4x the encoding latency. Final policy is 768x432,
compression 6, 1 FPS / 0.5 FPS while speaking.

Level 6 restored and loaded via receipt 86815acc-3650-4552-9dc7-272e5164803e.
Startup confirms max 768x432, compression 6, 1 FPS / 0.5 FPS while speaking.
Loopy remains asleep; recording 20261011T070438Z-managed.
