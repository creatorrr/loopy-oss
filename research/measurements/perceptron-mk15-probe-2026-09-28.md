# Perceptron Mk1.5 as a replacement for Gemini Robotics ER (offline probe, 2026-09-28)

Question (user): can Perceptron Mk1.5 replace Gemini Robotics ER for Loopy's looks? This probe tests it
offline on the exact frames ER answered in the recorded sessions. No robot was used.

**Verdict: use it for grounding, not as a drop-in ER replacement.** Given a named target it is as accurate
as ER and about twice as fast, at about 1% of ER's cost. It is stateless HTTP, so it also removes ER's
one-socket contention, which caused the tracker re-ground starvation. When it has to decide from speech
plus an image what Loopy should look at, it is weaker than ER on this data: it defaults to the person
where ER picks the held-up object or follows a pointing gesture. The natural split:
- Gemini Live (or ER) decides the target and names it;
- Mk1.5 grounds it fast, for one-shot looks and for the local tracker's seeds and re-grounds.

## Model facts (docs.perceptron.inc, model card)

- **Inputs:** text, images, video and audio.
- **Grounding output:** markup in `message.content` on a 0–1000 grid, (x, y), origin top-left:
  - `<point>` (x, y);
  - `<point_box>` (x1, y1) (x2, y2);
  - `<polygon>`;
  - `<track>` over video, with timestamps.

  Choose the format with `vision_config.annotation_format`.
- **Other features:** tool calling, JSON Schema/regex outputs, and `reasoning_effort` (none, minimal = low,
  low, medium, high).
- **Limits:** a 36,864-token context and 8,192 output tokens.
- **Pricing:** $0.15/M input and $1.50/M output.
- **Rate limit:** 300 requests/min by default, with a 120 s request budget.
- **Tracking:** video tracking returns sparse timestamped boxes. The docs' "high fidelity tracking" recipe
  (model waypoints, then optical flow, then an appearance tracker) is the same design as our ER-seeded
  `loopy_track.py`.

## Method

`research/perceptron/probe.py` (this branch):
- **Test set:** 67 unique ER `look_at_point` answers from the six sessions with `er_review` output. Each
  row has the JPEG ER saw (640×360), ER's point and label, ER's latency and the head pose at exposure.
- **`ground`:** asks Mk1.5 to locate ER's label in that frame. It compares the answer with ER's point in
  head degrees, through the same calibration `er_review` uses.
- **`decide`:** replays ER's actual job for the 37 spoken requests. It uses ER's system prompt and
  `look_at_point`/`ack` tools, the frame, the transcript and the body note.
- **Execution:** requests run one at a time from this WSL host.
- **Providers:** OpenRouter (`perceptron/perceptron-mk1.5`) and Perceptron's own API (`perceptron-mk1.5`).
- **Storage:** results, overlays and contact sheets are in
  `~/loopy-data/analysis/perceptron-probe-2026-09-28/`, not in git, because they contain frames and
  transcripts.

## Results

**Grounding a named target (n = 67)**

| Provider, format, reasoning | Errors | Latency p50 / p90 / max | Aim gap to ER p50 / p90 | Within 5° | ER point in box |
|---|---|---|---|---|---|
| Perceptron API, point, default | 0 | **0.74 / 1.20 / 1.83 s** | 2.2° / 9.0° | 52/67 | — |
| Perceptron API, box, default | 0 | 0.74 / 1.16 / 2.05 s | 2.0° / 13.2° | 58/67 | 65/67 |
| OpenRouter, box, default | 2 timeouts | 0.91 / 1.85 / 60 s | 2.1° / 6.9° | 56/65 | 63/65 |
| OpenRouter, box, reasoning none | 3 timeouts | 1.02 / 1.98 / 60 s | 2.1° / 12.7° | 53/64 | 62/64 |
| OpenRouter, box, reasoning low | 1 timeout, 8 length | 1.78 / 2.48 / 60 s | 2.3° / 6.1° | 52/58 | 58/58 |

ER on the same looks: median latency 1.61 s, measured from request to answer inside its streaming
session, on frames that were already about 2 s old.

- **Large gaps are mostly semantics, not misses.** A box around the whole person or plush has its centre
  on the chest or body, while ER pointed at the face or head. Labels such as "upwards" or "where fingers
  are pointing" are not objects. For aiming, point format is the right one.
- **Reasoning does not help grounding.** At `low` it costs about 0.9 s, 4× the tokens, and some empty
  answers at a 256-token budget. `none` is the same as the default. Use the default, or `none`.
- **OpenRouter** hung for 60 s on 6 of 201 requests (3%). The direct API had 0 errors in 171 requests,
  a lower median and a much lower tail. Production would need the direct API with a client deadline of
  about 2 s and one retry.
- **Cost:** about 250 prompt tokens per 640×360 frame plus about 20–25 output tokens, so about $0.00007
  per look. At ER's 2 s heartbeat that is about $0.13/h, against about $13/h for ER.

**Deciding from speech (n = 37, ER's prompt and tools, Perceptron API)**

- **Latency:** p50 0.92 s, p90 1.42 s, maximum 1.62 s, with about 830 prompt tokens.
- **Choices:** 28 `look_at_point` and 9 `ack`. Eight of the acks are cases where ER looked at the
  speaker's face; ER's own prompt says not to do that, so these acks are arguably correct.
- **Among the looks:** the aim gap to ER is 6.0° at p50 and 42.7° at p90. From the drawn disagreements:
  - ER was better in 5 cases: an introduced plush held up (ER picked the plush, Mk1.5 the person), a seal
    held up twice, a pointing gesture (Mk1.5 picked the opposite side of the room), and "look at my face"
    (Mk1.5 aimed at the top of the head).
  - Mk1.5 was better in 1: "stuffed animal", where ER hit a tag on the toy.
  - 2 were ties: "far side" and "look up".
- ER's prompt was written for Gemini, so a prompt tuned for Mk1.5 might close some of this. It was not
  tried.

## What it would take (not built)

1. **A grounding client.** Use the direct API, `vision_config.annotation_format: "point"`, a named target
   from Live's tool call or ER's label, a 2 s deadline and one retry. Map the point through `Calibration`
   exactly as ER looks are mapped. Everything downstream stays the same: the quiet-head gate, the
   one-mover rule, `validate_look` and the reach clamp.
2. **Tracker re-grounds on Mk1.5.** Each re-ground is an independent request, so talk can no longer starve
   it, and it can run every 1–2 s instead of every 3 s. This is the largest win.
3. **Keep a decider.** Either keep ER for "what matters now" (salience, gestures, held-up objects), or move
   that into Live's tool call (Live names the target, Mk1.5 grounds it). Re-test with a Mk1.5-specific
   prompt before moving deciding to Mk1.5.
4. **Not measured yet:**
   - on-robot end-to-end latency;
   - higher-resolution frames;
   - video or multi-frame tracking (`<track>` over the last seconds of frames);
   - Mk1.5 audio input as a replacement for ER's audio arm;
   - Perceptron's Detect endpoint.

## Built: the pointer, in shadow first (branch `claude/perceptron-pointer`)

Items 1 and 2 above are built behind `--pointer perceptron` (default off). Nothing was run on the robot.

- **Naming.** ER's `look_at_point` already has a required `label`, and a track already carries it
  into its `[TRACKING]` turns. The pointer uses that label and changes nothing in ER's prompt or
  tools, so shadow cannot change what ER does. A look with no label keeps ER's behaviour and asks
  nothing. `loopy_pointer.nameable` marks direction-like labels ("upwards", "far side", "where
  fingers are pointing"). Shadow still asks for them and logs the flag; "on" skips them.
- **Client (`loopy_pointer.py`).** Perceptron's API first, then OpenRouter as the fallback:
  - a 2 s timeout per provider inside one 3.5 s deadline;
  - a provider that fails is skipped for 30 s;
  - no other retries;
  - a spend cap per run (`--pointer-budget-usd`, $2).

  Requests run on a small thread pool, three at most; a fourth is refused, never queued. The host
  polls answers on its tick, the way it polls the object tracker.
- **Shadow (`--pointer-mode shadow`, the default).** The pointer asks for the same label on the
  same frame for every labelled ER look, including seeds and ER's own re-grounds. While a track is
  live it also asks for the track's label on the newest frame every `--pointer-reground` s (1.5).
  Answers go to `<er-trace>.pointer.jsonl` beside `--er-trace`, or to `--pointer-trace`. Each row
  has:
  - the frame tag and time;
  - ER's point, outcome and latency;
  - Perceptron's point, the head aim it would give, latency, provider, tokens and cost;
  - the angular gap to ER's point (or, for a re-ground, to the tracker's point in that frame).

  `er_review` joins these rows to ER's looks by request and call. It draws Perceptron's point in
  magenta and summarises latency, gap and spend.
- **"on" (`--pointer-mode on`).** The pointer does two things that shadow does not:
  - **Re-grounds a live track by name, in place.** It uses the same lease and does not wait for
    ER's socket. The ER `[TRACKING]` check keeps its own timer, so ER can still switch targets or
    end the track.
  - **Re-aims a look that failed the quiet-head gate.** When ER named the target but its frame was
    taken while the head moved (`untrusted_geometry`), the pointer re-aims on a newer quiet frame.

  Both go through the existing gates:
  - `validate_look` (quiet head, reach), or `validate_track` plus the tracker seed and reach check;
  - the one-mover rule (Live moved since the request);
  - newer speech;
  - the wait for Live's decision;
  - `would_look`/`look_at`.

  The pointer never starts a track or a look that ER did not name. An ER seed always wins the
  tracker's single candidate slot.
- **Offline replay.** `research/perceptron/replay_pointer.py` replays recorded looks through
  `Embodied`'s own shadow code with the real client, then runs `er_review` on a scratch view of the
  session. Result on 10 looks from `20260927T093720Z-er-on`: 10/10 found, all via the direct API,
  latency p50 0.77 s and p90 1.57 s, gap to ER p50 1.9°, 9/10 within 5°, $0.0006 in total.

## Cross-review fixes (2026-09-28, branch `claude/pointer-er-review`)

From `research/consults/2026-09-28-pending-fixes/` (P1–P4). Offline only; nothing ran on the robot.

- **P1: a late answer about ER's old target.** Every pointer re-ground job now carries the track's
  *ER target revision* and label. The revision changes whenever ER picks the target: a new track,
  or an ER re-ground in place, even under the same label. An answer that arrives after a change is
  logged with action `track_changed` and seeds nothing. The seed is checked again before
  promotion (`pointer_action` reason `track_changed`).
- **P2: a pointer refresh blocked ER's "gone".** A `[TRACKING]` request records the revision it
  asks about, and ER's `ack` ends the track while that revision is current. A pointer re-ground
  refreshes `grounded` (the give-up window) but never the revision, so it can no longer outvote
  ER's own later answer.
- **P3: agreement before acting ("on").** A re-ground answer may seed only if it agrees with the
  tracker in the same frame: inside the tracker's box, or under 5° from its point
  (`POINTER_AGREE_DEG`). Otherwise the row logs `disagrees`, or `unverified` when the tracker had
  no point in that frame, and nothing moves. Every re-ground row, shadow included, now carries
  `agrees`. `nameable()` still skips direction-like labels in "on".
- **P4: the client.**
  - The transport (`HttpTransport`, on httpcore) caps every blocking step by what is left of one
    wall-clock deadline: name lookup, connect, TLS, each write and each read. A server that
    trickles bytes can no longer hold a worker past it; locally a call ended within 2 ms of its
    deadline. `close()` shuts every open socket, so requests in flight end at once.
  - An answer is a point only when the completion finished (`finish_reason` "stop"), with one
    choice and exactly one closed annotation whose every coordinate is on the grid. Anything else
    has status `invalid` and a `reason`, such as `finish_reason:length`, `incomplete_box`,
    `multiple_annotations` or `off_grid`. It is never a target and never triggers a fallback.
  - A live check (three calls, about $0.0002) confirmed that both providers report
    `finish_reason`: "stop" normally, and "length" with empty content when truncated.
