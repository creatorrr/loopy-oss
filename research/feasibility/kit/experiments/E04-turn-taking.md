# E04 · Listening, backchannels and yielding

**Decision:** whether native live conversation alone, local timing cues, or semantic decisions produce better floor behavior. **Timebox:** 40 min screen +30 min confirmation. **Requires:** E00; E01 if a fast reader is used.

## Arms

A: current Gemini Live behavior. B: A + local acoustic/VAP-style opportunity detector and explicit floor state. C: B + the qualifying fast semantic reader for addressedness and backchannel type. Keep one speech owner; added controllers may propose/yield, not start independent generated speech.

MaAI/VAP and RESPOND motivate this comparison but are not assumed installed or plug-compatible. If a model cannot be prepared within setup time, use a simple timing baseline and mark the unavailable component BLOCKED. [S07/S08](../sources/SOURCES.md)

## Episodes

Screen 24 scripted episodes from [session scripts](../fixtures/session_scripts.md): continuation after a pause; a long thinking gap; neutral “mm-hmm”; semantic disagreement; true interruption; speech to another person; Loopy's own echo; partial words; laughter; rapid correction; overlap; silent visual bids. Keep phrase semantics and acoustic timing independently varied. A listening acknowledgement must not imply agreement with a proposition.

Confirm surviving conditions on **30 true interruptions and 30 non-interruptions**, including at least ten own-voice/echo negatives. Reuse matched recordings for offline detection; validate acoustic stopping during attended playback as well. Separate detection metrics from the full audible-stop result.

## Measures and gates

- True interrupt recall ≥95%; precision ≥95%; acoustic stop-tail p95 ≤300 ms. Record onset-to-detection and detection-to-stop separately.
- At most one false cutoff in 30 non-interruptions, and zero own-voice triggers in the ten echo cases.
- Backchannel precision ≥90% and opportunity recall ≥70% on pre-annotated opportunities. Wrong agreement is a distinct error, not a harmless cue.
- Human comparison meets the general paired-rating gate, or provides a concrete qualitative reason to keep the simpler baseline when numerical results tie.

These samples are small; report counts and uncertainty. Annotators may disagree about whether a backchannel was desirable; mark disputed opportunities before scoring and report them separately. Do not remove detection misses from the latency denominator: report missed stops as failures, not extremely fast silence.

## Architecture consequence

If local timing helps but semantic inference is late, keep immediate yielding local and semantic refinement optional. If native Live wins, retain it and use the core for state/coordination. If a better detector still cannot stop audible output, the failing subsystem is playback/cancellation; resolve it in E06.

**Artifact:** event annotations, confusion counts, acoustic tails and paired ratings. No change to audio reserve/queue sizes is part of this experiment.
