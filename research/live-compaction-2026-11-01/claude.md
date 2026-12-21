# Claude Fable 5.1 — independent proposal

Requested model: `claude-fable-5-1`; effort: `xhigh`.
Design consultation only; no implementation or provider validation.

**Preferred design in one line:** keep a local, append-only event ledger as the only source of truth, render it into a fresh session through three fidelity tiers at an IDLE boundary, shape the oldest tier as a stage manager's prompt book of referents and open loops rather than chronological prose, and test a handoff letter written by the outgoing session as the ingredient that makes it feel like one continuous Loopy.

## Three different shapes

**1. Ledger and lenses.** The laptop process already sees everything. Make a typed ledger the authority, and treat every server session as a disposable rendering of it. Compaction is re-rendering older bands at lower fidelity, then cutting over to a fresh session. This is the user's proposal made explicit, and it fits the verified transport. Client content appends, so we never edit, we re-project. Strength: everything is replayable and auditable. Weakness alone: tiered chronology still drifts toward a flat "then we talked about" account at the far end.

**2. The prompt book.** Instead of summarizing time, summarize what the conversation is made of. Referents such as objects, people, places and nicknames. Running bits. Stances and corrections. Open loops. The user's current intention. Each entry carries evidence: a quote, a keyframe, a tool outcome, a provenance tag. Strength: shared references and jokes survive because they are indexed by what they are about, not when they happened. Weakness alone: it loses the felt sequence of the afternoon, so a thin timeline must sit beside it.

**3. The handoff letter.** Only the live session has actually heard the user's voice and seen the frames in context. Before cutover, ask it to write a structured note to its successor through a data-only function call, with playback muted locally. First person, in Loopy's voice: what matters now, how the user seems, what it was about to say. Strength: companion continuity is mostly stance and tone, which transcripts flatten. Weakness: it is the model's own inference and must be labelled as such, and it costs one turn of headroom.

Preference: the ledger is the backbone, the prompt book is the shape of the oldest tier, and the letter is the experiment.

## The design, developed

**The ledger.** Each event has a capture timestamp, a sequence number, and an evidence class that never blurs:

- heard: user speech transcript segments, from input transcription.
- said: assistant output transcript, as generated.
- played: spans of assistant audio actually sent to the speaker, with the cut-off word if interrupted.
- seen: frames the laptop chose to keep, each with a reason and a caption.
- did: function call, argument gist, result gist, completion time, and whether the result was ever voiced.
- told: state injections and composer contributions.
- inferred: anything a background model concluded.

Exchanges close at IDLE with no blocking call pending. The coordinator groups exchanges into episodes by topic shift, time gap, or a tool arc. Orientation updates key off exchange ids rather than frame timestamps, which removes the churn you see today.

**Three tiers in the rendered session**, placed oldest first after the system prompt:

- Prompt book. Referents, open loops, corrections written as "was / now", verbatim anchors, mood observations tagged inferred, and a one-line-per-episode timeline. Small, stable, rewritten rather than appended.
- Replay script. Verbatim heard and said text in stage-play format with timestamps, keyframes inline with captions, did records as short outcome lines, and explicit markers for interruptions and silences. The oldest half of the raw media lands here.
- Rich tail. The most recent exchanges. The high-fidelity plan includes real user audio, frames, and assistant audio with original roles, if validation on this endpoint succeeds. The fallback is verbatim transcript, dense keyframes, and the handoff letter. Either way the system prompt says the tail is re-read history, not recalled hidden state.

**What survives verbatim longest.** Corrections together with the thing corrected. Names, nicknames, coinages, the exact wording of a joke. Explicit asks and promises. Deictic utterances paired with their frame. Tool outcomes the user acted on. What reduces first: filler, status chatter, assistant monologue beyond its gist, redundant frames, and anything already promoted into the prompt book. An inference never gets promoted into a fact by reduction. It keeps its tag or it is dropped.

**Visual selection: choose frames late.** Speech start and end frames miss the moment. Keep a rolling raw frame buffer of the last minute or two locally at low rate, which the existing debug recording path already makes cheap. Promote keyframes retroactively from triggers:

- Deixis in the transcript: "this", "like this", "see?", "watch", "that one".
- The user's pause mid-demonstration. People go quiet at the peak of showing.
- The instant of a function call and the instant a result lands.
- Head or gaze moves issued by the one motor writer, since that is exactly when Loopy's view changed.
- Scene change and hand presence scores from local frame differencing.
- A later retrieval query. When the user says "the thing I showed you", the coordinator can revisit the buffer and promote a better frame for the next render.

A short sequence can be tiled into one filmstrip composite with timestamps, so a demonstration costs one image. Every frame carries a caption such as "captured at 14:32:07 while you said 'see this brown bit'". The system prompt forbids presenting a remembered frame as the current view and encourages "hold it up and I'll look again".

**Background construction.** The coordinator maintains a standing reconstruction. The prompt book and replay script are kept current up to a stable cursor, the last closed exchange whose tools have all resolved. It advances at idle boundaries, so when compaction is needed the heavy work is already done. It emits only text, captions and frame selections through the context composer. It never speaks or moves.

**Cutover.**

- Trigger. The local token estimate crosses the soft threshold, then we wait for a boundary. Conditions: IDLE, playback queue drained so played spans are known, voice activity quiet for a short window, no blocking tool in flight. Native compression stays armed at the emergency threshold.
- Render. The standing reconstruction plus a live tail from the ledger between the stable cursor and the boundary. The tail is cheap to render, so the gap costs little.
- Hydrate. Fresh session, initial history in client content enabled, system prompt explaining the tiers and provenance tags, then prompt book, replay script, rich tail, and a final message with turn complete set. That path is verified not to trigger a model call.
- Switch. Live ingress moves once hydration is acknowledged. If the user starts speaking during the switch, the laptop buffers audio and forwards it after the barrier. If the switch exceeds a short patience window, abort, keep the old session, retry at the next boundary.
- Tools. Non-blocking calls in flight become open loops, and their results are delivered to the new session when they land. Historical tool events render as did records in text. Rendering them as real function parts in history is a separate validation item, because a copied call must never read as an instruction to act again.
- Motor. The writer holds the current posture across the switch and accepts nothing from the old session after the cutover request.

**Permanence.** The ledger and reconstruction are session continuity and expire with the session unless promoted. An episodic archive is a frozen replay script plus prompt book, kept only when an Activity was involved, the user asked, or Loopy flagged it. Explicit long-term memories stay on the existing saved-memory path and remain the only thing that persists by default. A correction is a ledger event that supersedes. In the session it shows as "was / now", and in an archive the "was" falls away. "Forget that" writes a redaction that removes the referent from the prompt book, any archive, and the rolling buffer, leaving at most a content-free tombstone. Notebook interests are linked by thread id, never copied in.

## One afternoon, compacted

Sam is repotting a haworthia at the kitchen table. "Look at this," they say, lifting it toward Loopy. The laptop marks a deixis trigger and later pulls the frame from two seconds after the phrase, when Sam has gone quiet and the roots are clearest. Loopy says "Those look like an aloe's roots." Sam: "It's not an aloe, it's a haworthia, people always do that." A correction event lands, verbatim.

Sam asks whether cinnamon helps cut roots heal. Loopy fires a non-blocking research call to the coordinator and keeps chatting. Loopy begins "The short version is that cinnamon is mostly a mild antifungal, so for a clean cut you'd..." and Sam cuts in: "Hang on, the kettle." The said transcript holds the whole sentence. The played span ends at "so for". The ledger records an interrupted utterance with an unheard remainder, and the prompt book gains an open loop.

The research result arrives four minutes later, during a long drift about Sam's sister visiting. Loopy voices a one-line version. The did record notes it was voiced, and when.

Twenty minutes on, the token estimate crosses the soft line. The standing reconstruction already covers the repotting episode. At the next IDLE with the speaker drained and Sam quiet, the laptop renders the live tail, opens a fresh session, hydrates, and switches. Sam notices nothing but a half-second of Loopy's ears settling.

The rendered prompt book now holds a referent, "the haworthia, Sam's, repotted today", with the roots frame captioned by capture time and Sam's words. A correction, "aloe / haworthia", with Sam's exact line. An open loop, "cinnamon explanation cut off at 'so for', research result voiced briefly". A running bit about people misnaming plants. A mood line tagged inferred: "relaxed, teasing".

Later Sam asks, "Remember the roots I showed you? Did I cut enough off?" The new session finds the referent, reads the kept frame, and answers in the right register: "From the frame I kept when you said 'see this brown bit', the mushy part was mostly on the left side. That's from earlier though, not what I'm seeing now. Hold it up again and I'll check. Also, you never let me finish about the cinnamon. Kettle's fault." Remembered imagery is named as remembered. The interrupted thread is offered, not re-executed.

**The bold experiment: the handoff letter.** With headroom still below the emergency threshold, send the old session a short text turn asking it to call a data-only function with fields for what matters now, how the user seems, what it was about to say, and what it wants its next self to notice. The laptop mutes any audio from that turn and the motor writer ignores it. The letter renders at the top of the rich tail, labelled as Loopy's own note. Function calling is verified. What is not verified is whether the model answers without also speaking, which is why muting is local rather than assumed. The hypothesis is that first-person stance survives compaction better than any third-person summary, because continuity is attitude before it is facts.

**The small first experiment.** No new sessions in production. Take one recorded forty-minute debug session, build the ledger offline, render the tiers, and hydrate a fresh session three ways: a bland chronological summary, the replay script plus prompt book, and the same plus a handoff letter written by a session that saw the raw recording. Ask ten friend-style probes. What did I show you. What did I correct. What is still pending. What was the joke. How did I seem. What can you not see right now. A person scores each against the recording for reference resolution, correction retention, open-loop recall, tone, and honesty about imagery. Token count is reported but not scored.

**Three decisions.**

- Compaction is fresh-session hydration from a local authoritative ledger. Server history is a rendering, never the source of truth.
- The oldest tier is a prompt book of referents, corrections, open loops and anchors with provenance tags. Chronology lives in the replay script, not the summary.
- Keyframes are selected retroactively from a rolling buffer by deixis, pauses, tool events, head moves and later queries. Every frame carries a capture-time caption, and the system prompt forbids presenting it as the current view.

**The unresolved choice.** Who writes the compacted account. The background coordinator is auditable, provenance-strict and third-person. The outgoing live session alone experienced the raw stream and can write in Loopy's own voice, but it will blend inference with observation. A split is possible, with the coordinator writing the facts and the live session writing only the feel section. That split sets the character of everything Loopy remembers, and it deserves a real conversation.
