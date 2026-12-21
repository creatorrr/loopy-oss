# Loopy phased trailing compression: second design consultation

You are one of three independent design collaborators. The user explicitly
asked for ideas and brainstorming, not a review or an exercise in poking holes.
Be imaginative, put your thinking cap on, and help develop and explore a good
design. Use judgment; the aim is diversity of ideas, not consensus by repetition.
Constructive alternatives are welcome. Avoid spending your answer on a generic
risk register, a safety checklist, or reasons this cannot work.

This is a text-only consultation. Everything needed is below. Do not use tools,
inspect files/accounts, browse, edit anything, start agents, or operate a robot.
Return your proposal in your final text response. All interactions you invent
must be explicitly hypothetical. Distinguish design proposals from established
provider capabilities. No implementation or live experiment is requested.

## Setting and current implementation

Loopy is a conversational, embodied Reachy Mini robot. A laptop Python process
owns media, immediate admission, lifecycle, and exactly one motor writer.
Gemini Live Extended Thinking is the conversational model. A Node/Chord
coordinator and SQLite-backed state hold background research, explicit saved
memories, and a persistent associative notebook. Background contributions pass
through a shared composer; they do not directly speak or actuate. Public
Activities have commitments and outcomes; private notebook threads can hold
interests and imagined scenes without becoming tasks.

Current Live context accumulates system text, user audio/video, assistant
audio, tool calls/results, and injected state. Native sliding-window compression
is configured to trigger at 104857 tokens and retain about 52428 tokens. At
81920 tokens, Loopy requests an early full orientation checkpoint at the next
eligible quiet boundary. A decrease in reported prompt tokens also requests
orientation repair. These checkpoints append state; they are not summaries.

The current full orientation includes capabilities, activities, selected saved
memories, notebook threads, and eight recent transcript entries (not eight
exchanges), with further character/list limits. It has no systematic rolling
conversation summary or selected historical imagery. Ordinary changed-section
orientation sends now exclude frame churn and duplicate transcripts. Guarded
GoAway resumption carries a tool replay ledger; otherwise recovery starts a
fresh session with bounded orientation. These maintenance fixes are committed,
but do not implement the new design below. The user reports current compaction
feels choppy and loses recent context. Whatever the responsible pathway,
preserving recent exchanges through a handoff is a primary design objective.

Existing local session recordings include streams and events. They are debug
artifacts, distinct from explicit saved long-term memory. We do not need a new
framework, on-robot model, or a second motor writer.

## Direction agreed with the user in this discussion

1. Own compaction at the application level by reconstructing fresh sessions.
2. Build the replacement representation continuously in the background; crossing
   a threshold should leave little summarization on the critical path.
3. Keep exact recent exchanges and progressively reduce older episodes. An
   episode may span multiple transport turns; one long turn may cover several
   topics. Episode boundaries need not block ordinary recording.
4. Preserve conversational status: generated speech, played speech, acknowledged
   information, interruptions, pending results, and unfinished explanations.
5. Use decision models such as Jev or OpenAI Decisions to help choose which
   images best represent a video clip together with its transcript. Treat the
   names as candidate decision-model interfaces, not a request for API research.
6. Do NOT add new history-search or retrieval tools to the Gemini Live loop.
   The user thinks this would make its job harder. Any selection or context
   assembly happens in the background; useful context is carried directly into
   reconstruction. Recognition cues may be preserved in that context, but do
   not make continuity depend on Gemini deciding to search for missing history.
7. Take prefill and prefix caching seriously. Completed blocks can be immutable
   and serialized consistently. Avoid continually rewriting an early summary
   or inserting changing session IDs/timestamps ahead of reusable content.
   Immutable blocks alone do not guarantee cache hits after an earlier prefix
   changes. Larger occasional consolidation may amortize rebuilding.
8. First measure handoff latency. IF it is too high, consider opening the next
   session while the current one continues, preparing/prefilling it, then
   switching streams at the current agent's speech end. Overlap is conditional,
   not mandatory complexity for the first version.
9. A useful initial design can simply be phased trailing compression, even
   before elaborate summaries: old rich material becomes transcripts + selected
   frames + short tool outcomes, while the newest complete exchanges survive.

Provisional layout, not an obligation to fill fixed percentages:

    system contract
      | occasionally consolidated older account
      | chronological transcripts + selected frames + tool outcomes
      | protected recent rich exchanges

The middle tier can be implemented before older-account summarization. An
initial hypothesis was to reconstruct near 80% and keep native compression near
95% as an emergency backstop; these percentages are hypotheses, not settled
provider-safe settings. Think in headroom and observed cost as appropriate.

## Relevant mechanics and known unknowns

These facts were checked against the Gemini Developer API reference during
this discussion (2026-11-01). You do not need to look them up.

- clientContent appends to history and can interrupt generation; no documented
  arbitrary prefix deletion/replacement exists. Native slidingWindow discards
  older content, retaining system instructions and a recent suffix cut at USER
  boundaries; it does not promise a semantic summary.
- Resuming a session restores server state; it is distinct from reconstructing
  selected history into a fresh session.
- historyConfig.initialHistoryInClientContent=true tells the server to process
  initial clientContent after setupComplete. The final initial-history message
  has turnComplete=true and does not trigger a model call; realtime input follows.
  Loopy has provider evidence for silent text-state hydration and corrections.
- setupComplete is sent BEFORE this history hydration. It is not evidence that
  prefill has finished. The documented protocol does not expose a separate
  explicit prefill-complete acknowledgement. Whether incremental history is
  actually prefilling while hydration stays open is an experimental question.
- Sending all history bytes does not prove computation has finished. A fixed
  follow-up's first-audio latency is measurable. A useful experiment can vary
  time between uploading history and asking that follow-up.
- General Gemini caching docs recommend common prefixes, but they do not
  establish guaranteed cross-session cache reuse for this Live endpoint/model.
  Live usage schemas include cached token fields; availability/semantics and
  relationship to latency must be measured rather than presumed. Existing
  within-session state and cache reuse in a fresh session are distinct.
- Rich multimodal historical replay, especially assistant-role raw audio and
  real historical tool parts, remains unvalidated on this exact endpoint/model.
  Propose a rich path and an honest simpler fallback. Accepted generic Content
  schema shapes are not proof that multimodal temporal fidelity survives.
- Extended Thinking can emit several utterances while reasoning continues.
  interactionStatus=IDLE plus drained local playback is the appropriate complete
  interaction boundary, not turnComplete alone. One utterance end is not enough.
- Python remains the only owner of physical effects and audio admission. A
  prepared second session would have no output authority until cutover.
- If session B was prepared through source event N while A continued, B must
  receive events N+1 through a chosen final boundary M, including A's latest
  utterance and its delivery status. Otherwise overlap loses the freshest turn.
  New user input arriving during cutover also needs one coherent owner.
- Long-running Activities may outlive a connection. Their results pass through
  the existing composer. Do not send an old function-call ID as a fresh-session
  function response unless that exact protocol is separately established.
- Playback evidence does not establish what a person heard, and exact word-level
  playback cutoffs require validated alignment. Keep uncertainty explicit.
- Frame candidates can be collected retrospectively around transcript cues,
  gestures/demonstrations and changes. Selecting multiple similar top-scoring
  frames may waste the budget; a complementary set may be more useful.
- Session continuity artifacts are separate from deliberate long-term memory.
  Do not propose changing recording retention or silently saving every exchange
  as permanent autobiographical memory.

## What we want from you

Please give about 1200-1800 words of useful, specific design thought. Prioritize
new mechanisms, tradeoffs, and vivid examples over polished terminology.

Explore:

- A concrete phased trailing-compression mechanism: when episodes become
  eligible, how much tail is protected, how reduction proceeds, and how to make
  it already useful before building a large memory system.
- How decision models choose a small image set that preserves a clip's meaning
  with its transcript, including before/after and pointing/correction moments.
  Show a small example of the decisions or selection objective. No API code.
- A cache-conscious representation and compaction schedule. Explain what could
  plausibly be reused and what is necessarily rebuilt without inventing cache
  capabilities. Develop at least one interesting alternative.
- A practical handoff-latency experiment and, only if justified, a warm-session
  overlap strategy with tail catch-up. Turn unknown readiness into something
  experimentally decidable instead of assuming a prefill-ready event.
- One vivid hypothetical interaction showing what survives successive reductions
  and how the first post-handoff response feels continuous.
- One bold but plausible experiment beyond the obvious, plus the smallest useful
  first implementation. End with the two or three choices most worth discussing.

No code or tools. No new history-search tool in Live. Do not merely repackage the
brief into a checklist. Help us find the most promising design and interesting
possibilities. You are advising; your response is not implementation approval.
