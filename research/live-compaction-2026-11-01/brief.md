# Loopy Live context compaction: independent design consultation

You are one of three independent design collaborators. The user explicitly
requested imaginative ideas and brainstorming, NOT a review, audit, or an
exercise in poking holes. Put your thinking cap on: develop this direction,
explore possibilities, and help us discover a compelling, concrete design.
Disagree creatively when a different mechanism would achieve the intention
better. Do not spend your answer on a generic risk register.

This is a text-only consultation. Everything needed is in this brief. Do not
use tools, inspect files or accounts, edit files, start agents, contact services,
run code, or operate a robot. Return your proposal as your final text response.
Distinguish proposed mechanisms from verified API capabilities. Do not invent
new API fields to make a proposal work. We will discuss before implementing.

## Setting

Loopy is a conversational, embodied Reachy Mini robot. A laptop Python process
owns live media, lifecycle, immediate admission, and exactly one motor writer.
Gemini Live Extended Thinking is the conversational and intentional model. A
Node/Chord coordinator and SQLite-backed state hold background research,
explicit saved memories, and a persistent associative notebook. The notebook
can develop private interests, imagined scenes, or questions; these are distinct
from public Activities with commitments and outcomes. Background contributions
go through a shared context composer; they cannot directly speak or actuate.
Preserve this architecture rather than migrating everything to a new framework.

The problem is companion-like continuity during long multimodal conversations.
The Live session accumulates system text, user audio, video frames, assistant
audio, function calls/results, and injected state. Provider sliding-window
compression discards the oldest history. Loopy currently repairs orientation
from selected state, eight recent transcript entries, activities, selected saved
memories, and notebook threads. It sends updates at idle boundaries and on
suspected pruning. There is no rolling semantic summary of the full conversation.
Camera/frame timestamps can cause redundant orientation churn. We want to own
what survives, and progressively transform expensive raw experience into useful
memory, not merely bolt on a generic chat summary.

Separate fixes are already prepared locally: keep newest conversation entries
when projection budgets shrink; provide an early checkpoint before pruning;
guard normal GoAway resumption with tool replay ledgers. These are background
maintenance, NOT the proposed new compaction design, and are not deployed here.

## User's proposal, accepted as our starting direction

Notation: S=system, I=input, O=output, t=text, v=video, a=audio,
f=function call/result. Current context is loosely:

    [S_t, I_av, O_af, I_f, I_v, ...]

The user proposes:

1. Take full application-level responsibility for compaction.
2. Possibly keep native compression enabled, triggered at about 95%, only as
   an emergency backstop.
3. Record transcripts and camera snapshots at user and assistant speech
   start/end, plus snapshots around function calls and shortened/elided tool
   results, with timestamps.
4. At around 80% context usage, replace the oldest 50% of the context's raw
   audio/video with those transcripts, selected snapshots and tool records,
   retaining the recent richer portion.
5. If already-compacted text/snapshots grow past their budget (suggested 50%),
   summarize older material in the background and place that account right
   after the system prompt.
6. Explain this memory organization to Loopy in its system prompt.

Intended result:

    [system | older summary | transcripts + keyframes + tool outcomes |
     recent rich multimodal experience]

The user agreed with the important implementation adjustment below: this is
session reconstruction, not editing individual entries in the current server
history. The percentages are initial hypotheses, not sacred constants.

## Verified transport constraints and honest unknowns

Verified against current Gemini Developer API docs on 2026-11-01:

- `clientContent` APPENDS history; no documented arbitrary deletion/replacement
  of the old prefix. It can interrupt current generation. No public native
  summarization strategy is exposed in `ContextWindowCompressionConfig`;
  `slidingWindow` selects the mechanism, `triggerTokens` its threshold,
  `targetTokens` the retained size.
- Native sliding-window compression retains the system instruction and recent
  suffix, cutting at USER turn boundaries; it does not promise semantic summary.
- A session resumption handle restores server state; it is not a handle to edit
  that history. Ordinary network rollover and intentional compaction are
  distinct paths.
- `historyConfig.initialHistoryInClientContent=true` allows initial history to
  be consumed before realtime input. The final history message has
  `turnComplete=true` and does not trigger a model call. Loopy has already tested
  silent text-state hydration and correction on this path. Subsequent ordinary
  silent updates are not equivalent to this startup barrier.
- Our viable baseline is: prepare a reconstruction, cut over at an appropriate
  completed interaction boundary, create a FRESH session (not resume old state),
  hydrate selected history, then continue live ingress.
- Reconstructing the recent raw audio/video tail, especially assistant audio
  with its original role, is NOT yet validated on this exact model/endpoint.
  Generic Content schemas permit media, and Google's Cloud examples describe
  multimodal historical turns, but that is not proof for our Developer API
  path. Offer a high-fidelity plan and an honest text+keyframes fallback; don't
  assume a copied byte stream reproduces the same hidden state or timing.
- The Developer API reference says session setup cannot be mutated while open.
  Google's Cloud documentation additionally describes `context_update` for
  changing system instructions/tools on Gemini 3.8. Endpoint parity is not
  established. That does not grant arbitrary history replacement. Keep the
  baseline design independent of this optional feature.
- Extended Thinking can emit multiple utterances while still working.
  `interactionStatus=IDLE` is the completion boundary, not `turnComplete` alone.
  NON_BLOCKING function calls are supported; SILENT/WHEN_IDLE scheduling of
  function responses is not supported on this model.
- Generated assistant speech, actually played speech, and what the user heard
  are different evidence. Capture time, generation time, and playback time also
  differ. An interrupted sentence isn't a completed shared exchange.
- Prompt token counts are aggregate usage observations, not an exposed mapping
  from every local frame to exact server token positions. Percent cutoffs need
  local accounting/estimates and completed-turn boundaries.

Primary references for context (no need to open them):
https://ai.google.dev/api/live
https://ai.google.dev/gemini-api/docs/live-api/session-management
https://ai.google.dev/gemini-api/docs/live-api/capabilities

## Design space to explore

Think beyond a bland chronological summary. What representation preserves a
conversation's meaning, shared references, changed intentions, sensory grounding,
ongoing jokes or imagined scenes, emotional tone and the reasons something
matters? What can be progressively reduced without turning inference into fact?
How should images be selected when start/end frames miss the meaningful instant
in a demonstration? Can tool events, pointing, deictic phrases, surprising
changes, or future retrieval queries guide that selection? Which raw snippets
deserve to survive longer? How might Loopy later expand a compact memory without
pretending remembered imagery is its current view?

Explore how background construction and foreground cutover fit together:
completed episodes, stable event cursors, a live tail accrued during preparation,
the user's next utterance, actual playback, tool calls still in progress,
and the one motor writer. Keep the design light enough for this codebase.
Do not prescribe parallel models that both speak or actuate. Rich replay is
context-only, never re-execution of past commands.

Existing recordings already save local streams for debugging; selected durable
memory is intentionally separate. Owning session compaction should not silently
make every conversation permanent autobiographical memory. Offer a clean way
to distinguish current-session continuity, episodic archives and explicit
long-term memories, including corrections/forgetting, without making this an
essay about governance.

## Requested response

Aim for 1,500-2,200 words of useful design thought, not implementation code.

1. Give two or three genuinely different architectural ideas, with a clear
   preference or promising combination. Be imaginative and specific.
2. Develop the best proposal: representations, progressive reduction, what
   survives verbatim, visual selection, background work, and cutover.
3. Walk through one vivid hypothetical interaction that includes a physical
   demonstration, a user correction, a delayed tool result, and an interrupted
   assistant reply, followed by compaction and a later reference to the scene.
4. Include one bold but plausible experiment that might produce unusually good
   companion-like continuity, and a small first experiment that tests the core
   idea without building the whole system. Focus evaluation on meaningful
   continuity, not just a lower token count.
5. End with three concrete design decisions and one valuable unresolved choice
   for the user and us to discuss.

No generic hole-poking, no requests for approval, no product/framework migration,
no claim that a hypothetical mechanism is already supported by the API.
