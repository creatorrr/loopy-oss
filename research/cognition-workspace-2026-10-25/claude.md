# Independent consultation: claude-fable-5-1

Requested effort: `xhigh`. Returned successfully on 2026-10-25.

This is the model’s brainstorming response, preserved as source material. Its proposed interfaces, examples, and capability claims are not adopted or validated merely by inclusion. The [design sketch](../cognition-workspace-design-2026-10-25.md) records the selected design. Workspace links were normalized for this archive.

---

I read the research notes and the code anchors. Nothing was run or edited. The design below treats the current code as the baseline: the bounded context queues and silent idle updates in `loopy_gemini_runtime.py`, the task revision and cancellation generation in the coordinator, the frozen request bundles in `loopy_fusion.py`, and the frame-bound dashboard context.

## Three starting ideas

**1. The pursuit ledger.** Make ongoing intentional activity a first-class object. A pursuit is an intention held over time. It has an owner, a target, a status, the evidence it rests on, and composition links to other pursuits. BML's verbs become ledger operations: merge a refinement into a pursuit, append one after another, replace one in the same slot, cancel with cascade. Effects stay what they are today, the admission-level steps of a pursuit. Every tool result returns a pursuit id, so a late result or a correction can name what it belongs to even after the turn that spawned it has been pruned.

**2. The stage.** A room-anchored situational model in the LIDA sense, keeping only the three parts the user already likes. Entities carry identity status and belief status, zones come from the map, Loopy's own body is an entity, and an alignment version stamps every room coordinate. Salience is computed locally and broadcast as short notices. Action selection stays with the Supervisor. The stage never actuates. It is where ER's grounded looks, perception tracks, the LingBot map and the ledger meet under shared ids.

**3. The journal.** Deliver continuity to Gemini as a first-person page in Loopy's private shorthand, rendered from state rather than appended as a log. The page is idempotent. It can be re-sent after compaction or reconnection and always says what is true now, including what was cancelled and why.

These are not alternatives. The ledger is the spine, the stage is the ground, the journal is the voice. I develop them as one design.

## The design: stage, ledger, page

**Core idea.** Loopy is one creature because one composer renders one state. Every loop writes evidence and pursuits into Python-owned state. One composer renders that state into views: the orientation page and frame line for Gemini, the request bundle for ER, the sensor header for Pi, the HUD legend. Views differ in detail and register, never in facts or ids. Gemini is the protagonist, not the director. It authors intentions and adopts notices. Background loops propose, refine and notice. They never decide on Gemini's behalf and never surprise it.

**Components and dataflow.**

- Evidence stays as it is: frozen envelope facts, perception tracks, transcripts, cognition results with citations, body receipts. Each has an id, capture and receipt times, and a producer.
- The stage lives in Python beside the observation hub. Entities carry ids like E4, a kind, identity status for people, belief status for objects, a last observation with its evidence id and alignment version, and user-confirmed aliases. A future map worker publishes geometry and bumps the alignment version on relocalization. Until then the version is constant and entities come from perception tracks, recognized names and ER-registered looks.
- The ledger lives in Python beside the Supervisor. The coordinator's durable task state is mirrored into it, not moved. The task id is the pursuit id and the cancellation generation is the cancel.
- The composer is a set of pure functions from stage, ledger, transcripts and capabilities to text. It owns all textual delivery to Gemini, replacing the separate behavior slot, the body-state notice and the rollover notice with one page and one note path.
- Delivery keeps the existing provider primitives. Pages go as silent client content at idle, the way `_silent_context` already sends behavior context. Notes that should earn a reply go on the prompting path that cognition results use today.

**Representing intentional activity.**

```
Pursuit
  id          P22
  owner       gemini | embodied | behavior | cognition | stage | operator
  kind        attend | hold | express | find_out | remember | notice | commit
  target      E4 | "clay place Sunday hours" | none
  status      proposed, accepted, active, settled, cancelled, superseded, expired
  scope       epoch, spawning utterance id
  evidence    (F1490, E4@align2, transcript u88 v3)
  since, expected_by, tombstone_until
  relation    after P21 | merges_into P21 | replaces P18 | continues P24
  outcome     receipts: commanded, clamped, arrived, seen, result, withheld, reason
```

The composition verbs:

- **Append** uses the `after` link. The next pursuit activates when the first settles. The queued-moves chain already behaves this way.
- **Merge** folds a refinement from another owner into a pursuit on the same target. The pursuit keeps its owner and id. ER's refined look merges into Gemini's attend. The behavior controller's styled reaction merges into the standing demeanor.
- **Replace** supersedes a pursuit in the same slot and leaves a tombstone. A new move_view replaces the hold, a new set_emotion replaces the demeanor.
- **Cancel** is scoped: by pursuit id with cascade along `after` links, by utterance on interrupt, by epoch on sleep and fault. Cancel stops continuation and delivery. It does not erase outcomes. A result that arrives after a cancel is withheld, not destroyed.

Settlement is evidence-graded. Commanded is not arrived, and arrived is not seen. The ledger keeps these as separate receipts, matching the existing truth rule in the body prompt.

**Agreement with background loops.** Targets, not channels, are the unit of agreement.

- A Gemini pursuit on E4 is a lease on E4. Face following yields, ER may merge, and nothing replaces it except Gemini, an interrupt, sleep or a fault.
- The existing decision boundary generalizes from utterances to targets. A background proposal touching a Gemini target waits for IDLE after the spawning utterance, then merges if the pursuit is still active and no PRIMARY motion claimed the target. Otherwise it becomes its own EMBODIED pursuit under the existing precedence.
- Noticing is the broadcast. The stage raises a notice pursuit for a new person, a changed entity, or a long-unseen thing. Notices are rate-limited and latest-per-entity, delivered as a note at idle. Adoption is by action: Gemini calling a tool on E9 continues the notice. Silence expires it. No tool ever asks permission.
- Reflexes stay off the ledger. Face following, antenna cues and echo gating are the body's own and are described once in the prompt.

**Context selection and delivery.** Two registers, both only at idle.

| What | Register | When |
|---|---|---|
| Frame line: pursuits plus stage digest | silent, rides the existing frame context | every delivered frame |
| Orientation page | silent | open, reconnect, resume, page-hash change after a minimum interval, a staleness clock, the pruning hint |
| Settlement of a Gemini pursuit | silent, prompting only if it contradicts expectation | at idle |
| find_out result, high-salience notice | prompting, bound to a pursuit id | at idle |
| Tombstones | inside the page | until a TTL expires |

The frame line costs no new transport. The `embodiment` field in `loopy_dashboard.context` already carries the held view and last receipt. It grows to carry active pursuit ids and the two or three most relevant entities. A page rendered by the composer looks like this:

```
[ORIENTATION r41 | awake 6.7 min | continuity: same session]
ROOM desk-room map v2, aligned (relocalized +5:10). Facing the left desk, torso 20 left.
WHO Diwank E1, recognized, to my right, talking. Unknown person E9 at the door since +6:12.
KNOWN blue mug E4: not on the left desk now (F1497), where unknown. Window E2 behind me.
DOING P23 attend E1, holding since +6:14. P18 demeanor joy +0.4 since +1:02.
WAITING none.
JUST CHANGED P21 looked at left desk, mug not there (+6:07).
  P22 find-out clay place: Diwank cancelled +6:14. Result arrived +6:15, withheld. recall(P22) hears it.
  P24 notice E9 at the door: open invitation.
LAST EXCHANGE D: "drop the clay place, I'll call them." Me: "Dropped." Open question: none.
```

Every line carries an id, a time in awake minutes, and for spatial claims either camera degrees for visible things or room words plus the alignment version for unseen things. That is how identity, evidence, time and coordinate alignment survive the rendering.

**Opening prompt.** One new section in Loopy's first person, in the body prompt, titled HOW I'M PUT TOGETHER. It says: the mind talks and chooses what to pursue. The body has reflexes it does not need to command, and a demeanor it sets. A slow visual thinker sometimes refines a look. A back-of-mind runs errands and reports back as evidence. A stage keeper tracks who and what is where and raises notices, which are invitations, not orders. Ids like E4 and P22 are for reading and never said aloud. Settled means the body said so. A tombstone means do not continue and do not claim. The latest page is the truth of now and outranks anything earlier in the conversation. After a fresh connection the page is what I remember and I do not apologize for more than it covers. System instructions persist across compression, so this section is the only place these contracts need to live.

**Compaction and reconnection.** The sliding window drops old turns without a summary. So nothing Gemini needs may live only in turns. Static contracts live in the system instruction. Dynamic truth lives in the page, re-sent on a staleness clock and on the pruning hint. The pruning hint today only refreshes capability notices. It should also mark the page stale. On resume with a handle the page says continuity: resumed. On a fresh session it says continuity: fresh and carries the last exchange from the input and output transcripts Python already holds. The current "do not pretend to remember" notice becomes unnecessary and slightly false, because we do remember the last exchange. Tombstones make cancellations and corrections survive. A post-compaction Gemini sees P22 cancelled with its reason, not a pending task it might narrate as still running.

## Walkthrough, what it unlocks, and the first slice

**Tuesday, the blue mug.** Loopy has been awake six minutes on the desk. Stage: Diwank E1 to the right, blue mug E4 last seen on the left desk eleven minutes ago and out of view, the door E7 behind-right, alignment valid.

- **+6:02** Diwank: "Seen my blue mug?" The frame line already says E4 was last on the left desk. Gemini calls move_view with target E4. The ledger opens P21 attend E4, owner gemini, evidence F1490 and the E4 record. Receipt: turning left, torso assisting, arrival unconfirmed. Face following yields. Gemini: "Left desk, last I saw it."
- **+6:05** Diwank: "And find out if the clay place is open Sunday." Gemini calls task. P22 find_out opens, executed by cognition, expected within half a minute. Gemini: "Asking the back of my mind."
- **+6:07** The head arrives. Perception sees no mug in that zone. The stage marks E4 not at its last-seen location, position unknown, evidence F1497. P21 settles as arrived, target not seen. Because the outcome contradicts expectation, the note goes on the prompting register. Gemini: "Hm. Not there now." The antennas droop from the behavior controller, styled by the standing demeanor. No call needed.
- **+6:12** A stranger appears at the door. The stage opens P24 notice E9, salience high. Gemini is mid-sentence, so the note waits for idle.
- **+6:14** Diwank changes his mind: "Oh, it's here. Never mind the mug. And drop the clay place, I'll call them." Gemini calls cancel on P22 and move_view toward E1. P23 attend E1 replaces the lingering hold on the left desk. P22 gets a tombstone: cancelled by Diwank at +6:14.
- **+6:15** The late result for P22 arrives two seconds after the cancel. The coordination layer withholds it, as it does today when the cancellation generation has moved. The ledger records result arrived, withheld on the tombstone. Gemini will never say "still checking".
- **+6:16** Idle. The P24 note goes out: unknown person at the door since +6:12, still there. Gemini glances with move_view on E9. P25 attend E9 continues P24. "Hello. You're new."
- **+6:40** Diwank: "Did you ever hear back about Sunday?" Whether or not compression has dropped the earlier turns, the page still carries the tombstone. Gemini: "You told me to drop it. The answer did come back, if you want it." Diwank: "Go on." Gemini calls recall on P22. The withheld result is delivered as evidence bound to P22. "Open till two."
- **+9:00** A GoAway rollover. The page is the first thing the new session reads, flagged resumed, with the last exchange and P23 still holding. Loopy's first words do not apologize for amnesia.

**What this unlocks for personality.** Curiosity becomes data-driven instead of prompted. Unknown entities, changed entities and long-unseen things are notice candidates with salience weights. The HEXACO profile maps onto adoption policy: self-directed inquisitiveness means Loopy adopts notices it finds interesting and lets assigned ones expire. Low conscientiousness becomes an honest tombstone, "lost interest in P17", rather than a silent drop. Sentimentality means people and named objects get persistent entity records with user-confirmed aliases. Chord's autonomous agenda gets fed by the stage: "find out what kind of plant E12 is" during quiet, surfacing later as a notice. The sheet's private notebook can go live through a note_to_self tool that writes shorthand bound to entities and pursuits, re-rendered into the page, so the character's continuity is partly self-authored.

**One bold idea: prospective pursuits.** Give Gemini a later tool: a trigger and an intention in its own words. Triggers are stage predicates: E9 leaves, E1 reappears, P22 settles, ten minutes pass, Diwank goes quiet. The stage evaluates them and the composer delivers a firing as a prompting note, "your own reminder". Nothing actuates. Gemini decides. Bounded count, TTL, durable through sleep via coordinator memory. It gives Loopy the ability to keep its own small promises, and it fills the kit's A07 gap by making future-stamped intentions explicit and admitted. It is also where a low-conscientiousness character becomes endearing: the reminder fires and Loopy may still decide it was a dull idea.

**Proposed semantics versus provider guarantees.** The provider guarantees, verified 2026-10-25: system instructions persist, the sliding window discards older turns without a semantic summary, IDLE is the completion signal, tools are NON_BLOCKING, client content interrupts a live generation, resumption handles last two hours, realtime input is unordered. Everything else here is ours and Python-enforced: pursuit lifecycle, tombstone TTLs, page idempotency, the two registers, delivery only at local idle, adoption by action, alignment versions. "Gemini acknowledged the page" is not a provider feature. We only know it was sent at idle before the next turn.

**First slice in this repository.**

- Add a pursuits module with the frozen record above and a bounded ledger: propose, accept, settle, cancel with cascade, supersede, tombstones. Wire the three body tools and their writer corrections, the task tools mirrored from the coordinator, and ER admitted looks.
- Add an orientation module holding the composer: a page renderer and a frame-line renderer. Give the provider a latest-only page slot beside `enqueue_behavior`, with the send policy from the table. Retire the body-state and rollover notices into the page.
- Add the HOW I'M PUT TOGETHER section to the body prompt and declare pursuit ids in every tool result schema.
- Stage v0 over existing perception tracks, recognized names and ER-registered looks, with a constant alignment version and a hook for IMU-based invalidation. LingBot stays offline until saved-map relocalization is tested.
- Tests stay offline: ledger semantics, deterministic page rendering, and a replay of a recorded session's HUD notes to check the page tells the truth. The recall and later tools are a second slice. None of this is physical acceptance.

**Three design choices I would make.**

1. Pursuits are the unit of intention and Effects remain the unit of admission. The ledger lives in Python beside the Supervisor, and the coordinator's task state is mirrored into it rather than moved.
2. Gemini receives state, not logs. One idempotent page with tombstones, re-sent on change, on a staleness clock, on reconnect and on the pruning hint, plus a one-line pursuit field riding every frame context. Events reach it only as short notes carrying pursuit ids, and only on the prompting register when a reply is wanted.
3. Background loops propose, merge or notice. They never replace a Gemini pursuit on the same target, and a notice is adopted by Gemini's action or expires in silence. No tool asks for consent, and no loop speaks for the creature.
