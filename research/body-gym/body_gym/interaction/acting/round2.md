# Second audition and incremental policy

The first actor study passed 1,703 of 1,800 script rows, but sent too many duplicate actions, answered indirect reports and lost direct gestures in longer generated speech. The four reviewed stimuli, those two generated panels and audition 1 are now diagnostics. Keep all three out of every gradient step and development decision. Preserve the existing v62 Gemma speech adapter and the public training split. Compare a small additional head with the LoRA pilot. Use historical v5 and v13 training rows as local, frozen features only. Treat v62's positive action as a useful prior. When it is not performing, learn to distinguish speech in character, actual revisions and quiet narration. Do not issue a second identical action or supplant an active celebration. Rehearse from the actual body state.

Reserve another 32 fictional lines with new vocabulary and two different voices for the second audition. Measure requested final action, order of distinct gestures, responses in quiet controls, late changes, clearance refusals, interruptions and direct stance separately. Compare both earlier panels and disclose any post-test tuning. Select the weights and timing parameters on development and freeze the policy before viewing the new audition. Retain every failure.

Train and validate the camera policy separately. An initial version on known-neutral measurements caused extra responses during fidgeting. Train against the actual estimated resting axes. With the second version, a short camera dropout could put the new baseline at the apex of a tilt. Remember initial resting geometry to veto a response on straightening. The development panel was used to diagnose and check these changes. Test on 2,400 unseen episodes plus 900 stress cases. Allocate the same gesture executor, direction and importance of explicit plans to both arms.


The first incremental diagnostic disclosed a defect in attribution handling. This was on the four previously seen scenes. A quote that ends with attribution could prompt a second response. Keep these diagnostic outcomes. The revision adds an independent logistic decision after completion of a quote. Train against existing archived stance labels and fictional rows. Select on the historical development subset, after filtering reserved strings. Use 0.78 for the revision role, 0.84 for quoted speech and 0.54 to differentiate tone, as declared in the first director implementation. Require high confidence for new direct actions when v62 would have stayed quiet. The second audition remains a locked test of the revision. Weight selection has not read any of its performance outcomes. Compare intent at the last admitted action. Report second actions, quiet misses, geometric vetoes, stale proposals and sampled viewer impressions separately. For a quotation with multiple clauses, the goal is to portray it once and avoid an assertion on behalf of the quoted speaker.


## A separate prediction when the narrator resumes

On both initial panels the handoff version failed to give the intended answer to any of the eight quote-then-response takes. Refit a seven-way readout on the current clause, using only the speech adapter and the new words after portrayal. The "reply" weights were selected on held-out v13 clause fragments. The next test was 24 lines in two other voices, with an even split between answers and neutral continuations. These lines and the earlier panel outcomes are diagnostics for the next experiment.

## Wait for the revealing word

The reply version hit 18 of 24 answers on this challenge, but expressed delight on both readings of a sad line before its last adjective became available. Train the same-sized readout with deliberately ambiguous prefixes. Before the word that distinguishes two continuations, the target is wait. Train on fictional stems distinct from all four auditions, plus the earlier training set. Validate on distinct stems and the same v13 development set. Select using the mean of their scores with 57% weight on the correct positive class and 43% on silence within each score. Retain all candidates. Use the same thresholds for the first portrayal and the same motion trajectories.

Use the new forks panel for a paired timing comparison after selection. The pipe follows the first word needed to disambiguate the response. Report premature calls at the observation clock even if the movement starts late enough to look correct. Compare positive and negative reactions sharing a prefix, crisp answers, and neutral reports, in two voices. For this challenge count success only if the correct final response was requested after the word mark. For the reporting controls there should be no further opinion after the quotation. Verify the earlier tests and the four diagnostic examples again. Keep the reply version if the added supervision causes more lost final actions than prevented errors or if it fails to improve paired timing.


## Tilt amplitude

A consequence of earlier initiation is that the median accepted tilt has not reached its full size. Compare three ways to choose a target angle on the same detected events. Keep the calibrated tracker median, use the latest measured angle when it agrees with that median, or predict the eventual size from the measurements already available. The target remains three quarters of the person's eventual angle, up to the existing 15 degree maximum. Direction, waiting, the pitch lead, return and physical fit remain the tracker's responsibility.

Compare angular error for valid starts and additional motion on accidental starts on development. Choose the lowest mean absolute error on development with at most one degree mean extra motion on false starts, preferring a simple geometrical rule within 0.15 degrees. Check on a fresh synthetic seed and the prior test and stress sets. These are procedural labels. The small set of real recordings has no human labels of intent.


The first three alternatives left the tracker median in place. The two challengers added over one degree on accidental starts in development. I then evaluated nine further settings on training and development for blending the median with the latest estimate when the model is confident. Use 0.82 through 0.98, selected on development. The prior test, confirmation and stress results have been inspected. Use a new 3,200-episode audit for the final comparison. Version 2 of the camera package stores the two calibration values with the same classifier. Version 1 remains usable.


## Recently heard words under a falling voice

The Mac trial matched the CUDA replay on all 13 films at fixed timing. On the missed final adjective, the simulator had already received the word mark while the last 200 ms of audible samples were too quiet to request an inference. No benefit is possible from weight changes alone during a skipped request.

Compare the same fitted responses with one narrowly scoped extension to the energy check. The input is still live playback of a new clause after a portrayal. The latest mark must be at most 250 ms old. The new clause must have at least two words. Allow a recently voiced sample within half a second. Preserve word timing, turn identity, end of playback, interruption and the active motion checks. No new observation, extra polling, extension into the playback tail or wall clock lookahead. Judge this on identical replays. Use an additional short final-word panel for the decision and keep the unmodified version if there is no benefit. This is a runtime experiment using the same weights.


At the 240 ms test cadence, a half-second window before polling fixed the missed adjective. At 250 ms it did not. The last audible energy above the threshold was at 3.706 s, the word mark at 4.075 s, the polls at 4.08 and 4.24 s. Stop the broad diagnostic sweep of this polling variant. Measure half a second back from the new word mark, allowing up to 250 ms of scheduling delay. Keep the same minimum energy. This version is fixed before testing the new final-word panel. Compare the complete panels with the original energy check. Only the controlled playback samples are supplied to the readout.


## A late result on the last word

On the 40 final-word clips the aligned window turned 12 misses into correct reactions. In 11 more cases a correct result was already in flight when playback ended. Add a 120 ms acceptance window for one post-quotation response to live speech. Do not make any new request from a playback tail. Verify the final turn, phrase, audible text, previous gesture and cancellation state again after rehearsal. A hold or interruption must win even while a result is pending.

This is a controller change made after inspecting the final-word panel. Re-run those clips with fresh workers and frozen replies. Use the new curtain panel for a forward check, with alternate endings, neutral reports, another person's feelings and mentions of affective words. Compare the existing weights with and without the final acceptance window. The measured Mac check also changes polling cadence, so it tests the two changes together. See the [results](README.md).
