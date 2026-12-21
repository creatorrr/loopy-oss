# Wave motor distillation after the attended v60 trial

The operator recognized several waves but found them too slow and subtle. The first visual peek lost ownership after 0.43 s. A later sweep and peek took the bow-shaped recovery from a raised gaze. Train the motor decision downstream of cue recognition. Keep E4B, the v57 hand reader, local speech recognition and the single physical writer fixed.

## Data and split

Generate new posture seeds for train, development and final test. Include level, raised and lowered gaze, measured-to-command lag, split torso yaw, antenna positions, nonzero translations, explicit tempo, all ten personalities and different valence and arousal. Cross each pose with the three intended greetings. Generate both directions of feasible waves where the motor repertoire allows them. Rehearse using the real writer with delayed torso and SDK linkage. Keep illegal candidates and poses with no eligible reply as negatives. Keep all variants and candidates for a pose together. Preserve the 96 historical physical postures and the complete latest attended session for separate replay. They helped design the runtime teacher, so a new seeded split supplies the independent student test.

## Training comparisons

Train direct waypoint students with and without the requested greeting, plus a phase-weighted student that emphasizes early head travel. Compare learned candidate selectors with pose information removed, feasibility supervision alone, preference supervision alone and joint feasibility and graded performance supervision. Replicate the joint fit with independent initialization. Use the same candidates and splits for every comparison. Hold the writer's clearance and slew limits fixed. Ground the graded preference in first visible movement, early head travel, roll and bob amplitudes, matching the intended greeting, return to the starting gaze and requested tempo. No room video or voice recordings need to leave the workstation.

## Evaluation and delivery

Select by development results before opening the fresh test scores. Report standalone admission and first-choice quality, attempts needed when the writer checks more than one proposal, and final coverage against the faster v60 runtime. Count unsafe and empty proposals distinctly. Compare the four admitted starts from today's physical trial including the slower final greeting. Keep explicit holds, speech responses, standing pursuit and puppy tilts on their existing path. Save reproducible code and candidate weights locally and on the shared GPU filesystem. Offer the selected weights as an opt-in checkpoint only if they beat a meaningful baseline without losing tested coverage. Check for active GPU work and verify the local copies before reporting the instance can be returned.

The first ten development fits favored the selector trained on graded return, with feasibility-only the strongest at first-choice admission. Before opening the independent scores, add 2,048 new training poses. Compare two return-model initializations, a smaller 48-unit return model and one joint-loss model using all 3,072 training poses. Freeze by highest development first-choice utility, scoring an invalid first choice as zero. Break ties by final utility and rehearsal count.

## Follow-up after the first 14 fits

The selected joint model improved first-choice admission on fresh poses. It reduced average roll on the recent recorded starts from 15.6° to 9.1° and delayed visible motion. Compare a quality-only ranker, and two seeds of a ranker that allows a small number of writer rejections in exchange for visible first-stroke quality. Use existing training poses, a new development split and a second untouched test split. Select by final admitted utility with at least 80% first-choice admission and no loss of final coverage. Compare with the paced baseline, the earlier joint selector and the movement-only control. Report archived and latest-pose replay separately. Treat a reduction in latest-pose quality as a reason to keep the paced default.

## Results

The first sweep trained ten heads on 1,024 poses and four heads on all 3,072 poses. The second compared four conditional-quality heads on those same training poses. E4B, cue recognition, candidate movements, and writer checks were fixed. The original test had 601 feasible requests out of 960. The first sweep's selected joint model admitted 571 first proposals, compared with 170 for paced v60. Its lower roll amplitude on previously recorded poses prompted the follow-up.

The second development split selected `visibility_guard_17`. The fresh test crossed 384 poses with three greetings. Each selector completed all 689 feasible requests out of 1,152. The remaining requests had no admissible candidate for the requested variation. Utility is a bounded, writer-checked waveform score. Writer rehearsals and simulated onset are distinct from end-to-end cue latency.

| Fresh test | First proposal admitted | Writer rehearsals per feasible request | Final utility | Visible onset | Head roll range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paced v60 | 214 / 689 | 3.03 | 0.816 | 0.170 s | 15.9° |
| Movement-only ranking | 258 / 689 | 3.04 | 0.834 | 0.164 s | 16.0° |
| First sweep, joint selector | 653 / 689 | 1.06 | 0.825 | 0.169 s | 15.1° |
| Follow-up, conditional quality | 591 / 689 | 1.29 | 0.837 | 0.163 s | 15.4° |

At the 96 archived robot postures, final utility increased from 0.835 for paced v60 to 0.848 for the follow-up. At the four latest recorded starts crossed with three greeting variants, the follow-up matched paced v60's mean 0.13 s onset and 15.6° roll, while the first sweep's model yielded 0.24 s and 9.1°. These recent postures informed the correction. They measure replay behavior. The independent estimate comes from the fresh seeded poses. The optional Mac checkpoint is `~/loopy-body-gym/trial-v62-wave-visibility`.

Among 231 feasible fresh requests that began looking upward by at least 8°, first admission increased from 24 to 201. Final utility rose from 0.843 to 0.854. A paired bootstrap resampling whole starting poses placed the utility difference between +0.004 and +0.018 at 95%. The production Mac worker loaded the checkpoint and issued four-waypoint packets for alternating simulated visual and verbal cues, cycling through peek, bounce, sweep and peek.
