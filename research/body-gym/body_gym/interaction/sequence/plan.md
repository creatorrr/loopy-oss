# Second pass on timing and motion

Keep the original experiments, labels and deployment criteria intact. Work entirely in the simulator with the installed v62 baseline. Reuse the 19-hour public training mixture and speaker splits. The first test is now a regression suite. Use development only to choose new models and parameters. Report stronger tests even if they disagree.

1. Compare causal voice activity history, detailed frame acoustics and their combination. Train three seeds per candidate and evaluate each on identical future activity labels. Average both channels and four horizons in nats. Select by original development data. Also score by conversation and on a new transfer set of AMI headset meetings. Treat cross-talk and the other three speakers as distribution shifts. Do not tune on those meetings.
2. Compare constrained smoothing with original playback, using the actual 50 Hz writer and a bank of other motion families to test for transfer. Retain the original gesture shape, amplitude and exact holds. Require path validation before emitting any trajectory. Track gesture form error and timing in addition to jerk.
3. Replay more than the first action. Preserve previous posture, current ownership and priority for holds, cancellation and explicit requests. Score false starts, misses, overlap, duplicated gestures and late resumes. Use v13 training and validation for fitting, v13 test for regression, and the distinct v14 prospective clips plus independently written paired challenge scenes for new evidence.
4. Evaluate expression in simulator recordings with sound. Compare matched clips including quiet controls, intervening speech and the same punchline with different reactions. Keep subjective observations apart from any objective gates. Do not infer a human preference from a model review.

Keep the original approval ceiling and $1,400 experiment sub-budget. No live deployment or changes to the installed checkpoint.
