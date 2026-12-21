# Extra speech examples

Add 16 evenly spaced shards from the aligned English QA training family in EmiliaDuplex. Keep both channels on their shared clock. Use the audio only. These are scripted interactions with synthetic assistant speech and fixed timing conventions. Never count them as human evaluation. Do not derive the targets from event metadata. Check for repeated session identifiers and count original families where available.

Compare the existing small predictor and the development-selected Mimi representation. Use the existing architecture, three seeds, same eight seconds of history and targets. Compare mixing one quarter synthetic speech throughout and starting with synthetic speech followed by adapting on real calls. Keep the original training and development split. Select one per frontend by development BCE against WebRTC activity on the original data. Include the previous model when choosing. Run selected checkpoints on the regression sets. Evaluate any winner on a separate, previously unused group of AMI meetings with four-channel audio. The WebRTC table is still fitted only on the original training set. A failure to transfer counts as evidence against adding these examples.

Do not apply a second audio system to the robot. The callback cost and causal streaming equivalence are separate requirements.
