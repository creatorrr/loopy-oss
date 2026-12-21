# Fixed natural-speech diagnostics

Check whether the differences in aggregate forecast loss carry over to short decisions in public stereo recordings. Keep both speaker assignments. At each 100 ms boundary after eight seconds of history, use only VAD history to define a moment of interest. Evaluate on the original 13-call test and two AMI transfer sets. No data or cutoff fitting on these sets.

* An overlap starts with both sides active, after one side had the floor for at least two 100 ms blocks while the other side was quiet. Does the new speaker remain active at +250 ms?
* A pause starts when both go quiet for two 100 ms blocks after one side was active alone. Does the old speaker resume by the +500 ms measurement? The label measures activity in that future bin, not the intention to keep talking.

Define active as at least three of five WebRTC frames. Count the first matching endpoint only. Compare the energy and WebRTC tables, the chosen small controller, Mimi, the delayed model and the new compact network with likelihood, Brier score and AUROC. Also report a fixed 0.62 cutoff as a diagnostic. No claim that one should move just because someone will speak. Mapping the mixed AMI channel to a speaker is approximate.
