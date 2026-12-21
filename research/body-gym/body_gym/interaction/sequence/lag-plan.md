# Give speech encoding time to finish

Synchronous two-channel Mimi passed the original energy threshold with the extra training examples. It missed the stronger WebRTC target and the serial 50 ms budget. Try offsetting slow context by one or two complete 100 ms blocks, always keeping acoustic and VAD observations current. Use zero context at the beginning of each independent recording, never the end of another speaker's call. No live service.

Fit the four combinations of 100 or 200 ms lag with either original or 65% soft targets. Retain the same training data, 25% auxiliary sampling, scoring, three seeds, development-only selection, and evaluation of one winner. Compare the selected network with the current small student and synchronous Mimi. The three evaluation sets have already been seen. Report results regardless of which method wins.

Only if the chosen model improves on the small student, test its deadline behavior on the Mac. Require explicit fallback when a context row is missing. Separate the forecast's visible age from any processing time hidden by pipelining. Count deadline misses and failure to reproduce the offline features. Keep CPU work and real-time reaction latency separate. Do not count a background job as free or claim a serial latency pass from this experiment.
