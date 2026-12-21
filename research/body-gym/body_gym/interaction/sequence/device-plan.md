# Independent synthetic replay

When a live worker occupies the Mac, keep the frozen backbone on a single H100 using the existing E4B and two adapter copies there. Keep the text processor, auxiliary models, stance features, speech readout, motion decisions, writer and simulator on the workstation. Only use audio generated for this experiment, black image inputs, fixed initialization and test text. No live streams, conversation captures, recordings of people or camera frames. Send tensor inputs through a foreground SSH process. No public endpoint or persisted input on the GPU machine. Keep output separate.

First replay all 52 synthetic prefix cases with `deliberate`. Compare the first semantic label and start, complete admission sequence and maximum target difference with the original Apple run. Compare v62 as well before using v62 as a reference. Check signed drift even with the same label. Do not substitute H100 results for primary Mac comparisons or pool costs across devices. The experimental timing horizon is virtual. Read network timings only as job runtime.

On each device compare the short-answer timing check with the combined arm, long conversations with v62, and the three approaches to returning to rest with each other. Use identical simulated inputs, horizons, initial poses and gates within each pair. Any difference between devices must stay in the report.
