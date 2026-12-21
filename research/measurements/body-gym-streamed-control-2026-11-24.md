# When a body instruction arrives while Loopy is busy

The Mac simulator lost six of six current System 2 requests when the camera or the previous prediction held up the first decision. After a scheduling change the same E4B checkpoint carried out all six. Each comparison used the same Atlas library scene, initial pose, personality, words and command lifetime. The camera sampled at 4 fps and the simulator recorded the head at 50 Hz. [Before-and-after simulator video](/home/diwank/loopy-data/experiments/loopy-streamed-control-v43/delayed-commands.mp4)

The two command handlers used the time since receipt to locate a gesture in its demonstration. By the time the first prediction saw the instruction, the gesture's initial action could already be more than 0.8 seconds old. Both handlers then returned zero waypoints. The controller now keeps the receipt time for authority and the original pose, and starts the demonstration clock when it consumes the first current decision. An explicit single gesture can run once per request. An identical new request can perform it again. A new directive or the first usable frame after a camera gap also wakes the decision loop.

## Measured motion

Each cell shows seconds from instruction receipt until the corresponding head axis changed by 2°. There was one trial per command and condition on each version. The late-camera condition withheld all frames until 1.16 seconds into the trial. The busy condition deliberately held the preceding prediction until 1.14 seconds. These delays were injected to test ownership and timing. The simulator ran the model on the Mac for every prediction.

| Condition | Right tilt, previous → updated | Look left, previous → updated | Nod twice, previous → updated |
| --- | --- | --- | --- |
| Ordinary | 0.84 → 0.84 | 0.58 → 0.58 | 0.60 → 0.60 |
| Late first frame | Still → 1.66 | Still → 1.26 | Still → 1.30 |
| Worker busy | Still → 1.62 | Still → 1.24 | Still → 1.26 |

Each updated tilt finished at 12° roll, starting at −1°. Each updated look finished at 19° yaw, starting at 1°. Each updated double nod showed two pitch peaks about 0.8 seconds apart and returned to its original pitch. A stale in-flight prediction was discarded on all three busy trials. Both controllers held still on a request whose lease expired before the first image. During a look, a replacing hold produced at most 0.13° further yaw on either controller. Replacing the look with a tilt crossed 2° roll in 0.56 seconds on the updated controller. A second explicit double nod interrupted the preceding performance and produced two peaks of its own.

The replay starts its clock at the local body interface. Gemini's upstream tool latency, physical tracking under load, and recognition of emotion by a person are separate measurements. The checkpoint ran with file-fed media. [Per-trial scores](/home/diwank/loopy-data/experiments/loopy-streamed-control-v43/results.json) · [Prediction and admission timestamps](/home/diwank/loopy-data/experiments/loopy-streamed-control-v43/candidate-results/rows.json)

The managed launcher also accepts the automatic camera rate and round-trips explicit 1 and 4 fps overrides. Its previous validator rejected the default. The focused app and managed-launcher checks passed 139 tests, the data-backed gym passed 106, and the coordinator passed 204. In the full app run, an experiment script shadowed the feasibility kit's scorer in five tests. All five passed on rerun from the repository, and the other 1,981 passed in the full run with one skipped. Four existing repository lint findings remain in the simulator-audio and runtime code. [Focused checks](/home/diwank/loopy-data/experiments/loopy-streamed-control-v43/focused-final.log) · [Feasibility rerun](/home/diwank/loopy-data/experiments/loopy-streamed-control-v43/app-feasibility-retest.log)
