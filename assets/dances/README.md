# Five-second dances

These motion-only excerpts adapt [Anne-Charlotte/pollen-dance](https://huggingface.co/datasets/Anne-Charlotte/pollen-dance/tree/5e877d7d0a996f850f1c6107ffb5245e254dbd9a/data) under [Apache-2.0](../../LICENSE). Community tag `reachy_mini_community_moves`.

| Request | Recording | Start |
|---|---|---|
| Torso Twist | reachy-halloween | 0.457 s |
| Little Giant | little-giant | 53.225 s |
| Level Up | little-robot-level-up | 53.220 s |

Run `python tools/dev/prepare_dances.py` in the lab environment to regenerate the local clips from the pinned revision. The script smooths, resamples and scales each take relative to its first frame. Loopy anchors the clip to the current pose, fades in and out, and uses the same writer as other deliberate movements. No music or recorded voices are included.

With recorded moves enabled, try “a little bit of a dance would be nice”, “do the Little Giant dance” or “do a torso twist”. With GPT-Live, say “again” to request a repeat or “do another one” to ask for a different routine. The delegate uses the conversation to resolve follow-ups. “Stop moving” interrupts the performance.

<p align="center">
  <a href="../../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/illustrations/small/table-for-three-still.webp">
    <img src="../../docs/illustrations/small/table-for-three.webp" width="400" alt="Two friends lean in across the table. A bass line gets them both nodding with Loopy.">
  </picture></a>
</p>
