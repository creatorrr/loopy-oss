# Loopy

<p align="center">
  <a href="docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/illustrations/small/toast-of-the-town-still.webp">
    <img src="docs/illustrations/small/toast-of-the-town.webp" width="400" alt="A mint toaster pops up a slice of toast with exactly the same pair of round lenses as Loopy.">
  </picture></a>
</p>

**A small desk robot with strong opinions about ordinary things.**

Loopy talks, looks around, notices a head tilt and sometimes answers with one of her own. Ask her to nod twice, then ask for the same thing slower. Tell her a story about someone else's terrible day and watch whose feelings she acts out.

[Project site](https://creatorrr.github.io/loopy-oss/) · [Watch four side-by-side experiments](https://creatorrr.github.io/loopy-oss/films/watch.html) · [Technical report](docs/report.md) · [Training cookbook](notebooks/README.md) · [Research archive](docs/archive.md)

This is a working companion for Reachy Mini Wireless and the laboratory we used to train it. We wanted to find out what a robot should remember about a shared experience, how those memories might change its reactions, and how late a gesture can arrive before it feels wrong.

## Try it without a robot

[Open the MuJoCo desk replay in your browser](https://creatorrr.github.io/loopy-oss/desk.html). Drag the slider to see how the robot responds when its target changes.

To run it locally, use Python 3.12 and [uv](https://docs.astral.sh/uv/). Start in a writable directory.

```sh
git clone --recurse-submodules https://github.com/creatorrr/loopy-oss.git
cd loopy-oss
uv sync --locked --extra lab --python 3.12
source .venv/bin/activate
loopy demo
loopy sim --open
```

The first command opens the recorded comparisons in your browser. The second runs the scripted teacher through the shared motion writer and an ideal kinematic plant. It saves a self-contained camera and pose replay to `loopy-demo.html`. Use a fresh output name on subsequent runs. Try `loopy sim --desk --output desk.html --open` for the MuJoCo version with OpenGL. Both examples run offline after setup without camera, microphone, API keys or motors.
<p align="center">
  <a href="docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/illustrations/small/sea-legs-still.webp">
    <img src="docs/illustrations/small/sea-legs.webp" width="400" alt="Loopy sails in a folded paper boat under a crescent moon. An orange fish jumps just ahead of the bow.">
  </picture></a>
</p>

| If you want to… | Start here |
|---|---|
| Run the full companion on an Apple Silicon Mac | [Setup, Play, sleep, wake and End](docs/start.md) |
| Try the whole app on a Mac before the robot arrives | [A practice start](docs/start.md#a-practice-start-without-the-robot) |
| Try continuous movement and see what changed | [Loopy in motion (v70)](docs/v70.md) |
| Understand how Live speech and local movement interact | [Teaching a conversational AI to inhabit a body](docs/report.md) |
| Teach the robot a new response | [Ten runnable notebooks](notebooks/README.md) |
| Train in generated worlds | [Body gym](research/body-gym/README.md) and [camera replay](research/camera-replay/README.md) |
| Inspect failures and hardware measurements | [Experiment index](docs/archive.md) |
| Modify the application | [Architecture](docs/architecture.md) and [contributing](CONTRIBUTING.md) |

## What runs where

GPT-Live 1.2 talks and sees. Chord keeps memory, handles corrections and delegates research to GPT-6.2 Astra. Gemma 4 E4B runs locally, with a small speech director and a learned mirroring policy. Python combines gaze, expression and deliberate motion through one 50 Hz writer. Gemini and Duplex experiments remain available. Provider access, availability and billing vary by account.

<p align="center">
  <a href="docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/illustrations/small/copycat-still.webp">
    <img src="docs/illustrations/small/copycat.webp" width="400" alt="An orange kitten peers over the rim of a box and tilts its head. Loopy leans in to match it.">
  </picture></a>
</p>

The featured profile pairs v62 with Stage C. The v62 Playful baseline is still available. Some of the nicest changes in simulation remain hard to establish in ordinary conversation. Our [comparison](research/body-gym/body_gym/interaction/acting/README.md) and [physical notes](research/measurements/stage-c-physical-2026-12-21.md) separate those results.

## Downloads

For exact versions, sizes and verification commands, see the [v0.1.0 download guide](docs/artifacts.md).

- [Controller](https://huggingface.co/diwank/loopy-controller) • 68 v62 components, Stage C add-ons and wake model
- [Research checkpoints](https://huggingface.co/diwank/loopy-controller-research) • earlier systems, nine Stage C fits and replay inputs
- [Body gym](https://huggingface.co/datasets/diwank/loopy-body-gym-oss) • 14 generated rooms and 768 replay episodes
- [Supervised training](https://huggingface.co/datasets/diwank/loopy-body-sft-oss) • demonstrations, labels, generated performers and features

<p align="center">
  <a href="docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/illustrations/small/table-for-three-still.webp">
    <img src="docs/illustrations/small/table-for-three.webp" width="400" alt="Two friends lean in across the table. A bass line gets them both nodding with Loopy.">
  </picture></a>
</p>

[Loopy in 29 drawings](docs/illustrations/README.md) by [@ijindal1](https://github.com/ijindal1).

Original Loopy code, documentation and model work are [Apache-2.0](LICENSE). See [third-party terms and credits](NOTICE.md). This is an independent project built on [Pollen Robotics’ Reachy Mini](https://github.com/pollen-robotics/reachy_mini).
