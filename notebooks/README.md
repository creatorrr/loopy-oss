# Training cookbook

Open these lessons in order or use the table to jump in. Start at the checkout root with Python 3.12.

```sh
uv sync --locked --extra lab --extra notebooks
source .venv/bin/activate
uv pip install torch  # lessons 03 and 07
jupyter lab notebooks
```

For lesson 06 use a machine with sufficient accelerator memory. Also install `uv pip install -e 'research/body-gym[train,listener]' scikit-learn==1.9.1` and run `loopy models download --with-base`. The other lessons can run without the full Gemma model. Run 04 with a display or configured headless OpenGL for its optional MuJoCo branch. The default path never calls paid services.

| Lesson | Requirements |
|---|---|
| [01 · Meet Loopy in simulation](01-meet.ipynb) | CPU, offline |
| [02 · Measure the effects of an action](02-camera.ipynb) | CPU, offline |
| [03 · Train a mirroring policy](03-mirror.ipynb) | CPU with Torch |
| [04 · From calibrated camera to generated room](04-worlds.ipynb) | CPU, optional MuJoCo or downloaded Atlas scenes |
| [05 · Build a small curriculum](05-demonstrations.ipynb) | CPU, offline |
| [06 · Run the pretrained body controller](06-controller.ipynb) | Apple Silicon or CUDA with model downloads |
| [07 · Fit a speech director from frozen features](07-speech.ipynb) | CPU with Torch |
| [08 · Recompute the acting comparison](08-ablation.ipynb) | CPU, offline |
| [09 · Find a timing bug that passes a gesture test](09-timing.ipynb) | CPU, offline |
| [10 · Design a curious glance](10-behavior.ipynb) | CPU, offline |

<p align="center">
  <a href="../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../docs/illustrations/small/a-little-closer-still.webp">
    <img src="../docs/illustrations/small/a-little-closer.webp" width="400" alt="A green inchworm peeks out of a red apple. Loopy leans close enough for a tiny nose bump.">
  </picture></a>
</p>

## Data and scale

The small speech subset contains 320 training and 96 development rows drawn with seed 937 from the archived mix. It is a teaching exercise. The full study trained on 17,776 examples, selected on 2,640 and checked for overlap with complete evaluation scripts. See the [report](../docs/report.md), [full reproduction instructions](../research/body-gym/body_gym/interaction/acting/reproduce.md) and [third-party credits](../NOTICE.md).

The score and verification files are the original Stage C summaries. The mirroring file is the released version 2 policy. No examples connect to motors. Keep original evaluation panels frozen when experimenting.
