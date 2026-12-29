# Loopy v0.1.0 downloads

For a first run, use the [offline demo](../README.md) or [companion setup](start.md). The ten [cookbook lessons](../notebooks/README.md) include small examples. Only lesson 06 needs the full multimodal controller.

## Published snapshots

| Collection | Size | Revision |
|---|---:|---|
| [Mac controller](https://huggingface.co/diwank/loopy-controller) | 1.13 GB | [`516144823925`](https://huggingface.co/diwank/loopy-controller/tree/516144823925bb689937069639bc5fe43d82f945) |
| [Research models and Stage C replay](https://huggingface.co/diwank/loopy-controller-research) | 5.61 GB | [`48665283d927`](https://huggingface.co/diwank/loopy-controller-research/tree/48665283d9272df58e33fd2e8c096db8844e51e1) |
| [Rooms and episodes](https://huggingface.co/datasets/diwank/loopy-body-gym-oss) | 1.38 GB | [`8a46f657fac2`](https://huggingface.co/datasets/diwank/loopy-body-gym-oss/tree/8a46f657fac24277be499b797ef3be9894c3586f) |
| [Supervised data](https://huggingface.co/datasets/diwank/loopy-body-sft-oss) | 0.32 GB | [`fa5c2ec0aee8`](https://huggingface.co/datasets/diwank/loopy-body-sft-oss/tree/fa5c2ec0aee8ba5a18d87971fc2c79adc1ad27fa) |

From the checkout with the lab environment active, choose the downloads you need. Each destination should be a fresh directory. The controller installer already pins and checks the runtime files.

```sh
hf download diwank/loopy-controller --repo-type model --revision 516144823925bb689937069639bc5fe43d82f945 --local-dir downloads/controller
hf download diwank/loopy-controller-research --repo-type model --revision 48665283d9272df58e33fd2e8c096db8844e51e1 --local-dir downloads/controller-research
hf download diwank/loopy-body-gym-oss --repo-type dataset --revision 8a46f657fac24277be499b797ef3be9894c3586f --local-dir downloads/body-gym-oss
hf download diwank/loopy-body-sft-oss --repo-type dataset --revision fa5c2ec0aee8ba5a18d87971fc2c79adc1ad27fa --local-dir downloads/body-sft-oss
```

Verify a complete download before loading serialized files. For example, from the checkout run the following for the research models.

```sh
(cd downloads/controller-research && shasum -a 256 -c SHA256SUMS)
export ARCHIVE="$PWD/downloads/controller-research/stage-c-replay.tar.zst"
```

## What to run

- [Reproduce the speech comparison](../research/body-gym/body_gym/interaction/acting/reproduce.md) using that archive and the supplementary long panels in the checkout. The saved Mac predictions let you check the analysis without rerunning Gemma.
- [Train in generated rooms](../research/body-gym/README.md) using the room bakes and replay episodes in `releases/v62`. Keep the supplied train, validation and test splits.
- [Inspect the emotion demonstrations](../research/body-gym/recorded-emotions.md) and [wave supervision](../research/body-gym/wave-motor-distillation.md) using the supervised data.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/odd-sock-still.webp">
    <img src="illustrations/small/odd-sock.webp" width="400" alt="A luggage trolley stops. Only one striped sock turns up. Loopy lowers one antenna.">
  </picture></a>
</p>

The public tree starts with a fresh history. It omits desk credentials and configuration, raw personal sessions, enrollment galleries, local caches and third-party base weights. The [archive](archive.md) preserves historical procedures including references to workstation files. See [terms and credits](../NOTICE.md) before redistributing artifacts.
