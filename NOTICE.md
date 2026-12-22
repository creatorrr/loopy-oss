# Credits and reuse

Copyright 2026 Diwank Singh Tomer and Loopy contributors. Original Loopy software, documentation and model contributions are offered under Apache-2.0. The license covers our contributions to combined works. Preserve supplied licenses, credits and modification notices. The following materials have their own provenance.

| Material | Source and terms |
|---|---|
| Reachy Mini SDK, documentation and skill wrappers | [Pollen Robotics](https://github.com/pollen-robotics/reachy_mini/tree/v1.11.0), Apache-2.0. Vendored as a pinned submodule. Loopy adapts the SDK examples and documentation for this application. |
| Dance excerpts | [Anne-Charlotte/pollen-dance](https://huggingface.co/datasets/Anne-Charlotte/pollen-dance), Apache-2.0. Three short, smoothed and rescaled trajectories. See [source cuts and changes](assets/dances/README.md). |
| Robot motion demonstrations | [Reachy Mini emotions](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library), Anne-Charlotte and Pollen Robotics. Source motions are sampled, retimed and projected to Loopy's trajectories. See the [experiment](research/body-gym/recorded-emotions.md) and per-file upstream inventory in the SFT release. |
| Face detector | Google MediaPipe BlazeFace short range, bundled unchanged. [Source and checksum](assets/face/README.md). |
| Base models | [Google Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) and [OpenAI Whisper](https://github.com/openai/whisper) are downloaded separately. Adapter training and readouts are described in [Body Gym](research/body-gym/README.md). |
| Listener models | Checkpoint folders carry credits and the FunASR Model 1.1 license for the emotion2vec+ base ONNX conversion by PenxPen, originally by Ziyang Ma and the emotion2vec team. The graph is unchanged. See [listener credits](https://huggingface.co/diwank/loopy-controller/blob/main/v62/checkpoint/listener-credits.md) before reuse. |
| Sound effects | [Attribution](research/personality/sound-emoji/library2/ATTRIBUTION.md) and [per-clip provenance](research/personality/sound-emoji/library2/manifest.json). Includes Google, Wikimedia Commons, Freesound, CC0 and generated effects. The duck squeak adaptation remains [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep the attribution for [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) clips too. |
| Reference images and experimental code | Keep the [image credits](research/personality/prompt-lab/images/CREDITS.md) and [LingBot-Map patch terms](research/lingbot-map/patches/LICENSE.lingbot-map.txt). Research quotations and references belong to their respective authors. |
| Rooms and clips | Paid World Labs Atlas output is used under [World Labs terms](https://worldlabs.ai/terms-of-service). The [social scenes report](research/measurements/generated-social-scenes-2026-12-04.md) covers generated video and view reconstruction. Preserve source metadata. |
| Speech examples | [Reachy Gestures data](https://huggingface.co/datasets/HuggingFaceM4/reachy-gestures-data) includes OpenAssistant and GoEmotions under Apache-2.0 and [BRIGHTER](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories) under CC BY 4.0. Loopy filters English lines and builds prefixes. Preserve the corpus credits in the replay bundle. |

Hosted model APIs require your own account. Their service terms and pricing are independent of this repository. The research archive describes a particular workstation and software versions. Follow the current setup guide for installation.
