"""Audio-native Gemma backbone with a regression head for sparse, timed actions."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoProcessor

from .actions import empty_action
from .backbones import (
    MODEL as MODEL,
)
from .backbones import (
    MOE,
    checkpoint_config,
)
from .backbones import (
    REVISION as REVISION,
)
from .backbones import (
    weights as weights,
)
from .joint_actions import template_distribution, template_outputs

SCALE = np.array([25, 25, 60, 60, 90, 90, 0.025, 0.025, 0.025], np.float32)


def numeric(obs):
    age = np.asarray(obs["exposure"])
    plan = obs["plan"]
    return np.concatenate(
        [
            np.asarray(obs["state"]) / SCALE,
            (np.asarray(obs["poses"]) / SCALE).flatten(),
            np.where(age < 0, -1, np.minimum(6, obs["time"][0] - age) / 6),
            [obs["remaining"][0] / 2, plan["count"] / 4],
            (np.asarray(plan["target"]) * plan["axes"])[:, :7].flatten(),
            np.asarray(plan["seconds"]).flatten() / 2,
            [min(6, obs["time"][0] - obs["issued"][0]) / 6],
        ]
    ).astype(np.float32)


class Policy(nn.Module):
    def __init__(
        self,
        device,
        checkpoint=None,
        base=None,
        *,
        train_adapter=False,
        model=None,
        spatial=False,
    ):
        super().__init__()
        self.config = checkpoint_config(checkpoint, model)
        if spatial and not checkpoint:
            self.config["spatial"] = True
        packed = (
            os.getenv("LOOPY_GYM_PACKED_BASE") if self.config["model"] == MOE else None
        )
        if (
            self.config["model"] == MOE
            and torch.device(device).type == "mps"
            and not packed
        ):
            raise ValueError(
                "set LOOPY_GYM_PACKED_BASE to the packed 26B expert weights"
            )
        base = base or packed or weights(self.config["model"])
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(base)
        self.processor.tokenizer.padding_side = "left"
        self.external_audio = self.config["model"] == MOE
        self.register_buffer("templates", None)
        if packed:
            from .packed_experts import load

            backbone = load(Path(packed), self.device)
        else:
            backbone = AutoModel.from_pretrained(
                base,
                dtype=torch.bfloat16,
                attn_implementation="sdpa"
                if self.external_audio
                else {
                    "audio_config": "eager",
                    "text_config": "sdpa",
                    "vision_config": "sdpa",
                },
            )
            if (
                self.device.type == "mps"
                and self.config.get("map_per_layer_embedding_on_mac")
                and not train_adapter
            ):
                from .mapped_lookup import map_per_layer_embedding

                map_per_layer_embedding(backbone, base)
            backbone = backbone.to(self.device)
        if self.external_audio:
            from transformers import WhisperFeatureExtractor, WhisperModel

            speech_base = weights("openai/whisper-base.en")
            self.speech_processor = WhisperFeatureExtractor.from_pretrained(speech_base)
            self.speech_encoder = (
                WhisperModel.from_pretrained(speech_base).encoder.to(self.device).eval()
            )
            self.speech_encoder.requires_grad_(False)
        if checkpoint:
            self.backbone = PeftModel.from_pretrained(
                backbone, str(Path(checkpoint) / "adapter"), is_trainable=train_adapter
            )
        else:
            self.backbone = get_peft_model(
                backbone,
                LoraConfig(
                    r=8,
                    lora_alpha=16,
                    target_modules=r"language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
                ),
            )
        hidden = backbone.config.text_config.hidden_size
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.head = nn.Sequential(
            nn.Linear(hidden + 108, 256), nn.SiLU(), nn.Linear(256, 5 + 4 * 16)
        ).to(self.device)
        if checkpoint and self.config.get("joint_templates"):
            self.templates = torch.load(
                Path(checkpoint) / "templates.pt",
                weights_only=True,
                map_location=self.device,
            )
        self.conversation_head = None
        self.directive_head = None
        self.tilt_torso = None
        self.context_head = None
        self.trajectory_policy = None
        self.style_bank = None
        self.command_memory = None
        if checkpoint:
            self.head.load_state_dict(
                torch.load(
                    Path(checkpoint) / "head.pt",
                    map_location=self.device,
                    weights_only=True,
                )
            )
            path = Path(checkpoint) / "directive_head.pt"
            if path.is_file():
                self.directive_head = self.new_directive_head()
                self.directive_head.load_state_dict(
                    torch.load(path, map_location=self.device, weights_only=True)
                )
                calibration = Path(checkpoint) / "tilt_torso.json"
                if calibration.is_file():
                    self.tilt_torso = json.loads(calibration.read_text())
            path = Path(checkpoint) / "context_head.pt"
            if path.is_file():
                self.enable_context_head()
                self.context_head.load_state_dict(
                    torch.load(path, map_location=self.device, weights_only=True)
                )

            conv = Path(checkpoint) / "conversation.pt"
            if self.config.get("conversation") and not conv.is_file():
                raise ValueError("conversational checkpoint is missing its action head")
            if conv.exists():
                self.enable_conversation()
                self.conversation_head.load_state_dict(
                    torch.load(conv, map_location=self.device, weights_only=True)
                )
            if self.config.get("trajectory_policy"):
                from .trajectory_policy import TrajectoryPolicy

                self.trajectory_policy = TrajectoryPolicy.load(
                    Path(checkpoint) / "trajectory-policy.pt", self.device
                )
            if self.config.get("style_bank"):
                from .streaming_speech import CueReadout, PlaybackEncoder
                from .style_bank import StyleBank

                self.style_bank = StyleBank(Path(checkpoint))
                self.style_checkpoint = Path(checkpoint)
                self.playback_encoder = PlaybackEncoder(self.device)
                cue = torch.load(
                    Path(checkpoint) / "speech-cue.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                self.cue_readout = CueReadout(cue["width"])
                self.cue_readout.load_state_dict(cue["weights"])
                self.cue_readout.to(self.device)
                self.cue_threshold = cue["threshold"]
                self.cue_cuts = cue.get("cuts", False)
                self.delivery_readout = None
                word_weights = Path(checkpoint) / "playback-words.json"
                if word_weights.is_file():
                    from .playback_words import PlaybackWords

                    self.playback_words = PlaybackWords(word_weights, self.device)
                    speech_motor = Path(checkpoint) / "speech-motor"
                    if speech_motor.is_dir():
                        from .speech_motor import SpeechMotor

                        self.speech_motor = SpeechMotor(speech_motor, self)
                delivery = Path(checkpoint) / "delivery-readout.npz"
                if delivery.is_file():
                    from .delivery import DeliveryReadout

                    self.delivery_readout = DeliveryReadout(delivery)
            if self.config.get("command_memory"):
                from .command_policy import CommandMemory

                tilt_fit = self.tilt_torso if self.config.get("command_tilt_torso") else None
                if self.config.get("command_tilt_torso") and tilt_fit is None:
                    raise ValueError("Command tilt adaptation requires the trained torso fit")
                self.command_memory = CommandMemory(Path(checkpoint), self.device, tilt_torso=tilt_fit)

    def enable_conversation(self):
        self.config["conversation"] = True
        width = 2 * self.norm.normalized_shape[0] + 108 + 37
        if self.external_audio:
            width += 8 * self.speech_encoder.config.d_model
        self.conversation_head = nn.Sequential(
            nn.Linear(width, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 5 + 4 * 20),
        ).to(self.device)

    def conversation_features(self, observations, ablate=None):
        fused = self.features(observations, ablate)
        lang, _ = self.text_summary([o["instruction"] for o in observations])
        extra = []
        for o in observations:
            signals = []
            for key in ("audio", "own_audio"):
                audio = np.asarray(o.get(key, np.zeros(32000)), np.float32)
                blocks = np.array_split(audio, 8)
                signals.extend(
                    [float(np.log1p(100 * np.sqrt(np.mean(b * b)))) for b in blocks]
                )
            if ablate == "audio":
                signals = [0.0] * 16
            pending = np.asarray(o["plan"]["target"]) * o["plan"]["axes"]
            translations = (
                pending[:, 7:].flatten() if pending.shape[1] == 9 else np.zeros(8)
            )
            extra.append(
                [
                    *o.get("modes", [0.0, 0.5, 0.5]),
                    *o.get("coverage", [1.0] * 5),
                    *o.get("sound_direction", [0.0] * 4),
                    *signals,
                    float(o.get("preview", 0.0)),
                    *translations,
                ]
            )
        x = torch.tensor(extra, device=self.device, dtype=torch.float32)
        parts = [fused, lang, x]
        if self.external_audio:
            # Independent time pools retain ordering and source identity. Silence
            # padding beyond the available two seconds carries no future signal.
            pcm = [
                np.asarray(o.get(role, np.zeros(32000)), np.float32)
                for o in observations
                for role in ("audio", "own_audio")
            ]
            if ablate == "audio":
                pcm = [np.zeros_like(wave) for wave in pcm]
            mel = self.speech_processor(
                pcm, sampling_rate=16000, return_tensors="pt"
            ).input_features
            with torch.no_grad():
                encoded = self.speech_encoder(mel.to(self.device)).last_hidden_state[
                    :, :100
                ]
            parts.append(
                encoded.reshape(len(observations), 2, 4, 25, -1).mean(3).flatten(1)
            )
        return torch.cat(parts, dim=1)

    def enable_context_head(self):
        width = 2 * self.norm.normalized_shape[0] + 108 + self.head[-1].out_features
        self.context_head = nn.Sequential(
            nn.Linear(width + (4 if self.config["spatial"] else 0), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, self.head[-1].out_features),
        ).to(self.device)
        nn.init.zeros_(self.context_head[-1].bias)
        nn.init.zeros_(self.context_head[-1].weight)

    def new_directive_head(self):
        # The first logit selects the supplemental readout. The remaining logits
        # use exactly the same sparse waypoint representation as the original.
        width = (
            2 * self.norm.normalized_shape[0] + self.head[-1].out_features + len(SCALE)
        )
        return nn.Sequential(
            nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 1 + 5 + 4 * 16)
        ).to(self.device)

    def encode(self, observations, ablate=None):
        texts, images, audios, states = [], [], [], []
        for o in observations:
            frames = o["rgb"]
            if ablate == "vision":
                frames = np.zeros_like(frames)
            frame_images = [Image.fromarray(im) for im in frames]
            if "miniature" in o:
                card = Image.fromarray(o["miniature"]).resize((70, 80))
                frame_images[-1].paste(card, (0, 0))
            hud_caption = ""
            if "hud" in o and 0 <= float(o["hud_age"]) <= 1.5:
                hud = Image.fromarray(o["hud"])
                if ablate == "vision":
                    hud = Image.new("RGB", hud.size)
                frame_images.append(hud)
                hud_caption = (
                    f"The final image is a sensor dashboard from {float(o['hud_age']):.1f}s ago. "
                    "Its upper panel shows the camera and its lower panel shows body and sensor telemetry.\n"
                )
            images.append(frame_images)
            audios.append(
                np.zeros_like(o["audio"]) if ablate == "audio" else o["audio"]
            )
            audio_caption = "" if self.external_audio else self.processor.audio_token
            if (
                not self.external_audio
                and getattr(self, "conversation_head", None) is not None
            ):
                own = o.get("own_audio", np.zeros_like(o["audio"]))
                audios.append(np.zeros_like(own) if ablate == "audio" else own)
                audio_caption = (
                    " Room microphone: "
                    + self.processor.audio_token
                    + " Loopy playback: "
                    + self.processor.audio_token
                )
            texts.append(
                f"{o['system']}\n{o['instruction']} Affect: {o['affect']}.\n"
                + (f"Camera observation: {o['tracker_update']}\n" if o.get("tracker_update") and ablate != "vision" else "")
                + hud_caption
                + self.processor.image_token * len(frame_images)
                + audio_caption
                + " Next movement:"
            )
            states.append(numeric(o))
        inputs = self.processor(
            text=texts,
            images=images,
            **({} if self.external_audio else {"audio": audios}),
            images_kwargs={"max_soft_tokens": 70},
            text_kwargs={"padding": True},
            return_tensors="pt",
        )
        return inputs.to(self.device, dtype=torch.bfloat16), torch.from_numpy(
            np.stack(states)
        ).to(self.device)

    def features(self, observations, ablate=None):
        inputs, state = self.encode(observations, ablate)
        hidden = self.backbone(**inputs, use_cache=False).last_hidden_state
        return torch.cat([self.norm(hidden[:, -1].float()), state], dim=-1)

    def text_summary(self, texts):
        tokens = self.processor.tokenizer(
            texts,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        embeddings = self.norm(
            self.backbone.get_input_embeddings()(tokens.input_ids).float()
        )
        mask = tokens.attention_mask.unsqueeze(-1)
        language = self.norm((embeddings * mask).sum(1) / mask.sum(1).clamp_min(1))
        salient = self.norm(embeddings.masked_fill(~mask.bool(), -1e4).amax(1))
        return language, salient

    def directive_features(self, observations, fused, original_logits):
        # Preserve lexical distinctions after the six images and audio segment.
        language, salient = self.text_summary([o["instruction"] for o in observations])
        # Retain the multimodal prediction and give the readout the actual
        # nine-axis pose to learn torso compensation at a turned head position.
        hidden_size = self.norm.normalized_shape[0]
        current_pose = fused[:, hidden_size : hidden_size + len(SCALE)]
        return torch.cat(
            [language, salient, original_logits, 20 * current_pose], dim=-1
        )

    @staticmethod
    def unpack(raw):
        slots = raw[:, 5:].reshape(raw.shape[0], 4, -1)
        axes = (slots.shape[-1] - 2) // 2
        return (
            raw[:, :5],
            slots[:, :, :axes],
            slots[:, :, axes : 2 * axes].tanh(),
            slots[:, :, -2:].sigmoid(),
        )

    def base_logits(self, observations, fused):
        raw = self.head(fused)
        if self.context_head is not None:
            language, salient = self.text_summary(
                [f"{o['instruction']} Affect: {o['affect']}" for o in observations]
            )
            cue = (
                [o.get("sound_direction", [0.0] * 4) for o in observations]
                if self.config["spatial"]
                else None
            )
            raw = self.context_logits(fused, language, salient, raw, cue)
        return raw

    def conversation_outputs(self, features, observations=None, ablate=None):
        if self.style_bank is not None:
            from .expressive_policy import realize

            return realize(self, observations, features, ablate)
        if self.trajectory_policy is not None:
            return self.trajectory_policy(features)
        raw = self.conversation_head(features)
        if self.templates is not None:
            idx = template_distribution(raw, self.templates).mode
            return template_outputs(raw, self.templates, idx)
        return self.unpack(raw)

    def forward(self, observations, ablate=None):
        if self.style_bank is not None:
            from .expressive_policy import realize

            return realize(self, observations, ablate=ablate)
        if self.conversation_head is not None:
            return self.conversation_outputs(
                self.conversation_features(observations, ablate), observations, ablate
            )
        return self.legacy_outputs(observations, self.features(observations, ablate))

    def legacy_outputs(self, observations, fused):
        raw = self.base_logits(observations, fused)
        if self.directive_head is None:
            return self.unpack(raw)
        proposal = self.directive_head(
            self.directive_features(observations, fused, raw)
        )
        selected = proposal[:, :1] > 0
        count, masks, targets, times = self.unpack(
            torch.where(selected, proposal[:, 1:], raw)
        )
        if self.tilt_torso is not None:
            fit = self.tilt_torso
            yaw = targets.new_tensor(
                [o["state"][fit["input_index"]] for o in observations]
            )
            torso = (yaw * fit["slope"] + fit["intercept"]).clamp(*fit["range"])
            axis = fit["output_index"]
            targets = targets.clone()
            targets[:, 0, axis] = torch.where(
                selected[:, 0] & (masks[:, 0, axis] > 0), torso, targets[:, 0, axis]
            )
        return count, masks, targets, times

    def context_logits(self, fused, language, salient, raw, cue):
        features = [language, salient, 8 * fused[:, -108:], raw]
        if self.config["spatial"]:
            features.append(
                8 * torch.as_tensor(cue, dtype=raw.dtype, device=raw.device)
            )
        return raw + self.context_head(torch.cat(features, dim=1))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "backbone.json").write_text(json.dumps(self.config, indent=2) + "\n")
        if self.templates is not None:
            torch.save(self.templates.cpu(), path / "templates.pt")
        if self.trajectory_policy is not None:
            self.trajectory_policy.save(path / "trajectory-policy.pt")
        if (
            self.style_bank is not None
            and path.resolve() != self.style_checkpoint.resolve()
        ):
            import shutil

            for name in ("style-bank.json", "speech-cue.pt"):
                shutil.copyfile(self.style_checkpoint / name, path / name)
            if self.command_memory is not None:
                for name in ("command-readout.pt", "command-examples.json"):
                    shutil.copyfile(self.style_checkpoint / name, path / name)
                for name in ("slow-tilts.json", "tilt-language.pt"):
                    source = self.style_checkpoint / name
                    if source.is_file():
                        shutil.copyfile(source, path / name)
                    else:
                        (path / name).unlink(missing_ok=True)
        self.backbone.save_pretrained(path / "adapter")
        torch.save(self.head.state_dict(), path / "head.pt")
        if self.conversation_head is not None:
            torch.save(self.conversation_head.state_dict(), path / "conversation.pt")
        else:
            (path / "conversation.pt").unlink(missing_ok=True)
        context_weights = path / "context_head.pt"
        if self.context_head is not None:
            torch.save(self.context_head.state_dict(), context_weights)
        else:
            context_weights.unlink(missing_ok=True)
        directive_weights = path / "directive_head.pt"
        if self.directive_head is None:
            directive_weights.unlink(missing_ok=True)
        else:
            torch.save(self.directive_head.state_dict(), directive_weights)
        calibration = path / "tilt_torso.json"
        if self.tilt_torso is None:
            calibration.unlink(missing_ok=True)
        else:
            calibration.write_text(json.dumps(self.tilt_torso, indent=2))


def loss(outputs, actions):
    counts, masks, targets, times = outputs
    device = counts.device
    n, m, y, s = [
        torch.as_tensor(np.asarray([a[key] for a in actions]), device=device)
        for key in ("count", "axes", "target", "seconds")
    ]
    present = torch.arange(4, device=device)[None, :] < n[:, None]
    active = present[:, :, None] * m.bool()
    weighted = ((targets - y.float()).square() * active).sum() / active.sum().clamp_min(
        1
    )
    duration = ((times - s.float() / 2).square() * present[:, :, None]).sum() / (
        2 * present.sum()
    ).clamp_min(1)
    axes = (
        F.binary_cross_entropy_with_logits(masks, m.float(), reduction="none")
        * present[:, :, None]
    ).sum() / (m.shape[-1] * present.sum()).clamp_min(1)
    return F.cross_entropy(counts, n.long()) + axes + 8 * weighted + 4 * duration


def actions_from(outputs):
    counts, masks, targets, times = [x.detach().float().cpu().numpy() for x in outputs]
    if not all(np.isfinite(array).all() for array in (counts, masks, targets, times)):
        raise ValueError("body policy produced nonfinite outputs")
    actions = []
    for count, mask, target, seconds in zip(counts, masks, targets, times, strict=True):
        n = int(count.argmax())
        action = empty_action(mask.shape[-1])
        action["count"] = n
        if n:
            axes = mask[:n] > 0
            for i in range(n):
                if not axes[i].any():
                    axes[i, mask[i].argmax()] = True
            action["axes"][:n] = axes
            action["target"][:n] = target[:n] * axes
            # Work in 25 Hz units, reserving one travel tick per waypoint.
            extra = np.maximum(0, np.rint(seconds[:n] * 50) - np.array([[1, 0]]))
            extra = np.floor(extra * min(1.0, (50 - n) / max(1.0, extra.sum())))
            action["seconds"][:n] = (extra + np.array([[1, 0]])) / 25
        actions.append(action)
    return actions


@torch.inference_mode()
def predict(policy, observations, ablate=None):
    words = getattr(policy, "playback_words", None)
    if words is None or ablate == "audio":
        return actions_from(policy(observations, ablate))
    # A finished transcript owns the corresponding PCM tail. Keep ambient
    # inputs available while preventing a second gesture on the same words.
    observations = [
        dict(o, own_audio=np.zeros_like(o["own_audio"]), preview=0.0)
        if o.get("playback_words_tail")
        else o
        for o in observations
    ]
    actions = [words.action(policy, o) for o in observations]
    remaining = [i for i, a in enumerate(actions) if a is None]
    if remaining:
        regular = actions_from(policy([observations[i] for i in remaining], ablate))
        for i, action in zip(remaining, regular, strict=True):
            actions[i] = action
    return actions
