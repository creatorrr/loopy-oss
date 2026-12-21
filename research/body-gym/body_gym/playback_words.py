"""A fitted readout on the words available during Loopy's own audio playback."""

import json
import re
from collections import Counter

import numpy as np

from .actions import empty_action
from .conversation_contract import fresh_directive
from .streaming_speech import audible_prefix
from .style_bank import SEMANTIC, action_key


def beat_features(wave, age):
    """A causal description of pauses near a predicted sentence boundary."""
    samples = np.asarray(wave[-32000:], np.float32)
    frames = np.pad(samples, (32000 - len(samples), 0)).reshape(-1, 320)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    quiet = rms < max(0.004, np.quantile(rms, 0.90) * 0.09)
    edges = np.diff(np.r_[False, quiet, False].astype(int))
    starts, stops = np.where(edges == 1)[0], np.where(edges == -1)[0]
    since = (len(quiet) - stops) * 0.02
    length = (stops - starts) * 0.02
    values = [min(age, 2.0), float(quiet[-3:].mean())]
    for duration in (0.10, 0.20, 0.32):
        # Ignore the leading silence at turn onset and an unfinished pause.
        eligible = (starts > 0) & (since >= 0.04) & (length >= duration)
        near = since[eligible & (since < age + 0.50)]
        values.extend(
            (float(bool(len(near))), min(1.5, float(near.min())) if len(near) else 0.0)
        )
    return values


class PlaybackWords:
    def __init__(self, path, device="cpu"):
        data = json.loads(path.read_bytes())
        self.vocabulary = data["vocabulary"]
        self.idf = np.asarray(data["idf"])
        self.weights = np.asarray(data["weights"])
        self.bias = np.asarray(data["bias"])
        self.threshold = data["threshold"]
        self.classes = data["classes"]
        beat_path = path.with_name("speech-beats.json")
        self.beat = json.loads(beat_path.read_bytes()) if beat_path.is_file() else None
        self.semantic = None
        self.classifier = None
        self.disappointment_weights = None
        self.disappointment_threshold = 0.0
        classifier_path = path.with_name("speech-classifier")
        semantic_path = path.with_name("word-semantics.npy")
        if classifier_path.is_dir():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            evidence = json.loads((classifier_path / "evidence.json").read_bytes())
            self.threshold = evidence["threshold"]
            gate = evidence.get("disappointment_evidence", {})
            self.disappointment_threshold = gate.get("minimum", 0.0)
            if "weights" in gate:
                import torch

                self.disappointment_weights = torch.tensor(
                    gate["weights"], device=device
                )
                self.disappointment_cutoff = gate["cutoff"] - gate["bias"]
            self.tokenizer = AutoTokenizer.from_pretrained(
                classifier_path, local_files_only=True
            )
            self.classifier = (
                AutoModelForSequenceClassification.from_pretrained(
                    classifier_path, local_files_only=True
                )
                .to(device)
                .eval()
            )
        elif semantic_path.is_file():
            from transformers import AutoModel, AutoTokenizer

            encoder_path = path.with_name("word-encoder")
            self.tokenizer = AutoTokenizer.from_pretrained(
                encoder_path, local_files_only=True
            )
            self.encoder = (
                AutoModel.from_pretrained(encoder_path, local_files_only=True)
                .to(device)
                .eval()
            )
            self.semantic = np.load(semantic_path)
        self.audio = None
        acoustic_path = path.with_name("marked-speech.npz")
        if acoustic_path.is_file():
            with np.load(acoustic_path) as f:
                self.audio = {key: f[key] for key in f.files}

    def classify(self, text):
        if self.classifier is not None:
            import torch

            inputs = self.tokenizer(
                text, truncation=True, max_length=72, return_tensors="pt"
            ).to(self.classifier.device)
            with torch.inference_mode():
                result = self.classifier(
                    **inputs,
                    output_hidden_states=self.disappointment_weights is not None,
                )
                probabilities = result.logits[0].float().softmax(0)
                probability, index = probabilities.max(0)
            if probability.item() < self.threshold:
                return None
            label = self.classifier.config.id2label[index.item()]
            if (
                label == "disappointment"
                and probability.item() < self.disappointment_threshold
            ):
                return None
            if label == "disappointment" and self.disappointment_weights is not None:
                state = torch.nn.functional.normalize(
                    result.hidden_states[-1][0, 0].float(), dim=0
                )
                if (
                    torch.dot(state, self.disappointment_weights).item()
                    < self.disappointment_cutoff
                ):
                    return None
            return {
                "yes": "nod",
                "no": "shake",
                "unsure": "uncertain",
                "delight": "delivery-delight",
                "curiosity": "delivery-curiosity",
                "disappointment": "delivery-disappointment",
            }.get(label, "plain")
        words = re.findall(r"(?u)\b\w\w+\b", text.lower())
        tokens = words + [a + " " + b for a, b in zip(words, words[1:], strict=False)]
        counts = Counter(self.vocabulary[t] for t in tokens if t in self.vocabulary)
        if not counts and self.semantic is None:
            return None
        logits = self.bias.copy()
        if counts:
            indices = list(counts)
            values = (1 + np.log(list(counts.values()))) * self.idf[indices]
            logits += self.weights[:, indices] @ (values / np.linalg.norm(values))
        if self.semantic is not None:
            import torch

            inputs = self.tokenizer(
                text, truncation=True, max_length=96, return_tensors="pt"
            ).to(self.encoder.device)
            with torch.inference_mode():
                state = self.encoder(**inputs).last_hidden_state[0].mean(0)
                vector = (
                    torch.nn.functional.normalize(state, dim=0).float().cpu().numpy()
                )
            logits += self.semantic @ vector
        probabilities = np.exp(logits - logits.max())
        k = int(logits.argmax())
        return (
            self.classes[k]
            if probabilities[k] / probabilities.sum() >= self.threshold
            else None
        )

    def action(self, policy, o):
        turn = o.get("playback_turn")
        if not turn and not o.get("playback_words_tail"):
            return None
        bank = policy.style_bank
        from .expressive_policy import state_performance

        request = bank.request(o["instruction"])
        if request != "release" or (
            o.get("system2_first_observation") and state_performance(bank, o, request)
        ):
            return None
        overlap = getattr(bank, "speaker_overlap", None)
        if turn and overlap is not None and overlap.present(o):
            from .speaker_attention import attend

            attention = attend(bank, o)
            if attention is not None:
                return attention
        if o.get("playback_words_tail"):
            # Let the active performance settle while its final syllables
            # remain in the PCM history. New sounds or System 2 can interrupt.
            direction = o.get("sound_direction", (0, 0, 0, 0))
            if (
                fresh_directive(o)
                or all(direction[:2])
                or (
                    bank.room_sound is not None
                    and bank.room_sound.cue(o["audio"]) is not None
                )
            ):
                return None
            return empty_action(9)
        if not o.get("playback_words") and self.audio is None:
            return None
        motor = getattr(policy, "speech_motor", None)
        director = getattr(motor, "director", None)
        wave = audible_prefix(o)
        # A new word can arrive as the speaker trails off. Only an eligible
        # reply after a portrayal can use this extra audible history.
        span = director.lookback(o) if director is not None else 3200
        if np.max(np.abs(wave[-span:]), initial=0) <= 0.008:
            return empty_action(9) if o.get("playback_words") else None
        empty = empty_action(9)
        if o.get("playback_gesture_done") or o.get("playback_turn_age", 0) < 0.38:
            return empty
        free = (
            motor is not None
            and o.get("playback_words")
            and (not o.get("playback_previous_gesture") or director is not None)
            and float(o["remaining"][0]) <= 0.06
        )
        evidence_only = False
        if o.get("playback_phrase", 0):
            age = o["playback_phrase_age"]
            if self.beat is None:
                early = age < 0.20
            else:
                features = beat_features(wave, age)
                early = (
                    np.dot(self.beat["weights"], features) + self.beat["bias"]
                    < self.beat["cutoff"]
                )
            if early:
                # The first audible evidence can arrive with the next clause.
                # A fitted pause is still required between successive gestures.
                if not (
                    free
                    and getattr(
                        getattr(motor, "epistemic", None), "first_across_clauses", False
                    )
                ):
                    return empty
                evidence_only = True
        if (
            motor is not None
            and o.get("playback_words")
            and (
                not o.get("playback_phrase")
                or getattr(motor, "commit", None) is not None
                or getattr(motor, "positive_delivery", None) is not None
                or getattr(motor, "epistemic", None) is not None
            )
            and free
        ):
            if evidence_only:
                proposal = motor.propose(policy, o, evidence_only=True)
                if proposal is None:
                    return empty
            else:
                proposal = motor.propose(policy, o)
            if proposal is not None:
                action, gesture = proposal
                return self.mark(action, turn, o, gesture)
        if o.get("playback_words"):
            kind = self.classify(o["playback_words"])
        else:
            from .delivery import prosody

            encoding = policy.playback_encoder([wave])[0].float().cpu().numpy()
            features = np.concatenate((encoding, prosody(wave)))
            x = np.clip((features - self.audio["mean"]) / self.audio["scale"], -6, 6)
            logits = x @ self.audio["coef"] + self.audio["bias"]
            p = np.exp(logits - logits.max())
            k = int(logits.argmax())
            kind = (
                self.classes[k] if p[k] / p.sum() >= self.audio["threshold"] else None
            )
        if kind is None or kind == "plain":
            return empty
        if kind == o.get("playback_previous_gesture"):
            return empty
        gesture = kind
        if float(o["remaining"][0]) > 0.06:
            if kind not in SEMANTIC or (
                action_key(o["plan"]) not in bank.delivery_plans
                and not (motor is not None and motor.owns(turn, o["plan"]))
            ):
                return empty
            if kind == "uncertain" and "recover-uncertain" in bank.groups:
                kind = "recover-uncertain"
        elif kind == "uncertain" and "spoken-uncertain" in bank.groups:
            kind = "spoken-uncertain"
        if bank.language is not None:
            style = bank.language.resolve(policy, [o["system"]])[0]
            o = dict(o, performance_style=style)
        if o.get("playback_previous_gesture") and "phrase-" + kind in bank.groups:
            action = bank.phrase_action(kind, o)
        elif o.get("playback_previous_gesture") and "reply-" + kind in bank.groups:
            action = bank.action("reply-" + kind, o)
        else:
            action = bank.action(kind, o)
        return self.mark(action, turn, o, gesture)

    @staticmethod
    def mark(action, turn, o, gesture):
        if action["count"]:
            action["playback_turn"] = turn
            if "playback_phrase" in o:
                action.update(
                    playback_phrase=o["playback_phrase"], playback_gesture=gesture
                )
        return action
