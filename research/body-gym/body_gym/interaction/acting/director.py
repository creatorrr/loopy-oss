"""Optional multi-task speech readout. No second language model or motor writer."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from body_gym.speech_stance import stance_features
from loopy.motion.speech_motion import QUOTED, directed_plan

INTENTS = (
    "wait",
    "nod",
    "shake",
    "uncertain",
    "delivery-curiosity",
    "delivery-pleased",
    "delivery-disappointment",
)
VOICE = ("narrator", "quotation", "double-take")


class Director(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.stem = nn.Sequential(
            nn.LayerNorm(7680),
            nn.Dropout(0.12),
            nn.Linear(7680, 144),
            nn.GELU(),
            nn.LayerNorm(144),
        )
        self.out = nn.Linear(144, 17)
        self.uses_handoff = False
        self.clause_only = False
        self.ending = False
        self.align_end = False
        if path is not None:
            with np.load(Path(path), allow_pickle=False) as package:
                version = package["version"].item()
                if version == 2:
                    self.uses_handoff = True
                    for key, shape in (
                        ("center", (7680,)),
                        ("opinion", (7680,)),
                        ("intercept", (1,)),
                        ("alpha", ()),
                        ("cutoff", ()),
                    ):
                        value = package[key]
                        if value.shape != shape or not np.isfinite(value).all():
                            raise ValueError("Invalid handoff weights")
                        self.register_buffer(
                            key, torch.as_tensor(value, dtype=torch.float32)
                        )
                    if not (0 <= self.alpha <= 1 and 0 <= self.cutoff <= 1):
                        raise ValueError("Invalid handoff threshold")
                elif version in (3, 4, 5):
                    self.ending = version >= 4
                    self.align_end = version == 5
                    self.uses_handoff = True
                    self.clause_only = True
                    for key, shape in (
                        ("answer_weight", (7, 7680)),
                        ("answer_bias", (7,)),
                        ("answer_center", (7680,)),
                    ):
                        value = package[key]
                        if value.shape != shape or not np.isfinite(value).all():
                            raise ValueError("Invalid response weights")
                        self.register_buffer(
                            key, torch.as_tensor(value, dtype=torch.float32)
                        )
                elif version != 1:
                    raise ValueError("Unknown director checkpoint")
                state = {
                    k: torch.from_numpy(package[k])
                    for k in package.files
                    if k != "version"
                }
                if not all(torch.isfinite(v).all() for v in state.values()):
                    raise ValueError("Nonfinite speech director")
                self.load_state_dict(state, strict=True)
            self.eval()

    def forward(self, x):
        return self.out(self.stem(x)).split((7, 3, 7), dim=-1)

    def new_clause(self, obs):
        return (
            self.clause_only
            and obs.get("playback_previous_gesture") in QUOTED
            and bool(obs.get("playback_phrase"))
        )

    def recent_word(self, obs):
        """A final word mark may land after the last strongly voiced sound."""
        return (
            self.ending
            and self.new_clause(obs)
            and obs.get("playback_turn")
            and not obs.get("playback_gesture_done")
            and float(obs.get("remaining", [0.0])[0]) <= 0.06
            and not obs.get("playback_words_tail")
            and 0 <= obs.get("playback_words_age", 1.0) <= 0.25
            and len(obs.get("playback_words", "").split()) >= 2
        )

    def lookback(self, obs):
        """Look back from the word clock, independent of polling phase."""
        if not self.recent_word(obs):
            return 3200
        return 8000 + (
            round(16000 * obs["playback_words_age"]) if self.align_end else 0
        )

    def apply_to_speech(self, observation, scores, original):
        from body_gym.actions import empty_action
        from loopy.motion.body import Pose

        previous = observation.get("playback_previous_gesture")
        # A portrayal can leave the speaker free to answer in the next clause.
        if previous and (previous not in QUOTED or self.uses_handoff):
            original = (empty_action(9), "plain")
        known = original[1] if original and original[0]["count"] else None
        name = proposal(observation, scores, known)
        if name:
            action = directed_plan(name, Pose(*observation["state"]))
            if action is not None:
                return action, name
        return original

    def read(self, sequence, mask, *, clause=False):
        x = stance_features(sequence, mask).flatten(1)
        scores = self(x)
        if self.clause_only:
            if not clause:
                return probabilities(scores)[0]
            z = torch.nn.functional.normalize(x - self.answer_center, dim=1)
            intent = (z @ self.answer_weight.T + self.answer_bias).softmax(dim=1)
            gate = intent.argmax(dim=1) != 0
            return (
                torch.cat(
                    [
                        intent,
                        scores[1].softmax(1),
                        scores[2].softmax(1),
                        gate.float().unsqueeze(1),
                    ],
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()[0]
            )
        if self.uses_handoff:
            z = torch.nn.functional.normalize(x - self.center, dim=1)
            p = torch.sigmoid(z @ self.opinion + self.intercept)
            gate = p * self.alpha + (1 - scores[0].softmax(dim=1)[:, 0]) * (
                1 - self.alpha
            )
            return (
                torch.cat(
                    [
                        *(s.softmax(dim=1) for s in scores),
                        (gate >= self.cutoff).float().unsqueeze(1),
                    ],
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()[0]
            )
        return probabilities(scores)[0]


def probabilities(scores):
    return torch.cat([s.softmax(dim=1) for s in scores], dim=1).detach().cpu().numpy()


def pick(probs):
    j = int(np.argmax(probs))
    return j, float(probs[j])


def proposal(obs, scores, original=None):
    """An accepted new accent owns only its own phrase. Avoid repeating the last move."""
    words = obs["playback_words"].strip()
    prior = obs.get("playback_previous_gesture", "")
    context = obs.get("playback_prior_words", "").strip()
    if (
        not words
        or obs.get("playback_gesture_done")
        or obs.get("playback_words_tail")
        or obs.get("remaining", [0.0])[0] > 0.06
        or "celebration_phase" in obs
        or not obs.get("playback_turn")
        or obs.get("playback_phrase") is None
    ):
        return None
    y, confidence = pick(scores[:7])
    voice, v = pick(scores[7:10])
    tone, m = pick(scores[10:17])
    count = len(words.split())
    if voice == 2 and v >= 0.78 and context and count >= 2 and prior != "double-take":
        return "double-take"
    if voice == 1 and v >= 0.84 and count >= 2 and not prior:
        if m >= 0.54:
            return {
                3: "quotation-doubt",
                4: "quotation-question",
                5: "quotation-elated",
            }.get(tone, "quotation")
        return "quotation"
    if prior in QUOTED and len(scores) == 18:
        if not scores[17] or count < 2 or voice == 1:
            return None
        # The old binary gate or the new clause classifier identified an
        # opinion. Select its type among the non-neutral alternatives.
        y = int(np.argmax(scores[1:7])) + 1
        return (
            "",
            "answer-yes",
            "answer-no",
            "uncertain-aside",
            "wonder",
            "bright",
            "disappointed",
        )[y]
    if original or voice != 0 or not y or v < 0.72:
        return None
    if prior and prior not in QUOTED:
        return None
    if prior in QUOTED and count < 3:
        return None
    if count < 3 and not words.endswith((".", "?", "!")):
        return None
    if confidence < (0.81 if prior in QUOTED else 0.91):
        return None
    return (
        "",
        "answer-yes",
        "answer-no",
        "uncertain-aside",
        "wonder",
        "bright",
        "disappointed",
    )[y]
