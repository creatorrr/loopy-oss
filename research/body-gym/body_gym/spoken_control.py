"""Read a completed microphone transcript with the resident System 1 backbone."""

import numpy as np
import torch


LABELS = ("none", "hold", "release")


@torch.inference_mode()
def language_features(policy, texts):
    tokenizer = policy.processor.tokenizer
    prompts = []
    for text in texts:
        question = (
            "A tabletop robot hears the following words on its microphone. Decide whether "
            "the person is actually asking this robot to stay physically still right now, "
            "expressly releasing it to move again, or saying something else. Pay attention "
            "to who is being addressed, quotations, negation, conditions and corrections.\n"
            f"Microphone transcript:\n{text}\nEnd transcript.\n"
            "A. Something else or ambiguous\nB. Hold still now\nC. Free to move again now\nAnswer A, B or C."
        )
        prompts.append(tokenizer.apply_chat_template(
            [dict(role="user", content=question)], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        ))
    encoded = tokenizer(prompts, padding=True, return_tensors="pt").to(policy.device)
    hidden = policy.backbone(**encoded, use_cache=False).last_hidden_state[:, -1].float()
    return torch.nn.functional.normalize(hidden, dim=-1).cpu().numpy()


class SpokenControl:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.coef = data["coef"]
            self.bias = data["bias"]
            self.margin = data["margin"]

    def classify(self, policy, text):
        if not isinstance(text, str) or not 0 < len(text) <= 1024:
            return "none"
        scores = language_features(policy, [text])[0] @ self.coef.T + self.bias
        if not np.isfinite(scores).all():
            return "none"
        best, second = np.argsort(scores)[-2:][::-1]
        return LABELS[best] if scores[best] - scores[second] >= self.margin[best] else "none"
