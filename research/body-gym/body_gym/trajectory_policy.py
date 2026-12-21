"""Learn to choose complete demonstrated movements, including their timing."""

import torch
from torch import nn
from torch.nn import functional as F


class TrajectoryPolicy(nn.Module):
    def __init__(self, width, count, hidden):
        super().__init__()
        self.hidden = hidden
        self.readout = nn.Sequential(
            nn.Linear(width, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(256, count + 1),
        )
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.register_buffer("counts", torch.ones(count, dtype=torch.long))
        self.register_buffer("masks", torch.zeros(count, 4, 9))
        self.register_buffer("targets", torch.zeros(count, 4, 9))
        self.register_buffer("seconds", torch.zeros(count, 4, 2))
        self.register_buffer("origins", torch.zeros(count, 9))
        self.register_buffer("slopes", torch.zeros(count, 4, 9))
        # Policy.numeric normalizes in Pose order. Actions use the public goal order.
        from loopy.motion.pose_goals import ConversationalGoals

        from .conversation_contract import FACTOR, FIELD
        from .policy import SCALE

        self.register_buffer("order", torch.as_tensor(FIELD, dtype=torch.long))
        self.register_buffer(
            "factor",
            torch.tensor(
                SCALE[FIELD] * FACTOR / list(ConversationalGoals.limits.values()),
                dtype=torch.float32,
            ),
        )

    def pose(self, x):
        return x[:, self.hidden : self.hidden + 9][:, self.order] * self.factor

    def logits(self, x):
        return self.readout(((x - self.mean) / self.scale).clamp(-8, 8))

    def forward(self, x):
        return self.decode(x, self.logits(x))

    def decode(self, x, logits):
        chosen = logits[:, 1:].argmax(1)
        n = torch.where(logits[:, 0] > 0, self.counts[chosen], 0)
        delta = self.pose(x) - self.origins[chosen]
        target = self.targets[chosen] + delta[:, None, :] * self.slopes[chosen]
        return (
            F.one_hot(n, 5).float(),
            self.masks[chosen] * 2 - 1,
            target.clamp(-1, 1),
            self.seconds[chosen] / 2,
        )

    @classmethod
    def load(cls, path, device):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(saved["width"], saved["count"], saved["hidden"])
        obj.load_state_dict(saved["weights"])
        return obj.to(device)

    def save(self, path):
        torch.save(
            dict(
                width=self.mean.numel(),
                count=self.counts.numel(),
                hidden=self.hidden,
                weights=self.state_dict(),
            ),
            path,
        )
