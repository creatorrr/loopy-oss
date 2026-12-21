"""Action templates preserve count and joint participation during policy exploration."""

import torch
from torch.nn import functional as F


def catalog(actions):
    patterns = {
        (int(a["count"]), tuple(bool(v) for row in a["axes"] for v in row))
        for a in actions
    }
    return torch.tensor([[n, *mask] for n, mask in sorted(patterns)], dtype=torch.int16)


def template_distribution(raw, table):
    counts = table[:, 0].long()
    masks = table[:, 1:].reshape(-1, 4, 9).float()
    present = (torch.arange(4, device=raw.device)[None, :] < counts[:, None]).float()
    logits = raw[:, 5:].reshape(-1, 4, 20)[:, :, :9]
    match = torch.einsum(
        "bsj,tsj->bt", logits, masks * present[:, :, None]
    ) - torch.einsum("bs,ts->bt", F.softplus(logits).sum(-1), present)
    # Normalize mask choices within each count. Counts with more possible
    # joint combinations must not gain probability from their cardinality.
    conditional = match.clone()
    supported = counts.unique()
    for n in supported:
        subset = counts == n
        conditional[:, subset] = match[:, subset].log_softmax(-1)
    return torch.distributions.Categorical(logits=raw[:, :5][:, counts] + conditional)


def template_outputs(raw, table, index, continuous=None):
    rows = table[index]
    n = rows[:, 0].long()
    masks = rows[:, 1:].reshape(-1, 4, 9).float()
    slots = raw[:, 5:].reshape(-1, 4, 20)
    values = slots[:, :, 9:] if continuous is None else continuous
    return (
        F.one_hot(n, 5).float(),
        2 * masks - 1,
        values[:, :, :9].tanh(),
        values[:, :, 9:].sigmoid(),
    )
