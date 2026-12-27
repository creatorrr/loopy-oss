"""The network is causal, trains toward any acceptable answer, and runs identically without torch."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from body_gym.v70 import mind as M  # noqa: E402
from body_gym.v70.contract import MAX_TRACKS, PHASES, SKILLS  # noqa: E402


def inputs(b=2, t=30, seed=0):
    r = np.random.default_rng(seed)
    tracks = r.normal(size=(b, t, MAX_TRACKS, M.TRACK)).astype(np.float32)
    tracks[..., 0] = r.random((b, t, MAX_TRACKS)) < 0.5
    return [torch.from_numpy(a.astype(np.float32)) for a in (r.normal(size=(b, t, 4 * M.HEAR)), tracks, r.normal(size=(b, t, M.SELF)), r.normal(size=(b, t, M.SLOW + 2)))]


def test_the_future_cannot_change_the_present():
    net, x = M.network().eval(), inputs()
    y = [a.clone() for a in x]
    for a in y:
        a[:, 15:] = 9.0
    y[1][:, 15:, :, 0] = 1
    with torch.no_grad():
        a, b = net(*x)[0], net(*y)[0]
    assert all(torch.equal(a[k][:, :15], b[k][:, :15]) for k in a)


def test_numpy_runner_matches_torch(tmp_path):
    net, x = M.network().eval(), inputs(1, 40)
    M.export(net, tmp_path / "m.npz")
    run = M.Runner(tmp_path / "m.npz")
    with torch.no_grad():
        want = net(*x)[0]
    for t in range(40):
        got = run.step(*(a[0, t].numpy() for a in x))
        for k, v in got.items():
            np.testing.assert_allclose(v, want[k][0, t].numpy(), atol=2e-3, rtol=1e-3)


def test_learning_either_acceptable_answer_and_avoiding_the_forbidden_one():
    torch.manual_seed(0)
    net, x = M.network(), inputs(4, 20)
    start, look, tilt, nod = PHASES.index("start"), SKILLS.index("look"), SKILLS.index("tilt"), SKILLS.index("nod")
    accept = torch.full((4, 20, 3, 4), -1)
    accept[:, :, 0] = torch.tensor([start, look, M.SOUND, 1])
    accept[:, :, 1] = torch.tensor([start, tilt, M.SOUND, 1])
    forbid = torch.zeros(4, 20, len(SKILLS))
    forbid[..., nod] = 1
    b = dict(accept=accept, weight=torch.tensor([0.6, 0.4, 0]).expand(4, 20, 3), shape=torch.full((4, 20, 3, 3), 0.5), forbid=forbid,
             kind=torch.full((4, 20), 3), use=torch.ones(4, 20))
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    for _ in range(80):
        value, _ = M.loss(net(*x)[0], b)
        opt.zero_grad()
        value.backward()
        opt.step()
    p = net(*x)[0]["skill"].softmax(-1).mean((0, 1))
    assert p[look] + p[tilt] > 0.95 and p[tilt] > 0.15 and p[nod] < 0.01


def test_quiet_life_survives_at_the_rate_of_the_rules():
    """The rules start something of their own at 0.47 of the quiet moments they consider, one every four seconds."""
    def starts(go, seconds=2000, seed=0):
        out, decide = {k: np.zeros(n) for k, n in M.HEADS.items()}, M.Decider(seed=seed)
        out["phase"][:] = -30
        out["phase"][PHASES.index("wait")], out["phase"][PHASES.index("start")] = np.log(1 - go), np.log(go)
        moved = np.array([decide(out)["phase"] == "start" for _ in range(round(seconds / 0.08))])
        return moved.sum() / (seconds / 4)

    assert 0.4 < starts(0.47) < 0.54 and starts(0.02) < 0.05
    out, decide = {k: np.zeros(n) for k, n in M.HEADS.items()}, M.Decider(seed=1)
    out["phase"][PHASES.index("start")] = 1.6  # just over even odds, so something is happening
    assert decide(out)["phase"] == "start"


def test_a_decision_to_move_never_falls_back_to_a_stock_gesture():
    out = {k: np.zeros(n) for k, n in M.HEADS.items()}
    out["phase"][PHASES.index("start")] = 20
    out["skill"][:] = -20
    out["skill"][SKILLS.index("still")], out["skill"][SKILLS.index("giggle")] = 9, 2
    assert {M.Decider(seed=i)(out)["skill"] for i in range(20)} == {"giggle"}


def test_size_keeps_the_spread_it_was_taught():
    torch.manual_seed(0)
    net, x = M.network(), inputs(8, 20)
    accept = torch.full((8, 20, 1, 4), -1)
    accept[:, :, 0] = torch.tensor([PHASES.index("start"), SKILLS.index("look"), M.SOUND, 1])
    size = torch.rand(8, 20, 1, 1) * 0.6 + 0.3  # nothing in the input explains it
    b = dict(accept=accept, weight=torch.ones(8, 20, 1), shape=torch.cat([size, size, size], -1), forbid=torch.zeros(8, 20, len(SKILLS)),
             kind=torch.full((8, 20), 3), use=torch.ones(8, 20))
    opt = torch.optim.AdamW(net.out.parameters(), 3e-3)
    for _ in range(60):
        value, _ = M.loss(net(*x)[0], b)
        opt.zero_grad()
        value.backward()
        opt.step()
    out = {k: v[0, 0].detach().numpy() for k, v in net(*x)[0].items()}
    drawn = [M.Decider(seed=i)(out)["intensity"] for i in range(200)]
    assert 0.1 < np.std(drawn) < 0.25 and 0.45 < np.mean(drawn) < 0.75
