import unittest
from types import SimpleNamespace

import torch
from body_gym.actions import empty_action
from body_gym.joint_actions import catalog, template_distribution, template_outputs
from body_gym.packed_experts import RoutedExperts, pack, unpack
from body_gym.speech_ppo import advantage, decision
from torch.nn import functional as F


class JointActionsTest(unittest.TestCase):
    def test_log_probability_and_inactive_joints(self):
        move = empty_action(9)
        move["count"] = 1
        move["axes"][0, 2] = 1
        table = catalog([move, empty_action(9)])
        raw = torch.zeros(3, 85, requires_grad=True)
        index = torch.tensor([1, 0, 1])
        _, z, lp, _ = decision(raw, table, index)
        delta = z.clone()
        delta[:, 2:, 2:] += 3
        self.assertTrue(torch.equal(lp, decision(raw, table, index, delta)[2]))
        lp.sum().backward()
        self.assertTrue(raw.grad.isfinite().all())
        self.assertEqual(template_outputs(raw, table, index)[1][0, 0].gt(0).sum(), 1)
        self.assertTrue(
            torch.allclose(
                template_distribution(raw, table).probs, torch.full((3, 2), 0.5)
            )
        )

    def test_episode_boundary_blocks_bootstrap(self):
        reward = torch.tensor([[0.0], [1.0], [0.0]])
        done = torch.tensor([[0.0], [1.0], [0.0]])
        estimates = advantage(
            reward, done, torch.zeros_like(reward), torch.tensor([2.0])
        )
        self.assertEqual(estimates[1].item(), 1.0)
        self.assertAlmostEqual(estimates[2].item(), 1.98, places=5)

    def test_packed_experts_retain_routing_and_projection(self):
        torch.manual_seed(412)
        w = torch.randn(3, 64, 32, dtype=torch.bfloat16) * 0.1
        down = torch.randn(3, 32, 32, dtype=torch.bfloat16) * 0.1
        original = SimpleNamespace(gate_up_proj=w, down_proj=down, act_fn=F.silu)
        module = RoutedExperts(original, encode=True)
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1], [0, 2], [2, 1], [1, 2]])
        scales = torch.tensor([[0.8, 0.2]] * 4, dtype=torch.bfloat16)
        expected = torch.zeros_like(x)
        for row, (h, experts) in enumerate(zip(x, ids, strict=True)):
            for slot, expert in enumerate(experts):
                a, b = F.linear(h, w[expert]).chunk(2)
                expected[row] += scales[row, slot] * F.linear(
                    F.silu(a) * b, down[expert]
                )
        got = module(x, ids, scales)
        self.assertGreater(
            F.cosine_similarity(
                expected.float().flatten(), got.float().flatten(), dim=0
            ),
            0.96,
        )
        bits, sc = pack(w)
        self.assertEqual(bits.numel() * 2, w.numel())
        self.assertEqual(unpack(bits, sc).shape, w.shape)
