import os
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
from body_gym.actions import empty_action
from body_gym.conversation import RATE, sound_window, specification
from body_gym.conversation_sources import LINES, SPLITS, phrases


class ConversationTest(unittest.TestCase):
    def test_group_and_wording_splits(self):
        counts = {key: 0 for key in SPLITS}
        for group in range(192):
            variants = [specification(group, i) for i in range(4)]
            for key in ("split", "room", "perch", "phase", "preview", "duration"):
                self.assertEqual(len({v[key] for v in variants}), 1)
            counts[variants[0]["split"]] += 1
        self.assertEqual(list(counts.values()), [144, 24, 24])
        train = {line for act in LINES for line in phrases("train", act)}
        self.assertFalse(
            any(
                line in train
                for split in SPLITS[1:]
                for act in LINES
                for line in phrases(split, act)
            )
        )

    def test_audio_windows_are_causal_and_left_padded(self):
        audio = np.zeros(4 * RATE, np.float32)
        audio[RATE] = 1
        self.assertFalse(sound_window(audio, RATE).any())
        self.assertEqual(sound_window(audio, RATE + 1)[-1], 1)
        self.assertFalse(sound_window(audio, 4 * RATE).any())

    @unittest.skipUnless(
        os.getenv("LOOPY_CONVERSATION_ROOT"), "requires the built conversation corpus"
    )
    def test_registered_gym_roundtrip(self):
        root = Path(os.environ["LOOPY_CONVERSATION_ROOT"])
        env = gym.make(
            "body_gym:LoopyConversation-v0",
            corpus=root / "corpus",
            voices=root / "voices",
            bakes=os.environ["LOOPY_GYM_BAKES"],
            split="test",
        )
        obs, _ = env.reset(seed=3, options={"episode": "007-0"})
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.render().shape, (180, 320, 3))
        old = obs["plan"]["axes"].copy()
        bad = empty_action(9)
        bad["count"] = 1
        bad["seconds"][0] = [1.8, 1.8]
        nxt, _, _, _, info = env.step(bad)
        self.assertIsNotNone(info["rejection"])
        self.assertTrue(env.observation_space.contains(nxt))
        self.assertFalse(np.shares_memory(obs["plan"]["axes"], nxt["plan"]["axes"]))
        np.testing.assert_equal(obs["plan"]["axes"], old)
        n = 1
        while not env.step(empty_action(9))[3]:
            n += 1
        self.assertGreater(n, 80)
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(empty_action(9))
        env.close()

    @unittest.skipUnless(
        os.getenv("LOOPY_CONVERSATION_ROOT"), "requires the built voice bank"
    )
    def test_authority_and_self_speech_counterfactuals(self):
        from body_gym.controller import pack
        from body_gym.conversation import Conversation
        from body_gym.conversation_corpus import verify

        from loopy.motion.pose_goals import ConversationalGoals

        voices = Path(os.environ["LOOPY_CONVERSATION_ROOT"]) / "voices"
        bakes = Path(os.environ["LOOPY_GYM_BAKES"])

        def situation(group, variant):
            return Conversation(specification(group, variant), bakes, voices)

        own, room, held = [situation(7, variant) for variant in range(3)]
        yes = next(e for e in own.events if e["act"] == "yes")
        self.assertEqual(yes["role"], "self")
        t = next(t for t, beat in own.beats.items() if beat[0] == "nod")
        self.assertLess(t / 50, (yes["end"] + 12) / 50)
        self.assertFalse(any(k in {"nod", "shake"} for k, _ in room.beats.values()))
        for env in (own, room, held):
            env.expose(0)
        own_obs = own.observe(yes["end"])
        room_obs = room.observe(yes["end"])
        self.assertTrue(own_obs["own_audio"].any())
        self.assertFalse(room_obs["own_audio"].any())
        self.assertTrue((held.target(t)["axes"][:, :5] == 0).all())
        self.assertFalse(
            any(k == "double" for k, _ in situation(175, 0).beats.values())
        )
        self.assertTrue(any(k == "double" for k, _ in situation(175, 1).beats.values()))
        fast = pack([({"yaw_deg": 40}, 0.04, 0)], ConversationalGoals)
        with self.assertRaisesRegex(ValueError, "slew"):
            verify(own, fast, 0)
