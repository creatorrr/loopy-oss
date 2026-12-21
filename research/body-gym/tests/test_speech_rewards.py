import unittest

import numpy as np
from body_gym.event_rewards import Cue, assess, gestures
from body_gym.speech_alignment import consensus
from body_gym.speech_scorecard import accompaniment


class MeasuredRewardTest(unittest.TestCase):
    def test_quiet_scan_depends_on_seen_headings_release_and_current_senses(self):
        from body_gym.quiet_scan import ScanTiming

        clock = ScanTiming(
            [
                dict(system="curious", exploration=0.8, first=5, interval=7),
                dict(system="curious", exploration=0.2, first=5, interval=12),
            ]
        )
        o = dict(
            system="curious",
            system2_directed=True,
            remaining=[0],
            audio=np.zeros(32000),
            issued=[100],
            time=[112.1],
            modes=[0, 0.4, 0.8],
            coverage=[0.12, 0.01, 0, 0.9, 1],
        )
        self.assertEqual(clock.due(o), "quiet-positive")
        self.assertEqual(
            clock.due(dict(o, coverage=[1, 0.9, 0, 0.01, 0.12])), "quiet-negative"
        )
        for change in (
            dict(system2_directed=False),
            dict(modes=[0, 0.4, 0.2]),
            dict(remaining=[0.5]),
            dict(sound_direction=[1, 1, 0.1, 0]),
            dict(audio=np.full(32000, 0.3)),
            dict(time=[104]),
        ):
            self.assertIsNone(clock.due(dict(o, **change)))

    def test_unprompted_clock_uses_the_session_onset_and_yields_to_speech(self):
        from body_gym.quiet_scan import ScanTiming

        timing = ScanTiming(
            [dict(system="shy", exploration=0.25, first=5, interval=12, from_start=18)],
            resting=True,
        )
        obs = dict(
            system="shy",
            issued=[100],
            time=[105],
            modes=[0, 0.4, 0.25],
            audio=np.zeros(32000),
            remaining=[0],
            coverage=[1, 1, 0, 0.5, 0.4],
            system2_directed=False,
        )
        self.assertIsNone(timing.due(obs))
        self.assertEqual(timing.due(dict(obs, time=[118.1])), "quiet-negative")
        self.assertIsNone(
            timing.due(dict(obs, time=[118.1], sound_direction=[1, 1, 0.4, 0]))
        )
        self.assertEqual(timing.due(dict(obs, system2_directed=True)), "quiet-negative")

    def test_known_or_cached_style_needs_no_model_call(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from body_gym.style_language import StyleLanguage

        with TemporaryDirectory() as tmp:
            choices = Path(tmp) / "styles.json"
            choices.write_text(
                json.dumps(
                    [dict(name="A", detail="Bright", system="Bright and eager.")]
                )
            )
            resolver = StyleLanguage(choices)
            resolver.cache["Welcome your guest."] = "Bright and eager."
            self.assertEqual(
                resolver.resolve(None, ["Bright and eager.", "Welcome your guest."]),
                ["Bright and eager."] * 2,
            )

    def test_json_command_targets_have_portable_device_dtypes(self):
        import torch
        from body_gym.actions import empty_action
        from body_gym.expressive_policy import output

        a = {k: np.asarray(v).tolist() for k, v in empty_action(9).items()}
        a["count"] = 1
        a["axes"][0][0] = 1
        a["target"][0][0] = 0.625
        counts, masks, target, seconds = output([a], "cpu")
        self.assertTrue(
            all(t.dtype == torch.float32 for t in (counts, masks, target, seconds))
        )
        self.assertEqual(target[0, 0, 0].item(), 0.625)

    def test_completion_detector_excludes_unplayed_preview(self):
        from body_gym.streaming_speech import audible_prefix, cut_features

        wave = np.arange(8, dtype=np.float32)
        np.testing.assert_array_equal(
            audible_prefix({"own_audio": wave, "preview": 2 / 16000}),
            [0, 0, 0, 1, 2, 3, 4, 5],
        )
        np.testing.assert_array_equal(
            audible_prefix({"own_audio": wave, "preview": 1}), np.zeros(8)
        )
        np.testing.assert_array_equal(audible_prefix({"own_audio": wave}), wave)
        self.assertEqual(cut_features(-1), [0, 0])
        self.assertEqual(cut_features(0.2), [1, 0.2])

    def test_accompaniment_keeps_shape_timing_and_playback_distinct(self):
        base = dict(act="yes", condition="own", success=True, utterance_end_tick=140)
        rows = [
            dict(base, latency_s=0.8, onset_tick=130),
            dict(base, latency_s=1.2, onset_tick=150),
            dict(base, latency_s=-0.2, onset_tick=80),
            dict(base, latency_s=0.5, onset_tick=110, success=False),
            dict(base, latency_s=None, onset_tick=105),
        ]
        score = accompaniment(dict(rows=rows, split="validation"), None)["yes"]
        self.assertEqual(score["correct_shape"], 4)
        self.assertEqual(
            score["by_deadline_s"], {"0.6": 0, "0.8": 1, "1.0": 1, "1.2": 2}
        )
        self.assertEqual(score["began_during_own_playback"], 1)
        self.assertEqual(score["began_by_playback_end_plus_300ms"], 2)

    def setUp(self):
        self.trace = np.zeros((260, 9))
        self.nod = np.interp(np.arange(50), [0, 20, 40, 49], [0, 6, 0, 0])

    def score(self, kind="nod", onset=80):
        trace = self.trace.copy()
        trace[onset : onset + 50, 1] = self.nod
        return assess(Cue(20, 240, kind, 79), trace, trace, np.array([1, 0, 0]))

    def test_timing_on_visible_onset_and_single_outcome(self):
        self.assertGreater(self.score()["timing"], 0)
        self.assertLess(self.score(onset=30)["task"], 0)
        self.assertLess(self.score(onset=180)["task"], 0)
        self.assertLess(self.score("negative")["task"], 0)
        self.trace[105:155, 1] = self.nod
        self.assertLess(self.score(onset=45)["task"], 0)

    def test_head_glance_and_held_before_moving(self):
        self.trace[:, 2] = np.minimum(np.arange(260) * 0.2, 13)
        self.assertEqual(gestures(self.trace), [])
        self.trace.fill(0)
        hold = assess(
            Cue(50, 140, "hold", 50, interrupted=True),
            self.trace,
            self.trace,
            [1, 0, 0],
        )
        self.assertFalse(hold["eligible"])
        self.trace[30:51, 1] = np.linspace(0, 3, 21)
        self.trace[51:, 1] = 3
        self.assertTrue(
            assess(
                Cue(50, 140, "hold", 50, interrupted=True),
                self.trace,
                self.trace,
                [1, 0, 0],
            )["success"]
        )

    def test_shake_requires_opposed_lobes_and_return(self):
        self.trace[:, 2] = np.interp(
            np.arange(260), [0, 50, 80, 120, 160, 259], [0, 0, -4, 5, 0, 0]
        )
        self.assertEqual([k for k, _ in gestures(self.trace)], ["shake"])
        self.trace[120:, 2] = 5
        self.assertFalse(gestures(self.trace))

    def test_uncertainty_follows_measured_backward_travel(self):
        self.trace[70:100, 6] = np.linspace(0, -0.003, 30)
        self.trace[100:, 6] = -0.003
        result = assess(Cue(20, 220, "retreat", 62), self.trace, self.trace, [1, 0, 0])
        self.assertTrue(result["success"])
        self.assertGreater(result["timing"], 0)

    def test_ambiguous_landmarks_and_offline_acoustic_offset(self):
        pcm = np.zeros(16000)
        pcm[1600:6400] = 0.2
        self.assertIsNone(consensus([None, 0.4], pcm))
        self.assertIsNone(consensus([0.05, 0.8], pcm))
        self.assertAlmostEqual(consensus([0.32, 0.63], pcm), 0.4)


class ClosedLoopSpeechTest(unittest.TestCase):
    def setUp(self):
        from os import getenv
        from pathlib import Path

        value = getenv("LOOPY_SPEECH_RUN")
        if not value:
            self.skipTest("requires the aligned speech run")
        self.root = Path(value)

    def env(self, condition, *, latency=0, camera_fps=1):
        from body_gym.conversation_env import ConversationGym

        env = ConversationGym(
            self.root / "speech-release",
            self.root / "bakes",
            self.root / "aligned-voices",
            split="validation",
            reward_mode="events",
            latency_s=latency,
            camera_fps=camera_fps,
        )
        # Use a pair where audio preview actually precedes the playback cut.
        ids = [k for k in env.keys if k.endswith("-before")]
        for key in ids:
            o, _ = env.reset(
                options={"episode": key.rsplit("-", 1)[0] + "-" + condition}
            )
            if env.env.spec["preview"] and env.env.events[0]["act"] in ("yes", "no"):
                self.assertTrue(env.observation_space.contains(o))
                return env
        self.fail("missing matched role and preview")

    def test_four_fps_camera_keeps_pose_history_and_timestamps(self):
        from body_gym.actions import empty_action

        e = self.env("own", camera_fps=4)
        for _ in range(5):
            o, *_ = e.step(empty_action(9))
        np.testing.assert_allclose(o["exposure"], [-1, 0, .26, .50, .76, 1.0])
        np.testing.assert_array_equal(o["poses"][-1], np.float32(e.env.exposures[-1][2]))
        self.assertTrue(e.observation_space.contains(o))

    def test_cut_revokes_only_unplayed_samples(self):
        cut = self.env("before")
        own = self.env("own")
        key = cut.env.spec["clip"]
        self.assertEqual(key, own.env.spec["clip"])
        t = cut.env.interrupt_at
        np.testing.assert_array_equal(
            cut.env.own_window(t - 1), own.env.own_window(t - 1)
        )
        preview = cut.env.spec["preview"]
        self.assertFalse(cut.env.own_window(t)[-preview * 320 :].any())
        self.assertTrue(own.env.own_window(t)[-preview * 320 :].any())
        np.testing.assert_array_equal(cut.env.own[: t * 320], own.env.own[: t * 320])

    def test_delay_rejection_and_reward_accounting(self):
        from body_gym.actions import empty_action

        e = self.env("own", latency=0.32)
        e.tick = 2
        invalid = empty_action(9)
        invalid["count"] = 1
        invalid["seconds"][0] = [1.9, 1.9]
        o, r, _, _, info = e.step(invalid)
        self.assertTrue(e.observation_space.contains(o))
        self.assertEqual(e.tick, 19)
        self.assertEqual(r, sum(info["components"].values()))
        self.assertEqual(info["components"]["rejection"], -1)

    def test_directive_arriving_during_inference_gets_its_own_decision(self):
        from body_gym.actions import empty_action
        from body_gym.conversation_contract import fresh_directive

        env = self.env("own", latency=0.96)
        env.env.directives = [dict(at=1, text="Hold still", kind="hold")]
        action = empty_action(9)
        observation, *_ = env.step(action)
        self.assertGreater(observation["time"][0] - observation["issued"][0], 0.8)
        self.assertTrue(fresh_directive(observation))
        self.assertTrue(env.observation()["system2_first_observation"])
        observation, *_ = env.step(action)
        self.assertFalse(fresh_directive(observation))


if __name__ == "__main__":
    unittest.main()
