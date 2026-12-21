"""Route a learned speech cue or whole-trajectory decision to a matched performance."""

import numpy as np
import torch
from torch.nn import functional as F

from .actions import empty_action
from .conversation_contract import IDLE, audible_playback, fresh_directive
from .policy import actions_from
from .style_bank import SEMANTIC, action_key


def output(actions, device):
    counts, masks, targets, seconds = [
        torch.as_tensor(
            np.asarray([a[key] for a in actions], dtype=dtype), device=device
        )
        for key, dtype in (
            ("count", np.int64),
            ("axes", np.float32),
            ("target", np.float32),
            ("seconds", np.float32),
        )
    ]
    return (
        F.one_hot(counts.long(), 5).float(),
        2 * masks.float() - 1,
        targets.float(),
        seconds.float() / 2,
    )


def state_performance(bank, observation, request):
    """Look up the demonstrated affect for a current System 2 state request."""
    if request != "release" or not fresh_directive(observation):
        return None
    emotion = {
        "joyful": "delight",
        "curious": "curiosity",
        "concerned": "disappointment",
    }.get(observation.get("affect"))
    if emotion is not None:
        for kind in ("state-delivery-" + emotion, "delivery-" + emotion):
            if kind in bank.groups:
                return kind
    return None


def realize(policy, obs, features=None, ablate=None):
    from .actions import nine

    bank = policy.style_bank
    if bank.language is not None:
        styles = bank.language.resolve(policy, [o["system"] for o in obs])
        obs = [
            dict(o, performance_style=style)
            for o, style in zip(obs, styles, strict=True)
        ]
    trajectory = policy.trajectory_policy
    actions = [empty_action(9) for _ in obs]
    requests = [bank.request(o["instruction"]) for o in obs]
    for i, request in enumerate(requests):
        o = obs[i]
        state_kind = state_performance(bank, o, request)
        if state_kind and o.get("system2_first_observation"):
            actions[i] = bank.action(state_kind, o)
            requests[i] = "deliberate"
            continue
        # The active System 2 instruction owns the head. Admit a new hold
        # before a simultaneous sound can request an antenna acknowledgement.
        settled_hold = (
            request == "hold"
            and o["remaining"][0] <= 0.001
            and o["time"][0] - o["issued"][0] >= 0.50
        )
        listening = bank.listening is not None and ablate != "audio"
        if listening and request == "release" and not audible_playback(o):
            from .speaker_attention import attend

            social = getattr(bank, "social_startle", None)
            turn = social.response(bank, o) if social is not None else None
            if turn is None:
                turn = attend(bank, o)
            tone = getattr(bank, "listener_tone", None)
            if tone is not None and (turn is None or not turn["count"]):
                response = tone.response(bank, o)
                if response is not None:
                    turn = response
                elif o.get("listener_tone_active") and o["remaining"][0] > .06:
                    turn = empty_action(9)
            if turn is not None:
                actions[i] = turn
                requests[i] = "deliberate"
                continue
        if (
            bank.room_sound is not None
            and not (listening and all(o.get("sound_direction", (0, 0))[:2]))
            and (request == "release" or settled_hold)
            and ablate != "audio"
            and not audible_playback(obs[i])
        ):
            from .room_sound import reaction

            cue = bank.room_sound.cue(obs[i]["audio"])
            if cue is not None:
                actions[i] = reaction(bank, obs[i], cue, request == "hold")
                if actions[i]["count"]:
                    bank.room_sound.proposed = action_key(actions[i])
                requests[i] = "deliberate"
                continue
        if (
            (o.get("mirroring_face_tilt") or o.get("reacquiring_upper_face") or o.get("wave_plan_owner") == "hand_wave")
            and request == "release" and o["instruction"] == IDLE
            and not o.get("system2_directed") and not audible_playback(o)
        ):
            # Let a greeting or tilt finish, or a high face settle in the frame.
            # Own speech, room sounds and explicit requests keep their usual priority.
            requests[i] = "deliberate"
            continue
        if (
            bank.visual_interest is not None
            and ablate != "vision"
            and request == "release"
            and not audible_playback(o)
            and not all(o.get("sound_direction", (0, 0))[:2])
            and not fresh_directive(o)
        ):
            look = bank.visual_interest.action(bank, o)
            if look is not None:
                actions[i] = look
                requests[i] = "deliberate"
                continue
        if (
            bank.scan_timing is not None
            and request == "release"
            and not o.get("tracking_face")
            and not audible_playback(obs[i])
        ):
            if bank.ambient:
                from .ambient import quiet_action

                autonomous = quiet_action(bank, obs[i])
                if autonomous is not None:
                    actions[i] = autonomous
                    requests[i] = "deliberate"
                    continue
            kind = bank.scan_timing.due(obs[i])
            if kind is not None:
                actions[i] = bank.action(kind, obs[i])
                requests[i] = "deliberate"
                continue
        if state_kind and not audible_playback(o) and o["remaining"][0] <= 0.06:
            actions[i] = bank.action(state_kind, o)
            requests[i] = "deliberate"
            continue
        directed = bank.directed_action(request, obs[i])
        if directed is not None:
            actions[i] = directed
            requests[i] = "deliberate"
        elif (o.get("tracking_face") and request == "release" and o["instruction"] == IDLE
              and not o.get("system2_directed") and not audible_playback(o)):
            # Face pursuit already owns idle gaze. Audio cues and independent
            # moving objects have had their chance to take the body above.
            requests[i] = "face_update" if o.get("new_tracker_update") and o["remaining"][0] <= .06 else "deliberate"
        elif (listening and request == "release" and o["instruction"] == IDLE
              and not audible_playback(o) and not state_kind):
            tone = getattr(bank, "listener_tone", None)
            window = getattr(tone, "attention_window", 0.)
            if window and 0 <= o.get("listener_voice_age", float("inf")) <= window:
                # Keep the current pose or in-flight turn through a speaking pause.
                # Every cue and explicit state request above still gets evaluated.
                requests[i] = "deliberate"
            elif (getattr(policy, "config", {}).get("wait_for_camera_history")
                  and not o.get("system2_directed") and len(o.get("exposure", ())) >= 2
                  and o["exposure"][-2] < 0 <= o["exposure"][-1]
                  and not any(o.get("sound_direction", ())[:2]) and not np.any(o["audio"])):
                # A quiet first exposure has five padding images. Give the next
                # exposure or a new instruction a chance before general inference.
                requests[i] = "deliberate"
    deliberate = [i for i, request in enumerate(requests) if request == "other"]
    if policy.command_memory is not None and deliberate:
        classifications = policy.command_memory.classify(
            policy, [obs[i]["instruction"] for i in deliberate]
        )
        for i, result in zip(deliberate, classifications, strict=True):
            action = policy.command_memory.action(result, obs[i])
            if action is not None:
                actions[i] = action
                requests[i] = "deliberate"
    audible = {
        i: np.asarray(o["own_audio"], np.float32)
        for i, o in enumerate(obs)
        if requests[i] in ("release", "hold")
        and ablate != "audio"
        and audible_playback(o)
    }
    # Marked playback and a head hold have dedicated causal readouts. Ambient
    # decisions and deliberate commands still use the multimodal backbone.
    full = [
        i
        for i, r in enumerate(requests)
        if r not in ("hold", "deliberate") and not (r == "release" and i in audible)
    ]
    kinds, base = {}, {}
    if full:
        context = (
            features[full]
            if features is not None
            else policy.conversation_features([obs[i] for i in full], ablate)
        )
        raw = trajectory.logits(context)
        indices = raw[:, 1:].argmax(1).tolist()
        moving = (raw[:, 0] > 0).tolist()
        proposals = actions_from(trajectory.decode(context, raw))
        for local, i in enumerate(full):
            kinds[i] = bank.types[indices[local]] if moving[local] else None
            base[i] = proposals[local]
        direct = [j for j, i in enumerate(full) if requests[i] == "other"]
        if direct:
            direct_ids = [full[j] for j in direct]
            legacy = policy.legacy_outputs(
                [obs[i] for i in direct_ids], context[direct, : trajectory.hidden + 108]
            )
            for i, a in zip(direct_ids, actions_from(legacy), strict=True):
                actions[i] = nine(a)
    heard = {}
    if audible:
        if policy.cue_cuts:
            from .streaming_speech import audible_prefix, cut_features

            waves = [audible_prefix(obs[i]) for i in audible]
            acoustic = policy.playback_encoder(waves)
            emb = acoustic
            observed = [
                cut_features(float(obs[i].get("playback_cut_age", -1))) for i in audible
            ]
            emb = torch.cat([emb, emb.new_tensor(observed)], dim=1)
        else:
            waves = list(audible.values())
            acoustic = policy.playback_encoder(waves)
            emb = acoustic
        prob = policy.cue_readout(emb).softmax(1)
        confidence, cls = prob.max(1)
        heard = {
            i: ("", "nod", "shake", "uncertain")[k]
            for i, k, c in zip(audible, cls.tolist(), confidence.tolist(), strict=True)
            if k and c >= policy.cue_threshold
        }
        if policy.delivery_readout is not None:
            # Reuse the acoustic encoding already paid for by the yes/no cue.
            # An explicit conversational gesture has priority over delivery.
            ids = list(audible)
            extra = [
                j
                for j, i in enumerate(ids)
                if i not in heard
                and float(obs[i]["remaining"][0]) <= 0.06
                and np.max(np.abs(waves[j][-3200:]), initial=0) > 0.008
            ]
            if extra:
                labels = policy.delivery_readout.classify(
                    acoustic[extra].float().cpu().numpy(), [waves[j] for j in extra]
                )
                for j, label in zip(extra, labels, strict=True):
                    if label is not None:
                        heard[ids[j]] = "delivery-" + label
    for i, o in enumerate(obs):
        request = requests[i]
        if request in ("other", "deliberate"):
            continue
        kind = kinds.get(i)
        remaining = float(o["remaining"][0])
        if request == "face_update":
            # Let the backbone read the new observation once. Its learned ear
            # acknowledgement can accompany the continuously tracked heading.
            if kind == "ear":
                from .room_sound import reaction
                actions[i] = reaction(bank, o, kind, False)
            continue
        if request == "hold":
            # A superseding hold anchors the current measured pose. Once it
            # settles the ears can still respond independently to a speech cue.
            if remaining > 0.16 or (
                remaining <= 0.001 and o["time"][0] - o["issued"][0] < 0.50
            ):
                actions[i] = bank.action("hold", o)
            elif remaining <= 0.001 and i in heard:
                actions[i] = bank.action("held-ears", o)
        elif i in audible and request == "release":
            if i in heard:
                # A newly audible speech act may supersede an optional flourish.
                # Match the writer's actual admitted waypoints before interrupting.
                preempt = (
                    policy.config.get("semantic_preemption", False)
                    and heard[i] in SEMANTIC
                    and action_key(o["plan"]) in bank.delivery_plans
                )
                if remaining <= 0.06 or preempt:
                    kind = heard[i]
                    if (
                        preempt
                        and remaining > 0.06
                        and kind == "uncertain"
                        and "recover-uncertain" in bank.groups
                    ):
                        kind = "recover-uncertain"
                    actions[i] = bank.action(kind, o)
        elif kind in SEMANTIC and request == "release":
            continue
        elif kind in bank.groups:
            if remaining <= 0.06 or kind == request:
                actions[i] = bank.action(kind, o)
        elif kind is not None:
            actions[i] = base[i]
    return output(actions, policy.device)
