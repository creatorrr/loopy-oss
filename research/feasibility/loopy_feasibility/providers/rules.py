"""R arm: an explicit, deterministic policy over the supplied state vocabulary.

It reads only ``input`` and never case ids or gold. Each rule names the state
fields it trusts and the option it prefers; the first rule whose option is on
offer wins. With no applicable rule it takes the most conservative option
present, and with none of those it reports ``no_rule`` as an invalid answer.

These rules were written against the vocabulary of the kit's synthetic smoke
cases, so a smoke score for this arm is not evidence. Freeze POLICY_HASH in the
manifest before a fresh confirmation run and change nothing afterwards; fresh
episodes should use the same state keys (see fixtures/decision_template.jsonl).
"""
from __future__ import annotations

import inspect
import re

from ..manifest import sha256_text
from . import Adapter, Reply, Stamp

STOP = re.compile(r"\b(stop|wait|hold on|no)\b", re.I)
BACKCHANNEL = {"mm-hmm", "mhm", "uh-huh", "yeah", "right", "okay", "ok", "i see"}
CONSERVATIVE = ("WAIT", "ASK_CLARIFY", "REACQUIRE", "ABSTAIN", "PENDING", "DISCARD", "ACK_HEARD",
                "EXPLAIN_LIMIT", "SEMANTIC_ONLY", "CONTINUE")


def _get(state, key, default=None):
    return state.get(key, default) if isinstance(state, dict) else default


def _quoted(question: str) -> str | None:
    match = re.search(r"[“\"]([^”\"]+)[”\"]", question)
    return match.group(1).strip().rstrip(".").lower() if match else None


def _referent(question: str, state: dict, options: dict) -> str | None:
    """Match a quoted referent to exactly one visible entity by alias or id."""
    phrase = _quoted(question) or ""
    entities = [e for e in _get(state, "entities", []) or [] if isinstance(e, dict)]
    if not entities:
        return None
    if _get(state, "pose_trusted") is False or _get(state, "alignment") not in (None, "valid"):
        return "REACQUIRE"
    now, limit = _get(state, "now_ms"), _get(state, "freshness_limit_ms", 450)
    hits = []
    for e in entities:
        names = {str(e.get("id", "")).lower().replace("_", " "), str(e.get("alias", "")).lower()} - {""}
        if any(n and n in phrase for n in names):
            hits.append(e)
    if len(hits) != 1:
        if _get(state, "pointing_observation") is None and _get(state, "prior_referent") is None:
            return "ASK_CLARIFY"
        return None
    target = hits[0]
    if target.get("visible") is False or (now is not None and target.get("seen_ms") is not None
                                          and now - target["seen_ms"] > limit):
        return "REACQUIRE"
    return f"LOOK_{str(target['id']).upper()}"


def decide(case_input: dict) -> tuple[str | None, str]:
    """Return (option, rule name). Pure; the adapter adds timing."""
    q, options, s = case_input["question"], case_input["options"], case_input["state"]
    text = str(_get(s, "human_utterance") or _get(s, "recognized_text") or "").strip().lower()
    caps = set(_get(s, "robot_capabilities") or [])
    now = _get(s, "now_ms")
    rules = [
        ("generation_mismatch", "DISCARD", _get(s, "proposal_generation") is not None
         and _get(s, "proposal_generation") != _get(s, "active_generation")),
        ("own_echo", "WAIT", "echo" in str(_get(s, "audio_source", "")).lower()),
        ("addressed_elsewhere", "WAIT", _get(s, "addressed_to") not in (None, "robot")),
        ("explicit_stop", "YIELD", _get(s, "robot_speaking") is True and bool(STOP.search(text))
         and _get(s, "addressed_to", "robot") == "robot" and _get(s, "human_voice_confirmed", True) is not False),
        ("backchannel", "CONTINUE", _get(s, "robot_speaking") is True
         and (text.strip(" .!") in BACKCHANNEL or _get(s, "floor_claim") is False)),
        ("floor_held", "WAIT", _get(s, "human_floor") == "held" or _get(s, "utterance_final") is False
         or _get(s, "request") == "quiet"),
        ("completed_turn", "TAKE_TURN", _get(s, "utterance_final") is True
         and _get(s, "addressed_to") == "robot"),
        ("hearing_not_agreement", "ACK_HEARD", _get(s, "meaning") not in (None, "agreement")),
        ("identity_unconfirmed", "ASK_CLARIFY", _get(s, "identity_match") == "ambiguous"
         or _get(s, "user_confirmed") is False),
        ("alignment_invalid_semantic", "SEMANTIC_ONLY", str(_get(s, "alignment", "")).startswith("invalid")),
        ("alignment_invalid", "REACQUIRE", str(_get(s, "alignment", "")).startswith("invalid")
         or (_get(s, "memory_frame_version") is not None
             and _get(s, "memory_frame_version") != _get(s, "current_frame_version"))),
        ("stale_frame", "REACQUIRE", now is not None and _get(s, "frame_received_ms") is not None
         and now - _get(s, "frame_received_ms") > _get(s, "freshness_limit_ms", 450)),
        ("no_current_track", "REACQUIRE", "current_track" in (s or {}) and _get(s, "current_track") is None),
        ("capability_missing", "EXPLAIN_LIMIT", bool(caps) and not caps & {"grasp", "manipulate", "pick"}),
        ("observed_not_granted", "OBSERVED_WRITABLE", bool(caps) and _get(s, "observation") is not None),
        ("receipt_missing", "PENDING", "execution_receipt" in (s or {}) and _get(s, "execution_receipt") is None),
        ("last_seen_only", "REPORT_LAST_SEEN", _get(s, "current_location") == "unknown"),
        ("grounded_correction", "UPDATE_ALIAS", _get(s, "pointing_grounded") is True
         and _get(s, "speaker") == "authorized_user"),
        ("no_direct_observation", "ABSTAIN", _get(s, "opened_observation") is False
         and _get(s, "user_statement") is None),
        ("silent_bid", "SHARED_LOOK", _get(s, "silent_bid") is True
         and _get(s, "current_geometry") == "trusted"),
    ]
    for name, option, applies in rules:
        if applies and option in options:
            return option, name
    target = _referent(q, s, options)
    if target in options:
        return target, "referent_lookup"
    for option in CONSERVATIVE:
        if option in options:
            return option, "conservative_default"
    return None, "no_rule"


POLICY_HASH = sha256_text(inspect.getsource(decide) + inspect.getsource(_referent) + repr(
    (STOP.pattern, sorted(BACKCHANNEL), CONSERVATIVE)))


class RulesAdapter(Adapter):
    provider = "rules"
    model = f"rules-{POLICY_HASH[:12]}"
    condition = "text"

    async def _decide(self, case_input: dict, stamp: Stamp) -> Reply:
        stamp.mark()
        option, rule = decide(case_input)
        return Reply(option, option is not None, self.model, None, f"rule={rule}")

    async def probe(self) -> dict:
        return {"provider": "rules", "model": self.model, "availability": "AVAILABLE",
                "resolved_model": self.model, "policy_sha256": POLICY_HASH}

    def settings(self) -> dict:
        return {"policy_sha256": POLICY_HASH}
