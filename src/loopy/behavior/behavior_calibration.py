"""Versioned text-read calibration artifacts. No inference or robot handles."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from loopy.behavior.behavior import (
    CELERIS_CONTEXT,
    CELERIS_OUTGOING_CONTEXT,
    CELERIS_OUTGOING_QUESTIONS,
    CELERIS_QUESTIONS,
    CONTEXT,
    CONVERSATION_LIMIT,
    CONVERSATION_SECONDS,
    CONVERSATION_TEXT_LIMIT,
    QUESTIONS,
    CelerisReadGate,
    ReadGate,
)


def schema_sha256(*, provider=None):
    # Preserve question/criterion order: it changes label mapping and the prefix.
    contract = {"context": CONTEXT, "questions": QUESTIONS, "think": "never",
                "state_fields": ["role", "text", "provisional", "holding", "frame_sequence"]}
    if provider == 'celeris_decisions':
        contract.update(context=CELERIS_CONTEXT, questions=CELERIS_QUESTIONS)
        contract['outgoing'] = {'context': CELERIS_OUTGOING_CONTEXT, 'questions': CELERIS_OUTGOING_QUESTIONS}
        contract['state_fields'].append('conversation')
        contract['conversation'] = {'active': 'bool', 'recent_turns': ['role', 'text'],
                                    'max_turns': CONVERSATION_LIMIT, 'max_age_s': int(CONVERSATION_SECONDS),
                                    'max_text_chars': CONVERSATION_TEXT_LIMIT}
        contract['gate_policy'] = 'streamed_assistant_origin_v2'
        contract['delta_delivery'] = {'concurrent': 4, 'pending_budget': 64, 'partial_reactions': True}
    return hashlib.sha256(json.dumps(contract, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Calibration:
    ident: str
    digest: str
    backend: str
    n_probs: int
    gate: ReadGate
    excluded_case_ids: frozenset[str]

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        if (data["version"] != 1 or data["status"] != "development_candidate"
                or data["schema_sha256"] != schema_sha256(provider=data.get('provider'))
                or data["think"] != "never" or data["modality"] != "text"
                or data["timeout_s"] != 1.5
                or not data["allowed_modes"]
                or not set(data["allowed_modes"]) <= {"offline", "shadow", "on"}):
            raise ValueError("Unsupported or mismatched calibration contract")
        if data.get("provider"):
            # Cloud decision providers have no local service backend or n_probs;
            # the model id is the backend identity and there is no health check.
            if data["provider"] != "celeris_decisions" or not data.get("model"):
                raise ValueError("Calibration must identify its cloud provider and model")
            backend, n_probs = data["model"], 0
        else:
            if not data["backend"] or type(data["n_probs"]) is not int or data["n_probs"] < 1:
                raise ValueError("Calibration must identify model and n_probs")
            backend, n_probs = data["backend"], data["n_probs"]
        gate = (CelerisReadGate if data.get('provider') == 'celeris_decisions' else ReadGate)(**data["gate"])
        if not gate.candidate:
            raise ValueError("Candidate calibration needs a question-specific gate")
        return cls(data["id"], hashlib.sha256(raw).hexdigest(), backend, n_probs,
                   gate, frozenset(data["excluded_case_ids"]))

    def validate_backend(self, health):
        # Service-reported path identity, not a cryptographic weight-file hash.
        if health.get("backend") != self.backend or health.get("n_probs") != self.n_probs:
            raise ValueError("Calibration model/n_probs does not match the running service")

    def validate_fresh_cases(self, cases):
        if any(case["id"] in self.excluded_case_ids for case in cases):
            raise ValueError("Calibration validation requires fresh held-out cases; historical/dev IDs are excluded")


def capture_response(raw):
    """Convert the optimizer's direct-reader capture to the public wire shape.

    Retain measured precision; do not fabricate missing thought/cache fields.
    This adapter is offline only and changes no reader interface.
    """
    answers = {}
    for name, answer in raw["answers"].items():
        answers[name] = {key: answer[key] for key in ("choice", "noul", "probabilities") if key in answer}
        answers[name]["_read"] = {key: answer[key] for key in
                                  ("confidence", "reads", "stderr", "agreement", "h1",
                                   "label_mass", "floored", "argmax_is_label") if key in answer}
    log = raw["log"]
    timing = {"wall_ms": log["wall_ms"], "question_ms": log["forward_ms"]}
    # Raw reads have no automatic thought path; if a thought was recorded,
    # preserve its actual duration instead of silently labeling it thinking-off.
    timing["think_ms"] = raw["think"]["ms"] if raw.get("think") else 0.
    return {"answers": answers, "timing": timing,
            "cache": {key: log[key] for key in
                      ("prefix_reused_tokens", "tokens_cached", "slot_was_primed") if key in log}}
