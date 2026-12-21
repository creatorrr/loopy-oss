import hashlib
import json
import time

import httpx
import pytest

from loopy.behavior.behavior import Act, Evidence, ReadsClient, confidence_blockers
from loopy.runtime.runtime import Scope
from tools.diagnostics.loopy_behavior_diagnostics import summarize


def response():
    return {"answers": {
        "addressed": {"noul": .92, "_read": {"confidence": .598, "floored": 0, "argmax_is_label": True}},
        "act": {"choice": "question", "probabilities": {"question": .99, "none": .01},
                "_read": {"confidence": .98, "floored": 0, "argmax_is_label": True}}},
        "timing": {"wall_ms": 970., "think_ms": 0., "question_ms": [925., 40.]},
        "cache": {"prefix_reused_tokens": 96, "tokens_cached": [96, 329], "slot_was_primed": False},
        "usage": {"input_tokens": 321, "output_tokens": 0},
        "thought": {"text": "PRIVATE THOUGHT MUST NOT BE LOGGED"}}


async def interpret(payload):
    # Serialize ourselves for malformed NaN tests: HTTPX correctly disallows
    # NaN in its json= response construction, but a broken server can emit it.
    client = ReadsClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, text=json.dumps(payload))))
    now = time.monotonic()
    try:
        return await client.interpret(Evidence("e", Scope(1, 0), "u", "user", "PRIVATE TRANSCRIPT", now, now+3))
    finally:
        await client.close()


async def test_read_diagnostics_keep_confidence_probability_timing_without_text():
    payload = response()
    payload["answers"]["act"]["_read"]["PRIVATE UNKNOWN FIELD"] = .2
    payload["answers"]["act"]["probabilities"]["PRIVATE UNKNOWN LABEL"] = .1
    result = await interpret(payload)
    assert result.act == Act.QUESTION and result.addressed and result.confidence == .598
    assert confidence_blockers(result) == ("addressed",)
    data = dict(result.diagnostics)
    assert data["act.confidence"] == .98 and data["addressed.confidence"] == .598
    assert data["addressed.probability.yes"] == .92 and data["act.probability.question"] == .99
    assert data["timing.think_ms"] == 0 and data["timing.question_ms.0"] == 925
    assert data["cache.tokens_cached.1"] == 329
    assert "PRIVATE" not in json.dumps(data)


@pytest.mark.parametrize("question,bad", [("addressed", float("nan")), ("addressed", 2.), ("act", float("inf"))])
async def test_individual_invalid_confidence_cannot_hide_behind_minimum(question, bad):
    payload = response()
    payload["answers"][question]["_read"]["confidence"] = bad
    assert await interpret(payload) is None


async def test_diagnostics_attribute_binary_gate_and_reject_wrong_labels_file():
    result = await interpret(response())
    raw = (json.dumps({"id": "d", "addressed": True, "act": "question"})+"\n").encode()
    report = {"model": "distill6", "cases_sha256": hashlib.sha256(raw).hexdigest(), "rows": [{
        "id": "d", "eligible": True, "correct_on_time": False, "prediction": result.act,
        "addressed": result.addressed, "confidence": result.confidence, "diagnostics": dict(result.diagnostics)}]}
    summary = summarize(report, raw)
    assert summary["uncovered_eligible"] == {"addressed": 1}
    assert summary["questions"]["addressed"]["bins"][1]["accuracy"] == 1
    assert not summary["thresholds_changed"] and summary["timing_ms"]["think_ms"]["median"] == 0
    with pytest.raises(ValueError, match="hashes"):
        summarize(report, raw+b"\n")
    # Old logs contain only combined confidence. Never reconstruct missing fields.
    report["rows"][0]["diagnostics"] = {}
    old = summarize(report, raw)
    assert old["uncovered_eligible"] == {"low_confidence_unattributed": 1}
    assert old["questions"]["addressed"]["missing_confidence"] == 1
    assert old["timing_ms"]["think_ms"]["median"] is None
