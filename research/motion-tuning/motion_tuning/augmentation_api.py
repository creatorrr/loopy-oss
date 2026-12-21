"""Structured Responses calls with a persistent call cap and content-addressed cache."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sqlite3
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read_key(env_file=None):
    """Read one value without sourcing shell code or changing the process environment."""
    if env_file is None:
        value = os.environ.get("OPENAI_API_KEY", "")
    else:
        values = []
        for line in Path(env_file).read_text().splitlines():
            match = re.match(r"^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*(.*)$", line)
            if match:
                try:
                    parts = shlex.split(match.group(1), comments=True)
                except ValueError:
                    raise ValueError("Malformed OPENAI_API_KEY assignment") from None
                if len(parts) != 1:
                    raise ValueError("Malformed OPENAI_API_KEY assignment")
                values.append(parts[0])
        if len(values) != 1:
            raise ValueError("Expected exactly one OPENAI_API_KEY assignment")
        value = values[0]
    if not value or any(c.isspace() for c in value) or "$" in value or "`" in value:
        raise ValueError("OPENAI_API_KEY is absent or is not a literal value")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ModelSettings(StrictModel):
    model: str
    effort: str
    max_output_tokens: int = Field(ge=128, le=16000)
    max_calls: int = Field(ge=0, le=10000)


class StructuredAPI:
    """One serial worker per ledger. Failed/uncertain requests also consume the cap.

    Pending requests after a crash are NOT retried automatically: their charge is
    uncertain. A new ledger is an explicit new budget, not an implicit resume.
    """
    def __init__(self, path, settings, *, env_file=None, client=None):
        self.settings = settings
        self.env_file = env_file
        self.client = client
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, status TEXT, receipt TEXT)")
        self.db.commit()

    def close(self):
        self.db.close()

    def ask(self, schema, instructions, content):
        body = dict(model=self.settings.model, reasoning={"effort": self.settings.effort},
                    max_output_tokens=self.settings.max_output_tokens, store=False,
                    instructions=instructions, input=[dict(role="user", content=content)],
                    text={"format": dict(type="json_schema", name=schema.__name__, strict=True,
                                         schema=schema.model_json_schema())})
        if len(canonical(body)) > 12_000_000:
            raise ValueError("Request exceeds local 12 MB bound")
        key = fingerprint(body)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            existing = self.db.execute("SELECT status, receipt FROM calls WHERE key=?", (key,)).fetchone()
            if existing:
                self.db.commit()
                if existing[0] != "complete":
                    raise RuntimeError("Prior request failed or has uncertain status; inspect the ledger")
                receipt = json.loads(existing[1])
                return schema.model_validate(receipt["result"]), receipt
            count = self.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
            if count >= self.settings.max_calls:
                raise RuntimeError("Persistent API call budget exhausted")
            self.db.execute("INSERT INTO calls VALUES (?, 'pending', NULL)", (key,))
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        try:
            if self.client is None:
                from openai import OpenAI
                self.client = OpenAI(api_key=read_key(self.env_file), max_retries=0,
                                     timeout=180, base_url="https://api.openai.com/v1")
            response = self.client.responses.create(**body)
            if response.status != "completed":
                raise ValueError("Incomplete provider response")
            result = schema.model_validate_json(response.output_text)
            receipt = dict(request_sha256=key, response_id=response.id,
                           requested_model=self.settings.model, returned_model=response.model,
                           effort=self.settings.effort,
                           usage=response.usage.model_dump(mode="json") if response.usage else None,
                           result=result.model_dump(mode="json"))
            self.db.execute("UPDATE calls SET status='complete', receipt=? WHERE key=?", (canonical(receipt), key))
            self.db.commit()
            return result, receipt
        except Exception as exc:
            # Never persist exception bodies, HTTP headers, keys, or reasoning output.
            failure = {"error_type": type(exc).__name__}
            status = getattr(exc, "status_code", None)
            code = getattr(exc, "code", None)
            if isinstance(status, int):
                failure["http_status"] = status
            if code in ("invalid_api_key", "invalid_organization", "insufficient_quota",
                        "model_not_found", "permission_denied", "rate_limit_exceeded"):
                failure["code"] = code
            self.db.execute("UPDATE calls SET status='failed', receipt=? WHERE key=?",
                            (canonical(failure), key))
            self.db.commit()
            raise RuntimeError(f"Structured API request failed: {canonical(failure)}") from None
