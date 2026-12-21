"""Scoped MemStore MCP tools for one Play conversation."""
import asyncio
import json
import re

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from loopy.providers.gpt_context import excerpt
from loopy.providers.rollups import RollupChange, rollups


class UnknownThread(Exception):
    pass


class NoIssue(Exception):
    pass


def tool_data(result):
    """Decode both FastMCP result forms without logging error details."""
    text = "".join(part.text for part in result.content if part.type == "text")
    if result.isError:
        if "unknown thread" in text.casefold():
            raise UnknownThread
        if "no issues yet for this subscription" in text.casefold():
            raise NoIssue
        raise RuntimeError("MemStore declined the call")
    data = result.structuredContent or json.loads(text)
    if not isinstance(data, dict) or data.get("error"):
        raise ValueError("Invalid MemStore result")
    return data


def _client(token, tools):
    async def call(name, *, current, **arguments):
        if name not in tools or not current():
            raise PermissionError
        async with (
            httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"},
                              timeout=httpx.Timeout(90, connect=5), trust_env=False,
                              follow_redirects=False) as http,
            streamable_http_client("https://mem.store/mcp", http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            if not current():
                raise asyncio.CancelledError
            result = await session.call_tool(name, arguments)
        return tool_data(result)
    return call


def store_client(token, workspace_token=None):
    """The separate service account can only fetch a workspace overview."""
    if not token or token.startswith("msa_"):
        raise ValueError("Loopy requires a personal store token")
    personal = _client(token, {"checkin", "recall", "record", "rollups"})
    workspace = _client(workspace_token, {"checkin"}) if workspace_token and workspace_token.startswith("msa_") else None
    return MemStore(personal, workspace)


def _summary(data, kind):
    # Never forward checkin metadata, the team roster, source IDs or unreviewed asks.
    text = data.get("overview")
    if not isinstance(text, str) or not text.strip():
        return dict(status="no_overview")
    text = re.sub(r"\b\S+@\S+|https?://\S+", "[private]", text, flags=re.I)
    return dict(status=kind, text=excerpt(text.strip(), 1800))


class MemStore:
    """Reuse a personal thread until a new briefing. Never resubmit a write."""

    def __init__(self, call, workspace=None):
        self._call = call
        self._workspace = workspace
        self.workspace_available = workspace is not None
        self._thread = None
        self._lock = asyncio.Lock()

    async def _checkin(self, current, *, briefing=False):
        async with self._lock:
            if not current():
                return None
            if self._thread is None or briefing:
                intent = ("Give a short personal briefing on current priorities and open questions." if briefing
                          else "Help with an explicit personal memory or digest request.")
                opened = await self._call("checkin", current=current, agent="Loopy",
                                          agent_role="desk-companion", intent=intent)
                thread = opened.get("thread_id")
                if not isinstance(thread, str) or not thread.strip():
                    raise ValueError("Missing MemStore thread")
                if not current():
                    return None
                self._thread = thread
                if briefing:
                    return _summary(opened, "personal_overview")
            return self._thread

    async def run(self, name, arguments, current):
        if name == "memstore_personal_briefing":
            return await self._checkin(current, briefing=True)
        if name == "memstore_workspace_briefing":
            if not self._workspace or not current():
                return dict(status="workspace_unavailable")
            data = await self._workspace("checkin", current=current, agent="Loopy", agent_role="desk-companion",
                                          intent="Give a short spoken summary of current shared work.")
            return _summary(data, "workspace_overview") if current() else None
        digest = name == "memstore_rollups"
        save = name == "memstore_record"
        if digest and isinstance(arguments, dict) and arguments.get("action") == "workspace":
            return dict(status="workspace_rollups_unavailable")
        if not digest:
            value = arguments.get("content" if save else "query")
            if (name not in ("memstore_record", "memstore_recall") or not isinstance(value, str)
                    or not value.strip() or len(value) > 512):
                return dict(status="invalid_request")
        for attempt in range(2):
            thread = await self._checkin(current)
            if not thread or not current():
                return None
            try:
                if digest:
                    async def call(thread=thread, **params):
                        return await self._call("rollups", current=current, thread_id=thread, **params)
                    return await rollups(arguments, call, current)
                if save:
                    data = await self._call("record", current=current, thread_id=thread, content=value,
                                            confirmation="full_review")
                else:
                    data = await self._call("recall", current=current, thread_id=thread, query=value, search_team=False,
                                            context="Asked aloud in a conversation with Loopy. Answer briefly.")
            except NoIssue:
                return dict(status="no_issues_yet")
            except UnknownThread:
                if self._thread == thread:
                    self._thread = None
                if save or isinstance(arguments, RollupChange) or attempt:
                    return dict(status="declined")
                continue
            if not current():
                return None
            if save:
                status = data.get("status")
                if status not in ("recorded", "saved", "deduped", "noop", "processing"):
                    status = "save_unconfirmed"
                return dict(status=status)
            answer = data.get("answer")
            if not isinstance(answer, str):
                raise ValueError("Missing MemStore answer")
            return dict(status="retrieved", text=excerpt(answer.strip(), 1800)) if answer.strip() else dict(status="no_answer")
