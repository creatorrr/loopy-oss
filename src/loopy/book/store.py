"""Where Loopy's memories live for good: her own store at MemStore, with her own key and for herself alone. No voice ever names it.

    async with Store(key, thread) as store:
        await store.recall("Who won last time?", "Ada is listening.")    dict(answer, sources), sources as [(id, what it is about)]
        await store.record("I won ...", at="2026-05-04T12:30:00-07:00")   the ids of the memories that came of it. None: it wants none
        await store.forget("M-1234", why)                                ("pending", "erased" or "declined", the reason)
        await store.deposit("a.jpg", "image/jpeg", data, key)             the address of a file, which ``record`` can then put on a memory
        await store.holders(address, "a red hat")                         the ids of the memories that have it

What goes wrong has two names, since they are not the same for whoever writes something down: with ``Refused`` nothing has come of a call and
it may be made again, with ``Lost`` nobody knows. A day's money that is used up (``daily_cap_reached``) is a refusal and ends at midnight UTC.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re

import httpx
from mcp import ClientSession, McpError
from mcp.client.streamable_http import streamable_http_client

ADDRESS = "https://mem.store/mcp"
WAITS_S, WRITES_S = 60., 300.
SAVED = frozenset({"recorded", "saved", "deduped", "partial"})  # "partial" with a name: it is in there, and something around it was left undone
BACKGROUND = ("From Loopy's own notes after a visit, checked against what was said. Loopy is a small desk robot and the owner of this store: 'I' and 'me' always mean Loopy, "
              "never whoever is with her. Keep her wording, and who said a thing. What is told as a dream or as made up is no fact about anybody.")


class Refused(Exception):
    """Nothing has come of it. The text is the store's own reason, or why nobody could be asked."""

    @property
    def spent(self):
        """Whether there is no use in asking again before tomorrow."""
        return "daily_cap_reached" in str(self)


class Lost(Exception):
    """It was sent, and no answer has come."""


class Store:
    def __init__(self, key, thread="", *, transport=None, files=None):
        """``thread`` is the one of an earlier ``checkin``. Without one the first call asks for it, which takes some five seconds."""
        self.key, self.thread, self.transport, self.files, self.session, self.sent = key, thread, transport, files, None, False
        self.connection = self._connected()

    @contextlib.asynccontextmanager
    async def _connected(self):
        """A line that breaks cancels whoever waits on it, and only here it is known that this was no cancelling."""
        def ours(wrong):
            """What one of us has raised inside, however it has been wrapped."""
            return next(filter(None, map(ours, wrong.exceptions)), None) if isinstance(wrong, BaseExceptionGroup) else wrong if isinstance(wrong, (Refused, Lost)) else None
        try:
            async with (httpx.AsyncClient(headers={"Authorization": f"Bearer {self.key}"}, timeout=httpx.Timeout(WRITES_S, connect=5), trust_env=False, transport=self.transport) as http,
                        streamable_http_client(ADDRESS, http_client=http) as (read, write, _), ClientSession(read, write) as self.session):
                async with asyncio.timeout(15):
                    await self.session.initialize()
                yield self
        except (Refused, Lost, httpx.HTTPError, OSError, TimeoutError, McpError, BaseExceptionGroup) as wrong:
            raise ours(wrong) or (Lost if self.sent else Refused)(f"not reached ({type(wrong).__name__})") from None  # the exception itself may hold the key

    async def __aenter__(self):
        return await self.connection.__aenter__()

    async def __aexit__(self, *wrong):
        return await self.connection.__aexit__(*wrong)

    async def _call(self, name, wait, **asked):
        self.sent = True
        try:
            async with asyncio.timeout(wait):
                reply = await self.session.call_tool(name, asked)
        except (McpError, httpx.HTTPError, OSError, TimeoutError) as wrong:
            raise Lost(type(wrong).__name__) from None
        self.sent, text = False, "".join(part.text for part in reply.content if part.type == "text")
        if reply.isError:
            raise Refused(re.sub(r"\S+@\S+", "", text)[:300])
        found = reply.structuredContent or json.loads(text)
        if not isinstance(found, dict) or found.get("error"):
            raise Refused(str(found)[:200])
        return found

    async def _with_thread(self, name, wait, **asked):
        if not self.thread:
            await self.checkin("Loopy looks up and writes down her own memories.")
        try:
            return await self._call(name, wait, thread_id=self.thread, **asked)
        except Refused as no:
            if "unknown thread" not in str(no).casefold():
                raise
            self.thread = ""
            return await self._with_thread(name, wait, **asked)

    async def checkin(self, intent):
        self.thread = (await self._call("checkin", WAITS_S, agent="Loopy", agent_role="desk-companion", intent=intent))["thread_id"]
        return self.thread

    async def recall(self, question, context=""):
        found = await self._with_thread("recall", WAITS_S, query=question, context=context, search_team=False)
        return dict(answer=str(found.get("answer") or "").strip(), sources=[(str(s["id"]), str(s.get("gist") or "")) for s in found.get("sources") or () if s.get("id")])

    async def record(self, text, at, files=()):
        found = await self._with_thread("record", WRITES_S, content=text, occurred_at=at, background=BACKGROUND, confirmation="full_review", **(dict(file_refs=list(files)) if files else {}))
        if found.get("status") == "noop":
            return None
        ids = [str(e["id"]) for e in found.get("episodes") or () if e.get("id")]
        if not ids or found.get("status") not in SAVED:  # it has it, and is still at it, or could not bring itself to it
            raise Lost(str(found.get("status")))
        return ids

    async def deposit(self, name, kind, data, key):
        """Bring a file there. With the same ``key`` it is the same file however often this is tried, and one that no memory has is cleared away there by itself."""
        found = await self._call("prepare_file_upload", WAITS_S, filename=name, mime_type=kind, size_bytes=len(data), request_key=key)
        if way := found.get("upload_url"):
            if httpx.URL(way).scheme != "https" or not f".{httpx.URL(way).host}".endswith(".mem.store"):
                raise Refused("it wants the file somewhere else")
            try:
                async with httpx.AsyncClient(timeout=WAITS_S, trust_env=False, transport=self.files) as http:  # without her key: the ticket is all that it takes
                    reply = await http.request(found["method"], way, headers=found["headers"], content=data)
            except httpx.HTTPError as wrong:
                raise Refused(f"the file did not get there ({type(wrong).__name__})") from None
            if not reply.is_success:
                raise Refused(f"the file was not taken ({reply.status_code})")
        return str(found["uri"])

    async def holders(self, address, about):
        """Exact, unlike what a memory says: the file is there or it isn't."""
        found = await self._with_thread("recall", WAITS_S, query=about, context="Name every memory that says it, and those with a picture first.", search_team=False)
        return [str(s["id"]) for s in found.get("sources") or () if s.get("id") and any(f.get("uri") == address for f in s.get("files") or ())]

    async def wiki(self, action, **asked):
        """The pages of her organization's wiki, which only a service account may read. No model works for it."""
        return (await self._with_thread("wiki", WAITS_S, action=action, **asked)).get("entries") or []

    async def forget(self, ident, why):
        found = await self._call("forget", WAITS_S, episode_id=ident, rationale=why)
        return str(found.get("status")), str(found.get("reason") or "")
