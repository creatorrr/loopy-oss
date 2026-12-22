"""Robot-owned rollup confirmations, with an in-process MCP double only."""
import asyncio
import json

import pytest

from loopy.providers.gpt_intent import local_request
from loopy.providers.memstore import MemStore, NoIssue, UnknownThread
from loopy.providers.rollups import RollupChange
from loopy.runtime.tools import runtime_tools
from tests.test_gemini_runtime import until
from tests.test_gpt_live import rig


class Store:
    def __init__(self):
        self.calls = []
        self.rows = [dict(subscription_id="private-id", topic="Rockets", schedule="30 8 * * *",
                          delivery="email", status="active", kind="topic")]
        self.fail = None

    async def __call__(self, name, *, current, **args):
        assert current()
        self.calls.append((name, args))
        if name == "checkin":
            return dict(thread_id="my-thread", overview="A private priority.", asks=["secret"])
        assert name == "rollups" and args.pop("thread_id") == "my-thread"
        action = args.pop("action")
        if action == "list":
            return {"subscriptions": self.rows}
        if self.fail:
            raise self.fail
        if action == "read":
            assert args == {"subscription_id": "private-id"}
            return dict(**args, body_md="Three launches.", sources=["secret"])
        if action == "create":
            return dict(**args, subscription_id="new-id", status="active", next_fire_local="08:00 (UTC)")
        assert args["subscription_id"] == "private-id"
        status = {"pause": "paused", "resume": "active", "cancel": "canceled", "run_now": "pending"}.get(action, "active")
        return dict(**args, status=status)


def current():
    return True


def parse(phrase):
    name, args = local_request(phrase)
    assert name == "memstore_rollups"
    return args


async def test_explicit_workspace_brief_never_selects_personal_credentials_or_forwards_roster():
    store = Store()
    calls = []
    async def workspace(name, *, current, **args):
        calls.append((name, args))
        return dict(overview="Launch Tuesday. owner@example.org", team=["secret"], thread_id="other")
    client = MemStore(store, workspace)
    name, args = local_request("Loopy, give me the workspace briefing.")
    result = await client.run(name, args, current)
    assert result == {"status": "workspace_overview", "text": "Launch Tuesday. [private]"}
    assert len(calls) == 1 and calls[0][0] == "checkin" and not store.calls and client._thread is None
    assert await MemStore(store).run(name, args, current) == {"status": "workspace_unavailable"}
    assert not store.calls
    for words in ("List my workspace rollups.", "Read the latest team rollup."):
        result = await client.run("memstore_rollups", parse(words), current)
        assert result == {"status": "workspace_rollups_unavailable"}
    assert len(calls) == 1 and not store.calls
    name, args = local_request("Give me my personal briefing.")
    assert await client.run(name, args, current) == {"status": "personal_overview", "text": "A private priority."}
    await client.run("memstore_rollups", parse("List my MemStore rollups"), current)
    assert [name for name, _ in store.calls] == ["checkin", "rollups"] and len(calls) == 1


async def test_rollup_read_requires_exactly_one_topic_and_filters_ids():
    store = Store()
    client = MemStore(store)
    listed = await client.run("memstore_rollups", parse("Check my Mem Store roll ups."), current)
    assert listed == {"status": "listed", "text": "Rockets (active, email)"}
    for text in ("Read my latest rollup", "Read the rockets digest", "Read my roll up about Rockets",
                 "What's in my latest roll-up?", "Read me the rockets rollup", "What did my last rollup say?"):
        result = await client.run("memstore_rollups", parse(text), current)
        assert result == {"status": "latest_issue", "text": "Three launches."}
    store.fail = NoIssue()
    assert (await client.run("memstore_rollups", parse("Read the rockets rollup"), current))["status"] == "no_issues_yet"
    store.rows += [dict(store.rows[0], subscription_id="other")]
    for text in ("Read my latest rollup", "Cancel the rockets rollup"):
        assert (await client.run("memstore_rollups", parse(text), current))["status"] == "ambiguous_topic"
    store.rows.clear()
    for words in ("List rollups", "What rollups do I have?", "Which roll-ups am I subscribed to?",
                  "Read me my MemStore rollups.", "Do I have any digests?"):
        assert (await client.run("memstore_rollups", parse(words), current))["status"] == "no_rollups"


@pytest.mark.parametrize("issue,status", [({"status": "pending"}, "preparing"), ({"nothing_new": True}, "nothing_new")])
async def test_pending_and_quiet_issues_do_not_speak_a_placeholder(issue, status):
    store = Store()
    async def call(name, **kwargs):
        data = await store(name, **kwargs)
        return data | issue if kwargs.get("action") == "read" else data
    result = await MemStore(call).run("memstore_rollups", parse("Read my latest rollup"), current)
    assert result == {"status": status}


@pytest.mark.parametrize("request_text,fields", [
    ("Create a rollup on forests weekdays at 8 AM", dict(action="create", topic="forests", schedule="0 8 * * 1-5", delivery="none")),
    ("Please create a daily rollup about violet rabbits at eight a.m., without email.",
     dict(action="create", topic="violet rabbits", schedule="0 8 * * *", delivery="none")),
    ("Create a daily rollup about bees at 12:15 PM by email", dict(action="create", topic="bees", schedule="15 12 * * *", delivery="email")),
    ("Create a rollup about progress on the boat on Fridays at 9 AM",
     dict(action="create", topic="progress on the boat", schedule="0 9 * * 5", delivery="none")),
    ("Move my Rockets rollup to every Tuesday at seven AM", dict(action="update", schedule="0 7 * * 2")),
    ("Change my Rockets digest to no email", dict(action="update", delivery="none")),
    ("Rename my Rockets rollup to Space", dict(action="update", topic="Space")),
    ("Pause the Rockets rollup", dict(action="pause")),
    ("Resume my Rockets roll up", dict(action="resume")),
    ("Cancel the Rockets rollup.", dict(action="cancel")),
    ("Run the Rockets digest now", dict(action="run_now", preview=False)),
    ("Preview my Rockets rollup", dict(action="run_now", preview=True)),
])
async def test_change_requires_a_proposal_and_rechecks_before_one_write(request_text, fields):
    store = Store()
    original = store.__call__
    payloads = []
    async def call(name, **args):
        if name == "rollups":
            payloads.append({k: v for k, v in args.items() if k not in ("thread_id", "current")})
        return await original(name, **args)
    client = MemStore(call)
    proposal = await client.run("memstore_rollups", parse(request_text), current)
    assert isinstance(proposal, RollupChange)
    assert payloads == [{"action": "list"}]
    assert "private-id" not in proposal.summary
    if fields["action"] == "cancel":
        assert "permanently" in proposal.summary
    if fields["action"] == "run_now":
        assert "email" in proposal.summary
    result = await client.run("memstore_rollups", proposal, current)
    if fields["action"] != "create":
        fields["subscription_id"] = "private-id"
    else:
        assert result["text"] == "08:00 (UTC)"
    assert payloads == [{"action": "list"}, {"action": "list"}, fields]
    assert result["status"] == ("preparing" if fields["action"] == "run_now" else "confirmed")


async def test_changed_delivery_and_unknown_write_are_not_retried():
    store = Store()
    client = MemStore(store)
    req = parse("Preview the rockets rollup")
    plan = await client.run("memstore_rollups", req, current)
    store.rows[0]["delivery"] = "none"
    assert (await client.run("memstore_rollups", plan, current))["status"] == "subscription_changed"
    assert len(store.calls) == 3
    proposal = await client.run("memstore_rollups", req, current)
    store.fail = UnknownThread()
    assert (await client.run("memstore_rollups", proposal, current))["status"] == "declined"
    assert len(store.calls) == 6


@pytest.mark.parametrize("case", ["confirmed", "other_turn", "unacknowledged", "late_ack", "generic_yes", "expired"])
async def test_live_rollup_confirmation_is_one_shot_in_the_same_conversation(case):
    store = Store()
    async with rig(memstore=MemStore(store), extra_tools=runtime_tools(True, True)) as (provider, peer, _):
        def settle(text, start):
            provider._delta("user", dict(delta=text, start_ms=start, end_ms=start + 400))
            provider._settle("user", provider.captions["user"])
        settle("Pause the rockets rollup.", 0)
        peer.function("memstore_rollups", 400, action="pause", topic="rockets")
        await until(lambda: any("needs_confirmation" in e.get("content", "") for e in peer.sent))
        proposal = next(e for e in peer.sent if "needs_confirmation" in e.get("content", ""))
        assert "private-id" not in json.dumps(peer.sent)
        if case == "late_ack":
            provider._delta("user", dict(delta="Confirm ", start_ms=500, end_ms=950))
        if case != "unacknowledged":
            peer.emit("commentary.appended", client_event_id=proposal["event_id"])
            await until(lambda: "acknowledged" in provider.context_deliveries.values())
        if case == "other_turn":
            settle("Tell me a joke.", 500)
        if case == "expired":
            scope, number, _, key, draft = provider._rollup_confirmation
            provider._rollup_confirmation = (scope, number, 0., key, draft)
        settle({"generic_yes": "Yes.", "late_ack": "rollup."}.get(case, "Confirm rollup."), 1000)
        if case != "generic_yes":
            peer.function("memstore_rollups", 1400, action="confirm")
            await until(lambda: len(peer.results) == 2)
        await until(lambda: not provider._lookups)
        settle("Confirm rollup.", 1500)
        peer.function("memstore_rollups", 1900, action="confirm")
        await asyncio.sleep(.01)
        assert len(store.calls) == (4 if case == "confirmed" else 2)


@pytest.mark.parametrize("text", ["Don't cancel the Rockets digest", "Pause my rollup", "He said confirm rollup",
                                  "Create a rollup on gardens at 7", "Create a rollup on food daily at 19 AM",
                                  "Preview my books and movies rollup", "If I cancel the team rollup"])
def test_ambiguous_or_incomplete_changes_are_never_actions(text):
    assert local_request(text) is None
