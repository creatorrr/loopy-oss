import asyncio
import json
import stat

import pytest

import loopy.operator.sidechannel as loopy_sidechannel
from loopy.operator.sidechannel import Sidechannel, decode_packet, request


async def echo(value):
    return {"ok": True, **value}


@pytest.mark.asyncio
async def test_private_socket_round_trip_status_and_cleanup(tmp_path):
    path = tmp_path / "private" / "control.sock"
    called = []
    async def handler(value):
        called.append(value)
        return {"ok": True, "state": "asleep"}
    channel = Sidechannel(path, handler)
    await channel.start()
    try:
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert await request(path, {"id": "one", "command": "status"}) == {"ok": True, "state": "asleep"}
        assert called == [{"id": "one", "command": "status"}]
    finally:
        await channel.close()
    assert not path.exists()
    await channel.close()


@pytest.mark.asyncio
async def test_active_socket_cannot_be_replaced(tmp_path):
    path = tmp_path / "p" / "c.sock"
    first, second = Sidechannel(path, echo), Sidechannel(path, echo)
    await first.start()
    try:
        with pytest.raises(OSError):
            await second.start()
        assert (await request(path, {"command": "status"}))["ok"]
        await second.close()
        assert path.exists()
    finally:
        await first.close()


@pytest.mark.asyncio
async def test_cleanup_preserves_replacement_path(tmp_path):
    path = tmp_path / "p" / "c.sock"
    channel = Sidechannel(path, echo)
    await channel.start()
    path.unlink()
    path.write_text("another owner")
    await channel.close()
    assert path.read_text() == "another owner"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["symlink", "public"])
async def test_unsafe_directory_rejected(tmp_path, kind):
    path = tmp_path / "p"
    if kind == "public":
        path.mkdir(mode=0o755)
    else:
        target = tmp_path / "target"
        target.mkdir(mode=0o700)
        path.symlink_to(target, target_is_directory=True)
    with pytest.raises(PermissionError):
        await Sidechannel(path / "c.sock", echo).start()


@pytest.mark.asyncio
@pytest.mark.parametrize("packet", [b"[]\n", b'{"id":1,"id":2}\n', b'{"x":NaN}\n',
                                    b"\xff\n", b"{" + b" " * 1000 + b"}\n"])
async def test_malformed_or_oversize_never_reaches_handler(tmp_path, packet):
    called = []
    async def handler(value):
        called.append(value)
        return {}
    path = tmp_path / "p" / "c.sock"
    channel = Sidechannel(path, handler, max_packet=256)
    await channel.start()
    try:
        reader, writer = await asyncio.open_unix_connection(path)
        writer.write(packet)
        await writer.drain()
        response = await asyncio.wait_for(reader.readline(), 1)
        assert json.loads(response)["error"] == "invalid_packet"
        assert called == []
        writer.close()
        await writer.wait_closed()
    finally:
        await channel.close()


@pytest.mark.asyncio
async def test_slow_clients_bounded_and_dropped(tmp_path):
    path = tmp_path / "p" / "c.sock"
    channel = Sidechannel(path, echo, max_clients=1, timeout=.05)
    await channel.start()
    first = second = None
    try:
        read1, first = await asyncio.open_unix_connection(path)
        first.write(b'{"command":')
        await first.drain()
        read2, second = await asyncio.open_unix_connection(path)
        assert await asyncio.wait_for(read2.read(), .5) == b""
        assert await asyncio.wait_for(read1.read(), .5) == b""
        assert len(channel._clients) <= 1
    finally:
        for writer in (first, second):
            if writer:
                writer.close()
                await writer.wait_closed()
        await channel.close()


@pytest.mark.asyncio
async def test_same_uid_admission(tmp_path, monkeypatch):
    path = tmp_path / "p" / "c.sock"
    channel = Sidechannel(path, echo)
    await channel.start()
    try:
        monkeypatch.setattr(loopy_sidechannel, "same_user", lambda sock: False)
        reader, writer = await asyncio.open_unix_connection(path)
        assert await asyncio.wait_for(reader.read(), .5) == b""
        writer.close()
        await writer.wait_closed()
    finally:
        await channel.close()


@pytest.mark.asyncio
async def test_replay_ids_reach_host_unchanged_for_deduplication(tmp_path):
    receipts, effects = {}, []
    async def dedup_host(packet):
        if packet["id"] not in receipts:
            effects.append(packet["command"])
            receipts[packet["id"]] = {"id": packet["id"], "ok": True, "outcome": "accepted"}
        return receipts[packet["id"]]
    path = tmp_path / "p" / "c.sock"
    channel = Sidechannel(path, dedup_host)
    await channel.start()
    try:
        packet = {"id": "retry", "command": "wake"}
        assert await request(path, packet) == await request(path, packet)
        assert effects == ["wake"]
    finally:
        await channel.close()


def test_reject_unterminated_packet():
    with pytest.raises(ValueError):
        decode_packet(b"{}")


@pytest.mark.asyncio
async def test_status_to_missing_socket_does_not_create_directory(tmp_path):
    path = tmp_path / "missing" / "control.sock"
    with pytest.raises(FileNotFoundError):
        await request(path, {"id": "status", "command": "status"})
    assert not path.parent.exists()


@pytest.mark.asyncio
async def test_handler_errors_redacted_and_response_bound(tmp_path):
    async def handler(value):
        if value["command"] == "error":
            raise RuntimeError("SECRET_PAYLOAD")
        return {"too_big": "x" * 1024}
    path = tmp_path / "p" / "c.sock"
    channel = Sidechannel(path, handler, max_packet=256)
    await channel.start()
    try:
        assert (await request(path, {"command": "error"}))["error"] == "command_failed"
        assert (await request(path, {"command": "big"}))["error"] == "response_too_large"
    finally:
        await channel.close()
