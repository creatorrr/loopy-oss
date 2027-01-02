"""The way to the screen on Loopy's chest: hands it pictures over plain HTTP and tells it over ESPHome's own protocol to fetch them. A process of its own.

It runs in a Python that has aioesphomeapi (``~/.local/share/loopy/chest-venv``), because that wants another protobuf than the app, and because whatever happens to
the screen or the network then happens here. It imports nothing of Loopy, gets nobody's keys and knows nothing but the picture that it is handed. One line of JSON each way:

    in     {"host": "192.0.2.60", "key": ""}                                     first of all, once
           {"show": "<the file in base64>", "id": "a3", "grey": true, "keep": false}    or {"show": null, "id": "a3", ...} if it is still the same one
           {"blank": true}
    out    {"link": "up"}  {"link": "down", "why": "TimeoutError"}
           {"shown": "a3"}  {"busy": "a3"}  {"failed": "a3"}  {"touched": [240, 400]}  {"button": "ok"}  {"battery": 87}

When its input ends it waits until the screen has the last picture, for some seconds, and ends as well.
"""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import sys

PORT = 6053
# The program on the screen is not supplied, and docs/operation.md says what it has to do. On its battery ours sleeps while nobody is there, and looks for this
# computer for 25 s every quarter of an hour, or every hour after a day. So a try at its address, one at its name and the waits after them take less than that together, or it would sleep on.
REACHES_S, AGAIN_S = 7., 3.
NAME = "chest.local"  # what it calls itself, for when its address has changed
LISTS_S, LAST_S = 10., 5.
LARGEST = 1 << 22  # of a line


def say(**row):
    print(json.dumps(row), flush=True)


class Pictures:
    """A web server with one picture, for one reader."""

    def __init__(self):
        self.file, self.name, self.reader, self.server, self.at = b"", "", None, None, None

    async def open(self, towards):
        """Returns the address under which the screen finds this computer. It stays the same as long as it can, because by that the screen knows a picture again."""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((towards, PORT))  # sends nothing, and says which of its addresses this computer would use
            here = s.getsockname()[0]
        self.reader = towards
        if self.server is None or self.at != here:
            self.close()
            self.at, self.server = here, await asyncio.start_server(self._serve, here, 0)
        return f"http://{here}:{self.server.sockets[0].getsockname()[1]}"

    async def _serve(self, reader, writer):
        try:
            if writer.get_extra_info("peername")[0] != self.reader:
                return
            asked = (await asyncio.wait_for(reader.readline(), 5)).split()
            while (await asyncio.wait_for(reader.readline(), 5)).strip():
                pass
            there = len(asked) > 1 and asked[0] in (b"GET", b"HEAD") and asked[1] == f"/{self.name}.png".encode() and bool(self.file)
            body = self.file if there else b""
            writer.write(f"HTTP/1.1 {'200 OK' if there else '404 Not Found'}\r\nContent-Type: image/png\r\nContent-Length: {len(body)}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n".encode()
                         + body * (asked[:1] == [b"GET"]))
            await writer.drain()
        except (TimeoutError, OSError, ValueError):
            pass
        finally:
            writer.close()

    def close(self):
        if self.server is not None:
            self.server.close()
            self.server = None


def heard(call):
    """What the screen says of itself, in the words of this process, or None. ESPHome puts "esphome." before the name of an event."""
    name, data = call.service.rsplit(".", 1)[-1].removeprefix("chest_"), call.data
    if name in ("shown", "failed", "busy"):
        return {name: str(data.get("id", ""))}
    if name == "touched":
        try:
            return dict(touched=[min(479, max(0, int(float(data["x"])))), min(799, max(0, int(float(data["y"]))))])
        except (KeyError, ValueError, OverflowError):
            return None
    return dict(button=str(data.get("name", ""))[:20]) if name == "button" else None


class Link:
    def __init__(self, host, key):
        self.host, self.key = host, key
        self.pictures, self.base, self.client, self.does = Pictures(), "", None, {}
        self.tries = 0  # in vain, one after the other
        self.last, self.done = None, asyncio.Event()  # the last thing it was told to do, and whether the screen has answered it
        self.done.set()

    async def keep(self):
        """The connection, for as long as this runs."""
        wait, told = 1., set()
        while True:
            gone = asyncio.Event()
            try:
                await asyncio.wait_for(self._connect(gone), REACHES_S)
                say(link="up")
                wait, told, self.tries = 1., set(), 0
                await gone.wait()
                why = "it is gone"
            except Exception as wrong:  # and only what kind, since a key may stand in the rest
                why = type(wrong).__name__
                self.tries += 1
            await self._leave()
            if why not in told:  # it may sleep for days
                say(link="down", why=why)
                told.add(why)
            await asyncio.sleep(wait)
            wait = min(AGAIN_S, 2 * wait)

    async def _connect(self, gone):
        from aioesphomeapi import APIClient

        host = NAME if self.key and self.tries % 2 else self.host  # only with a key, by which it knows that it is hers
        found = await asyncio.get_running_loop().getaddrinfo(host, PORT, family=socket.AF_INET, type=socket.SOCK_STREAM)
        there = found[0][4][0]
        self.base = await self.pictures.open(there)
        self.pictures.reader = None  # until it has shown that it knows the key
        client = self.client = APIClient(there, PORT, noise_psk=self.key or None, client_info="Loopy", keepalive=15.)

        async def over(_expected):
            gone.set()
        await client.connect(on_stop=over, login=True)
        self.pictures.reader = there
        entities, does = await asyncio.wait_for(client.list_entities_services(), LISTS_S)
        self.does = {one.name: one for one in does}
        batteries = {e.key for e in entities if getattr(e, "device_class", "") == "battery" or getattr(e, "unit_of_measurement", "") == "%"}

        def state(value):
            if value.key in batteries and not getattr(value, "missing_state", False) and value.state == value.state:
                say(battery=round(value.state))
        client.subscribe_service_calls(self.answer)
        client.subscribe_states(state)

    async def _leave(self):
        client, self.client, self.does, self.pictures.reader = self.client, None, {}, None
        if client is not None:
            try:
                await client.disconnect(force=True)
            except Exception:
                pass

    def answer(self, call):
        if (row := heard(call)) is None:
            return
        if self.last is not None and row.get("shown", row.get("failed")) == self.last:
            self.done.set()
        say(**row)

    async def order(self, row):
        name = "blank" if row.get("blank") else "show"
        ident = str(row.get("id", ""))
        does = self.does.get(name)
        if does is None or self.client is None:
            return say(failed=ident)
        if row.get("show"):
            self.pictures.file, self.pictures.name = base64.b64decode(row["show"]), ident
        has = dict(url=f"{self.base}/{ident}.png", id=ident, grey=bool(row.get("grey")), keep=bool(row.get("keep")))
        self.last = ident
        self.done.clear()
        try:
            await self.client.execute_service(does, {a.name: has.get(a.name, _nothing(a)) for a in does.args})
        except Exception:
            say(failed=ident)


def _nothing(argument):
    return {"BOOL": False, "INT": 0, "FLOAT": 0., "STRING": ""}.get(getattr(argument.type, "name", ""), [])


async def main():
    loop = asyncio.get_running_loop()
    orders = asyncio.StreamReader(limit=LARGEST)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(orders), sys.stdin)
    first = json.loads(await orders.readline())
    link = Link(first["host"], first.get("key") or "")
    keeping = asyncio.create_task(link.keep())
    try:
        while line := await orders.readline():
            await link.order(json.loads(line))
        if link.client is not None:
            await asyncio.wait_for(link.done.wait(), LAST_S)
    except TimeoutError:
        pass
    finally:
        keeping.cancel()
        await asyncio.gather(keeping, return_exceptions=True)
        await link._leave()


if __name__ == "__main__":
    asyncio.run(main())
