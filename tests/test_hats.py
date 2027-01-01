"""The switch in her hat, as far as it can be tried without a hat: what a sensor really sent on 27 December 2026, with another address, and everything
that can go wrong with whoever listens to it."""

import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace

import pytest

from loopy.devices import hat_radio
from loopy.devices.hat_radio import Sorter, address, decode
from loopy.operator.hats import Bench, watch
from loopy.perception.hat import HANDS_S, SETTLED_S, SILENT_S, Hat
from loopy.runtime import hats
from loopy.runtime.config import app_arguments, defaults
from loopy.runtime.hats import Hats

HERS, MAKER = "02:00:00:00:00:01", "a90b0101000b14000a010000000002"
# (seconds, packet, 0 when the switch felt the magnet) of a bench test of half an hour, and whether it said anything new
BENCH = [(0, 51, 1), (90.1, 52, 0), (94.4, 53, 1), (99.7, 54, 0), (104.3, 55, 1), (110., 56, 0), (114.2, 57, 1), (119.1, 58, 0), (122.6, 59, 1),
         (127.5, 60, 0), (130.3, 61, 1), (146.5, 62, 1), (448.6, 63, 1), (590.4, 64, 0), (592.5, 65, 1), (592.8, 66, 1), (614., 67, 1), (676.2, 68, 0),
         (795.9, 69, 1), (812.1, 70, 1), (964.2, 71, 1), (969.5, 72, 1), (974.8, 73, 1), (980.1, 74, 1), (1132.2, 75, 1), (1137.4, 76, 1), (1142.7, 77, 1),
         (1148., 78, 1), (1153.3, 79, 1), (1158.6, 80, 1), (1163.9, 81, 1), (1219.9, 82, 0)]


def raw(packet, window):
    return f"4400{packet:02x}01642d{window:02x}3f00006402"


def test_a_report_is_understood_to_its_last_byte_or_not_at_all():
    assert decode("44003001642d013f01006401") == dict(packet=0x30, battery=100, window=1)
    assert decode("44003a01642d003f2dff6401")["window"] == 0  # a 2d among the values of another is none
    assert decode("4400300164") == dict(packet=0x30, battery=100)
    for wrong in ("", "44003001", "45003001642d01", "44002d02", "44002d002d01", "44009901", "00"):
        assert decode(wrong) is None
    assert address(MAKER) == HERS and address("4c000215") is None and address("a90b0a0100") is None and address("a90b99") is None


def test_the_ear_passes_each_report_on_once_and_with_its_address():
    told = []
    ear = Sorter(told.append)
    ear.hear(10., "a", raw(1, 1), "", -40)
    assert not told  # nobody knows yet whose that is
    ear.hear(10.3, "a", "", MAKER, -40)
    for i in range(30):
        ear.hear(10.4 + i / 20, "a", raw(1, 1), "", -40)
    ear.hear(12.5, "a", raw(2, 0), "", -40)
    ear.hear(12.6, "b", raw(9, 0), "", -90)  # somebody else's, and it never says who it is
    ear.hear(16., "b", "", MAKER.replace("01000000", "07000000"), -90)
    ear.hear(17., "a", "440099", MAKER, -40)
    assert [(row["address"], row["packet"], row["window"], row["at"]) for row in told] == [(HERS, 1, 1, 10.), (HERS, 2, 0, 12.5)]


class Bluetooth:
    """As much of pyobjc's CoreBluetooth and Foundation as the ear needs, with a sensor that says two things and a radio that is allowed or not."""

    def __init__(self, state):
        said = [(raw(1, 1), ""), ("", MAKER), (raw(1, 1), ""), (raw(2, 0), "")]
        key = type("CBUUID", (), dict(UUIDString=lambda self: "FCD2"))()
        options, rounds = [], iter(range(3))

        class Manager:
            def initWithDelegate_queue_(self, ear, queue):
                self.ear = ear
                return self

            def state(self):
                return state

            def scanForPeripheralsWithServices_options_(self, services, how):
                options.append(how)

        manager = Manager()

        def wait(_):
            if next(rounds, None) is None:
                raise BrokenPipeError
            if not options and state != 5:
                manager.ear.centralManagerDidUpdateState_(manager)
            elif not options:
                manager.ear.centralManagerDidUpdateState_(manager)
                peer = SimpleNamespace(identifier=lambda: SimpleNamespace(UUIDString=lambda: "PEER"))
                for service, maker in said:
                    data = dict(service={key: bytes.fromhex(service)} if service else None, maker=bytes.fromhex(maker) if maker else None)
                    manager.ear.centralManager_didDiscoverPeripheral_advertisementData_RSSI_(manager, peer, data, -44)

        self.options = options
        self.core = SimpleNamespace(CBCentralManager=SimpleNamespace(alloc=lambda: manager), CBCentralManagerScanOptionAllowDuplicatesKey="again",
                                    CBAdvertisementDataManufacturerDataKey="maker", CBAdvertisementDataServiceDataKey="service")
        self.foundation = SimpleNamespace(
            NSObject=type("NSObject", (), dict(alloc=classmethod(lambda cls: cls()), init=lambda self: self)),
            NSDate=SimpleNamespace(dateWithTimeIntervalSinceNow_=lambda s: s), NSRunLoop=SimpleNamespace(currentRunLoop=lambda: SimpleNamespace(runUntilDate_=wait)))


@pytest.mark.parametrize("state", [5, 3])
def test_the_ear_itself_tells_of_the_radio_and_of_her_sensor(monkeypatch, capsys, state):
    air = Bluetooth(state)
    monkeypatch.setitem(sys.modules, "CoreBluetooth", air.core)
    monkeypatch.setitem(sys.modules, "Foundation", air.foundation)
    with pytest.raises(BrokenPipeError):  # nobody reads it any more
        hat_radio.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0] == dict(radio=state) and rows[-1] == dict(radio=state)
    assert [(r["address"], r["packet"], r["window"]) for r in rows if "window" in r] == ([(HERS, 1, 1), (HERS, 2, 0)] if state == 5 else [])
    assert air.options == ([{"again": True}] if state == 5 else [])


def follow(rows, until, *, copies=6, lost=()):
    """[(when, what)] of all the news in a stretch of reports, each sent ``copies`` times over within a second and a half."""
    hat, news = Hat(), []
    sent = sorted((at + 1.5 * i / copies, packet, window) for at, packet, window in rows for i in range(copies) if (packet, i) not in lost)
    for tick in range(int(until * 10)):
        now = tick / 10
        while sent and sent[0][0] <= now:
            _, packet, window = sent.pop(0)
            hat.report(now, window == 0, packet, 100)
        if what := hat.news(now):
            news.append((round(now, 1), what))
    return hat, news


def test_half_an_hour_on_the_bench_is_told_as_it_was():
    hat, news = follow(BENCH, 1300)
    changes = [(at, "off" if window else "on") for (at, _, window), (_, _, before) in zip(BENCH[1:], BENCH, strict=False) if window != before]
    assert len(changes) == 15 and [what for _, what in news] == [what for _, what in changes]
    assert all(SETTLED_S <= told - at < SETTLED_S + .3 for (told, _), (at, _) in zip(news, changes, strict=True))
    assert hat.state(1300) == "on" and hat.battery == 100 and not hat.flickers(1300)


def test_one_burst_is_one_event_also_when_most_of_it_is_lost_or_comes_late():
    rows = [(1., 1, 1), (10., 2, 0), (30., 3, 1)]
    assert [what for _, what in follow(rows, 40)[1]] == ["on", "off"]
    assert [what for _, what in follow(rows, 40, lost={(p, i) for p in (1, 2, 3) for i in range(5)})[1]] == ["on", "off"]
    hat = Hat()
    hat.report(1., False, 7)
    hat.report(2., True, 8)
    hat.report(2.1, False, 7)  # an echo of the one before
    assert hat.on and hat.since == 2.


def test_silence_is_never_taken_for_a_bare_head():
    hat = Hat()
    assert hat.state(0.) == "unknown" and not hat.worn(0.)
    hat.report(1., False, 1)
    hat.report(5., True, 2)
    assert hat.state(5. + SILENT_S - 1) == "on" and hat.state(5. + SILENT_S + 1) == "unknown"
    assert hat.worn(1e6) and hat.keeps_her_up(1e6)
    hat.report(2e6, True, 3)
    assert hat.state(2e6) == "on" and hat.since == 5.
    hat.lost()
    assert hat.state(2e6) == "unknown" and hat.worn(2e6)
    hat.report(2e6 + 9, False, 4)  # taken off while nobody listened: it is off, nobody knows since when, and it is no news
    assert hat.state(2e6 + 9) == "off" and hat.since is None and hat.news(2e6 + 60) is None and not hat.keeps_her_up(2e6 + 60)


def test_what_was_already_so_when_she_began_to_listen_is_no_news():
    for on in (False, True):
        hat = Hat()
        hat.report(1., on, 1)
        assert hat.news(100.) is None and hat.worn(100.) is on


def test_hands_are_at_it_for_a_moment_after_every_change_and_a_flickering_switch_is_not_a_hand_for_ever():
    hat = Hat()
    hat.report(0., False, 0)
    assert not hat.still(0.)
    hat.report(10., True, 1)
    assert hat.still(10.) and hat.still(10. + HANDS_S - .1) and not hat.still(10. + HANDS_S)
    assert hat.news(10. + SETTLED_S - .1) is None and hat.news(10. + SETTLED_S) == "on" and hat.news(20.) is None
    hat.report(30., False, 2)
    hat.report(31., True, 3)  # only shifted
    assert hat.news(40.) is None
    news, still = [], 0
    for i in range(300):  # five minutes at the edge of the magnet
        hat.report(100. + i, bool(i % 2), 4 + i)
        news.append(hat.news(100.5 + i))
        still += hat.still(100.5 + i)
        assert hat.worn(100.5 + i) or i < 4
    assert not any(news) and hat.flickers(399.) and still < 25


def test_somebody_who_has_looked_is_believed_until_the_switch_closes_anew():
    hat = Hat()
    hat.report(0., False, 1)
    hat.report(9., True, 2)
    hat.waited_for = True
    hat.look()
    assert not hat.keeps_her_up(9.5) and not hat.still(9.5) and hat.news(11.) is None
    hat.report(20., True, 3)  # a dead magnet still stuck to it
    assert not hat.keeps_her_up(20.)
    hat.report(30., False, 4)
    hat.report(40., True, 5)
    assert hat.worn(40.) and hat.keeps_her_up(40.)


# Whoever listens.


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(hats, "folder", lambda: tmp_path / "hats")
    hats.write("sensor.json", dict(address=HERS))
    return tmp_path


def play_like(script):
    host = SimpleNamespace(clock=time.monotonic, provider=None, motion=SimpleNamespace(), runtime=None)
    return Hats(host, command=(sys.executable, "-I", "-u", "-c", "import json, sys, time\ndef tell(**row): print(json.dumps(row), flush=True)\n" + script))


async def until(ready, limit=8.):
    async with asyncio.timeout(limit):
        while not ready():
            await asyncio.sleep(.01)


async def test_an_ear_that_dies_is_started_again_and_what_was_known_is_no_longer_sure(home):
    h = play_like(f"""
tell(radio=5)
tell(at=time.time(), address="02:00:00:00:00:09", packet=1, window=0, battery=9, rssi=-1)
tell(at=time.time(), address="{HERS}", packet=1, window=1, battery=90, rssi=-1)
tell(at=time.time(), address="{HERS}", packet=2, window=0, battery=90, rssi=-1)
time.sleep(.3)
sys.exit(3)
""")
    task = asyncio.create_task(h.run())
    await until(lambda: h.hat.on)
    assert h.status()["state"] == "on" and h.status()["battery"] == 90 and h.status()["listening"]
    await until(lambda: h.why == "its process ended")
    assert h.hat.state(h.clock()) == "unknown" and h.hat.worn(h.clock()) and h.status()["why"] == "its process ended"
    await until(lambda: h.status()["listening"], 4.)  # another one
    assert not task.done() and json.loads((home / "hats/last.json").read_text()) == dict(on=True)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("script, why", [
    ("while True:\n    tell(radio=3)\n    time.sleep(.1)", hats.REFUSED),  # it lives on, and says so every time
    ("tell(radio=4)\ntime.sleep(9)", "Bluetooth is not on (4)"),
    ("print('no json', flush=True)\ntime.sleep(9)", "JSONDecodeError"),
    ("import nobody_has_this", "its process ended"),
    ("import os\nos.abort()", hats.KILLED),
    ("time.sleep(9)", "it no longer answers")])
async def test_an_ear_that_is_refused_broken_or_silent_stops_nobody_and_claims_nothing(home, monkeypatch, script, why):
    monkeypatch.setattr(hats, "QUIET_S", .6)
    h = play_like(script)
    task = asyncio.create_task(h.run())
    await until(lambda: h.why == why)
    assert not task.done() and h.status()["state"] == "unknown" and not h.hat.worn(h.clock())
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_the_ear_ends_with_play_and_gets_nobodys_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not for a radio")
    told = []
    code = "import json, os, time\nprint(json.dumps(dict(pid=os.getpid(), env=sorted(os.environ))), flush=True)\ntime.sleep(60)"
    task = asyncio.create_task(hats.listen((sys.executable, "-I", "-u", "-c", code), told.append))
    await until(lambda: told)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    with pytest.raises(ProcessLookupError):
        os.kill(told[0]["pid"], 0)
    assert "GEMINI_API_KEY" not in told[0]["env"]


async def test_only_her_own_sensor_counts_and_a_radio_that_is_switched_off_knows_nothing(home):
    h = play_like("")
    h.address = HERS
    h.take(dict(radio=5))
    h.take(dict(at=time.time(), address="02:00:00:00:00:09", packet=1, window=0, battery=9, rssi=-1))
    assert h.hat.on is None
    h.take(dict(at=time.time(), address=HERS, packet=1, window=0, battery=90, rssi=-1))
    assert h.status()["state"] == "on"
    h.take(dict(radio=4))
    assert h.status()["state"] == "unknown" and h.hat.worn(h.clock())


async def test_no_python_for_it_is_no_reason_to_stop_play(home):
    h = Hats(SimpleNamespace(clock=time.monotonic, provider=None, motion=SimpleNamespace(), runtime=None), command=("/nowhere/python",))
    task = asyncio.create_task(h.run())
    await until(lambda: h.why == "there is no Python with CoreBluetooth at /nowhere/python")
    assert not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_a_hat_that_was_on_when_play_ended_may_still_be_on(home):
    hats.write("last.json", dict(on=True))
    h = play_like("tell(radio=5)\ntime.sleep(9)")
    task = asyncio.create_task(h.run())
    await until(lambda: h.radio == 5)
    assert h.status()["state"] == "unknown" and h.hat.keeps_her_up(h.clock()) and h.hat.news(h.clock()) is None
    h.look()
    assert json.loads((home / "hats/last.json").read_text()) == dict(on=False)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def bench(home, **clock):
    (home / "hats/sensor.json").unlink()
    return Bench(command=("nobody",), **clock)


def test_the_bench_learns_the_sensor_nearby_that_feels_a_magnet_and_shows_it_in_big_letters(home):
    now = [100.]
    b = bench(home, clock=lambda: now[0], wall=lambda: now[0])

    def hear(address, packet, window, rssi=-45):
        now[0] += 1.
        b.take(dict(at=now[0], address=address, packet=packet, window=window, battery=77, rssi=rssi))
    b.take(dict(radio=5))
    b.why = ""
    assert "No sensor is known yet. Bring the magnet" in b.page() and "Nobody knows" in b.page()
    hear("02:00:00:00:00:09", 1, 1, -88)
    hear("02:00:00:00:00:09", 2, 0, -88)  # a door next door
    hear(HERS, 1, 1)
    hear(HERS, 2, 1)
    assert b.address is None
    hear(HERS, 3, 0)
    assert b.address == HERS and hats.read("sensor.json") == dict(address=HERS)
    assert "It is on" in b.page() and "42m" in b.page() and "battery 77 %" in b.page()
    hear(HERS, 4, 1)
    assert "It is off" in b.page() and "changed 1 times" in b.page()
    now[0] += SILENT_S + 1
    assert "When last heard of it was off" in b.page() and not (home / "hats/last.json").exists()
    b.radio, b.why = None, "its process ended"
    assert "Not listening: its process ended." in b.page()


def test_ten_times_on_and_off_is_not_taken_for_a_bad_magnet(home):
    now = [100.]
    b = bench(home, clock=lambda: now[0], wall=lambda: now[0])
    b.why = ""
    for i in range(21):
        now[0] += 2.5
        b.take(dict(at=now[0], address=HERS, packet=i, window=i % 2, battery=77, rssi=-45))
    assert "changed 19 times" in b.page() and "If nobody moves anything" in b.page()


async def test_the_bench_goes_on_showing_while_nobody_can_listen(home):
    pages = []
    task = asyncio.create_task(watch(bench(home), pages.append))
    await until(lambda: len(pages) > 3)
    assert not task.done() and "there is no Python with CoreBluetooth" in pages[-1]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def test_a_replay_plays_the_reports_in_their_time(tmp_path):
    script = tmp_path / "reports.jsonl"
    script.write_text("".join(json.dumps(row) + "\n" for row in (dict(at=50., raw=raw(1, 1)), dict(at=50.2, raw=raw(2, 0)), dict(at=50.3, raw="4500"), dict(at=50.4, lost=True))))

    async def play():
        h = Hats(SimpleNamespace(clock=time.monotonic, provider=None, motion=SimpleNamespace(), runtime=None), script=script)
        began, task = time.monotonic(), asyncio.create_task(h.run())
        await until(lambda: h.hat.on is not None)
        assert not h.hat.on
        await until(lambda: h.hat.on)
        assert time.monotonic() - began > .19 and h.status()["state"] == "on" and "why" not in h.status()
        await until(lambda: not h.hat.listening)
        assert not task.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(play())


def test_it_is_off_unless_somebody_asks_for_it():
    arguments = app_arguments(defaults(), "control", "coordination", None)
    assert "--hats" not in arguments or arguments[arguments.index("--hats") + 1] == "off"
    assert "--hats-file" not in arguments
