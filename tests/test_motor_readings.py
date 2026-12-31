"""Offline checks for the daemon bridge's read-only diagnostic packets."""

import json
import struct
import subprocess

import pytest

from loopy.devices.devices import RobotTaken, robot_owner, shared_lock_path
from tools.diagnostics import reachy_motor_readings as readings


def diagnostic_registers(model):
    flags = bytearray(7)
    flags[0], flags[6] = (0, 4) if model == 1190 else (1, 0)
    state = bytearray(31)
    struct.pack_into("<i", state, 0, 2048)
    struct.pack_into("<hh", state, 8, -99, -121)
    struct.pack_into("<i", state, 16, 1792)
    struct.pack_into("<H", state, 28, 70)
    state[30] = 41
    limits = bytearray(36)
    struct.pack_into("<i", limits, 0, -55)
    struct.pack_into("<HH", limits, 16, 885, 1193)
    struct.pack_into("<II", limits, 28, 4095, 0)
    return {
        (0, 7): struct.pack("<H", model) + b"\0" * 4 + b"\x2a",
        (10, 2): b"\x04\x03",
        (20, 36): bytes(limits),
        (60, 1): b"\x01" if model == 1190 else b"\x03",
        (63, 1): b"\x34" if model == 1190 else b"\x35",
        (64, 7): bytes(flags),
        (80, 6): struct.pack("<HHH", 13, 17, 300),
        (100, 16): struct.pack("<hhIII", -33, 45, 0, 300, 400),
        (116, 31): bytes(state),
    }


def install_bridge(monkeypatch, tmp_path, *, hardware_id="fixture-robot"):
    """Stub both transports; a temporary lock prevents use of the real owner lock."""
    requests = []
    packets = []
    connections = []
    ws_urls = []
    models = {10: 1190, 11: 1200, **dict.fromkeys(range(12, 19), 9999)}

    class HTTPConnection:
        closed = False

        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("192.0.2.123", 8000, 3)
            connections.append(self)

        def request(self, method, path):
            assert method == "GET"
            requests.append(path)
            self.path = path

        def getresponse(self):
            payload = {
                "/api/daemon/status": {
                    "hardware_id": hardware_id,
                    "state": "running",
                    "backend_status": {"ready": True, "error": None},
                },
                "/api/apps/current-app-status": None,
                "/api/move/running": [],
            }[self.path]

            class Response:
                status = 200

                def read(self):
                    return json.dumps(payload).encode()

            return Response()

        def close(self):
            self.closed = True

    class Bridge:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def send(self, packet):
            packets.append(packet)
            assert packet[:4] == b"\xff\xff\xfd\x00"
            assert len(packet) == 14
            assert struct.unpack_from("<H", packet, 5)[0] == 7
            assert packet[7] == 0x02, "The bridge must send READ, never WRITE"
            assert readings.crc(packet[:-2]) == int.from_bytes(packet[-2:], "little")
            motor = packet[4]
            address, count = struct.unpack_from("<HH", packet, 8)
            assert 10 <= motor <= 18
            assert (address, count) in readings.READ_RANGES
            model = models[motor]
            if model == 9999:
                assert (address, count) == (0, 7), "Unknown models must only read identity"
            payload = diagnostic_registers(model)[address, count]
            body = (b"\x55\x00" + payload).replace(b"\xff\xff\xfd", b"\xff\xff\xfd\xfd")
            response = b"\xff\xff\xfd\x00" + bytes([motor])
            response += struct.pack("<H", len(body) + 2) + body
            self.response = response + struct.pack("<H", readings.crc(response))

        async def recv(self):
            return self.response

    def connect(url, **kwargs):
        assert kwargs == {"open_timeout": 4, "close_timeout": 2, "proxy": None}
        ws_urls.append(url)
        return Bridge()

    async def inline_http(func, *args):
        # These HTTP stubs are immediate; executor scheduling is not under test.
        return func(*args)

    subprocess.run(["git", "init", "-q", tmp_path], check=True)  # a checkout, or its lock would be the one for folders without Git
    monkeypatch.setattr(readings, "ROOT", tmp_path)
    monkeypatch.setattr(readings.http.client, "HTTPConnection", HTTPConnection)
    monkeypatch.setattr(readings, "connect", connect)
    monkeypatch.setattr(readings.asyncio, "to_thread", inline_http)
    return requests, packets, connections, ws_urls


async def test_collect_reads_both_xl330_models_and_skips_unknown_tables(monkeypatch, tmp_path, capsys):
    requests, packets, connections, ws_urls = install_bridge(monkeypatch, tmp_path)
    await readings.collect("192.0.2.123", "fixture-robot")
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["motor"] for row in rows] == list(range(10, 19))
    for row, model, name, torque, error, startup, shutdown in [
        (rows[0], 1190, "XL330-M077", 0, 4, 1, 0x34),
        (rows[1], 1200, "XL330-M288", 1, 0, 3, 0x35),
    ]:
        assert row["model"] == model
        assert row["model_name"] == name
        assert row["firmware"] == 42
        assert row["torque_enabled"] == torque
        assert row["hardware_error_byte"] == error
        assert row["startup_configuration"] == startup
        assert row["shutdown_mask"] == shutdown
        assert row["position_D_I_P"] == [13, 17, 300]
        assert row["drive_mode"] == 4
        assert row["operating_mode"] == 3
        assert row["goal_position_raw"] == 2048
        assert row["present_position_raw"] == 1792
        assert row["position_error_degrees"] == 22.5
        assert row["present_pwm_raw"] == -99
        assert row["present_current_raw"] == -121
        assert row["voltage_V"] == 7.0
        assert row["temperature_C"] == 41
        assert row["goal_pwm"] == -33
        assert row["goal_current_raw"] == 45
        assert row["profile_acceleration_velocity"] == [300, 400]
        assert row["homing_offset"] == -55
        assert row["pwm_limit"] == 885
        assert row["current_limit_raw"] == 1193
        assert row["max_position_limit"] == 4095
        assert row["min_position_limit"] == 0
    assert all(row["model"] == 9999 and "skipped" in row for row in rows[2:])
    assert all("torque_enabled" not in row for row in rows[2:])
    for motor in (10, 11):
        ranges = [struct.unpack_from("<HH", packet, 8) for packet in packets if packet[4] == motor]
        assert len(ranges) == len(readings.READ_RANGES)
        assert set(ranges) == readings.READ_RANGES
    assert len(packets) == 2 * len(readings.READ_RANGES) + 7
    assert ws_urls == ["ws://192.0.2.123:8000/api/move/ws/raw/write"]
    assert requests == ["/api/daemon/status", "/api/apps/current-app-status", "/api/move/running"] * 2
    assert connections[0].closed
    assert (tmp_path / ".reachy-app.lock").is_file()


async def test_identity_mismatch_closes_http_without_opening_serial_bridge(monkeypatch, tmp_path):
    _, packets, connections, ws_urls = install_bridge(monkeypatch, tmp_path, hardware_id="other")
    with pytest.raises(RuntimeError, match="identity mismatch"):
        await readings.collect("192.0.2.123", "fixture-robot")
    assert not ws_urls
    assert not packets
    assert connections[0].closed


async def test_a_robot_that_another_repository_has_is_not_even_asked(monkeypatch, tmp_path):
    requests, _, _, ws_urls = install_bridge(monkeypatch, tmp_path)
    with robot_owner(shared_lock_path("fixture-robot")), pytest.raises(RobotTaken):
        await readings.collect("192.0.2.123", "fixture-robot")
    assert not requests and not ws_urls


@pytest.mark.parametrize("motor,address,count", [(9, 0, 7), (19, 0, 7), (10, 0, 256), (10, 64, 1)])
def test_read_packet_rejects_unapproved_ids_and_ranges(motor, address, count):
    with pytest.raises(ValueError, match="diagnostic allowlist"):
        readings.read_packet(motor, address, count)
