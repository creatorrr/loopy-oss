"""Read-only motor registers through Reachy's existing daemon serial bridge.

Run with the project Python environment. Does not instantiate an SDK client,
open a serial port, load credentials, or change torque, targets, or settings.
The bridge endpoint is named 'write', but every packet here is instruction
0x02 (READ), restricted to specific diagnostic register ranges.

Control tables: https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/ and
https://emanual.robotis.com/docs/en/dxl/x/xl330-m077/
Models 1200 (M288) and 1190 (M077 antennas) share the diagnostic register
layout used here; identity is checked before interpreting it. Other models
are reported and skipped. Hardware error bit 0 needs Reachy-specific interpretation:
the daemon tolerates its deliberately higher supply voltage up to 7.8 V.
"""

import argparse
import asyncio
import http.client
import ipaddress
import json
import struct
import sys
from pathlib import Path

from websockets.asyncio.client import connect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.devices.devices import robot_locks, robot_owner  # noqa: E402

READ_RANGES = {(0, 7), (10, 2), (20, 36), (60, 1), (63, 1), (64, 7), (80, 6), (100, 16), (116, 31)}
DIAGNOSTIC_MODELS = {1190: "XL330-M077", 1200: "XL330-M288"}


def crc(data):
    value = 0
    for byte in data:
        value ^= byte << 8
        for _ in range(8):
            value = (
                ((value << 1) ^ 0x8005) & 0xFFFF
                if value & 0x8000
                else (value << 1) & 0xFFFF
            )
    return value


def read_packet(motor, address, length):
    if motor not in range(10, 19) or (address, length) not in READ_RANGES:
        raise ValueError("Motor or register range is outside diagnostic allowlist")
    data = (
        b"\xff\xff\xfd\x00"
        + bytes([motor])
        + struct.pack("<H", 7)
        + b"\x02"
        + struct.pack("<HH", address, length)
    )
    return data + struct.pack("<H", crc(data))


def parse_response(response, motor, length):
    if not isinstance(response, bytes) or len(response) < 11:
        raise ValueError("Missing or short motor response")
    if response[:4] != b"\xff\xff\xfd\x00" or response[4] != motor:
        raise ValueError("Wrong motor response identity")
    if len(response) != 7 + int.from_bytes(response[5:7], "little"):
        raise ValueError("Wrong motor response length")
    if crc(response[:-2]) != int.from_bytes(response[-2:], "little"):
        raise ValueError("Invalid motor response CRC")
    body = response[7:-2].replace(b"\xff\xff\xfd\xfd", b"\xff\xff\xfd")
    if body[0] != 0x55 or body[1] & 0x7F:
        raise ValueError("Motor rejected read instruction")
    if len(body[2:]) != length:
        raise ValueError("Wrong register payload size")
    return body[2:]


async def read_registers(ws, motor, address, length):
    await ws.send(read_packet(motor, address, length))
    response = await asyncio.wait_for(ws.recv(), 3)
    result = parse_response(response, motor, length)
    await asyncio.sleep(0.03)
    return result


async def collect(host, expected_id):
    conn = http.client.HTTPConnection(str(host), 8000, timeout=3)

    def get(path):
        conn.request("GET", path)
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        return json.loads(data)

    async def health():
        status = await asyncio.to_thread(get, "/api/daemon/status")
        backend = status.get("backend_status") or {}
        if status.get("hardware_id") != expected_id:
            raise RuntimeError("Robot identity mismatch")
        if status.get("state") != "running" or not backend.get("ready"):
            raise RuntimeError("Robot backend is not ready")
        if backend.get("error"):
            raise RuntimeError("Robot backend reports an error")
        if await asyncio.to_thread(get, "/api/apps/current-app-status") is not None:
            raise RuntimeError("Managed app is active")
        if await asyncio.to_thread(get, "/api/move/running"):
            raise RuntimeError("Daemon movement is active")

    try:
        with robot_owner(*robot_locks(ROOT, expected_id)):
            await health()
            async with connect(
                f"ws://{host}:8000/api/move/ws/raw/write",
                open_timeout=4,
                close_timeout=2,
                proxy=None,
            ) as ws:
                for motor in range(10, 19):
                    ident = await read_registers(ws, motor, 0, 7)
                    model = int.from_bytes(ident[:2], "little")
                    result = {"motor": motor, "model": model, "firmware": ident[6]}
                    if model not in DIAGNOSTIC_MODELS:
                        result["skipped"] = "Different control table; model read only"
                    else:
                        result["model_name"] = DIAGNOSTIC_MODELS[model]
                        flags = await read_registers(ws, motor, 64, 7)
                        state = await read_registers(ws, motor, 116, 31)
                        mode = await read_registers(ws, motor, 10, 2)
                        startup = await read_registers(ws, motor, 60, 1)
                        shutdown = await read_registers(ws, motor, 63, 1)
                        gains = await read_registers(ws, motor, 80, 6)
                        goals = await read_registers(ws, motor, 100, 16)
                        limits = await read_registers(ws, motor, 20, 36)
                        goal = struct.unpack_from("<i", state, 0)[0]
                        present = struct.unpack_from("<i", state, 16)[0]
                        result.update(
                            torque_enabled=flags[0],
                            hardware_error_byte=flags[6],
                            goal_position_raw=goal,
                            present_position_raw=present,
                            position_error_degrees=round((goal - present) * 360 / 4096, 2),
                            present_current_raw=struct.unpack_from("<h", state, 10)[0],
                            present_pwm_raw=struct.unpack_from("<h", state, 8)[0],
                            voltage_V=struct.unpack_from("<H", state, 28)[0] / 10,
                            temperature_C=state[30],
                            drive_mode=mode[0],
                            operating_mode=mode[1],
                            startup_configuration=startup[0],
                            shutdown_mask=shutdown[0],
                            position_D_I_P=struct.unpack("<HHH", gains),
                            goal_pwm=struct.unpack_from("<h", goals, 0)[0],
                            goal_current_raw=struct.unpack_from("<h", goals, 2)[0],
                            profile_acceleration_velocity=struct.unpack_from("<II", goals, 8),
                            homing_offset=struct.unpack_from("<i", limits, 0)[0],
                            pwm_limit=struct.unpack_from("<H", limits, 16)[0],
                            current_limit_raw=struct.unpack_from("<H", limits, 18)[0],
                            max_position_limit=struct.unpack_from("<I", limits, 28)[0],
                            min_position_limit=struct.unpack_from("<I", limits, 32)[0],
                        )
                    print(json.dumps(result), flush=True)
            await health()
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=ipaddress.IPv4Address, default="reachy-mini.local")
    parser.add_argument("--expected-id", default="configure-your-reachy")
    args = parser.parse_args()

    async def bounded():
        async with asyncio.timeout(30):
            await collect(args.host, args.expected_id)

    asyncio.run(bounded())


if __name__ == "__main__":
    main()
