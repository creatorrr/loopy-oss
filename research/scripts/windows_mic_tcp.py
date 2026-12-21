"""Stream the Windows default (or named) capture device as raw PCM over TCP.

Run on Windows, not in WSL:

    py -3 -m pip install sounddevice
    py -3 windows_mic_tcp.py --list
    py -3 windows_mic_tcp.py --port 8765 --rate 24000

WSL:

    ffmpeg -f s16le -ar 24000 -ac 1 -i tcp://127.0.0.1:8765 -t 2 -y /tmp/win-mic.wav
"""

from __future__ import annotations

import argparse
import socket
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--device", default=None, help="sounddevice index or name substring")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--rate", type=int, default=24000)
    parser.add_argument("--channels", type=int, default=1)
    args = parser.parse_args()

    try:
        import sounddevice as sd
    except ImportError:
        print("pip install sounddevice", file=sys.stderr)
        return 1

    if args.list:
        print(sd.query_devices())
        return 0

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    sock.listen(1)
    print(f"listening on {args.host}:{args.port}  rate={args.rate} ch={args.channels}", flush=True)
    conn, addr = sock.accept()
    print(f"client {addr}", flush=True)

    def callback(indata, frames, time, status) -> None:  # type: ignore[no-untyped-def]
        if status:
            print(status, file=sys.stderr)
        try:
            conn.sendall(bytes(indata))
        except OSError:
            raise sd.CallbackStop()

    try:
        with sd.RawInputStream(
            samplerate=args.rate,
            channels=args.channels,
            dtype="int16",
            device=device,
            callback=callback,
        ):
            print("capturing — Ctrl+C to stop", flush=True)
            while True:
                sd.sleep(1000)
    except KeyboardInterrupt:
        return 0
    finally:
        conn.close()
        sock.close()


if __name__ == "__main__":
    raise SystemExit(main())
