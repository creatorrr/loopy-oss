#!/usr/bin/env bash
# Probe WSLg Pulse capture. arecord -l is expected to be empty in WSL.
set -euo pipefail

export PULSE_SERVER="${PULSE_SERVER:-unix:/mnt/wslg/PulseServer}"
secs="${1:-2}"
raw="/tmp/wsl-mic-check.raw"

if [[ ! -S /mnt/wslg/PulseServer ]]; then
  echo "FAIL: /mnt/wslg/PulseServer missing (no WSLg audio)"
  exit 1
fi

echo "PULSE_SERVER=$PULSE_SERVER"
pactl info | awk '/Server String|Default Source|Default Sink/'
pactl set-source-mute RDPSource 0 2>/dev/null || true
pactl set-source-volume RDPSource 65536 2>/dev/null || true

echo "Recording ${secs}s from RDPSource — speak now"
timeout "$secs" parecord --device=RDPSource --raw --channels=1 --rate=16000 "$raw" || true

python3 - "$raw" <<'PY'
import math, struct, sys
from pathlib import Path
p = Path(sys.argv[1])
data = p.read_bytes() if p.exists() else b""
n = len(data) // 2
if n < 1600:
    print(f"FAIL: only {len(data)} bytes (Pulse opened?)")
    sys.exit(2)
samples = struct.unpack("<" + "h" * n, data[: n * 2])
rms = math.sqrt(sum(s * s for s in samples) / n)
peak = max(abs(s) for s in samples)
print(f"bytes={len(data)} sec={n/16000:.2f} rms={rms:.1f} peak={peak}")
if rms < 20:
    print("SILENT: WSLg is connected but Windows is not feeding a live mic.")
    print("Set Windows default input to Realtek array or HD Pro C920, then retry.")
    print("If still silent, use research/scripts/windows_mic_tcp.py")
    sys.exit(3)
print("OK: capture has signal")
PY
