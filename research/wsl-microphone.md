# WSL microphone

Checked 2026-09-19 on Ubuntu-22.04 / WSLg / `networkingMode=consomme`.

WSL2 has **no ALSA sound card**. `arecord -l` will always say “no soundcards found.” That is not the bug. Capture has to go Windows → WSLg Pulse (`RDPSource`) or a Windows-side relay.

## What already works

| Piece | Observed |
|---|---|
| `PULSE_SERVER` | `unix:/mnt/wslg/PulseServer` |
| Pulse default source | `RDPSource` (s16le, mono, 44100 Hz) |
| ALSA default | already Pulse (`arecord -L` shows `default` → PulseAudio) |
| `/run/user/1000/pulse/native` | symlink into WSLg |
| Windows mic consent | Allow, including desktop apps; `msrdc.exe` (WSLg RDP) has used the mic |
| Live Windows capture devices | `Microphone (HD Pro Webcam C920)`, `Microphone Array (Realtek(R) Audio)` |

GStreamer / Python / `arecord` must use **Pulse**, never `hw:0`.

```bash
export PULSE_SERVER=unix:/mnt/wslg/PulseServer   # already set in this distro
pactl info                                       # Default Source: RDPSource
bash research/scripts/wsl-mic-check.sh           # 2s capture, prints RMS
```

Use `pulsesrc device=RDPSource` (or ALSA `pulse`), not `alsasrc` / `autoaudiosrc` hoping for a USB card.

## Why it still sounds dead

A 3s `parecord` from `RDPSource` opened cleanly and wrote ~44 kHz worth of frames, but RMS was ~0.4 (silence). WSLg is connected; Windows is not feeding a live mic into `msrdc`.

Usual causes, in order:

1. **Windows default input is an unplugged headset.** This machine also has Bose / Jabra / AirPods endpoints in state unplugged or not-present. WSLg follows the Windows default capture device, which can be a ghost even when waveIn only lists C920 + Realtek.
2. **Privacy:** Settings → Privacy & security → Microphone → on, and **Let desktop apps access your microphone** on. Then `wsl --shutdown` and reopen the distro.
3. **WSLg capture flake.** `/mnt/wslg/pulseaudio.log` shows `RDP Source` reconnecting often. If Pulse opens but stays silent after (1)+(2), skip WSLg and use the Windows relay.

## Fix 1 — point Windows at a live mic (try this first)

On Windows:

1. Settings → System → Sound → Input.
2. Set **Microphone Array (Realtek(R) Audio)** or **Microphone (HD Pro Webcam C920)** as the default (not Bose/Jabra/AirPods).
3. Speak; the Windows input meter must move.
4. In WSL: `bash research/scripts/wsl-mic-check.sh` while talking. RMS should jump well above 100.

No WSL package install is required for this path.

## Fix 2 — Windows capture relay (if WSLg stays silent)

Capture with Windows Python (WASAPI), stream raw PCM to WSL. Host and guest share `192.168.1.14` under consomme, so `127.0.0.1` is the first address to try.

Windows PowerShell:

```powershell
py -3 -m pip install sounddevice
py -3 \\wsl$\Ubuntu-22.04\home\diwank\github.com\creatorrr\reachy\research\scripts\windows_mic_tcp.py
```

WSL:

```bash
# 2s listen, 24 kHz mono s16le
ffmpeg -f s16le -ar 24000 -ac 1 -i tcp://127.0.0.1:8765 -t 2 -y /tmp/win-mic.wav
```

If that cannot connect, use `tcp://192.168.1.14:8765`. Pass `--list` on the Windows script to pick C920 vs Realtek.

GStreamer on the WSL side then reads the TCP PCM (or a fifo the script writes), not `RDPSource`.

## What not to do

- Do not compile a custom WSL kernel for `snd-usb-audio` unless USB passthrough (`usbipd-win`) is an explicit goal. `usbipd` is not installed here.
- Do not start a second Pulse/pipewire server in the distro. `pipewire-pulse` is running but its socket already aliases WSLg.
- Do not treat the Reachy Mini “No Audio USB device” log as a laptop-mic failure. That USB card is on the CM4.

## Dual-live implication

Layer 3 in dual-live-architecture.md (retired; in git history at 139f75a) must capture from Pulse `RDPSource` or the Windows TCP relay, resample 16 kHz (Gemini) / 24 kHz (GPT-Live), and mix playback to `RDPSink` (laptop speakers) until layer 8. Robot speaker remains WebRTC.
