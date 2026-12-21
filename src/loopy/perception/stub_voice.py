"""Short, locally transcribed motor instructions for the silent System 2 stub."""

import asyncio
import json
import logging
import os
import re
import struct
from collections import deque
from pathlib import Path

import numpy as np

from loopy.paths import CHECKOUT_ROOT
from loopy.runtime.runtime import Channel, Effect, Source


def motion_request(text):
    """Admit direct physical asks. Leave conversation and quotations alone."""
    if not isinstance(text, str) or len(text) > 180:
        return None
    words = re.sub(r"[^a-z' ]", " ", text.lower())
    words = " ".join(words.split())
    words = re.sub(r"^(?:hey |okay |ok )?(?:loopy|lupi|lupia|loopie|reachy mini|reachy) ", "", words)
    words = re.sub(r"^(?:please )?(?:(?:can|could|would|will) you )?(?:please )?", "", words)
    words = re.sub(r" please$", "", words)
    if re.search(r"\b(?:not|don't|never|if|unless|said|says|means|when)\b", words):
        return None
    if re.fullmatch(r"(?:release|relax|move again|you can move again|resume(?: moving| tracking)?|follow me again)", words):
        return dict(instruction="Resume autonomous attention.", purpose="release")
    if re.fullmatch(r"(?:freeze|stop moving|(?:stay|hold|keep)(?: your head)? still)", words):
        return dict(instruction="Hold your head still.", purpose="request", hold_across_interruptions=True)
    if re.fullmatch(
        r"(?:(?:slowly|gently|quickly) )?(?:"
        r"(?:nod|shake)(?: your head)?(?: yes| no| slowly| twice)?|"
        r"(?:turn|look|tilt|lean|roll|glance)(?: your (?:head|body|face))?"
        r"(?: (?:over|a little|slightly|back|to|toward|the|your|my|at|far|left|right|up|down|forward|backward|backwards|me|center|straight|ahead|side)){1,8}|"
        r"(?:raise|lower|wiggle|perk|twitch)(?: your)?(?: left| right| both)? (?:antenna|antennas|antennae|ears)|"
        r"(?:dance|do a (?:little )?dance|follow me|wave(?: back| hello| (?:back )?(?:at|to) me)?|give me a wave|"
        r"show (?:me )?(?:how happy you are|your happy face)|look happy|celebrate))"
        r"(?: (?:slowly|gently|quickly))?(?: and hold(?: it| there)?)?", words,
    ):
        args = dict(instruction=words.capitalize() + ".", purpose="request")
        if " and hold" in words:
            args["hold_across_interruptions"] = True
        return args
    return None


class StubVoice:
    def __init__(self, host):
        self.host = host
        self.queue = asyncio.Queue(maxsize=1)
        self.ready = False
        self.fault = None
        self.heard = self.accepted = 0
        self.scope = self.sequence = None
        self.clear()

    def clear(self):
        self.pre = deque(maxlen=8)
        self.frames = []
        self.quiet = self.voiced = 0
        self.overlong = False
        self.floor = .006

    def offer(self, obs):
        scope = self.host.runtime.snapshot.scope
        if (not self.ready or not self.host.runtime.is_current(scope)
                or self.host.audio.speaker_voiced or not self.host.outputs.motion_ready):
            if self.scope is not None:
                self.clear()
                self.scope = None
            return
        if self.scope != scope or (self.sequence is not None and obs.sequence != self.sequence + 1):
            self.clear()
        self.scope, self.sequence = scope, obs.sequence
        samples = np.frombuffer(obs.pcm, dtype="<i2").astype(np.float32) / 32768
        if not samples.size:
            return
        level = np.sqrt(np.mean(samples * samples))
        voiced = level >= max(.009, 2.7*self.floor)
        if not voiced:
            self.floor += .05 * (level - self.floor)
        self.quiet = 0 if voiced else self.quiet + 1
        if self.overlong:
            if self.quiet >= 12:
                self.clear()
            return
        if not self.frames:
            if not voiced:
                self.pre.append(obs.pcm)
                return
            self.frames.extend(self.pre)
            self.pre.clear()
        self.frames.append(obs.pcm)
        self.voiced += int(voiced)
        if len(self.frames) >= 300:
            self.frames.clear()
            self.overlong = True
        elif self.quiet >= 12:
            if self.voiced >= 8:
                if self.queue.full():
                    self.queue.get_nowait()
                self.queue.put_nowait((scope, self.host.body_policy.directive_token, obs.captured_at,
                                       obs.sequence, b"".join(self.frames)))
            self.frames.clear()
            self.voiced = 0

    async def run(self):
        python = os.environ.get("LOOPY_BODY_PYTHON") or Path.home() / "loopy-body-gym/env/bin/python"
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                str(python), "-u", str(CHECKOUT_ROOT / "research/body-gym/body_gym/stub_asr.py"),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
            if await asyncio.wait_for(process.stdout.readline(), 60) != b"READY\n":
                raise RuntimeError("Local speech model did not start")
            self.ready = True
            while True:
                scope, token, at, seq, pcm = await self.queue.get()
                process.stdin.write(struct.pack(">I", len(pcm)) + pcm)
                await process.stdin.drain()
                text = json.loads(await asyncio.wait_for(process.stdout.readline(), 6))
                if (not self.host.runtime.is_current(scope) or not self.host.outputs.motion_ready
                        or token is not self.host.body_policy.directive_token or self.host.clock() - at > 3):
                    continue
                self.heard += 1
                args = motion_request(text)
                if args:
                    ttl = 20 if args.get("hold_across_interruptions") else 5
                    effect = Effect(f"stub-voice:{scope.epoch}:{seq}", scope, Source.PRIMARY,
                                    Channel.MOTION, "direct_body", self.host.clock() + ttl)
                    result = self.host.outputs.body_tool(effect, args)
                    self.accepted += int(result["status"] != "rejected")
        except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
            self.fault = type(exc).__name__
            logging.getLogger("loopy.stub_voice").warning("Local stub voice unavailable (%s)", self.fault)
        finally:
            self.ready = False
            if process is not None and process.returncode is None:
                process.kill()
                await process.wait()
        await asyncio.Future()

    def status(self):
        return dict(ready=self.ready, utterances=self.heard, accepted=self.accepted, fault=self.fault)
