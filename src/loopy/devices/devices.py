"""Device boundaries for the robust host; importing this module performs no I/O."""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import http.client
import os
import pwd
import re
import subprocess
import sys
import time
from dataclasses import astuple
from pathlib import Path

NOWHERE = "/nowhere"  # as GIT_DIR it says that this app belongs to a rehearsal, whose robot is a stand-in (tools/robot/preflight.py)
SIMULATED = "mockup-sim"  # the simulator's robot (runtime/arguments.py)
UNNAMED = "", "configure-your-reachy"  # what a robot is called until somebody has said which one it is
SHARED_LOCKS = ".local/share/loopy/locks"  # in the account's home folder
GUEST = Path("/opt/orbstack-guest").exists()  # this is the Linux machine beside a Mac, and Play runs on the Mac
# What the Mac's own perl does with a lock: it takes it, says so and holds it until its input ends. The robot's own it makes if need be.
# While it is held the Mac stays awake: asleep, it would stop the Linux machine too, in the middle of a movement and with the motors on.
ON_THE_MAC = """exec /usr/bin/perl -MFcntl -MFile::Path -MFile::Basename -e '
my ($lock, $at_home) = @ARGV;
if ($at_home) { umask 077; chdir((getpwuid($<))[7]) or die; mkpath(dirname($lock)) }
sysopen(F, $lock, O_RDWR | O_NOFOLLOW | ($at_home ? O_CREAT : 0), 0600) or die;
flock(F, 6) or exit 75;
system("/usr/bin/caffeinate -dims -w $$ >/dev/null 2>&1 &");
$| = 1; print "held\\n"; <STDIN>' "$0" "$@" """


def owner_lock_path(root: Path, identity: str) -> Path:
    """All git worktrees share the original app lock, including the legacy app."""
    try:
        value = subprocess.check_output(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=root, stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return Path(value).parent / ".reachy-app.lock"
    except (OSError, subprocess.CalledProcessError):
        runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/loopy-{os.getuid()}"))
        return runtime_dir / f"loopy-{identity}.lock"


class RobotTaken(RuntimeError):
    """Somebody else has one of the robot's locks, or nobody can tell."""


def shared_locks() -> Path:
    """The folder with one lock for each robot, in the home folder of the account. Nothing moves it, not even HOME, or two apps could
    look at two different locks."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir) / SHARED_LOCKS


def shared_lock_path(identity: str) -> Path:
    """The robot's own lock. A checkout's lock says nothing to a checkout of another repository, and this one does.

    Apps that cannot name their robot share one lock. So two of them never drive the same robot, though they also keep each other
    from two different ones. Such an app cannot drive beside one that knows the ID either: everybody who takes these locks asks the
    daemon for its ID before anything moves, and stops unless it is the expected one. No robot has the placeholder for an ID.
    """
    name = re.sub(r"[^A-Za-z0-9._-]", "_", identity.strip())[:100]
    return shared_locks() / f"robot-{'unnamed' if name in UNNAMED else name}.lock"


def robot_locks(root: Path, identity: str, *, mode: str = "network", host: str | None = None) -> tuple[Path, ...]:
    """Every lock that an app or a tool holds while it has the robot to itself, in the order in which all of them take them.

    The checkout's comes first. It is all that an app knows which is older than the second one. The robot's own comes after it.
    The simulator has another robot, and so has a rehearsal: it says so in GIT_DIR and talks to this computer. Neither of them
    touches the robot's own lock, so neither keeps anybody from the robot or has to wait for it.
    """
    if mode == "simulator":
        return (owner_lock_path(root, SIMULATED),)
    own = owner_lock_path(root, identity)
    if mode == "network" and host == "127.0.0.1" and os.environ.get("GIT_DIR") == NOWHERE:
        return (own,)
    return own, shared_lock_path(identity)


def open_lock(path: Path) -> int:
    """The file of a lock, made if it is not there yet."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Refuse symlink tricks; the lock itself never contains credentials.
    return os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)


@contextlib.contextmanager
def robot_owner(path: Path, *more: Path, here_only: bool = False):
    """Holds all of these locks, taken in this order, or none of them. The first one is given back last.

    A lock that is taken on the Mac is not seen in the Linux machine beside it, nor the other way round. So in there each of them is
    taken on the Mac too, unless the robot is a stand-in and its own lock is not among them. ``here_only`` is for a launcher that goes
    on on the Mac, where the app takes them itself.
    """
    locks, shared = (path, *more), shared_locks()
    both = GUEST and not here_only and any(lock.parent == shared for lock in locks)
    with contextlib.ExitStack() as held:
        for lock in locks:
            held.callback(os.close, fd := open_lock(lock))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RobotTaken(f"Another application owns the robot. It holds {lock}. Stop that application. "
                                 "The file is never a stale one, and without it two of them could drive her") from exc
            if both:
                held.enter_context(owned_on_the_mac(lock, at_home=lock.parent == shared))
        yield


@contextlib.contextmanager
def owned_on_the_mac(path, *, at_home: bool = False):
    """The same lock once more as the Mac sees it, from the Linux machine beside it. ``at_home`` is for the robot's own: there it lies in
    another home folder than here. A checkout's is found by the folder in which this starts, as ``launch.sh`` finds its copy."""
    lock = Path(path)
    job = subprocess.Popen(["mac", "sh", "-c", ON_THE_MAC, *((f"{SHARED_LOCKS}/{lock.name}", "1") if at_home else (lock.name,))], cwd=lock.parent,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)  # or Ctrl-C would take the lock away before the End
    try:
        if job.stdout.readline() != "held\n":
            raise RobotTaken("Another application on the Mac owns the robot, or its lock cannot be reached")
        yield
    finally:
        job.stdin.close()
        job.stdout.close()
        job.wait(10)


def lock_state(path: Path) -> str:
    """Whether anybody has this lock now: held or free, absent while nobody has made it, or unreadable. To find out it takes a free one for an instant."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unreadable"
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return "free"
    except BlockingIOError:
        return "held"
    finally:
        os.close(fd)


class VerifiedPlayerClear:
    """Flush the send branch and require an HTTP success from the robot queue.

    The SDK's clear_player swallows remote HTTP failures. The injected callback
    makes those failures visible to AudioBridge's existing revocation barrier.
    A successful response is still not an acoustic silence measurement.
    """
    def __init__(self, audio, host: str, *, local=False, timeout=5.0,
                 connection_factory=http.client.HTTPConnection):
        self.audio, self.host, self.local = audio, host, local
        self.timeout, self.connection_factory = timeout, connection_factory
        self.confirmed = False

    def __call__(self):
        self.confirmed = False
        from gi.repository import Gst

        appsrc = getattr(self.audio, "_appsrc", None)
        if appsrc is None:
            raise RuntimeError("Speaker send branch unavailable")
        started = appsrc.send_event(Gst.Event.new_flush_start())
        stopped = appsrc.send_event(Gst.Event.new_flush_stop(reset_time=False))
        self.audio._appsrc_pts = -1
        if not started or not stopped:
            raise RuntimeError("Speaker send branch rejected flush")
        if self.local:
            pipeline = getattr(self.audio, "_pipeline", None)
            if pipeline is None:
                raise RuntimeError("Local speaker pipeline unavailable")
            result, current, _pending = pipeline.get_state(int(self.timeout * Gst.SECOND))
            if result == Gst.StateChangeReturn.FAILURE or current != Gst.State.PLAYING:
                raise RuntimeError("Local speaker pipeline is not playing")
        else:
            for attempt in range(2):
                connection = self.connection_factory(self.host, 8000, timeout=self.timeout)
                try:
                    connection.request("POST", "/api/media/clear_incoming_audio", body=b"")
                    response = connection.getresponse()
                    response.read(4096)
                    if not 200 <= response.status < 300:
                        raise RuntimeError("Robot speaker clear was not acknowledged")
                    break
                except (OSError, http.client.HTTPException):
                    # Clearing is idempotent and playback remains behind the
                    # same flush barrier. One fresh connection may recover a
                    # transient timeout; a second failure stays a real fault.
                    if attempt:
                        raise
                finally:
                    connection.close()
        self.confirmed = True


async def prepare_media(media, *, local=False, timeout=20):
    """Bring up voice without requiring a healthy camera; never enables motors."""
    from loopy.devices.media import (
        PLAYBACK_QUEUE_NS,
        configure_receive_audio,
        install_steady_clock,
        wait_speaker_stream,
    )

    audio = media.audio
    if audio is None:
        raise RuntimeError("Robot microphone/speaker are unavailable")
    async with asyncio.timeout(timeout):
        while getattr(audio, "_appsrc", None) is None:
            await asyncio.sleep(.02)
        pipeline = getattr(audio, "_pipeline", None) if local else getattr(audio, "_pipeline_record", None)
        if pipeline is None:
            raise RuntimeError("Media pipeline is unavailable")
        # The raw-clock workaround targets clock slewing on Linux. Keep
        # GStreamer's native clock on the Mac so a busy Python interpreter
        # cannot hold up the RTP threads on every clock read.
        if sys.platform != 'darwin':
            install_steady_clock(pipeline)
        appsrc = audio._appsrc
        appsrc.set_property("max-buffers", 0)
        appsrc.set_property("max-bytes", 0)
        appsrc.set_property("max-time", PLAYBACK_QUEUE_NS)
        send = pipeline.get_by_name("send_queue") if pipeline else None
        if local:
            peer = appsrc.get_static_pad("src").get_peer()
            send = peer.get_parent_element() if peer else None
            if send is None or send.get_factory().get_name() != "queue":
                raise RuntimeError("Local speaker queue is unavailable")
        if send is not None:
            send.set_property("max-size-buffers", 0)
            send.set_property("max-size-bytes", 0)
            send.set_property("max-size-time", PLAYBACK_QUEUE_NS)
            send.set_property("leaky", 0 if local else 2)
        if not local:
            while not getattr(audio, "_audio_send_ready", False):
                await asyncio.sleep(.02)
            await wait_speaker_stream(audio)
        while await asyncio.to_thread(media.get_audio_sample) is None:
            await asyncio.sleep(.02)
        if not local:
            # WebRTC builds the microphone decoder after the speaker track is ready.
            return configure_receive_audio(audio)


def _request_camera_keyframe(media, count):
    """Ask the existing WebRTC receiver for a fresh decodable picture."""
    sink = getattr(getattr(media, "camera", None), "_appsink_video", None)
    if sink is None:
        return False
    import gi

    gi.require_version("GstVideo", "1.0")
    from gi.repository import Gst, GstVideo
    event = GstVideo.video_event_new_upstream_force_key_unit(Gst.CLOCK_TIME_NONE, True, count)
    return sink.get_static_pad("sink").push_event(event)


async def camera_capture(media, hub, motion, *, attention=None, room_camera=None, fps=10, video_enabled=True,
                         consumers=(), video_format="png", body_policy=None, high_detail=lambda: False):
    """One camera reader for the SDK or the pose-synchronized simulator room.

    An optional attention consumer receives read-only BGR plus receipt timestamp
    and sequence; it must only enqueue work and must never call the SDK itself.
    Extra ``consumers`` (the ER object tracker) get the same latest-only offer.
    Camera faults withdraw capability and retry at a bounded rate.
    """
    import cv2

    sequence = 0
    read = None
    next_recovery = time.monotonic() + 3
    recoveries = 0
    while True:
        started = time.monotonic()
        try:
            if read is None:
                read = asyncio.create_task(room_camera.read() if room_camera else asyncio.to_thread(media.get_frame))
            # A timeout withdraws vision but retains the same reader. Native
            # threads cannot be cancelled; never spawn a competing read.
            done, _ = await asyncio.wait((read,), timeout=1)
            if not done:
                hub.withdraw_camera("camera_read_timeout")
                continue
            if room_camera:
                frame, pose = read.result()
            else:
                frame, pose = read.result(), None
            read = None
            received = pose.sampled_at if pose else time.monotonic()
            if frame is None:
                # The SDK's 20 ms appsink poll can keep returning None forever
                # without tripping the native read timeout. Withdraw stale vision
                # immediately and ask for a keyframe without restarting audio.
                if received >= next_recovery and not room_camera:
                    hub.withdraw_camera("camera_no_frames")
                    next_recovery = received + 5
                    recoveries += 1
                    await asyncio.to_thread(_request_camera_keyframe, media, recoveries)
                await asyncio.sleep(1 / fps)
                continue
            next_recovery = received + 3
            sequence += 1
            frame.flags.writeable = False
            exposure = (received, pose.values) if pose else None
            if attention is not None:
                if pose is None and getattr(body_policy, "streaming", False):
                    # The stream turns while it watches, so use where the head was at the exposure, or do without.
                    exposure = body_policy.exposure(received, frame)
                    if (there := exposure[1]) is not None:
                        attention.offer_frame(frame, received_at=received, sequence=sequence, pose=there)
                elif pose is None and getattr(motion, "face_yaw_feedback", None) is not None:
                    # Project the face with measured orientation. Keep the simultaneous
                    # writer yaw to tell a settled pointing error from a move in flight.
                    attention.offer_frame(frame, received_at=received, sequence=sequence,
                                          pose=astuple(body_policy.read_pose()), commanded_yaw=motion.pose.yaw)
                elif pose is None:
                    attention.offer_frame(frame, received_at=received, sequence=sequence)
                else:
                    attention.offer_frame(frame, received_at=received, sequence=sequence, pose=pose.values)
            if body_policy is not None:
                body_policy.offer_frame(frame, received, pose)
                eyes = getattr(getattr(body_policy, "stream", None), "eyes", None)
                if eyes is not None and body_policy.ready():
                    # Asked again, since it has just noted where the head is now.
                    at, there = exposure = exposure if pose else body_policy.exposure(received, frame)
                    if there is not None:
                        eyes.offer_frame(frame, received_at=received, sequence=sequence, pose=there, taken_at=at)
            for consumer in consumers:
                consumer.offer_frame(frame, received_at=received, sequence=sequence)
            # Only awake, high-detail Play needs the second sample each second.
            # The detector, ER and the local reader still share one camera.
            latest = hub.latest_video
            detailed = high_detail()
            publish = video_enabled and (latest is None or received - latest.captured_at >= (.5 if detailed else 1))
            if video_enabled and getattr(hub, "voice_view", None) and getattr(body_policy, "streaming", False):
                exposure = exposure or body_policy.exposure(received, frame)
                if pose and pose.provenance == "exposure_synchronized" or (
                        not pose and body_policy.camera_lag and body_policy.measured_poses
                        and body_policy.measured_poses[-1][0] >= exposure[0]):
                    # Submit the clean encode before preparing any labels on the host loop.
                    asyncio.get_running_loop().call_soon(hub.voice_view.offer, frame, sequence, received, exposure, publish)
            if publish:
                def encode(frame=frame, detailed=detailed):
                    height, width = frame.shape[:2]
                    # Keep native pixels if the source provides them. Never
                    # inflate a 720p camera into a nominal 1080p feed.
                    scale = min(1.0, (1920 if detailed else 1280) / max(height, width))
                    image = (frame if scale == 1 else
                             cv2.resize(frame, (round(width * scale), round(height * scale))))
                    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 98 if detailed else 95])
                    if not ok:
                        raise RuntimeError("Camera JPEG encoding failed")
                    png = None
                    if video_format == "png":
                        from loopy.perception.video import encode_live_png
                        png = encode_live_png(image)
                    live_jpeg = None
                    if video_format == "jpeg":
                        from loopy.perception.video import encode_live_jpeg
                        live_jpeg = encode_live_jpeg(image)
                    return data.tobytes(), png, live_jpeg

                from loopy.contracts.observations import PoseObservation

                pose = pose or PoseObservation(
                    tuple(getattr(motion.pose, field) for field in motion.pose.__dataclass_fields__),
                    received, "commanded_target",
                )
                jpeg, png, live_jpeg = await asyncio.to_thread(encode)
                published = hub.publish_video(jpeg, captured_at=received, pose=pose,
                                  capture_provenance="sensor_monotonic" if room_camera else "receipt_estimate", source_sequence=sequence,
                                  source_size=(frame.shape[1], frame.shape[0]), png=png, live_jpeg=live_jpeg)
                for consumer in consumers:
                    notify = getattr(consumer, 'on_video', None)
                    if notify is not None:
                        notify(published)
            await asyncio.sleep(max(0, 1 / fps - (time.monotonic() - started)))
        except asyncio.CancelledError:
            if read is not None:
                # Join the one native read before releasing device ownership.
                # This may delay teardown; it must not be reported as closed.
                if room_camera:
                    read.cancel()
                    await asyncio.gather(read, return_exceptions=True)
                else:
                    await asyncio.shield(read)
            raise
        except Exception:
            read = None
            hub.withdraw_camera("camera_capture_failed")
            await asyncio.sleep(1)
