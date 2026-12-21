"""Generate fictional, desk-height gesture clips with a shared starting image per actor."""

import argparse
import base64
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from dotenv import dotenv_values

MODEL = "gemini-omni-1.2-flash"
API = "https://generativelanguage.googleapis.com/v1beta/interactions"
ACTORS = {
    "a": "a woman with medium brown skin, short curly hair, and a blue cotton shirt against a light gray wall",
    "b": "a man with light skin, a close-cropped beard and a dark green henley in a warmly lit home study",
    "c": "an East Asian woman wearing eyeglasses and a russet sweater in a softly lit apartment",
    "d": "a Black man with short hair and a cream shirt by a window with indirect daylight",
    "e": "a gray-haired woman in a teal cardigan seated close to a library desk under warm lamp light",
    "f": "a South Asian man with glasses in a charcoal shirt at a maker-space table in side daylight",
    "g": "a woman with a brown ponytail wearing a striped blouse seated farther back at a bright kitchen table",
    "h": "a Black woman with braids in a yellow sweater seated near a softly lit rehearsal-room desk",
    "i": "a man with a shaved head in a blue sweatshirt seated farther back at a dim apartment workbench",
    "j": "an East Asian man with silver hair in a maroon jacket at an office table below fluorescent lights",
    "k": "a woman with olive skin and wavy hair in a green shirt at a pottery studio table in diffuse daylight",
    "l": "a bearded man with medium brown skin in a pale blue button-down at a sunlit conservatory table",
}
HAND_ACTIONS = {
    "hold": "raise an open palm beside the shoulder facing the camera, keep the palm and fingers perfectly still for two seconds, then lower it",
    "stop": "raise an open palm, push it directly forward toward the lens once to signal stop, hold it still, then pull it back down. Keep the hand centered laterally",
    "wrist": "raise an open palm beside the shoulder, wave hello through three clear alternating left-right wrist arcs with spread fingers, pause, then lower it",
    "finger": "raise an open palm beside the shoulder, keep the wrist and forearm in place and curl and straighten the four fingers together three times to greet the viewer, then lower it",
    "point": "lift one hand, extend the index finger and point once to a shelf off to the side, pause and lower the hand without waving",
    "lower": "lift an open hand beside the shoulder and immediately lower it along the same vertical path, keeping the fingers straight and wrist quiet",
}
SCENES = {
    "tilt": "With hands resting, tip the head toward one shoulder, hold, and return upright. Then lean closer to the lens and sit back. Keep the shoulders level during the tilt.",
    "pursuit": "With hands resting, slide sideways toward the edge of the image until the entire face passes out of view. Pause out of view and slide back into the original seat. The camera stays absolutely stationary.",
    "object": "Roll a bright magenta tennis ball sideways along the desk, behind a cardboard box that briefly hides it. Let it reappear beyond the box. Keep the head and camera still, no greeting.",
}


def request(key, url, payload=None):
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    body = json.dumps(payload).encode() if payload is not None else None
    try:
        with urlopen(Request(url, data=body, headers=headers), timeout=450) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = json.loads(exc.read())["error"]
        raise RuntimeError(
            f"HTTP {exc.code} {detail.get('status', '')}: {detail.get('message', '')[:700]}"
        ) from None


def video_content(data):
    if isinstance(data, dict):
        if data.get("data") and (
            data.get("type") == "video"
            or str(data.get("mime_type", data.get("mimeType", ""))).startswith("video/")
        ):
            return base64.b64decode(data["data"], validate=True)
        for key, value in data.items():
            if (
                key in ("output_video", "outputVideo")
                and isinstance(value, dict)
                and value.get("data")
            ):
                return base64.b64decode(value["data"], validate=True)
            result = video_content(value)
            if result:
                return result
    elif isinstance(data, list):
        for value in data:
            result = video_content(value)
            if result:
                return result
    return None


def save_anchor(video, anchor):
    tmp = anchor.with_suffix(".part.jpg")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-frames:v",
            "1",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(anchor)


def generate(root, actor, action, key):
    folder = root / actor
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / (action + ".mp4")
    anchor = folder / "neutral.jpg"
    if output.is_file():
        if action == "hold" and not anchor.is_file():
            save_anchor(output, anchor)
        return
    hand = "left" if actor in ("b", "d", "f", "h", "j", "l") else "right"
    direction = (
        f"At first keep both hands down for one second. Then with the {hand} hand, {HAND_ACTIONS[action]}. "
        "Finish with both hands at rest. Keep the other hand quiet."
        if action in HAND_ACTIONS
        else SCENES[action]
    )
    if actor in "efghijkl" and action in ("finger", "wrist"):
        pause = ("without a pause", "after half a second", "after a full second")[
            (ord(actor) - ord("e") + int(action == "finger")) % 3
        ]
        direction += (
            f" Begin the waving motion {pause} after the palm reaches shoulder height."
        )
    prompt = (
        f"One continuous realistic silent camera recording at desk-robot height. A fictional adult, {ACTORS[actor]}, "
        "seated at a desk an arm's length away. Fixed front view, head and both shoulders and hands visible, enough margin above both shoulders. "
        f"{direction} One unbroken shot without edits, lettering or camera motion."
    )
    content = [{"type": "text", "text": prompt}]
    if action != "hold":
        content.insert(
            0,
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "data": base64.b64encode(anchor.read_bytes()).decode(),
            },
        )
    receipt = folder / (action + ".request.json")
    rid = folder / (action + ".id")
    payload = {
        "model": MODEL,
        "input": content,
        "response_format": {
            "type": "video",
            "duration": "5s",
            "aspect_ratio": "16:9",
            "resolution": "720p",
        },
    }
    receipt.write_text(
        json.dumps(
            {
                "model": MODEL,
                "actor": actor,
                "action": action,
                "prompt": prompt,
                "reference": anchor.name if action != "hold" else None,
                "format": payload["response_format"],
            },
            indent=2,
        )
    )
    data = (
        request(key, API + "/" + rid.read_text().strip())
        if rid.exists()
        else request(key, API, payload)
    )
    if data.get("id"):
        rid.write_text(data["id"])
    for _ in range(100):
        clip = video_content(data)
        if clip:
            break
        if (
            data.get("status") not in ("in_progress", "queued", "running")
            or not rid.exists()
        ):
            raise RuntimeError(
                f"No video. Status {data.get('status')}, fields {list(data)}"
            )
        time.sleep(5)
        data = request(key, API + "/" + rid.read_text().strip())
    else:
        raise TimeoutError(f"Still pending: {rid}")
    tmp = output.with_suffix(".part.mp4")
    tmp.write_bytes(clip)
    subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(output)
    if action == "hold":
        save_anchor(output, anchor)
    print(actor, action, output.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("actor", choices=ACTORS)
    p.add_argument("actions", nargs="+", choices=[*HAND_ACTIONS, *SCENES])
    args = p.parse_args()
    values = dotenv_values(".env")
    key = next(
        os.environ.get(k) or values[k]
        for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")
        if os.environ.get(k) or values.get(k)
    )
    for action in args.actions:
        generate(args.out, args.actor, action, key)
