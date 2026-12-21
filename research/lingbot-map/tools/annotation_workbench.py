"""Local source-photo annotation editor; never modifies reconstruction inputs.

Run with ``python annotation_workbench.py --workspace /path/to/workspace``.
The workspace contains bundle.json, annotations.json, and optional backups/.
The bundle is the allowlist for image serving. No model or robot is loaded.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
MAX_BODY = 2 * 1024 * 1024


class RevisionConflict(ValueError):
    """The on-disk file changed after a client loaded it."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(raw):
    def invalid(value):
        raise ValueError(f"Non-finite JSON number: {value}")
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=invalid)


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _text(value, name, nonempty=False):
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError(f"{name} must be {'a nonempty string' if nonempty else 'a string'}.")


def validate_bundle(bundle):
    if not isinstance(bundle, dict) or type(bundle.get("version")) is not int or bundle["version"] != 1:
        raise ValueError("bundle.version must be 1.")
    source = bundle.get("source")
    if not isinstance(source, dict):
        raise ValueError("bundle.source must be an object.")
    _text(source.get("scan"), "bundle.source.scan", True)
    _text(source.get("predictions_sha256"), "bundle.source.predictions_sha256", True)
    size = bundle.get("image_size")
    if not isinstance(size, list) or len(size) != 2 or not all(_integer(v) and v > 0 for v in size):
        raise ValueError("bundle.image_size must contain two positive integers.")
    frames = bundle.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("bundle.frames must be a nonempty list.")
    indices = set()
    for frame in frames:
        if not isinstance(frame, dict) or not _integer(frame.get("frame_index")) or frame["frame_index"] < 0:
            raise ValueError("Every bundle frame needs a nonnegative integer frame_index.")
        if frame["frame_index"] in indices:
            raise ValueError("bundle frame_index values must be unique.")
        indices.add(frame["frame_index"])
        _text(frame.get("path"), "bundle frame path", True)
        if not Path(frame["path"]).is_absolute():
            raise ValueError("Bundle image paths must be absolute.")
    return bundle


def validate_annotations(annotations, bundle):
    """Validate without rounding, coercing, or removing extension fields."""
    if not isinstance(annotations, dict) or type(annotations.get("version")) is not int or annotations["version"] != 1:
        raise ValueError("annotations.version must be 1.")
    if annotations.get("source") != bundle["source"]:
        raise ValueError("Annotation source differs from bundle.source.")
    if annotations.get("image_size") != bundle["image_size"]:
        raise ValueError("Annotation image_size differs from bundle.image_size.")
    width, height = bundle["image_size"]
    frame_ids = {f["frame_index"] for f in bundle["frames"]}

    def frame_index(value, name):
        if not _integer(value) or value not in frame_ids:
            raise ValueError(f"{name} must refer to a frame in bundle.frames.")

    def point(value, name):
        if not isinstance(value, list) or len(value) != 2 or not all(_finite(v) for v in value):
            raise ValueError(f"{name} must contain two finite numbers.")
        if not (0 <= value[0] < width and 0 <= value[1] < height):
            raise ValueError(f"{name} must be inside [0,{width}) × [0,{height}).")

    regions = annotations.get("regions")
    if not isinstance(regions, list) or len(regions) > 200:
        raise ValueError("annotations.regions must be a list of at most 200 regions.")
    ids = set()
    for i, region in enumerate(regions):
        name = f"regions[{i}]"
        if not isinstance(region, dict):
            raise ValueError(f"{name} must be an object.")
        _text(region.get("id"), f"{name}.id", True)
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", region["id"]):
            raise ValueError(f"{name}.id must be a lowercase name, at most 80 characters.")
        if region["id"] in ids:
            raise ValueError(f"Duplicate region id: {region['id']}")
        ids.add(region["id"])
        _text(region.get("label"), f"{name}.label", True)
        if region.get("kind") not in {"plane", "reference_surface"}:
            raise ValueError(f"{name}.kind must be plane or reference_surface.")
        frame_index(region.get("frame_index"), f"{name}.frame_index")
        polygon = region.get("polygon")
        if not isinstance(polygon, list) or not 3 <= len(polygon) <= 100:
            raise ValueError(f"{name}.polygon needs 3–100 vertices.")
        for j, value in enumerate(polygon):
            point(value, f"{name}.polygon[{j}]")
        area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(polygon, polygon[1:] + polygon[:1]))) / 2
        if area < 4:
            raise ValueError(f"{name}.polygon area is too small.")
        if "fit_points" in region:
            if not isinstance(region["fit_points"], list):
                raise ValueError(f"{name}.fit_points must be a list.")
            for j, value in enumerate(region["fit_points"]):
                point(value, f"{name}.fit_points[{j}]")
            if region["fit_points"] and len(region["fit_points"]) < 3:
                raise ValueError(f"{name}.fit_points needs at least three points, or none.")
        if region.get("constraint") not in {"free", "horizontal", "vertical"}:
            raise ValueError(f"{name}.constraint must be free, horizontal or vertical.")
        for field in ("enabled", "fill"):
            if not isinstance(region.get(field), bool):
                raise ValueError(f"{name}.{field} must be a boolean.")
        if region["kind"] == "reference_surface" and region["fill"]:
            raise ValueError(f"{name}: reference surfaces cannot be filled.")
        _text(region.get("notes"), f"{name}.notes")
    reference = annotations.get("scale_reference")
    if reference is not None:
        if not isinstance(reference, dict):
            raise ValueError("scale_reference must be an object or null.")
        frame_index(reference.get("frame_index"), "scale_reference.frame_index")
        for field in ("a", "b"):
            point(reference.get(field), f"scale_reference.{field}")
        if math.dist(reference["a"], reference["b"]) < 5:
            raise ValueError("Scale reference endpoints must be at least five pixels apart.")
        if not _finite(reference.get("length_m")) or not 0 < reference["length_m"] < 100:
            raise ValueError("scale_reference.length_m must be positive, finite and less than 100 metres.")
        _text(reference.get("description"), "scale_reference.description")
    notes = annotations.get("notes")
    if not isinstance(notes, list) or not all(isinstance(note, str) for note in notes):
        raise ValueError("annotations.notes must be a list of strings.")
    # Keep geometric pixel checks identical to the worker's CLI feedback.
    from annotation_tool import validate
    validate(annotations, bundle)
    return annotations


class Workspace:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve(strict=True)
        self.path = self.directory / "annotations.json"
        self.bundle = validate_bundle(parse_json((self.directory / "bundle.json").read_bytes()))
        # Capture the allowlist once. Request paths never become filesystem paths.
        self.images = {f["frame_index"]: Path(f["path"]).resolve(strict=True) for f in self.bundle["frames"]}
        if not all(path.is_file() for path in self.images.values()):
            raise ValueError("Bundle frames must be files.")
        self.lock = threading.RLock()

    def snapshot(self):
        with self.lock:
            raw = self.path.read_bytes() if self.path.exists() else b""
            annotations = parse_json(raw) if raw else {
                "version": 1, "source": self.bundle["source"],
                "image_size": self.bundle["image_size"], "regions": [], "notes": [],
            }
            validate_annotations(annotations, self.bundle)
            return {"bundle": self.bundle, "annotations": annotations,
                    "revision": hashlib.sha256(raw).hexdigest()}

    def save(self, annotations, revision):
        validate_annotations(annotations, self.bundle)
        if not isinstance(revision, str):
            raise ValueError("revision must be the token returned by /api/state.")
        encoded = (json.dumps(annotations, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
        if len(encoded) > MAX_BODY:
            raise ValueError("Annotation document exceeds 2 MiB.")
        with self.lock:
            before = self.path.read_bytes() if self.path.exists() else b""
            if not secrets.compare_digest(hashlib.sha256(before).hexdigest(), revision):
                raise RevisionConflict("Annotations changed on disk. Reload explicitly before saving; your draft is retained.")
            backup = None
            if before:
                backup_dir = self.directory / "backups"
                backup_dir.mkdir(mode=0o700, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
                backup = backup_dir / f"annotations-{stamp}-{revision[:12]}.json"
                with backup.open("xb") as stream:
                    os.chmod(backup, 0o600)
                    stream.write(before)
                    stream.flush()
                    os.fsync(stream.fileno())
            fd, temporary = tempfile.mkstemp(prefix=".annotations-", suffix=".json", dir=self.directory)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
                # Also catch an external CLI edit made while the backup was written.
                current = self.path.read_bytes() if self.path.exists() else b""
                if current != before:
                    raise RevisionConflict("Annotations changed during save. Reload explicitly; your draft is retained.")
                os.replace(temporary, self.path)
            finally:
                Path(temporary).unlink(missing_ok=True)
            return {**self.snapshot(), "backup": str(backup.relative_to(self.directory)) if backup else None}


def make_handler(workspace, port):
    token = secrets.token_urlsafe(32)
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "AnnotationWorkbench/1"

        def log_message(self, *_):
            pass

        def trusted(self):
            host = self.headers.get("Host", "")
            return (host in hosts and self.headers.get("Origin") in {None, f"http://{host}"}
                    and self.headers.get("Sec-Fetch-Site") not in {"cross-site"})

        def send(self, status, value, content_type="application/json"):
            payload = json.dumps(value, allow_nan=False).encode() if content_type == "application/json" else value
            self.send_response(status)
            for name, value in {
                "Content-Type": content_type, "Content-Length": str(len(payload)),
                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; img-src 'self'; style-src 'unsafe-inline'; "
                    f"script-src 'nonce-{token}'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            }.items():
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if not self.trusted():
                return self.send(403, {"error": "Local same-origin requests only."})
            path = urlsplit(self.path).path
            try:
                if path == "/":
                    page = (ROOT / "annotation_workbench.html").read_text().replace("__TOKEN__", token)
                    return self.send(200, page.encode(), "text/html; charset=utf-8")
                if path == "/api/state":
                    return self.send(200, workspace.snapshot())
                match = re.fullmatch(r"/image/(\d+)", path)
                if match and int(match[1]) in workspace.images:
                    data = workspace.images[int(match[1])].read_bytes()
                    if not data.startswith(b"\xff\xd8"):
                        from PIL import Image
                        output = io.BytesIO()
                        with Image.open(io.BytesIO(data)) as source:
                            source.convert("RGB").save(output, "JPEG", quality=95)
                        data = output.getvalue()
                    return self.send(200, data, "image/jpeg")
                return self.send(404, {"error": "Not found."})
            except (ValueError, TypeError, KeyError, OSError, ImportError) as error:
                return self.send(400, {"error": str(error)})

        def do_POST(self):
            if not self.trusted() or not secrets.compare_digest(self.headers.get("X-Annotation-Token", ""), token):
                return self.send(403, {"error": "Local token required. Reload the workbench page."})
            if urlsplit(self.path).path != "/api/save":
                return self.send(404, {"error": "Not found."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Request body must be between 1 byte and 2 MiB.")
                if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                    raise ValueError("Content-Type must be application/json.")
                self.connection.settimeout(10)
                data = parse_json(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Save request must be an object.")
                return self.send(200, workspace.save(data.get("annotations"), data.get("revision")))
            except RevisionConflict as error:
                return self.send(409, {"error": str(error)})
            except (ValueError, TypeError, KeyError, OSError) as error:
                return self.send(400, {"error": str(error)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8774)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    workspace = Workspace(args.workspace)
    workspace.snapshot()  # Fail before listening if existing annotations are invalid.
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(workspace, args.port))
    print(f"Photo annotations: http://localhost:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
