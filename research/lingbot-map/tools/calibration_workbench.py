"""Photo-first local calibration workbench, with a separate Viser preview."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import numpy as np
import viser
import viser.transforms as vtf

from calibration_geometry import apply_transform
from calibration_session import CalibrationSession, StaleState

ROOT = Path(__file__).resolve().parent


class Preview:
    def __init__(self, session, port):
        self.session = session
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label="3D room preview")
        self.server.gui.configure_theme(control_layout="collapsible", show_logo=False, show_share_button=False)
        self.server.scene.set_up_direction("+z")
        self.server.scene.world_axes.visible = False
        self.root = self.server.scene.add_frame("/map", show_axes=False)
        self.extent = float(np.linalg.norm(np.quantile(session.points, .98, axis=0) - np.quantile(session.points, .02, axis=0)))
        self.server.scene.add_point_cloud("/map/room", session.points.astype(np.float32), session.colors,
                                          point_size=self.extent*.0015, precision="float32", point_shape="circle")
        self.helpers = self.server.scene.add_frame("/room_helpers", show_axes=False)
        self.grid = self.server.scene.add_grid("/room_helpers/grid", width=30, height=30, plane="xy", cell_size=.25,
                                               section_size=1, section_color=(105, 148, 130), visible=False)
        self.axes = self.server.scene.add_frame("/room_helpers/axes", axes_length=.5, axes_radius=.007, visible=False)
        self.markers = []
        self.candidate_handles = []
        self.matrix = np.eye(4)
        up = session.up
        x = session.poses[0, :3, 0].copy()
        x -= up*(x@up)
        x /= np.linalg.norm(x)
        self.matrix[:3, :3] = np.stack([x, np.cross(up, x), up])
        self.matrix[:3, 3] = -self.matrix[:3, :3] @ np.median(session.points, axis=0)
        self.root.wxyz = vtf.SO3.from_matrix(self.matrix[:3, :3]).wxyz
        self.root.position = self.matrix[:3, 3]
        self.refresh()
        self.server.on_client_connect(lambda client: self.overview(client))

    def overview(self, client=None):
        points = apply_transform(self.session.points[::5], self.matrix)
        low, high = np.quantile(points, [.02, .98], axis=0)
        center, extent = (low+high)/2, np.linalg.norm(high-low)
        basis = np.eye(3)
        try:
            basis = self.matrix[:3, :3] @ np.array(self.session.solution()["rotation_room_from_raw"]).T
        except ValueError:
            pass
        for c in [client] if client else self.server.get_clients().values():
            with c.atomic():
                c.camera.up_direction = basis[:, 2]
                c.camera.position = center + extent * (basis @ np.array([.55, -.75, .55]))
                c.camera.look_at = center
                c.camera.fov = np.deg2rad(48)

    def marker(self, prefix, point, label, color, size=.003):
        return [self.server.scene.add_icosphere(prefix+"/dot", radius=self.extent*size, color=color,
                                                position=tuple(point), subdivisions=1),
                self.server.scene.add_label(prefix+"/label", label, position=tuple(point), anchor="bottom-left")]

    def candidate(self, candidate=None):
        for handle in self.candidate_handles:
            handle.remove()
        self.candidate_handles = []
        if candidate:
            self.candidate_handles = self.marker("/map/preview", candidate["point"]["raw_xyz"],
                                                  "Preview " + candidate["role"], (246, 158, 36), .005)

    def refresh(self):
        state = self.session.snapshot()
        solution = state["solution"]
        # The cloud and viewing camera remain fixed during edits. Only the metric
        # floor helpers change. This avoids composing asynchronous camera updates
        # during rapid undo/redo and keeps the user's orbit stable.
        if solution:
            helpers = self.matrix @ np.array(solution["room_to_raw_similarity"])
            scale = np.cbrt(np.linalg.det(helpers[:3, :3]))
            self.helpers.wxyz = vtf.SO3.from_matrix(helpers[:3, :3]/scale).wxyz
            self.helpers.position = helpers[:3, 3]
            self.helpers.scale = scale
        self.grid.visible = self.axes.visible = solution is not None
        for handle in self.markers:
            handle.remove()
        self.markers = []
        for group, names, color in [
            ("scale_points", ["A", "B"], (235, 91, 54)),
            ("floor_points", [f"F{i+1}" for i in range(len(state["inputs"]["floor_points"]))], (27, 151, 114)),
            ("check_points", ["C", "D"], (128, 91, 210)),
        ]:
            picks = state["inputs"][group]
            for label, pick in zip(names, picks):
                if pick:
                    self.markers += self.marker(f"/map/points/{label}", pick["raw_xyz"], label, color)
            if group != "floor_points" and all(picks):
                points = np.array([[p["raw_xyz"] for p in picks]])
                self.markers.append(self.server.scene.add_line_segments(f"/map/lines/{group}", points, color, line_width=3))
            elif group == "floor_points" and len(picks) >= 3 and all(picks[:3]):
                p = [pick["raw_xyz"] for pick in picks[:3]]
                self.markers.append(self.server.scene.add_line_segments("/map/floor_outline", np.array([[p[0],p[1]],[p[1],p[2]],[p[2],p[0]]]), color, line_width=3))


def make_handler(session, preview, port, viewer_port):
    token = secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def trusted(self):
            return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

        def authenticated(self):
            return secrets.compare_digest(self.headers.get("X-Calibration-Token", ""), token)

        def send(self, status, value, content_type="application/json", cookie=False):
            data = json.dumps(value, allow_nan=False).encode() if content_type == "application/json" else value
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            if cookie:
                self.send_header("Set-Cookie", f"calibration={token}; HttpOnly; SameSite=Strict; Path=/")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if not self.trusted():
                return self.send(403, {"error": "Local requests only."})
            path = urlsplit(self.path).path
            if path == "/":
                page = (ROOT/"calibration_workbench.html").read_text().replace("__TOKEN__", token).replace("__VIEWER_PORT__", str(viewer_port))
                return self.send(200, page.encode(), "text/html; charset=utf-8", cookie=True)
            if path == "/api/state" and self.authenticated():
                return self.send(200, session.snapshot())
            if path == "/scene" and f"calibration={token}" in self.headers.get("Cookie", ""):
                # Serve the installed, self-contained Viser bundle with its generic
                # controls hidden. Workbench controls stay outside the preview.
                bundle = Path(viser.__file__).parent / "client/build/index.html"
                html = bundle.read_text().replace("</head>", "<style>.mantine-Paper-root,.mantine-ActionIcon-root{display:none!important}</style></head>")
                return self.send(200, html.encode(), "text/html; charset=utf-8")
            if path.startswith("/frame/") and f"calibration={token}" in self.headers.get("Cookie", ""):
                try:
                    index = int(path.removeprefix("/frame/").removesuffix(".jpg"))
                    if not 0 <= index < session.count:
                        raise ValueError()
                    return self.send(200, session.jpeg[index], "image/jpeg")
                except ValueError:
                    return self.send(404, {"error": "Photo not found."})
            self.send(404, {"error": "Not found."})

        def do_POST(self):
            if not self.trusted() or not self.authenticated():
                return self.send(403, {"error": "Reload the calibration page and try again."})
            if self.headers.get("Origin") not in {None, f"http://{self.headers.get('Host')}"}:
                return self.send(403, {"error": "Same-origin requests only."})
            if self.path != "/api/action":
                return self.send(404, {"error": "Not found."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Invalid request size.")
                self.connection.settimeout(10)
                data = json.loads(self.rfile.read(length))
                with session.lock:
                    kind = data.get("action")
                    if kind in ["recenter", "clear_preview"]:
                        if kind == "recenter":
                            preview.overview()
                        else:
                            preview.candidate()
                        return self.send(200, {"state": session.snapshot()})
                    response = session.action(data)
                    if kind == "preview":
                        preview.candidate(response["candidate"])
                    else:
                        preview.candidate()
                        preview.refresh()
                    return self.send(200, response)
            except StaleState as error:
                self.send(409, {"error": str(error), "state": session.snapshot()})
            except (ValueError, KeyError, TypeError) as error:
                self.send(400, {"error": str(error)})
            except Exception as error:
                import traceback
                traceback.print_exc()
                self.send(500, {"error": f"Could not complete this action: {error}"})
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--viewer-port", type=int, default=8780)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    session = CalibrationSession(ROOT/"results"/args.name, args.output)
    preview = Preview(session, args.viewer_port)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(session, preview, args.port, args.viewer_port))
    def shutdown(*_):
        preview.server.stop()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    print(f"Calibration workbench: http://localhost:{args.port}", flush=True)
    server.serve_forever()
