"""Photo-guided floor and wall proxies over an unchanged saved reconstruction."""
import argparse
import json
from pathlib import Path
import secrets
import signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import numpy as np
import viser
import viser.transforms as vtf
from calibration_workbench import Preview as CalibrationPreview
from calibration_session import StaleState
from structure_session import StructureSession, GROUPS

ROOT = Path(__file__).resolve().parent
COLORS = {"floor": (43, 180, 128), "wall1": (61, 142, 240), "wall2": (190, 109, 218)}


class Preview(CalibrationPreview):
    def __init__(self, session, port):
        self.session = session
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label="Room surfaces")
        self.server.gui.configure_theme(control_layout="collapsible", show_logo=False, show_share_button=False)
        self.server.scene.set_up_direction("+z")
        self.server.scene.world_axes.visible = False
        self.root = self.server.scene.add_frame("/map", show_axes=False)
        self.extent = float(np.linalg.norm(np.quantile(session.points, .98, axis=0)-np.quantile(session.points, .02, axis=0)))
        self.cloud = self.server.scene.add_point_cloud("/map/room", session.points, session.colors,
                            point_size=session.point_size, precision="float32", point_shape="circle")
        self.markers, self.candidate_handles, self.surface_handles = [], [], []
        self.layers = {"raw": True, "fitted": True}
        up = session.up
        x = session.poses[0, :3, 0].copy(); x -= up*(x @ up); x /= np.linalg.norm(x)
        self.matrix = np.eye(4)
        self.matrix[:3, :3] = np.stack([x, np.cross(up, x), up])
        self.matrix[:3, 3] = -self.matrix[:3, :3] @ np.median(session.points, axis=0)
        self.root.wxyz = vtf.SO3.from_matrix(self.matrix[:3, :3]).wxyz
        self.root.position = self.matrix[:3, 3]
        self.refresh()
        self.server.on_client_connect(lambda client: self.overview(client))

    def refresh(self):
        for handle in self.markers+self.surface_handles:
            handle.remove()
        self.markers, self.surface_handles = [], []
        state = self.session.snapshot()
        for name, (group, prefix) in GROUPS.items():
            color = COLORS[name]
            for i, point in enumerate(state["inputs"][group]):
                if point:
                    self.markers += self.marker(f"/map/picks/{prefix}{i+1}", point["raw_xyz"], f"{prefix}{i+1}", color)
            fit = state["surfaces"][name]["fit"]
            if fit:
                verts = np.array(fit["vertices_raw"], dtype=np.float32)
                mesh = self.server.scene.add_mesh_simple(f"/map/surfaces/{name}", vertices=verts,
                    faces=np.array(fit["faces"], dtype=np.uint32), color=color, opacity=.30,
                    side="double", visible=self.layers["fitted"])
                outline = self.server.scene.add_line_segments(f"/map/surfaces/{name}_outline",
                    np.stack([verts, np.roll(verts, -1, axis=0)], axis=1), color,
                    line_width=3, visible=self.layers["fitted"])
                self.surface_handles.extend([mesh, outline])
        for group, names, color in [("scale_points", "AB", (230, 139, 38)),
                                    ("check_points", "CD", (190, 116, 49))]:
            for i, point in enumerate(state["inputs"][group]):
                if point:
                    self.markers += self.marker(f"/map/picks/{names[i]}", point["raw_xyz"], names[i], color)

    def set_layers(self, data):
        for key in self.layers:
            if key in data:
                if not isinstance(data[key], bool):
                    raise ValueError("Invalid layer visibility.")
                self.layers[key] = data[key]
        self.cloud.visible = self.layers["raw"]
        for handle in self.surface_handles:
            handle.visible = self.layers["fitted"]


def make_handler(session, preview, port, viewer_port):
    token = secrets.token_urlsafe(32)
    def state():
        return {**session.snapshot(), "layers": dict(preview.layers)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def trusted(self):
            return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

        def authenticated(self):
            return secrets.compare_digest(self.headers.get("X-Calibration-Token", ""), token)

        def cookie_valid(self):
            return f"calibration={token}" in self.headers.get("Cookie", "").split("; ")

        def send(self, status, value, content_type="application/json", cookie=False):
            data = json.dumps(value, allow_nan=False).encode() if content_type == "application/json" else value
            self.send_response(status)
            for key, value in {"Content-Type": content_type, "Content-Length": str(len(data)),
                               "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                               "Referrer-Policy": "no-referrer", "X-Frame-Options": "SAMEORIGIN"}.items():
                self.send_header(key, value)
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
                page = (ROOT/"structure_workbench.html").read_text().replace("__TOKEN__", token).replace("__VIEWER_PORT__", str(viewer_port))
                return self.send(200, page.encode(), "text/html; charset=utf-8", cookie=True)
            if path == "/api/state" and self.authenticated():
                return self.send(200, state())
            if path == "/scene" and self.cookie_valid():
                html = (Path(viser.__file__).parent/"client/build/index.html").read_text()
                html = html.replace("</head>", "<style>.mantine-Paper-root,.mantine-ActionIcon-root{display:none!important}</style></head>")
                return self.send(200, html.encode(), "text/html; charset=utf-8")
            if path.startswith("/frame/") and self.cookie_valid():
                try:
                    index = int(path.removeprefix("/frame/").removesuffix(".jpg"))
                    if not 0 <= index < session.count:
                        raise ValueError()
                    return self.send(200, session.jpeg[index], "image/jpeg")
                except ValueError:
                    pass
            return self.send(404, {"error": "Not found."})

        def do_POST(self):
            if not self.trusted() or not self.authenticated():
                return self.send(403, {"error": "Reload the room guidance page and try again."})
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
                    if kind in ["recenter", "clear_preview", "layers"]:
                        if kind == "recenter": preview.overview()
                        elif kind == "layers": preview.set_layers(data)
                        else: preview.candidate()
                        return self.send(200, {"state": state()})
                    response = session.action(data)
                    if kind == "preview": preview.candidate(response["candidate"])
                    else:
                        preview.candidate(); preview.refresh()
                    response["state"]["layers"] = dict(preview.layers)
                    return self.send(200, response)
            except StaleState as error:
                return self.send(409, {"error": str(error), "state": state()})
            except (ValueError, KeyError, TypeError) as error:
                return self.send(400, {"error": str(error)})
            except Exception:
                import traceback
                traceback.print_exc()
                return self.send(500, {"error": "Could not complete this action. Your saved progress is retained."})
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--viewer-port", type=int, default=8781)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    session = StructureSession(ROOT/"results"/args.name, args.output)
    preview = Preview(session, args.viewer_port)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(session, preview, args.port, args.viewer_port))
    def shutdown(*_):
        preview.server.stop()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    print(f"Room guidance: http://localhost:{args.port}", flush=True)
    server.serve_forever()
