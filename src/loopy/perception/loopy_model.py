"""Software rendering of the pinned Reachy Mini exterior at a measured SDK pose."""
from functools import lru_cache
from xml.etree import ElementTree

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from loopy.paths import CHECKOUT_ROOT
from loopy.perception.dashboard import _transform, antenna_rotation

URDF = CHECKOUT_ROOT / 'vendor/pollen-robotics/reachy_mini/src/reachy_mini/descriptions/reachy_mini/urdf'
# Same base-to-neutral head height as the SDK's MuJoCo backend.
HEAD_Z = .177
_STL_FACE = np.dtype([('normal', '<f4', 3), ('points', '<f4', (3, 3)), ('attribute', '<u2')])


def _surface(visual, origin):
    path = URDF / 'assets' / visual.find('geometry/mesh').get('filename').split('/')[-1]
    faces = np.fromfile(path, dtype=_STL_FACE, offset=84)['points']
    transform = origin @ _transform(visual.find('origin'))
    triangles = faces @ transform[:3, :3].T + transform[:3, 3]
    rgb = np.fromstring(visual.find('material/color').get('rgba'), sep=' ')[:3]
    # Leave dark optics and antenna shafts legible on the dark panel.
    color = np.array([215, 211, 202]) if path.stem == 'antenna' else 60 + rgb[::-1] * 189
    return triangles, np.broadcast_to(color, (len(triangles), 3))


@lru_cache(maxsize=1)
def _exterior():
    root = ElementTree.parse(URDF / 'robot.urdf')
    def joint(name):
        return root.find(f"joint[@name='{name}']")
    def group(link, transform, names):
        surfaces = [_surface(v, transform) for v in root.find(f"link[@name='{link}']").findall('visual')
                    if v.find('geometry/mesh').get('filename').split('/')[-1].removesuffix('.stl') in names]
        return tuple(np.concatenate(items) for items in zip(*surfaces, strict=True))

    yaw_joint = joint('yaw_body')
    head_joint = joint('head_frame')
    head_origin = np.linalg.inv(_transform(head_joint.find('origin')))
    foot = group(yaw_joint.find('parent').get('link'), np.eye(4), {'body_foot_3dprint', 'body_turning_3dprint'})
    torso = group(yaw_joint.find('child').get('link'), _transform(yaw_joint.find('origin')),
                  {'body_down_3dprint', 'body_top_3dprint'})
    head = group(head_joint.find('parent').get('link'), head_origin,
                 {'head_front_3dprint', 'head_back_3dprint', 'glasses_dolder_3dprint',
                  'lens_cap_d30_3dprint', 'lens_cap_d40_3dprint', 'm12_fisheye_lens_1_8mm',
                  'neck_reference_3dprint'})
    antennas = []
    for side in ('right', 'left'):
        j = joint(f'{side}_antenna')
        mesh = group(j.find('child').get('link'), np.eye(4),
                     {'antenna', 'antenna_interface_3dprint', 'antenna_body_3dprint'})
        antennas.append((head_origin @ _transform(j.find('origin')), mesh))
    return foot, torso, head, antennas


def _rasterize(image, uv, depths, shades):
    """Resolve the front surface at pixel centers, including intersecting CAD parts."""
    h, w = image.shape[:2]
    low = np.maximum(np.ceil(uv.min(axis=1)).astype(int), [0, 0])
    high = np.minimum(np.floor(uv.max(axis=1)).astype(int), [w-1, h-1])
    size = np.maximum(high - low + 1, 0)
    areas = size[:, 0] * size[:, 1]
    face = np.repeat(np.arange(len(areas)), areas)
    offsets = np.arange(len(face)) - np.repeat(areas.cumsum() - areas, areas)
    x = low[face, 0] + offsets % size[face, 0]
    y = low[face, 1] + offsets // size[face, 0]
    a, b, c = uv.transpose(1, 2, 0)
    det = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    dx, dy = x-a[0, face], y-a[1, face]
    u = (dx*(c[1]-a[1])[face] - dy*(c[0]-a[0])[face]) / det[face]
    v = (dy*(b[0]-a[0])[face] - dx*(b[1]-a[1])[face]) / det[face]
    inside = (u >= 0) & (v >= 0) & (u+v <= 1)
    face, x, y, u, v = (arr[inside] for arr in (face, x, y, u, v))
    da, db, dc = depths.T
    z = da[face] + u*(db-da)[face] + v*(dc-da)[face]
    front = np.full((h, w), -np.inf)
    np.maximum.at(front, (y, x), z)
    nearest = z == front[y, x]
    image[y[nearest], x[nearest]] = shades[face[nearest]]


def draw_loopy(image, values, *, azimuth_deg=-20., elevation_deg=10.):
    """Draw the measured pose from a fixed view. Azimuth zero faces the robot head-on."""
    roll, pitch, yaw, body_yaw, right, left, x, y, z = values
    foot, torso, head, antennas = _exterior()
    rot = Rotation.from_euler('xyz', (roll, pitch, yaw), degrees=True).as_matrix()
    center = np.array([x, y, HEAD_Z + z])
    parts = [foot, (torso[0] @ Rotation.from_euler('z', body_yaw, degrees=True).as_matrix().T, torso[1]),
             (head[0] @ rot.T + center, head[1])]
    for (mount, (faces, color)), angle in zip(antennas, (right, left), strict=True):
        swivel = antenna_rotation(angle).as_matrix()
        parts.append((faces @ (rot @ mount[:3, :3] @ swivel).T + rot @ mount[:3, 3] + center, color))
    faces, colors = (np.concatenate(items) for items in zip(*parts, strict=True))
    azimuth, elevation = np.deg2rad([azimuth_deg, elevation_deg])
    if not np.isfinite([azimuth, elevation]).all():
        raise ValueError("Camera angles must be finite")
    # Match the original HUD projection at its default viewing angle.
    screen_x = np.round([-np.sin(azimuth), np.cos(azimuth), 0.], 3)
    screen_up = np.round([-np.cos(azimuth) * np.sin(elevation),
                          -np.sin(azimuth) * np.sin(elevation), np.cos(elevation)], 3)
    toward_eye = np.cross(screen_x, screen_up)
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    visible = np.einsum('ij,j->i', normals, toward_eye) > 1e-12
    faces, normals = faces[visible], normals[visible]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    light = np.maximum(0., np.einsum('ij,j->i', normals, [.62, -.35, .70]))
    shades = np.clip(colors[visible] * (.56 + .44 * light[:, None]), 0, 255).astype(np.uint8)
    # Supersample the narrow antenna shafts and lens rims before compositing.
    viewport = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    h, w = viewport.shape[:2]
    scale = min(h / .46, w / .30)
    floor = (w // 2, h - 34)
    uv = floor + (faces @ np.stack((screen_x, -screen_up), axis=1)) * scale
    cv2.ellipse(viewport, floor, (round(scale * .073), round(scale * .014)), 0, 0, 360, (33, 29, 24), -1, cv2.LINE_AA)
    _rasterize(viewport, uv, faces @ toward_eye, shades)
    image[:] = cv2.resize(viewport, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
