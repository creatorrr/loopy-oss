"""Compare a saved room with bounded plane correction and inferred surface fills."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

os.umask(0o077)
import cv2
import numpy as np
import trimesh
import viser
import viser.transforms as vtf
from calibration_geometry import apply_transform, camera_to_world, atomic_json, transform_cameras
from surface_cloud_geometry import classify, correct, fill_mesh

ROOT = Path(__file__).resolve().parent
PALETTE = np.array([[43, 180, 128], [61, 142, 240], [190, 109, 218]], dtype=np.uint8)
NAMES = ['floor', 'wall1', 'wall2']
LABELS = ['Floor', 'Wall 1', 'Wall 2']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(result, source, folder):
    calibration = json.loads(source.read_text())
    if calibration['units'] != 'metres' or calibration['frame'] != 'floor_aligned':
        raise ValueError('Use a metric, floor-aligned surface export.')
    predictions = result/'predictions.npz'
    if digest(predictions) != calibration['source']['predictions_sha256']:
        raise ValueError('Source predictions do not match the surface export.')
    matrix = np.array(calibration['raw_to_export'])
    scale = float(np.linalg.norm(matrix[:3, 0]))
    rotation = matrix[:3, :3]/scale
    surfaces = [calibration['surfaces'][n] for n in NAMES]
    with np.load(predictions, allow_pickle=False) as z:
        depth = z['depth'][..., 0]
        confidence = z['depth_conf']
        intrinsics = z['intrinsic']
        poses = camera_to_world(z['extrinsic'])
        images = (z['images'].transpose(0, 2, 3, 1)*255).clip(0, 255).astype(np.uint8)
    threshold = float(np.median(confidence))
    h, w = depth.shape[1:]
    vv, uu = np.indices((h, w))
    pixels = np.stack([uu, vv, np.ones_like(uu)], axis=-1)
    points, colors, normals, frames = [], [], [], []
    for i in range(len(depth)):
        rays = np.einsum('hwj,ij->hwi', pixels, np.linalg.inv(intrinsics[i]))
        camera_points = rays*depth[i, ..., None]
        smooth = cv2.GaussianBlur(depth[i], (5, 5), 1.0)
        local = rays*smooth[..., None]
        du, dv = np.zeros_like(local), np.zeros_like(local)
        du[:, 2:-2] = local[:, 4:]-local[:, :-4]
        dv[2:-2] = local[4:]-local[:-4]
        normal = np.cross(du, dv)
        lengths = np.linalg.norm(normal, axis=-1)
        normal /= np.maximum(lengths[..., None], 1e-12)
        kernel = np.ones((5, 5), np.uint8)
        variation = cv2.dilate(depth[i], kernel)-cv2.erode(depth[i], kernel)
        bad = (lengths < 1e-10) | (variation*scale > np.maximum(.07, depth[i]*scale*.04))
        normal[bad] = 0
        ids = np.flatnonzero((confidence[i] > threshold).ravel())[::3]
        camera_flat = camera_points.reshape(-1, 3)[ids]
        world = apply_transform(camera_flat, poses[i])
        points.append(apply_transform(world, matrix).astype(np.float32))
        world_normals = np.einsum('nj,ij->ni', normal.reshape(-1, 3)[ids], poses[i, :3, :3])
        normals.append(np.einsum('nj,ij->ni', world_normals, rotation).astype(np.float32))
        colors.append(images[i].reshape(-1, 3)[ids])
        frames.append(np.full(len(ids), i, dtype=np.uint16))
        if (i+1) % 25 == 0:
            print(f'Prepared {i+1}/{len(depth)} source views', flush=True)
    points, normals, colors, frames = map(np.concatenate, [points, normals, colors, frames])
    if not np.isfinite(points).all():
        raise ValueError('Non-finite geometry.')
    labels, distances = classify(points, normals, surfaces, .25)
    meshes = []
    for i, surface in enumerate(surfaces):
        selected = labels == i
        meshes.append(fill_mesh(surface, points[selected], colors[selected]))
    np.savez_compressed(folder/'comparison-data.npz', original_points_m=points,
                        colors=colors, normals=normals, source_frame=frames,
                        plane_id=labels, signed_distance_m=distances)
    item = dict(points=points, colors=colors, normals=normals, frames=frames,
                labels=labels, distances=distances, surfaces=surfaces, meshes=meshes,
                images=images, intrinsics=intrinsics, calibration=calibration,
                cameras=transform_cameras(poses, scale, rotation, matrix[:3, 3]),
                point_size=.75*float(np.median(depth)/np.median(intrinsics[:, 0, 0]))*scale,
                source=str(source), source_sha256=digest(source))
    print(json.dumps({'points':len(points), 'eligible_per_surface':{
        n:int(np.sum(labels==i)) for i,n in enumerate(NAMES)}}), flush=True)
    return item


def make_mesh(item, i, sampled=True):
    data = item['meshes'][i]
    # Offset the visual fill 3mm behind the plane to avoid coincident polygons.
    n = np.array(item['surfaces'][i]['normal'])
    center = np.array(item['surfaces'][i]['center'])
    if (np.median(item['cameras'][:, :3, 3], axis=0)-center) @ n < 0:
        n = -n
    vertices = data['vertices']-.003*n
    colors = data['colors'] if sampled else np.broadcast_to(data['neutral'], data['colors'].shape)
    return trimesh.Trimesh(vertices=vertices, faces=data['faces'],
                           vertex_colors=colors, process=False)


def display_glb(mesh):
    def material_settings(tree):
        materials = tree.setdefault('materials', [])
        if not materials:
            materials.append({})
        for material in materials:
            material['doubleSided'] = True
            material.setdefault('pbrMetallicRoughness', {}).update(
                metallicFactor=0., roughnessFactor=1.)
        for obj in tree.get('meshes', []):
            for primitive in obj['primitives']:
                primitive.setdefault('material', 0)
    return mesh.export(file_type='glb', tree_postprocessor=material_settings)


def summarize(item, modified, enabled, strength, radius):
    movement = np.linalg.norm(modified-item['points'], axis=1)
    per_surface = {}
    for i, name in enumerate(NAMES):
        ids = item['labels']==i
        n = np.array(item['surfaces'][i]['normal'])
        center = np.array(item['surfaces'][i]['center'])
        after = np.einsum('ni,i->n', modified[ids]-center, n)
        per_surface[name] = {'enabled':i in enabled, 'eligible_points':int(ids.sum()),
            'rms_before_m':float(np.sqrt(np.mean(item['distances'][ids]**2))) if ids.any() else None,
            'rms_after_m':float(np.sqrt(np.mean(after**2))) if ids.any() else None,
            'inferred_fill_vertices':len(item['meshes'][i]['vertices'])}
    return {'strength':strength, 'capture_distance_m':radius, 'max_normal_angle_degrees':30,
            'total_points':len(modified), 'moved_points':int(np.sum(movement>1e-6)),
            'max_movement_m':float(movement.max()), 'surfaces':per_surface,
            'scope':'Cosmetic plane correction and bounded inferred fills. No camera optimization, new observations, semantic segmentation, or room-wide accuracy claim.'}


def export(item, folder, strength=.9, radius=.25, enabled=(0,1,2), sampled=True):
    name = datetime.now(timezone.utc).strftime('export-%Y%m%dT%H%M%SZ-')+uuid.uuid4().hex[:6]
    output = folder/name
    output.mkdir(mode=0o700)
    modified = correct(item['points'], item['labels'], item['distances'],
                       item['surfaces'], strength, radius, enabled)
    np.savez_compressed(output/'corrected-cloud.npz', points_m=modified,
                        colors=item['colors'], source_frame=item['frames'], plane_id=item['labels'])
    trimesh.points.PointCloud(modified, colors=item['colors']).export(output/'corrected-cloud.ply')
    meshes = [make_mesh(item, i, sampled) for i in enabled]
    if meshes:
        trimesh.util.concatenate(meshes).export(output/'inferred-surfaces.ply')
    report = summarize(item, modified, enabled, strength, radius)
    report.update({'source_export':item['source'], 'source_export_sha256':item['source_sha256'],
                   'source':item['calibration']['source'], 'units':'metres', 'frame':'floor_aligned',
                   'raw_to_export':item['calibration']['raw_to_export'],
                   'independent_check_unmodified':item['calibration']['independent_check'],
                   'sampled_fill_colors':sampled, 'visual_fill_offset_m':.003,
                   'fill_scope':'Bounded convex hulls of user marks; inferred surfaces may extend beneath furniture. Neutral color beyond 20cm from selected surface evidence. No extra room boundary, doorway or hidden object evidence.',
                   'viewport_cutaway_applied_to_export':False})
    atomic_json(output/'correction.json', report)
    atomic_json(folder/'latest.json', {'directory':name, 'created_utc':datetime.now(timezone.utc).isoformat()})
    print(json.dumps({'saved':str(output), **report}), flush=True)
    return output


def serve(item, folder, port):
    server = viser.ViserServer(host='127.0.0.1', port=port, label='Room surface comparison')
    server.gui.configure_theme(control_layout='collapsible', show_logo=False, show_share_button=False)
    server.scene.set_up_direction('+z')
    server.scene.world_axes.visible = False
    server.gui.add_markdown('## Room surface comparison\nSame scan and calibration. Drag to orbit; scroll to zoom.')
    view = server.gui.add_dropdown('View', ('Original scan','Corrected points','Corrected + filled surfaces'), initial_value='Corrected + filled surfaces')
    status = server.gui.add_markdown('')
    overview = server.gui.add_button('Room overview')
    with server.gui.add_folder('Correction controls'):
        strength = server.gui.add_slider('Surface pull', min=0, max=1, step=.1, initial_value=.9)
        radius = server.gui.add_slider('Nearby points (cm)', min=10, max=35, step=5, initial_value=25)
        switches = [server.gui.add_checkbox(label, initial_value=True) for label in LABELS]
        highlight = server.gui.add_checkbox('Highlight affected points', initial_value=False)
    with server.gui.add_folder('Fill and viewing'):
        sampled = server.gui.add_checkbox('Colour fills from scan', initial_value=True)
        cutaway = server.gui.add_checkbox('Cut away ceiling', initial_value=True)
        height = server.gui.add_slider('Cutaway height (m)', min=1., max=4., step=.1, initial_value=2.6)
        point_size = server.gui.add_slider('Point size', min=.5, max=2, step=.25, initial_value=1.)
    with server.gui.add_folder('Inspect from a recorded camera', expand_by_default=False):
        frame = server.gui.add_slider('Photo', min=1, max=len(item['images']), step=1, initial_value=43)
        camera = server.gui.add_button('Use this camera viewpoint')
        photo = server.gui.add_image(item['images'][42], label='Source photo')
    save = server.gui.add_button('Save corrected copy')
    saved = server.gui.add_markdown('')
    server.gui.add_markdown('Filled regions are inferred. The original scan and your picks are preserved. Scale remains approximate; the bookshelf check is 8.9% short. Cutaway changes the view only.')
    lock = threading.RLock()
    cloud = None
    mesh_handles = []
    outlines = []
    last_radius = .25
    last_sampled = True
    for i in range(3):
        mesh_handles.append(server.scene.add_glb('/fills/'+NAMES[i], display_glb(make_mesh(item, i))))
        verts = np.array(item['surfaces'][i]['vertices'])
        outlines.append(server.scene.add_line_segments('/bounds/'+NAMES[i],
            np.stack([verts,np.roll(verts,-1,axis=0)],axis=1), PALETTE[i], line_width=1.5))

    def update(_=None):
        nonlocal cloud,last_radius,last_sampled
        with lock:
            enabled = [i for i,h in enumerate(switches) if h.value]
            distance = radius.value/100
            if distance != last_radius:
                item['labels'],item['distances'] = classify(item['points'],item['normals'],item['surfaces'],distance)
                # Membership changes also change the evidence used to colour fills.
                for i in range(3):
                    selected = item['labels']==i
                    item['meshes'][i] = fill_mesh(item['surfaces'][i],item['points'][selected],item['colors'][selected])
                last_radius = distance
                last_sampled = None
            if sampled.value != last_sampled:
                for i,h in enumerate(mesh_handles):
                    h.remove()
                    mesh_handles[i] = server.scene.add_glb('/fills/'+NAMES[i], display_glb(make_mesh(item,i,sampled.value)))
                last_sampled = sampled.value
            original = view.value=='Original scan'
            corrected = correct(item['points'],item['labels'],item['distances'],item['surfaces'],strength.value,distance,enabled)
            positions = item['points'] if original else corrected
            visible = positions[:,2] <= height.value if cutaway.value else np.ones(len(positions),dtype=bool)
            colors = item['colors'].copy() if highlight.value else item['colors']
            active = np.isin(item['labels'],enabled)
            if highlight.value:
                colors[active] = PALETTE[item['labels'][active]]
            if cloud is None:
                cloud = server.scene.add_point_cloud('/cloud',positions[visible],colors[visible],
                    point_size=item['point_size']*point_size.value,point_shape='circle',precision='float32')
            else:
                cloud.points=positions[visible];cloud.colors=colors[visible]
                cloud.point_size=item['point_size']*point_size.value
            for i,h in enumerate(mesh_handles):
                h.visible = not original and 'filled' in view.value and i in enabled
                outlines[i].visible=h.visible
            shown=int(visible.sum()); affected=int(active.sum())
            status.content=f'**{shown:,} visible points** · {affected:,} eligible for correction\n\nSurface pull: {strength.value:.0%}. Filled patches cover only the areas you marked.'

    def set_overview(client):
        lo,hi=np.percentile(item['points'][::20],[5,95],axis=0)
        center=(lo+hi)/2;center[2]=.8
        extent=float(np.linalg.norm(hi[:2]-lo[:2]))
        client.camera.up_direction=(0,0,1)
        # Position translates look_at in Viser; set the target last.
        client.camera.position=center+extent*np.array([.40,-.52,.64])
        client.camera.look_at=center

    @server.on_client_connect
    def connect(client):set_overview(client)
    @overview.on_click
    def reset(event):set_overview(event.client)
    @camera.on_click
    def camera_view(event):
        i=int(frame.value)-1;pose=item['cameras'][i]
        event.client.camera.position=pose[:3,3]
        event.client.camera.wxyz=vtf.SO3.from_matrix(pose[:3,:3]).wxyz
        event.client.camera.fov=2*np.arctan(item['images'].shape[1]/(2*item['intrinsics'][i,1,1]))
    @frame.on_update
    def change_photo(_):photo.image=item['images'][int(frame.value)-1]
    @save.on_click
    def save_copy(_):
        save.disabled=True;saved.content='Saving a separate copy…'
        try:
            with lock:
                output=export(item,folder,strength.value,radius.value/100,[i for i,h in enumerate(switches) if h.value],sampled.value)
            saved.content='Saved: `'+output.name+'`'
        finally:save.disabled=False
    for handle in [view,strength,radius,*switches,highlight,sampled,cutaway,height,point_size]:
        handle.on_update(update)
    update()
    saved.content='Initial corrected copy saved. Use the button to save different settings.'
    print(json.dumps({'url':f'http://localhost:{port}','trial':str(folder)}),flush=True)
    while True:time.sleep(1)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--surfaces',required=True)
    parser.add_argument('--port',type=int,default=8772)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    result=ROOT/'results'/args.name
    source=result/'structures'/args.surfaces/'surfaces.json'
    name=datetime.now(timezone.utc).strftime('trial-%Y%m%dT%H%M%SZ-')+uuid.uuid4().hex[:6]
    folder=result/'corrections'/name;folder.mkdir(parents=True,mode=0o700)
    start=time.monotonic();item=prepare(result,source,folder)
    export(item,folder)
    atomic_json(folder/'trial.json',{'source':str(source),'source_sha256':item['source_sha256'],
        'seconds_to_prepare_and_export':time.monotonic()-start,'viewer_port':args.port,
        'point_size_m':item['point_size']})
    atomic_json(result/'corrections/latest.json',{'directory':name})
    if not args.prepare_only:serve(item,folder,args.port)


if __name__=='__main__':main()
