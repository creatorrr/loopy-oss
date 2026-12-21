"""Prepare source-photo tasks and render auditable pixel annotations for agents.

All task data stays in an explicit external workspace. Screenshots of the target
reconstruction are not included as examples. Coordinates use original photos.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def inside_polygon(point, polygon):
    """Boundary-inclusive point membership without a numerical dependency."""
    x,y=point;inside=False
    for a,b in zip(polygon,polygon[1:]+polygon[:1]):
        dx,dy=b[0]-a[0],b[1]-a[1]
        cross=(x-a[0])*dy-(y-a[1])*dx
        if (abs(cross)<1e-7*max(1,math.hypot(dx,dy)) and
                min(a[0],b[0])-1e-7<=x<=max(a[0],b[0])+1e-7 and
                min(a[1],b[1])-1e-7<=y<=max(a[1],b[1])+1e-7):
            return True
        if abs(dy)>1e-12 and (a[1]>y)!=(b[1]>y) and x<dx*(y-a[1])/dy+a[0]:
            inside=not inside
    return inside


def validate(data, bundle):
    if data.get('version') != 1 or data.get('source') != bundle['source']:
        raise ValueError('Annotation version/source does not match this task.')
    if data.get('image_size') != bundle['image_size']:
        raise ValueError('Coordinates must use the original image size.')
    width, height = bundle['image_size']
    frames = {item['frame_index'] for item in bundle['frames']}
    ids = set()

    def point(p):
        if not isinstance(p, list) or len(p) != 2 or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in p
        ) or not (0 <= p[0] < width and 0 <= p[1] < height):
            raise ValueError(f'Invalid original-photo pixel: {p}')

    regions = data.get('regions')
    if not isinstance(regions, list) or len(regions) > 200:
        raise ValueError('Expected at most 200 regions.')
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError('Each region must be an object.')
        name = region.get('id', '')
        if not isinstance(name, str) or not re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', name) or name in ids:
            raise ValueError('Region IDs must be unique lowercase names.')
        ids.add(name)
        if not isinstance(region.get('label'), str) or not region['label'].strip():
            raise ValueError(f'{name}: label is required.')
        if not isinstance(region.get('notes', ''), str):
            raise ValueError(f'{name}: notes must be text.')
        if type(region.get('frame_index')) is not int or region['frame_index'] not in frames:
            raise ValueError(f'{name}: invalid zero-based frame index.')
        if region.get('kind') not in ('plane', 'reference_surface'):
            raise ValueError(f'{name}: unknown surface treatment.')
        if region.get('constraint') not in ('free', 'horizontal', 'vertical'):
            raise ValueError(f'{name}: unknown plane constraint.')
        for key in ('enabled', 'fill'):
            if type(region.get(key)) is not bool:
                raise ValueError(f'{name}: {key} must be boolean.')
        if region['kind'] == 'reference_surface' and (region['fill'] or region['constraint'] != 'free'):
            raise ValueError(f'{name}: curved reference surfaces require free constraint and no fill.')
        polygon = region.get('polygon', [])
        if not isinstance(polygon, list) or not 3 <= len(polygon) <= 100:
            raise ValueError(f'{name}: polygon needs 3–100 vertices.')
        for p in polygon:
            point(p)
        if len(set(tuple(p) for p in polygon)) != len(polygon):
            raise ValueError(f'{name}: repeated polygon vertex; do not repeat the first vertex at the end.')
        def cross(a,b,c):
            return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        edges=list(zip(polygon,polygon[1:]+polygon[:1]))
        for i,(a,b) in enumerate(edges):
            for j,(c,d) in enumerate(edges):
                if j<=i+1 or (i==0 and j==len(edges)-1):
                    continue
                box_overlap = all(max(min(a[k],b[k]), min(c[k],d[k])) <=
                                  min(max(a[k],b[k]), max(c[k],d[k])) + 1e-9 for k in (0,1))
                if box_overlap and cross(a,b,c)*cross(a,b,d)<=0 and cross(c,d,a)*cross(c,d,b)<=0:
                    raise ValueError(f'{name}: polygon edges {i} and {j} cross. Reorder boundary vertices.')
        area = abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(polygon,polygon[1:]+polygon[:1])))/2
        if area < 4:
            raise ValueError(f'{name}: polygon area is too small.')
        fits = region.get('fit_points', [])
        if not isinstance(fits, list):
            raise ValueError(f'{name}: fit_points must be a list.')
        for index,p in enumerate(fits):
            point(p)
            if not inside_polygon(p,polygon):
                raise ValueError(f'{name}: fit point {index} lies outside its polygon.')
        if fits and len(fits) < 3:
            raise ValueError(f'{name}: give at least three plane fit points, or omit them.')
        if fits:
            # Smallest centered singular value, computed without NumPy so the
            # CLI, web UI and Linux workers share the same preflight check.
            mean = [sum(p[k] for p in fits)/len(fits) for k in (0,1)]
            xx = sum((p[0]-mean[0])**2 for p in fits)
            yy = sum((p[1]-mean[1])**2 for p in fits)
            xy = sum((p[0]-mean[0])*(p[1]-mean[1]) for p in fits)
            minimum = max(0, ((xx+yy)-math.hypot(xx-yy,2*xy))/2)
            if math.sqrt(minimum)<.01:
                raise ValueError(f'{name}: fit points are collinear; spread them across the same face.')
    scale = data.get('scale_reference')
    if scale is not None:
        if not isinstance(scale, dict):
            raise ValueError('Scale reference must be an object or null.')
        if type(scale.get('frame_index')) is not int or scale['frame_index'] not in frames:
            raise ValueError('Scale reference has an invalid frame index.')
        point(scale['a']); point(scale['b'])
        length = scale.get('length_m')
        if type(length) not in (int, float) or not math.isfinite(length) or not 0 < length < 100:
            raise ValueError('Scale length must be finite positive metres.')
        if math.dist(scale['a'], scale['b']) < 5:
            raise ValueError('Scale endpoints are too close together.')
    notes = data.get('notes', [])
    if not isinstance(notes, list) or any(not isinstance(n, str) for n in notes):
        raise ValueError('Top-level notes must be a list of text.')
    return {'regions':len(regions), 'enabled':sum(r['enabled'] for r in regions),
            'planes':sum(r['kind']=='plane' for r in regions),
            'reference_surfaces':sum(r['kind']=='reference_surface' for r in regions),
            'frames':sorted({r['frame_index'] for r in regions}), 'scale_reference':bool(scale)}


def object_regions(data, bundle):
    """Adapt silhouettes to the same pixel validator/renderer, never corrections."""
    if any(data.get(k)!=bundle.get(k) for k in ('version','source','image_size')):
        raise ValueError('Object annotations do not match the source bundle.')
    if not isinstance(data.get('objects'),list):
        raise ValueError('Expected objects list.')
    result={k:data[k] for k in ('version','source','image_size')}
    result['regions']=[]
    ids=set()
    for obj in data['objects']:
        identifier=obj.get('id')
        if not isinstance(identifier,str) or not re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}',identifier) or identifier in ids:
            raise ValueError('Object IDs must be unique lowercase names.')
        ids.add(identifier)
        if any(not isinstance(obj.get(k),str) or not obj[k].strip() for k in ('label','category')):
            raise ValueError(f'{identifier}: label/category required.')
        if obj.get('confidence') not in ('low','medium','high') or not isinstance(obj.get('notes'),str):
            raise ValueError(f'{identifier}: confidence and notes required.')
        if not isinstance(obj.get('observations'),list) or not obj['observations']:
            raise ValueError(f'{identifier}: at least one silhouette observation required.')
        for i,observation in enumerate(obj['observations']):
            result['regions'].append({'id':f'{identifier[:65]}-view-{i}', 'label':obj['label'],
                'kind':'reference_surface','frame_index':observation.get('frame_index'),
                'polygon':observation.get('polygon'),'fit_points':[], 'constraint':'free',
                'enabled':True,'fill':False,'notes':obj['notes']})
    validate(result,bundle)
    return result


def prepare(root, name, workspace):
    from PIL import Image, ImageDraw
    source = root/'captures'/name/'frames'
    predictions = root/'results'/name/'predictions.npz'
    if not predictions.is_file():
        raise ValueError('Saved reconstruction not found.')
    workspace.mkdir(parents=True, exist_ok=False, mode=0o700)
    (workspace/'images').mkdir(mode=0o700)
    (workspace/'overlays').mkdir(mode=0o700)
    frames = []
    size = None
    for i, path in enumerate(sorted(source.glob('*.jpg'))):
        with Image.open(path) as image:
            if size is not None and size != list(image.size):
                raise ValueError('Source image dimensions differ.')
            size = list(image.size)
        target = workspace/'images'/f'frame-{i:03d}.jpg'
        shutil.copyfile(path, target)
        frames.append({'frame_index':i,'path':str(target.resolve())})
    if not frames:
        raise ValueError('No source frames.')
    bundle = {'version':1,'source':{'scan':name,'predictions_sha256':digest(predictions)},
              'image_size':size,'frames':frames,
              'created_utc':datetime.now(timezone.utc).isoformat(),
              'coordinates':'Original photo pixels, top-left origin; zero-based frame indices.',
              'task_inputs':'Source photos only; no target reconstruction screenshot examples.'}
    save_json(workspace/'bundle.json',bundle)
    save_json(workspace/'annotations.json',{'version':1,'source':bundle['source'],
              'image_size':size,'regions':[],'notes':[]})
    selected = sorted(set(round(i*(len(frames)-1)/15) for i in range(16)))
    sheet = Image.new('RGB',(1280,4*208),'#10191e')
    draw = ImageDraw.Draw(sheet)
    for j,i in enumerate(selected):
        with Image.open(frames[i]['path']) as image:
            image.thumbnail((320,180)); x,y=(j%4)*320,(j//4)*208
            sheet.paste(image,(x,y)); draw.text((x+6,y+182),f'frame_index {i} · {size[0]} x {size[1]}',fill='white')
    sheet.save(workspace/'contact-sheet.jpg',quality=95)
    print(json.dumps({'workspace':str(workspace),'frames':len(frames),'image_size':size}))


def render(workspace, frame, annotations=None, region_id=None, grid=False, objects=False):
    from PIL import Image, ImageDraw
    bundle=json.loads((workspace/'bundle.json').read_text())
    data=json.loads((annotations or workspace/('objects.json' if objects else 'annotations.json')).read_text())
    if objects:
        data=object_regions(data,bundle)
    validate(data,bundle)
    item=next((x for x in bundle['frames'] if x['frame_index']==frame),None)
    if item is None:
        raise ValueError('Frame not found.')
    image=Image.open(item['path']).convert('RGB')
    draw=ImageDraw.Draw(image)
    w,h=image.size
    if grid:
        for x in range(0,w,80):
            draw.line((x,0,x,h),fill=(120,160,150),width=1)
            draw.rectangle((x+2,0,x+32,14),fill='black');draw.text((x+3,1),str(x),fill='white')
        for y in range(0,h,60):
            draw.line((0,y,w,y),fill=(120,160,150),width=1)
            draw.rectangle((0,y+2,32,y+16),fill='black');draw.text((2,y+3),str(y),fill='white')
    selected=[r for r in data['regions'] if r['frame_index']==frame and (not region_id or r['id']==region_id)]
    palette=['#00ffd5','#ffce46','#ff82ea','#6bb5ff','#ff684e']
    for index,r in enumerate(selected):
        color=palette[index%len(palette)]; p=[tuple(v) for v in r['polygon']]
        draw.line(p+[p[0]],fill=color,width=3)
        for j,(x,y) in enumerate(p):
            draw.ellipse((x-3,y-3,x+3,y+3),fill=color)
            draw.text((x+4,y+3),f'v{j}',fill=color,stroke_width=1,stroke_fill='black')
        for j,(x,y) in enumerate(r.get('fit_points',[])):
            draw.line((x-5,y,x+5,y),fill='white',width=2)
            draw.line((x,y-5,x,y+5),fill='white',width=2)
            draw.text((x+5,y-12),f'p{j}',fill='white',stroke_width=1,stroke_fill='black')
    scale=data.get('scale_reference')
    if scale and scale['frame_index']==frame:
        draw.line([tuple(scale['a']),tuple(scale['b'])],fill='#ff4545',width=3)
        for key in ('a','b'):
            x,y=scale[key];draw.text((x,y),key.upper(),fill='red',stroke_width=1,stroke_fill='white')
    canvas=Image.new('RGB',(w,h+28+20*len(selected)),'#10191e');canvas.paste(image,(0,0))
    d=ImageDraw.Draw(canvas)
    d.text((8,h+6),f'frame_index={frame}; original photo {w}x{h}; coordinates exclude this legend',fill='white')
    for i,r in enumerate(selected):
        d.text((8,h+28+i*20),f"{r['id']} | {r['kind']} | {'enabled' if r['enabled'] else 'disabled'} | {r.get('label','')}",fill=palette[i%len(palette)])
    target=workspace/'overlays'/f"{'objects-' if objects else ''}frame-{frame:03d}{'-'+region_id if region_id else ''}{'-grid' if grid else ''}.png"
    canvas.save(target)
    print(str(target))


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--root',type=Path,required=True);p.add_argument('--name',required=True);p.add_argument('--workspace',type=Path,required=True)
    for command in ('render','validate','render-objects','validate-objects'):
        p=sub.add_parser(command);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--annotations',type=Path)
        if command.startswith('render'):
            p.add_argument('--frame',type=int,required=True);p.add_argument('--region');p.add_argument('--grid',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare':prepare(args.root,args.name,args.workspace.resolve())
    elif args.command.startswith('render'):render(args.workspace,args.frame,args.annotations,args.region,args.grid,args.command=='render-objects')
    else:
        bundle=json.loads((args.workspace/'bundle.json').read_text())
        data=json.loads((args.annotations or args.workspace/('objects.json' if args.command=='validate-objects' else 'annotations.json')).read_text())
        if args.command=='validate-objects':data=object_regions(data,bundle)
        print(json.dumps(validate(data,bundle),indent=2))


if __name__=='__main__':
    main()
