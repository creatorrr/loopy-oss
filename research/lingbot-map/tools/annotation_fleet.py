"""Observe and merge independent annotation workers without choosing geometry.

Workers write separate workspaces. Merging requires completed turns and rejects
conflicting IDs or scale references; it never edits or reconciles their picks.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def worker_status(workspace):
    workspace = Path(workspace)
    launch = read(workspace/'worker-launch.json')
    session, state = None, 'not_started'
    events = workspace/'worker-events.jsonl'
    if events.exists():
        for line in events.read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get('type')
            if kind == 'thread.started':
                session = event.get('thread_id')
            if kind in ('turn.started', 'turn.completed', 'turn.failed'):
                state = kind.removeprefix('turn.')
    result = {key:launch.get(key) for key in ('role','model','effort','pid')}
    result.update(workspace=str(workspace), session=session, state=state)
    for filename, key in [('annotations.json','regions'),('objects.json','objects')]:
        try:
            result[key] = len(read(workspace/filename)[key])
        except (OSError, ValueError, KeyError, TypeError):
            result[key] = None
    return result


def workers(fleet):
    rows=read(Path(fleet)/'fleet.json')
    return [Path(r['workspace']) for r in rows]


def launch(fleet, source_workspace, prompt_template, roles_path, model, effort, python):
    """Launch isolated CLI contexts; existing work is never overwritten."""
    fleet=Path(fleet).resolve()
    source_workspace=Path(source_workspace).resolve()
    bundle=read(source_workspace/'bundle.json')
    roles=read(roles_path)
    if not isinstance(roles,dict) or not roles:
        raise ValueError('Roles must map names to task instructions.')
    if any(not isinstance(name,str) or not name.replace('_','').isalnum() or not isinstance(task,str) for name,task in roles.items()):
        raise ValueError('Role names must be simple identifiers and tasks must be text.')
    template=Path(prompt_template).read_text()
    codex=shutil.which('codex')
    if not codex:
        raise ValueError('Codex CLI is not installed.')
    tool=Path(__file__).with_name('annotation_tool.py').resolve()
    # Resolving a venv interpreter symlink discards its site-packages context.
    python=str(Path(python).expanduser().absolute())
    fleet.mkdir(parents=True,exist_ok=False,mode=0o700)
    launches=[]
    processes=[]
    try:
        for role,instructions in roles.items():
            workspace=fleet/role;workspace.mkdir(mode=0o700);(workspace/'overlays').mkdir(mode=0o700)
            # Source images are allowlisted by the prepared bundle, not discovered
            # from other room directories or screenshots.
            (workspace/'images').mkdir(mode=0o700)
            for frame in bundle['frames']:
                target=workspace/'images'/f"frame-{frame['frame_index']:03d}.jpg"
                target.symlink_to(Path(frame['path']).resolve())
            shutil.copyfile(source_workspace/'contact-sheet.jpg',workspace/'contact-sheet.jpg')
            write(workspace/'bundle.json',bundle)
            initial={k:bundle[k] for k in ('version','source','image_size')}
            write(workspace/'annotations.json',{**initial,'regions':[],'notes':[]})
            write(workspace/'objects.json',{**initial,'objects':[]})
            footer=f'''\nFLEET ROLE: {role}\n{instructions}\nYour assignment overrides the broad region list/count above. Prefix IDs with {role}-. Only write your own workspace.\nWORKSPACE: {workspace}\nINTERPRETER WITH PILLOW: {python}\nTOOL: {tool}\nRun: {python} {tool} validate --workspace {workspace}\nRun: {python} {tool} render --workspace {workspace} --frame N [--grid]\nObject checks: replace validate/render with validate-objects/render-objects. Inspect resulting overlays with view_image. Do not install packages or access any robot.\nAfter surfaces, also deliver objects.json: version/source/image_size copied from bundle; objects:[{{id,label,category,observations:[{{frame_index,polygon:[[x,y],...]}}],notes,confidence:"low|medium|high"}}]. Each observation is a tight visible silhouette used only for rough observed-extent boxes; never invent hidden dimensions. Validate both files and inspect overlays before finishing. A reviewer may request revisions; retain previous proposals in backups.\n'''
            write_path=workspace/'task-prompt.md';write_path.write_text(template+footer)
            command=[codex,'-a','never','exec','--ignore-user-config','--model',model,
                     '-c',f'model_reasoning_effort="{effort}"','--sandbox','workspace-write',
                     '--skip-git-repo-check','--cd',str(workspace),'--json',
                     '--output-last-message',str(workspace/'worker-final.txt'),'-']
            with write_path.open() as prompt,(workspace/'worker-events.jsonl').open('w') as events,(workspace/'worker-stderr.log').open('w') as errors:
                process=subprocess.Popen(command,stdin=prompt,stdout=events,stderr=errors,start_new_session=True)
            processes.append(process)
            record={'role':role,'workspace':str(workspace),'pid':process.pid,
                    'model':model,'effort':effort,'argv':command,'prompt_sha256':sha(write_path)}
            write(workspace/'worker-launch.json',record);launches.append(record)
        write(fleet/'fleet.json',launches)
    except BaseException:
        for process in processes:
            process.terminate()
        raise
    return [{k:r[k] for k in ('role','pid','model','effort','workspace')} for r in launches]


def merge(fleet):
    from annotation_tool import validate, object_regions
    fleet=Path(fleet).resolve()
    paths=workers(fleet)
    status=[worker_status(p) for p in paths]
    unfinished=[r['role'] for r in status if r['state']!='completed']
    if unfinished:
        raise ValueError('Workers must complete before merging: '+', '.join(unfinished))
    snapshots={}
    def snapshot(path, *, json_data=True):
        raw=path.read_bytes()
        snapshots[path]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw) if json_data else raw
    bundle=snapshot(paths[0]/'bundle.json')
    annotations={'version':1,'source':bundle['source'],'image_size':bundle['image_size'],
                 'regions':[],'notes':[]}
    objects={'version':1,'source':bundle['source'],'image_size':bundle['image_size'],'objects':[]}
    region_ids,object_ids=set(),set()
    provenance=[]
    for path,state in zip(paths,status):
        other=snapshot(path/'bundle.json')
        if any(other[k]!=bundle[k] for k in ('source','image_size','frames')):
            raise ValueError(f'{path.name}: different source bundle.')
        selected=snapshot(path/'annotations.json')
        validate(selected,bundle)
        for region in selected['regions']:
            if region['id'] in region_ids:
                raise ValueError('Conflicting region ID: '+region['id'])
            region_ids.add(region['id']);annotations['regions'].append(region)
        annotations['notes'].extend(f"{path.name}: {note}" for note in selected.get('notes',[]))
        if selected.get('scale_reference'):
            if annotations.get('scale_reference'):
                raise ValueError('Multiple scale references require an annotator decision; no automatic choice.')
            annotations['scale_reference']=selected['scale_reference']
        found=snapshot(path/'objects.json')
        if any(found.get(k)!=objects[k] for k in ('version','source','image_size')) or not isinstance(found.get('objects'),list):
            raise ValueError(f'{path.name}: object source/schema mismatch.')
        object_regions(found,bundle)
        for item in found['objects']:
            if not isinstance(item,dict) or not isinstance(item.get('id'),str):
                raise ValueError(f'{path.name}: object requires ID.')
            if item['id'] in object_ids:
                raise ValueError('Conflicting object ID: '+item['id'])
            object_ids.add(item['id']);objects['objects'].append(item)
        snapshot(path/'task-prompt.md',json_data=False)
        provenance.append({**state,'annotations_sha256':snapshots[path/'annotations.json'],
                           'objects_sha256':snapshots[path/'objects.json'],
                           'prompt_sha256':snapshots[path/'task-prompt.md']})
    validate(annotations,bundle)
    # Per-worker validity does not establish validity of the combined document:
    # the shared object renderer also bounds the total silhouette count.
    object_regions(objects,bundle)
    if any(sha(path)!=expected for path,expected in snapshots.items()):
        raise ValueError('Worker inputs changed during merge; wait for a stable completed proposal.')
    if any(worker_status(path)['state']!='completed' for path in paths):
        raise ValueError('A worker resumed during merge; wait for it to complete.')
    stamp=datetime.now(timezone.utc).strftime('merged-%Y%m%dT%H%M%SZ-')+uuid.uuid4().hex[:8]
    out=fleet/stamp;out.mkdir(mode=0o700)
    (out/'overlays').mkdir(mode=0o700)
    write(out/'bundle.json',bundle);write(out/'annotations.json',annotations);write(out/'objects.json',objects)
    write(out/'provenance.json',{'workers':provenance,'scope':'Mechanical merge only; no selection, geometry editing or conflict resolution.'})
    latest={'workspace':str(out),'regions':len(region_ids),'objects':len(object_ids)}
    temp=fleet/('.latest-'+uuid.uuid4().hex+'.tmp');write(temp,latest);temp.replace(fleet/'latest.json')
    return latest


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['launch','status','merge'])
    parser.add_argument('--fleet',type=Path,required=True)
    parser.add_argument('--source-workspace',type=Path)
    parser.add_argument('--prompt-template',type=Path)
    parser.add_argument('--roles',type=Path)
    parser.add_argument('--model',default='gpt-6.1-terra')
    parser.add_argument('--effort',choices=['low','medium','high','xhigh','max'],default='xhigh')
    parser.add_argument('--python',default=sys.executable)
    args=parser.parse_args()
    if args.command=='launch':
        if not all([args.source_workspace,args.prompt_template,args.roles]):
            parser.error('launch requires --source-workspace, --prompt-template and --roles')
        result=launch(args.fleet,args.source_workspace,args.prompt_template,args.roles,args.model,args.effort,args.python)
    elif args.command=='status':
        result=[worker_status(p) for p in workers(args.fleet)]
    else:
        result=merge(args.fleet)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
