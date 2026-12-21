"""Mechanical merge checks with synthetic files; no model, images or geometry."""
import json
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from annotation_fleet import launch, merge, sha, worker_status, write


class FleetChecks(unittest.TestCase):
    def fixture(self, root):
        bundle={'version':1,'source':{'scan':'synthetic','predictions_sha256':'a'*64},
                'image_size':[960,540],'frames':[{'frame_index':0,'path':'/synthetic/frame.jpg'}]}
        members=[]
        for role in ('room','furniture'):
            w=root/role;w.mkdir()
            launch={'role':role,'model':'gpt-6.1-terra','effort':'xhigh','pid':0,'workspace':str(w)}
            write(w/'worker-launch.json',launch);members.append(launch)
            write(w/'bundle.json',bundle)
            (w/'task-prompt.md').write_text('Synthetic task, no images')
            (w/'worker-events.jsonl').write_text(json.dumps({'type':'thread.started','thread_id':role})+'\n'+json.dumps({'type':'turn.completed'})+'\n')
            document={'version':1,'source':bundle['source'],'image_size':bundle['image_size'],
                      'regions':[{'id':role+'-patch','label':role,'kind':'plane','frame_index':0,
                                  'polygon':[[10,10],[90,10],[90,90],[10,90]],'enabled':True,'fill':False,
                                  'constraint':'free','fit_points':[[20,20],[70,20],[40,70]],'notes':'Synthetic'}],
                      'notes':['Synthetic worker note']}
            write(w/'annotations.json',document)
            write(w/'objects.json',{'version':1,'source':bundle['source'],'image_size':bundle['image_size'],
                                   'objects':[{'id':role+'-object','label':role,'category':'synthetic','confidence':'low',
                                               'notes':'Synthetic fixture','observations':[{'frame_index':0,
                                               'polygon':[[10,10],[90,10],[90,90],[10,90]]}]}]})
        write(root/'fleet.json',members)

    def test_merged_selections_and_originals_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            paths=list(root.glob('*/annotations.json'))+list(root.glob('*/objects.json'))
            before={p:sha(p) for p in paths}
            output=merge(root)
            merged=json.loads((Path(output['workspace'])/'annotations.json').read_text())
            self.assertEqual(output['regions'],2);self.assertEqual(output['objects'],2)
            self.assertEqual(merged['regions'][0],json.loads((root/'room/annotations.json').read_text())['regions'][0])
            self.assertEqual(before,{p:sha(p) for p in paths})

    def test_unfinished_worker_not_consumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            (root/'room/worker-events.jsonl').write_text('{"type":"turn.started"}\n')
            self.assertEqual(worker_status(root/'room')['state'],'started')
            with self.assertRaisesRegex(ValueError,'complete'):
                merge(root)
            self.assertFalse((root/'latest.json').exists())

    def test_resumed_turn_blocks_merge_until_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            events=root/'room/worker-events.jsonl'
            with events.open('a') as stream:
                stream.write('{"type":"turn.started"}\n')
            self.assertEqual(worker_status(root/'room')['state'],'started')
            with self.assertRaisesRegex(ValueError,'complete'):
                merge(root)
            with events.open('a') as stream:
                stream.write('{"type":"turn.completed"}\n')
            self.assertEqual(worker_status(root/'room')['state'],'completed')
            self.assertEqual(merge(root)['regions'],2)

    def test_collinear_anchors_and_touching_boundary_rejected(self):
        for mode in ('line','touch','curved_constraint'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);self.fixture(root)
                path=root/'room/annotations.json';data=json.loads(path.read_text())
                r=data['regions'][0]
                if mode=='line':r['fit_points']=[[20,20],[30,30],[40,40]]
                elif mode=='touch':r['polygon']=[[10,10],[90,10],[90,90],[50,10],[10,90]]
                else:r.update(kind='reference_surface',constraint='horizontal')
                write(path,data)
                with self.assertRaises(ValueError):merge(root)

    def test_conflicts_require_worker_decision(self):
        for conflict in ('id','source','scale'):
            with self.subTest(conflict=conflict), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);self.fixture(root)
                p=root/'furniture/annotations.json';data=json.loads(p.read_text())
                if conflict=='id':data['regions'][0]['id']='room-patch'
                elif conflict=='source':data['source']['scan']='different'
                else:
                    ref={'frame_index':0,'a':[10,10],'b':[90,10],'length_m':1.17}
                    data['scale_reference']=ref
                    p2=root/'room/annotations.json';other=json.loads(p2.read_text());other['scale_reference']=ref;write(p2,other)
                write(p,data)
                with self.assertRaises(ValueError):merge(root)
                self.assertFalse((root/'latest.json').exists())

    def test_nonnull_empty_or_nonobject_scale_reference_rejected(self):
        for value in ({}, [], False, 0, ''):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);self.fixture(root)
                path=root/'room/annotations.json';data=json.loads(path.read_text())
                data['scale_reference']=value;write(path,data)
                with self.assertRaises(ValueError):
                    merge(root)
                self.assertFalse((root/'latest.json').exists())

    def test_combined_object_document_obeys_shared_renderer_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            for role in ('room','furniture'):
                path=root/role/'objects.json';data=json.loads(path.read_text())
                template=data['objects'][0]
                data['objects']=[]
                for index in range(101):
                    obj=copy.deepcopy(template);obj['id']=f'{role}-object-{index}'
                    data['objects'].append(obj)
                write(path,data)
            with self.assertRaisesRegex(ValueError, 'at most 200'):
                merge(root)
            self.assertFalse((root/'latest.json').exists())

    def test_crossed_object_boundary_rejected_before_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            path=root/'room/objects.json';data=json.loads(path.read_text())
            data['objects'][0]['observations'][0]['polygon']=[[10,10],[80,80],[80,10],[10,80],[5,40]]
            write(path,data)
            with self.assertRaisesRegex(ValueError,'edges .* cross'):
                merge(root)
            self.assertFalse((root/'latest.json').exists())

    def test_launch_isolates_contexts_and_preserves_requested_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            source=root/'room';(source/'contact-sheet.jpg').write_bytes(b'synthetic')
            template=root/'template.md';template.write_text('Use source photos only.')
            roles=root/'roles.json';write(roles,{'a':'Walls only.','b':'Furniture only.'})
            venv=root/'venv/bin';venv.mkdir(parents=True)
            executable=venv/'python';executable.symlink_to('/usr/bin/python3')
            with patch('annotation_fleet.shutil.which',return_value='/fake/codex'), \
                    patch('annotation_fleet.subprocess.Popen',return_value=Mock(pid=123)) as spawn:
                result=launch(root/'new-fleet',source,template,roles,'gpt-6.1-terra','xhigh',str(executable))
            self.assertEqual(len(result),2)
            for call in spawn.call_args_list:
                command=call.args[0]
                self.assertEqual(command[command.index('--model')+1],'gpt-6.1-terra')
                self.assertIn('model_reasoning_effort="xhigh"',command)
                self.assertNotIn('--image',command)
                self.assertIn('--ignore-user-config',command)
            for role in ('a','b'):
                prompt=(root/'new-fleet'/role/'task-prompt.md').read_text()
                self.assertIn(str(executable),prompt)
                self.assertEqual(json.loads((root/'new-fleet'/role/'annotations.json').read_text())['regions'],[])

    def test_outside_anchor_rejected_with_region_and_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            path=root/'room/annotations.json';data=json.loads(path.read_text())
            data['regions'][0]['fit_points'][1]=[95,20]
            write(path,data)
            with self.assertRaisesRegex(ValueError,'room-patch: fit point 1 lies outside'):
                merge(root)

    def test_concurrent_proposal_change_aborts_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            path=root/'room/annotations.json'
            original_sha=sha
            changed=False
            def changing_sha(file):
                nonlocal changed
                if file==path and not changed:
                    data=json.loads(path.read_text());data['notes'].append('Concurrent edit')
                    write(path,data);changed=True
                return original_sha(file)
            with patch('annotation_fleet.sha',side_effect=changing_sha):
                with self.assertRaisesRegex(ValueError,'changed during merge'):
                    merge(root)
            self.assertFalse((root/'latest.json').exists())


if __name__=='__main__':
    unittest.main(verbosity=2)
