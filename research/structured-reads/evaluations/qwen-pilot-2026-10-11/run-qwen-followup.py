import os,sys,time,json,hashlib,subprocess,urllib.request,socket
from pathlib import Path
root=Path('/home/diwank/github.com/creatorrr/reachy')
out=root/'research/structured-reads/evaluations/qwen-pilot-2026-10-11'
model=Path('/home/diwank/.cache/huggingface/hub/models--empero-ai--Qwen3.8-35B-A3B-Distill-GGUF/snapshots/b1f9d1dcc3de8aa867669b0ab919384aeeb9b8d5/Qwen3.8-35B-A3B-Q6_K.gguf')
expected='0bb743311ee5d58eeeeff67d42d0e62a52347539e825ceb320d1a2178003f47b'
previous=json.loads((out/'runtime.json').read_text())
assert previous['model_sha256']==expected and previous['model']==str(model)
assert model.stat().st_size==29208731296
digest=expected
asset=Path('/home/diwank/dgemma-reads')
env=os.environ.copy();env['HSA_ENABLE_DXG_DETECTION']='1'
env['LD_LIBRARY_PATH']=f'{asset}/llamacpp/shimB:{asset}/llamacpp/rocm:{asset}/vendor-rocdxg/roct/opt/rocm/lib:/usr/lib/wsl/lib'
cmd=[str(asset/'llamacpp/rocm/llama-server'),'-m',str(model),'-ngl','99','-c','16384','-np','4','-fa','on','--host','127.0.0.1','--port','8095','--no-webui','--jinja','-ctxcp','0']
s=socket.socket();assert s.connect_ex(('127.0.0.1',8095))!=0;s.close()
meta={'model':str(model),'model_sha256':digest,'command':cmd,'started':time.time(),'complete':False}
log=(out/'followup-server.log').open('w')
p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
meta['pid']=p.pid
try:
 for _ in range(180):
  if p.poll() is not None:raise RuntimeError('server exited')
  try:
   if json.load(urllib.request.urlopen('http://127.0.0.1:8095/health',timeout=2)).get('status')=='ok':break
  except Exception:pass
  time.sleep(1)
 else:raise TimeoutError('startup')
 print('Qwen ready; running pilot',flush=True)
 for name in ['pilot_temperature.py','pilot_validate_temperature.py']:
  result=subprocess.run([str(asset/'.venv/bin/python'),str(root/'research/structured-reads'/name)],env=env,cwd=root)
  assert result.returncode==0,result.returncode
 meta['complete']=True
finally:
 p.terminate()
 try:p.wait(timeout=30)
 except subprocess.TimeoutExpired:p.kill();p.wait()
 meta['server_exit']=p.returncode;meta['finished']=time.time()
 (out/'followup-runtime.json').write_text(json.dumps(meta,indent=2)+'\n')
 log.close()
 print('Pilot server stopped',flush=True)
