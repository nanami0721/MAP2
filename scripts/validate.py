import sys,pathlib,subprocess
from nd_metrics import is_schema3
if '--run-dir' in sys.argv:
 _run=sys.argv[sys.argv.index('--run-dir')+1].split(',')[0]
 if is_schema3(_run):
  sys.exit(subprocess.call([sys.executable,str(pathlib.Path(__file__).with_name('validate_nd.py'))]+sys.argv[1:]))
import argparse,json,pathlib,sys
from metrics import *
p=argparse.ArgumentParser();p.add_argument('--suite',required=True,choices=['basic','diagnostics','compare','smooth','khi','backend','restart','multi-gpu']);p.add_argument('--run-dir',required=True);p.add_argument('--reference');p.add_argument('--output');a=p.parse_args()
try:
 if a.suite=='khi':
  import subprocess
  proc=subprocess.run([sys.executable,str(pathlib.Path(__file__).with_name('khi_compare.py')),a.reference or str(pathlib.Path(__file__).resolve().parent.parent/'validation-reference/athenak-c5a0d7')]+a.run_dir.split(','),capture_output=True,text=True)
  if not proc.stdout:raise ValueError(proc.stderr)
  result=json.loads(proc.stdout)
 elif a.suite=='multi-gpu':
  from regression_checks import audit_multi_gpu
  manifest=pathlib.Path(a.run_dir)
  if manifest.is_dir():manifest=manifest/'multi_gpu_manifest.json'
  if not manifest.exists():result={'status':'pending','reason':'multi_gpu_manifest.json evidence map missing'}
  else:result=audit_multi_gpu(manifest)
 elif a.suite=='diagnostics':result=output_diagnostics(a.run_dir);result['status']='pass'
 elif a.suite=='basic':
  u,m=assemble(events(a.run_dir)[-1]);problem=m['metadata']['config']['problem'];
  if problem=='uniform':result=validate_uniform(a.run_dir)
  elif problem in ['sod','sod_y']:result=validate_sod(a.run_dir)
  elif problem=='smooth_advection':result=smooth_error(a.run_dir)
  else:raise ValueError('unsupported basic problem')
 elif a.suite=='smooth':
  cases=[smooth_error(p)for p in a.run_dir.split(',')];cases.sort(key=lambda x:x['n']);orders=[np.log2(l['rho_L1']/r['rho_L1'])for l,r in zip(cases,cases[1:])];ok=[c['n']for c in cases]==[32,64,128] and all(c['status']=='metrics_only'for c in cases)and min(orders)>=1.7 and cases[-1]['rho_L1']<=.002;result=dict(test='T02',status='pass'if ok else'fail',cases=cases,orders=orders)
 elif a.suite in ['compare','backend','restart']:
  if not a.reference:raise ValueError('--reference required')
  
  if a.suite=='backend':
   from regression_checks import full_compare
   result=full_compare(a.run_dir,a.reference,'backend')
  elif a.suite=='restart':
   from regression_checks import audit_restart
   result=audit_restart(a.run_dir,a.reference)
  else:result=compare_runs(a.run_dir,a.reference,a.suite)
 else:result={'status':'pending','reason':'requires qualified independent KHI reference or complete multi-GPU evidence'}
 print(json.dumps(result,indent=2))
 if a.output:pathlib.Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
 sys.exit(0 if result['status']=='pass'else 3 if result['status'] in ['pending','metrics_only']else 1)
except Exception as e:
 result={'status':'fail','error':str(e)};print(json.dumps(result,indent=2));sys.exit(1)
