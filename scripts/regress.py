import argparse,datetime,json,pathlib,subprocess,sys,os
import numpy as np
from metrics import *
from regression_checks import *
p=argparse.ArgumentParser();p.add_argument('--suite',required=True,choices=['basic','backend','restart','multi-gpu','decomposition','khi']);p.add_argument('--preset');p.add_argument('--ranks',type=int,default=1);p.add_argument('--binding-mode',default='shared-visible',choices=['auto','shared-visible','isolated','explicit']);p.add_argument('--transport',default='host-staging',choices=['host-staging']);p.add_argument('--run-dir');p.add_argument('--reference');p.add_argument('--continuous-run');p.add_argument('--input',default='khi256.ini');p.add_argument('--block-size',type=int);a=p.parse_args();root=pathlib.Path(__file__).resolve().parent.parent
if a.suite in ['multi-gpu','restart','decomposition','khi']:
 print(json.dumps({'status':'pending','reason':'This historical regression driver has not been adapted to schema 3. Use scripts/validate --suite backend/restart/diagnostics on explicitly produced schema-3 runs and the documented dimension-six qualification drivers.'}));sys.exit(3)
if a.suite=='khi':sys.exit(subprocess.call([str(root/'scripts/validate'),'--suite','khi','--run-dir',a.run_dir or'','--reference',a.reference or str(root/'validation-reference/athenak-c5a0d7')]))
if a.suite=='backend' and a.run_dir:
 from nd_metrics import is_schema3
 if is_schema3(a.run_dir):sys.exit(subprocess.call([sys.executable,str(root/'scripts/validate_nd.py'),'--suite','backend','--run-dir',a.run_dir,'--reference',a.reference or '']))
if a.suite=='backend':
 if not a.run_dir or not a.reference:print(json.dumps({'status':'pending','reason':'backend needs --run-dir and --reference existing actual backend runs'}));sys.exit(3)
 result=full_compare(a.run_dir,a.reference,'backend');print(json.dumps(result,indent=2));sys.exit(0 if result['status']=='pass'else 1)
if a.suite=='decomposition':sys.exit(subprocess.call([sys.executable,str(root/'scripts/decomposition_regression.py')]))
base=pathlib.Path(a.run_dir or root/('runs/step2/regress-'+a.suite+'-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))).resolve();base.mkdir(parents=True,exist_ok=True);preset=a.preset or('cuda-release'if a.suite=='multi-gpu'else'cpu-serial-release');mapping={}
def execute(label,inp,ranks,extra=(),expected_failure=False,env=None):
 path=base/label;cmd=[str(root/'scripts/run'),'--preset',preset,'--input',str(root/'solver/inputs'/inp),'--ranks',str(ranks),'--run-dir',str(path),'--binding-mode',a.binding_mode,'--no-vtk','--diagnostics','every-step']
 if a.binding_mode=='explicit':cmd+=['--device-map','0:0,1:1']
 cmd+=list(extra)
 try:r=subprocess.run(cmd,timeout=1800,env=env)
 except subprocess.TimeoutExpired:raise RuntimeError('regression hung: '+label)
 if expected_failure:
  if r.returncode==0:raise RuntimeError('expected rejection accepted: '+label)
  return {'log':str(path/'run.log'),'exit':r.returncode}
 if r.returncode:raise RuntimeError('execution failed: '+label)
 return str(path)
try:
 if a.suite=='basic':
  results=[];run=execute('uniform','uniform64.ini',a.ranks);results.append(validate_uniform(run));smooth=[]
  for n in[32,64,128]:smooth.append(smooth_error(execute('smooth'+str(n),'smooth'+str(n)+'.ini',a.ranks)))
  orders=[float(np.log2(x['rho_L1']/y['rho_L1']))for x,y in zip(smooth,smooth[1:])];results.append(dict(test='T02',status='pass'if min(orders)>=1.7 and smooth[-1]['rho_L1']<=.002 and all(x['status']=='metrics_only'for x in smooth)else'fail',orders=orders,cases=smooth));results.append(validate_sod(execute('sod','sod512.ini',a.ranks)));results.append(validate_sod(execute('sod-y','sod-y.ini',a.ranks)));result=dict(status='pass'if all(x['status']=='pass'for x in results)else'fail',cases=results)
 elif a.suite=='multi-gpu':
  if not preset.startswith('cuda')or a.ranks!=2:raise ValueError('multi-gpu requires CUDA preset and --ranks 2')
  for name,inp in [('boundary_peer','boundary-peer.ini'),('boundary_multipack','boundary-multipack.ini')]:mapping[name]=execute(name,inp,2,['--boundary-test'])
  for label,inp in [('uniform','uniform64.ini')]+[('smooth'+str(n),'smooth'+str(n)+'.ini')for n in[32,64,128]]+[('khi','khi256t1.ini')]:
   for group,ranks in [('single',1),('dual',2)]:mapping[label+'_'+group]=execute(label+'_'+group,inp,ranks)
  mapping['rollback']=execute('rollback','smooth64.ini',2,['--inject-rank','1']);mapping['rollback_control']=execute('rollback_control','smooth64.ini',2,['--control-retry']);mapping['persistent']=execute('persistent','smooth64.ini',2,['--inject-rank','1','--inject-persistent'],True);mapping['wrong_key']=execute('wrong_key','boundary-peer.ini',2,['--boundary-test','--wrong-key'],True)
  # Force both ranks onto the same visible physical card, without isolated adapter.
  save=a.binding_mode;a.binding_mode='explicit';env=dict(os.environ,CUDA_VISIBLE_DEVICES='0');mapping['duplicate_device']=execute('duplicate_device','uniform64.ini',2,['--device-map','0:0,1:0'],True,env);a.binding_mode=save;(base/'multi_gpu_manifest.json').write_text(json.dumps(mapping,indent=2)+'\n');result=audit_multi_gpu(base/'multi_gpu_manifest.json')
 else:
  if not a.reference or not a.continuous_run:print(json.dumps({'status':'pending','reason':'restart needs checkpoint --reference and --continuous-run'}));sys.exit(3)
  inp=root/'solver/inputs'/a.input;text=inp.read_text()
  if a.block_size:
   import re;text=re.sub(r'block_nx=\d+',f'block_nx={a.block_size}',text);text=re.sub(r'block_ny=\d+',f'block_ny={a.block_size}',text)
  local=base/'restart-input.ini';local.write_text(text);run=base/'restarted';r=subprocess.run([str(root/'scripts/run'),'--preset',preset,'--input',str(local),'--run-dir',str(run),'--ranks',str(a.ranks),'--restart',a.reference,'--no-vtk'],check=True);result=audit_restart(run,a.continuous_run)
 (base/'regression.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));sys.exit(0 if result['status']=='pass'else 1)
except Exception as e:
 result={'status':'fail','error':str(e)};(base/'regression.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));sys.exit(1)
