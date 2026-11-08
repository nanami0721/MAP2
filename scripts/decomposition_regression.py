import concurrent.futures,csv,json,pathlib,subprocess,sys,os
import numpy as np
from metrics import *
root=pathlib.Path(__file__).resolve().parent.parent;inp=root/'build/step2/decomposition-inputs';inp.mkdir(exist_ok=True);tasks=[]
for problem,grids in [('uniform',[64]),('smooth_advection',[32,64,128]),('khi_periodic_smooth_v1',[256])]:
 for n in grids:
  for b in [16,32,64]:
   if b>n or n%b:continue
   source=root/'solver/inputs'/('uniform64.ini'if problem=='uniform'else f'smooth{n}.ini'if problem=='smooth_advection'else'khi256t1.ini');text=source.read_text();import re;text=re.sub(r'block_nx=\d+',f'block_nx={b}',text);text=re.sub(r'block_ny=\d+',f'block_ny={b}',text);p=inp/f'{problem}-n{n}-b{b}.ini';p.write_text(text)
   for rank in [1,2,4]:tasks.append((problem,n,b,rank,p,root/f'runs/step2/final-decomp-{problem}-n{n}-b{b}-r{rank}'))
def execute(task):
 problem,n,b,rank,p,run=task
 if not(run/'summary.json').exists():
  r=subprocess.run([str(root/'scripts/run'),'--preset','cpu-serial-release','--ranks',str(rank),'--input',str(p),'--run-dir',str(run),'--no-vtk'])
  if r.returncode:return dict(run=str(run),status='fail',exit=r.returncode)
 return dict(run=str(run),status='executed')
results=list(concurrent.futures.ThreadPoolExecutor(max_workers=3).map(execute,tasks));(root/'step2-work/evidence/T06-execution.json').write_text(json.dumps(results,indent=2)+'\n')
reports=[]
for problem,n,b,rank,p,run in tasks:
 reference=root/f'runs/step2/final-decomp-{problem}-n{n}-b32-r1';a=json.loads((run/'summary.json').read_text());rs=json.loads((reference/'summary.json').read_text());expected=[0,rs['time']]if problem=='uniform'else[0,1]if problem=='smooth_advection'else[0,.5,1];pa=events(run);pb=events(reference);samples=[]
 for time in expected:
  def at(paths):
   found=[p for p in paths if abs(json.loads(p.read_text())['time']-time)<1e-14]
   if len(found)!=1:raise ValueError('missing/duplicate required decomposition event')
   return assemble(found[0])
  x,mx=at(pa);y,my=at(pb);scale=[2,1,1,1,4]if problem=='khi_periodic_smooth_v1'else[1,1,1,1,3];metric=norm(x,y,scale);tol=1e-13 if time==0 else 1e-9;samples.append(dict(time=time,**metric,status='pass'if metric['Dinf']<=tol and metric['D1']<=(1e-13 if time==0 else 1e-10)else'fail'))
 status='pass'if all(x['status']=='pass'for x in samples)and a['retry_count_total']==0 else'fail';reports.append(dict(problem=problem,n=n,block=b,ranks=rank,status=status,samples=samples))
result=dict(test='T06',status='pass'if all(r['status']=='pass'for r in reports)and all(r['status']=='executed'for r in results)else'fail',cases=reports);(root/'step2-work/evidence/T06-decomposition.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(test='T06',status=result['status'],cases=len(reports)),indent=2))
