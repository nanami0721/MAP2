import csv,json,pathlib,sys
import numpy as np
from metrics import *
root=pathlib.Path(__file__).resolve().parent.parent;reports=[];groups={}
for run in sorted((root/'runs/step2').glob('final-decomp-*')):
 if run.name.endswith('-wrapper-stage'):continue
 s=json.loads((run/'summary.json').read_text());c=s['config'];problem=c['problem'];n=c['global_shape'][0];b=c['block_shape'][0];rank=s['ranks'];ref=root/f'runs/step2/final-decomp-{problem}-n{n}-b32-r1';con,rows=conservation(run,[2,1,1,1,4]if problem.startswith('khi')else[1,1,1,1,3]);_,rr=conservation(ref,[2,1,1,1,4]if problem.startswith('khi')else[1,1,1,1,3]);legality=all(float(r['min_rho'])>1e-12 and float(r['min_p'])>1e-12 and int(r['nan_count'])==0 for r in rows);required=[0,float(rr[-1]['time'])]if problem=='uniform'else[0,1]if problem=='smooth_advection'else[0,.5,1];maximum=0
 for t in required:
  a=[r for r in rows if abs(float(r['time'])-t)<1e-14];z=[r for r in rr if abs(float(r['time'])-t)<1e-14]
  if len(a)!=1 or len(z)!=1:raise ValueError('missing diagnostic sample')
  for key,floor in [('A_mode',1e-5),('Ky',1e-8)]:maximum=max(maximum,abs(float(a[0][key])-float(z[0][key]))/max(abs(float(z[0][key])),floor))
 tol=1e-10 if problem.startswith('khi')else 1e-11;ok=legality and con<=tol and maximum<=1e-8 and s['retry_count_total']==0
 reports.append(dict(run=run.name,legality=legality,conservation=con,A_Ky_max_relative=maximum,status='pass'if ok else'fail',code_sha256=s['code_sha256']))
 if problem=='smooth_advection':groups.setdefault((b,rank),[]).append(smooth_error(run))
orders=[]
for key,cases in groups.items():
 cases.sort(key=lambda r:r['n']);expected=[n for n in [32,64,128]if n>=key[0]]
 if [r['n']for r in cases]!=expected:raise ValueError('missing smooth sequence')
 p=[float(np.log2(a['rho_L1']/b['rho_L1']))for a,b in zip(cases,cases[1:])];ok=min(p)>=1.7 and cases[-1]['rho_L1']<=.002;orders.append(dict(block=key[0],ranks=key[1],n=expected,orders=p,status='pass'if ok else'fail'))
execution=json.loads((root/'step2-work/evidence/T06-execution.json').read_text());execution_ok=all(r['status']=='executed'for r in execution);result=dict(test='T06-additional-audit',status='pass'if execution_ok and all(r['status']=='pass'for r in reports+orders)else'fail',execution_status_ok=execution_ok,cases=reports,smooth_sequences=orders);print(json.dumps(result,indent=2));sys.exit(0 if result['status']=='pass'else 1)
