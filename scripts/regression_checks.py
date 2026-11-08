import csv,json,pathlib,re
import numpy as np
from metrics import *
def full_compare(run,reference,kind='decomposition'):
 run=pathlib.Path(run);reference=pathlib.Path(reference);sa=json.loads((run/'summary.json').read_text());sb=json.loads((reference/'summary.json').read_text());ca=sa['config'];cb=sb['config'];problem=ca['problem'];keys=[k for k in ca if k not in ['block_shape','packs_per_rank']]
 if any(ca[k]!=cb[k]for k in keys):raise ValueError('physical/numerical/schedule mismatch')
 if kind=='backend'and{sa['backend'],sb['backend']}!={'Serial','Cuda'}:raise ValueError('backend test requires actual Serial/Cuda pair')
 if sa['time']!=sb['time']:raise ValueError('different final times')
 if problem=='uniform':
  if sa['nstep']!=100 or sb['nstep']!=100:raise ValueError('uniform needs 100 accepted steps')
  required=[0,sa['time']]
 elif problem=='smooth_advection':required=[0,1]
 elif problem in ['sod','sod_y']:required=[0,.2]
 elif problem=='khi_periodic_smooth_v1':required=[t for t in[0,.5,1,2]if t<=sa['time']+1e-14]
 else:raise ValueError('unsupported comparison problem')
 pa,pb=events(run),events(reference);scale=[2,1,1,1,4]if problem.startswith('khi')else[1,1,1,1,3];samples=[];cona,ra=conservation(run,scale);conb,rb=conservation(reference,scale)
 def at(paths,t):
  found=[p for p in paths if abs(json.loads(p.read_text())['time']-t)<1e-14]
  if len(found)!=1:raise ValueError('missing/duplicate required output time')
  return assemble(found[0])[0]
 for t in required:
  a,b=at(pa,t),at(pb,t);metric=norm(a,b,scale);diagnostic=0
  aa=[r for r in ra if abs(float(r['time'])-t)<1e-14];bb=[r for r in rb if abs(float(r['time'])-t)<1e-14]
  if len(aa)!=1 or len(bb)!=1:raise ValueError('missing/duplicate online event')
  for key,floor in[('A_mode',1e-5),('Ky',1e-8)]:diagnostic=max(diagnostic,abs(float(aa[0][key])-float(bb[0][key]))/max(abs(float(bb[0][key])),floor))
  tol_inf=1e-13 if t==0 else 1e-8 if kind=='backend'and problem.startswith('khi')else 1e-9;tol1=1e-13 if t==0 else 1e-9 if kind=='backend'and problem.startswith('khi')else 1e-10;dtol=1e-7 if kind=='backend'else 1e-8;ok=metric['Dinf']<=tol_inf and metric['D1']<=tol1 and diagnostic<=dtol
  if problem.startswith('khi')and t==2 and kind=='backend':
   q1=a.mean(axis=(1,2));q2=b.mean(axis=(1,2));integral=float(np.max(abs(q1-q2)/np.maximum(abs(q2),np.array(scale))));ok=integral<=1e-4;metric['integral_relative']=integral
  samples.append(dict(time=t,**metric,A_Ky_relative=diagnostic,status='pass'if ok else'fail'))
 legality=all(float(r['min_rho'])>1e-12 and float(r['min_p'])>1e-12 and int(r['nan_count'])==0 for r in ra+rb);periodic=ca['boundary_x']=='periodic'and ca['boundary_y']=='periodic';limit=1e-10 if problem.startswith('khi')else 1e-11;conok=(cona<=limit and conb<=limit)if periodic else True;ok=legality and conok and all(s['status']=='pass'for s in samples)and sa['retry_count_total']==0 and sb['retry_count_total']==0
 return dict(status='pass'if ok else'fail',samples=samples,legality=legality,conservation_a=cona if periodic else None,conservation_b=conb if periodic else None,code_a=sa['code_sha256'],code_b=sb['code_sha256'])

def audit_multi_gpu(manifest):
 manifest=pathlib.Path(manifest).resolve();mapping=json.loads(manifest.read_text());
 def relocate(value):
  if isinstance(value,dict):return{k:relocate(v)for k,v in value.items()}
  if isinstance(value,str):
   path=pathlib.Path(value)
   if not path.is_absolute():return str(manifest.parent/path)
  return value
 mapping=relocate(mapping);cases=[]
 for key in ['boundary_peer','boundary_multipack']:
  log=(pathlib.Path(mapping[key])/'run.log').read_text();ids=re.findall(r'BINDING rank=(\d+).*?physical=(\S+).*?backend=Cuda',log);physical={int(r):id for r,id in ids};ok='S2-BND PASS'in log and set(physical)=={0,1}and len(set(physical.values()))==2;cases.append(dict(test=key,status='pass'if ok else'fail',physical=physical))
 for label in ['uniform','smooth32','smooth64','smooth128','khi']:
  run=pathlib.Path(mapping[label+'_dual']);control=pathlib.Path(mapping[label+'_single']);log=(run/'run.log').read_text();ids=re.findall(r'BINDING rank=(\d+).*?physical=(\S+).*?backend=Cuda',log);physical={int(r):id for r,id in ids};s=json.loads((run/'summary.json').read_text());r=full_compare(run,control);r['test']=label;r['physical']=physical
  transport=re.findall(r'TRANSPORT rank=(\d+) d2h_bytes=(\d+) h2d_bytes=(\d+) messages=(\d+)',log);r['transport']=transport
  if {int(x[0])for x in transport}!={0,1}or not all(int(x[1])>0 and int(x[2])>0 and int(x[3])>0 for x in transport):r['status']='fail'
  if label=='uniform'and(validate_uniform(run)['status']!='pass'or validate_uniform(control)['status']!='pass'):r['status']='fail'
  if s['backend']!='Cuda'or s['ranks']!=2 or set(physical)!={0,1}or len(set(physical.values()))!=2:r['status']='fail'
  cases.append(r)
 for group in ['single','dual']:
  vals=[smooth_error(mapping[f'smooth{n}_{group}'])for n in[32,64,128]];orders=[float(np.log2(a['rho_L1']/b['rho_L1']))for a,b in zip(vals,vals[1:])];ok=min(orders)>=1.7 and vals[-1]['rho_L1']<=.002;cases.append(dict(test='T02-'+group,status='pass'if ok else'fail',orders=orders))
 inj=pathlib.Path(mapping['rollback']);ctrl=pathlib.Path(mapping['rollback_control']);a,_=assemble(events(inj)[-1]);b,_=assemble(events(ctrl)[-1]);n=norm(a,b,[1,1,1,1,3]);log=(inj/'run.log').read_text();proof=re.findall(r'ROLLBACK_PROOF rank=(\d+) before_sha256=(\w+) after_sha256=(\w+) changed_global=(\d+)',log);s=json.loads((inj/'summary.json').read_text());con,injrows=conservation(inj,[1,1,1,1,3]);_,ctrlrows=conservation(ctrl,[1,1,1,1,3]);control_summary=json.loads((ctrl/'summary.json').read_text());identity_ok=True
 for path in[inj,ctrl]:
  text=(path/'run.log').read_text();ident={int(r):id for r,id in re.findall(r'BINDING rank=(\d+).*?physical=(\S+).*?backend=Cuda',text)};ss=json.loads((path/'summary.json').read_text());identity_ok=identity_ok and ss['backend']=='Cuda'and ss['ranks']==2 and set(ident)=={0,1}and len(set(ident.values()))==2
 comparison=full_compare(inj,ctrl);comparable=all(x['status']=='pass'for x in comparison['samples'])and comparison['legality'];dt=float(injrows[1]['accepted_dt']);expected_dt=.5*s['config']['cfl']/float(injrows[0]['lambda_max']);dt_ok=abs(dt-expected_dt)<=1e-16 and dt==float(ctrlrows[1]['accepted_dt'])and int(injrows[1]['retry_count'])==1 and int(injrows[1]['hlle_count'])>0 and int(ctrlrows[1]['hlle_count'])>0 and bool(re.search(r'REJECT step=0 stage=2 retry=1 dt=.*mode=pc_hlle',log));ok=identity_ok and comparable and dt_ok and {int(x[0])for x in proof}=={0,1}and all(x[1]==x[2]and x[3]=='0'for x in proof)and s['retry_count_total']==1 and s['rejected_attempts_total']==1 and n['Dinf']<=1e-9 and n['D1']<=1e-10 and con<=1e-11;cases.append(dict(test='rollback',status='pass'if ok else'fail',**n,proof_count=len(proof),conservation=con,identity_ok=identity_ok,dt_halved_and_pc_hlle=dt_ok))
 for key in ['persistent','wrong_key','duplicate_device']:
  x=mapping[key];log=pathlib.Path(x['log']).read_text(errors='replace');reason={'persistent':'global retry limit exceeded (8)','wrong_key':'directed face descriptor mismatch before exchange','duplicate_device':'device binding rejected: duplicate physical GPU UUID or PCI parent'}[key];ok=x['exit']!=0 and x['exit']!=124 and reason in log;cases.append(dict(test=key,status='pass'if ok else'fail',exit=x['exit']))
 return dict(test='T09',status='pass'if all(c['status']=='pass'for c in cases)else'fail',cases=cases)


def audit_restart(run,continuous):
 run=pathlib.Path(run);continuous=pathlib.Path(continuous);sa=json.loads((run/'summary.json').read_text());sb=json.loads((continuous/'summary.json').read_text());ca=sa['config'];cb=sb['config'];ignored=['block_shape','packs_per_rank','output_times','checkpoint_times']
 if {k:v for k,v in ca.items()if k not in ignored}!={k:v for k,v in cb.items()if k not in ignored}:raise ValueError('restart continuous physical/numerical config differs')
 verification=json.loads((run/'restart_verification.json').read_text());cp=float(verification['time']);expected=[t for t in ca['output_times']if t>cp+1e-14];paths=events(run);manifests=[json.loads(p.read_text())for p in paths];actual=[m['time']for m in manifests]
 if actual!=expected:raise ValueError('restart events missing, duplicated, or current checkpoint repeated')
 for m in manifests:
  if m['output_event_id']!=ca['output_times'].index(m['time']):raise ValueError('restart output cursor mismatch')
 a,ma=assemble(paths[-1]);b,mb=assemble(events(continuous)[-1])
 if ma['time']!=mb['time']:raise ValueError('restart final time differs')
 metric=norm(a,b,[2,1,1,1,4]);_,ra=conservation(run,[2,1,1,1,4]);_,rb=conservation(continuous,[2,1,1,1,4]);aa=ra[-1];bb=rb[-1];diagnostic=max(abs(float(aa[k])-float(bb[k]))/max(abs(float(bb[k])),floor)for k,floor in[('A_mode',1e-5),('Ky',1e-8)]);ok=verification['bitwise_mismatches']==0 and metric['Dinf']<=1e-9 and metric['D1']<=1e-10 and diagnostic<=1e-8 and sa['retry_count_total']==0;return dict(test='T07',status='pass'if ok else'fail',**metric,A_Ky_relative=diagnostic,events_exactly_once=True,events=len(expected),verification=verification)
