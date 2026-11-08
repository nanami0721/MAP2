#!/usr/bin/env python3
"""Compare ACTUAL production C++ queries with independent direct chemistry."""
import argparse,bisect,copy,gzip,hashlib,json,math,pathlib,random,subprocess,time
from chemistry import Mixture
from thermodynamics import direct_thermo,nuclei_number,relative_sensitivity,validity_reasons
p=argparse.ArgumentParser();p.add_argument('--table',required=True);p.add_argument('--data',required=True);p.add_argument('--probe',required=True);p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
a=p.parse_args();start=time.monotonic();table_path=pathlib.Path(a.table)
def file_sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  while block:=f.read(1024*1024):h.update(block)
 return h.hexdigest()
table_sha=file_sha(table_path)
with table_path.open('rb') as f:binary=f.read(8)==b'\x89HDF\r\n\x1a\n'
if binary:
 import h5py
 with h5py.File(table_path,'r') as f:
  table=json.loads(bytes(f['metadata'][:]))
  table['logrho']=f['logrho'][:].tolist();table['logT']=f['logT'][:].tolist();table['valid']=f['valid'][:].reshape(-1)
else:table=json.loads(table_path.read_text())
model=Mixture(a.data);plan=json.loads(pathlib.Path(a.plan).read_text());rng=random.Random(plan['seed']);samples=[]
if table['data_sha256']!=file_sha(a.data):raise ValueError('direct reference source identity differs from table')
nr,nt=table['shape'];r0,r1=table['logrho'][0],table['logrho'][-1];t0,t1=table['logT'][0],table['logT'][-1]
strata=plan.get('strata',64);enhanced=plan.get('enhanced_count',512)
for i in range(strata):
 for j in range(strata):samples.append((math.exp(r0+(i+rng.random())*(r1-r0)/strata),math.exp(t0+(j+rng.random())*(t1-t0)/strata),'stratified'))
for region,low,high in [('dissociation',1501,6000),('Hion',6000,30000),('Heion',20000,200000)]:
 for k in range(enhanced):samples.append((math.exp(rng.uniform(r0,r1)),math.exp(rng.uniform(math.log(low),math.log(high))),region))
for k in range(enhanced):
 if k%2:samples.append((math.exp(rng.choice([r0,r1])+rng.choice([1,-1])*1e-12),math.exp(rng.uniform(t0,t1)),'boundary'))
 else:samples.append((math.exp(rng.uniform(r0,r1)),math.exp(rng.choice([t0,t1])+rng.choice([1,-1])*1e-12),'boundary'))
for anchor in plan.get('required_valid_anchors',[]):samples.append((anchor['rho'],anchor['T'],'required_valid:'+anchor['name']))
for anchor in plan.get('required_invalid_anchors',[]):samples.append((anchor['rho'],anchor['T'],'required_invalid:'+anchor['name']))
variants={}
if plan.get('check_sensitivity_interiors',True):
 for name,item in table['generation_manifest']['sensitivity_data'].items():
  path=pathlib.Path(item['path']);path=path if path.is_absolute() else pathlib.Path(a.data).parent/path
  if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('interior sensitivity source identity')
  variants[name]=Mixture(path)
 for label,factor in [('molecular_partition_low',.01),('molecular_partition_high',100)]:
  m=copy.deepcopy(model)
  for name in ['H2','H2plus']:
   m.data[name]['partition']['low_extension_excited_factor']=factor;m.data[name]['partition']['high_extension_partition_factor']=factor
  variants[label]=m
commands=''.join(f'T {r:.17g} {T:.17g}\n'for r,T,_ in samples)
command=[a.probe,str(table_path),table_sha]
proc=subprocess.run(command,input=commands,text=True,capture_output=True)
if proc.returncode:raise RuntimeError(proc.stderr)
lines=proc.stdout.splitlines()
if len(lines)!=len(samples):raise RuntimeError('production query count mismatch')
records=[];failed=[];unexpected=[];expected_valid_count=0;worst={};maxima={k:0 for k in ['p','e','ne','cs2','cv','Maxwell']};coverage={}
for index,((rho,T,region),line) in enumerate(zip(samples,lines)):
 vals=list(map(float,line.split()));status=int(vals[0]);coverage[str(status)]=coverage.get(str(status),0)+1
 lr,lt=math.log(rho),math.log(T)
 def canonical(x,lo,hi):
  eps=8*2.220446049250313e-16
  if x<lo:return lo if lo-x<=eps*max(1,abs(lo)) else None
  if x>hi:return hi if x-hi<=eps*max(1,abs(hi)) else None
  return x
 lr=canonical(lr,r0,r1);lt=canonical(lt,t0,t1)
 expected=False
 if lr is not None and lt is not None:
  ii=min(nr-2,max(0,bisect.bisect_right(table['logrho'],lr)-1));jj=min(nt-2,max(0,bisect.bisect_right(table['logT'],lt)-1))
  expected=all(table['valid'][(ii+di)*nt+jj+dj] for di in [0,1] for dj in [0,1])
 expected_valid_count+=int(expected)
 if region.startswith('required_valid:') and status!=0:unexpected.append(dict(index=index,reason='required_atmospheric_anchor_rejected',name=region))
 if region.startswith('required_invalid:') and status==0:unexpected.append(dict(index=index,reason='required_invalid_anchor_admitted',name=region))
 if len(vals)!=11 or not all(math.isfinite(v) for v in vals):
  unexpected.append(dict(index=index,reason='nonfinite_or_wrong_output_field_count'));continue
 if bool(status==0)!=expected or status in [3,4,5]:
  unexpected.append(dict(index=index,reason='unexpected_query_status',status=status,expected_valid=expected))
 if status:continue
 q=dict(zip(['p','e','T','ne','cs2','cv','p_rho','p_T','e_rho','iterations'],vals[1:]));direct=direct_thermo(model,rho,T);nuclei=nuclei_number(model,rho)
 physical_reasons=validity_reasons(direct,T,table['generation_manifest'])
 for name,variant in variants.items():
  state=direct_thermo(variant,rho,T);effect=relative_sensitivity(direct,state,nuclei)
  if max(effect.values())>table['generation_manifest']['max_physical_sensitivity']:physical_reasons.append('sensitivity_'+name)
 if physical_reasons:unexpected.append(dict(index=index,rho=rho,T=T,cell=[ii,jj],reason='admitted_invalid_interior',physical_reasons=physical_reasons))
 errors=relative_sensitivity(direct,q,nuclei)
 errors['Maxwell']=abs(q['e_rho']-(q['p']-T*q['p_T'])/rho**2)/((q['e']+q['p']/rho)/rho)
 i=min(nr-2,max(0,bisect.bisect_right(table['logrho'],math.log(rho))-1));j=min(nt-2,max(0,bisect.bisect_right(table['logT'],math.log(T))-1))
 if not all(math.isfinite(v) for v in errors.values()):unexpected.append(dict(index=index,reason='nonfinite_derived_error'))
 bad=any(errors[k]>plan['tolerances'][k] for k in errors)
 for key in errors:
  if errors[key]>maxima[key]:worst[key]=dict(index=index,rho=rho,T=T,region=region,cell=[i,j],error=errors[key])
  maxima[key]=max(maxima[key],errors[key])
 record=dict(index=index,rho=rho,T=T,region=region,cell=[i,j],errors=errors)
 if bad:failed.append(record)
 records.append(record)
 if index%512==0:print(json.dumps(dict(sample=index,total=len(samples),seconds=time.monotonic()-start)),flush=True)
# Roundtrip uses forward quantities produced by the actual table, then actual
# production inversions. This checks inversion separately from data error.
forward=[]
for (rho,T,region),line in zip(samples,lines):
 vals=list(map(float,line.split()))
 if int(vals[0])==0:forward.append((rho,T,vals[1],vals[2]))
commands=''.join(f'{mode} {rho:.17g} {v:.17g}\n'for rho,T,p,e in forward for mode,v in [('e',e),('p',p)])
proc=subprocess.run(command,input=commands,text=True,capture_output=True)
if proc.returncode:raise RuntimeError(proc.stderr)
roundtrip=0;inverse_failures=0
inverse_lines=proc.stdout.splitlines()
if len(inverse_lines)!=2*len(forward):raise RuntimeError('production inverse output count mismatch')
for k,line in enumerate(inverse_lines):
 vals=list(map(float,line.split()));rho,T,p,e=forward[k//2]
 if len(vals)!=11 or not all(math.isfinite(v) for v in vals) or int(vals[0]):inverse_failures+=1;continue
 target=e if k%2==0 else p;actual=vals[2]if k%2==0 else vals[1]
 roundtrip=max(roundtrip,abs(actual/target-1),abs(vals[3]/T-1))
raw_path=pathlib.Path(a.output).with_suffix('.raw.json.gz')
with gzip.open(raw_path,'wt',encoding='utf-8') as f:json.dump(dict(samples=samples,forward_lines=lines,inverse_inputs=forward,inverse_lines=inverse_lines,probe_command=command),f,separators=(',',':'))
result=dict(status=('pass' if plan.get('check_sensitivity_interiors',True) else 'numerical_pass_only') if expected_valid_count>0 and len(records)==expected_valid_count and not unexpected and not failed and not inverse_failures and roundtrip<=1e-10 else 'fail',table_sha256=table_sha,source_data_sha256=hashlib.sha256(pathlib.Path(a.data).read_bytes()).hexdigest(),plan=plan,shape=table['shape'],samples=len(samples),coverage=coverage,maxima=maxima,worst=worst,raw_output=str(raw_path),raw_output_sha256=file_sha(raw_path),failed=failed,roundtrip=roundtrip,inverse_failures=inverse_failures,valid_samples=len(records),expected_valid_samples=expected_valid_count,unexpected=unexpected,seconds=time.monotonic()-start,production_probe_sha256=hashlib.sha256(pathlib.Path(a.probe).read_bytes()).hexdigest())
pathlib.Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['failed','plan']}),flush=True)

raise SystemExit(0 if result['status'] in ['pass','numerical_pass_only'] else 1)
