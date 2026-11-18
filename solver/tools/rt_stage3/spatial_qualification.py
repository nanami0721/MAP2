#!/usr/bin/env python3
"""Frozen Stage3 analytical spatial cases; raw streaming errors, never fitted scales."""
import argparse,hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
import numpy as np
import h5py
PI=math.pi; SIGMA=5.670374419e-5; L=1e8; BSTAR=SIGMA*6000**4/PI

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def frozen(group,approval=None):
 p=Path(approval) if approval else ROOT/'docs/RT_STAGE3_QUALIFICATION_APPROVED.json'
 if approval is None and not p.exists():p=ROOT.parent/'rt-stage3-review/QUALIFICATION_APPROVED_SUBGROUPS.json'
 record=json.loads(p.read_text())
 if not any(x in record.get('status','') for x in ['frozen','approved']):raise ValueError('qualification approval is not frozen')
 entry=next(x for x in record['groups'] if x['group']['id']==group)
 digest=hashlib.sha256(json.dumps(entry['group'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if digest!=entry['sha256']:raise ValueError('frozen subgroup SHA256 mismatch')
 return entry['group']
def angles():
 a=math.sqrt((5-math.sqrt(10))/15);b=math.sqrt((5+2*math.sqrt(10))/15)
 return np.array([[(b if d==axis else a)*(1 if mask&(1<<d) else -1) for d in range(3)] for axis in range(3) for mask in range(8)]),np.full(24,4*PI/24)
def material(case,x):
 D=case['ndim'];s=x[:,:D]/L;family=case['family']
 B=BSTAR*(1+.1*np.sum(s+s*s,axis=1)) if family=='quadratic_manufactured' else np.full(len(x),BSTAR)
 chi=np.full(len(x),10/L if family=='quadratic_manufactured' else 1/L)
 if family=='linear_chi_isothermal':chi=.7/L*(1+.2*s.mean(axis=1))
 return B,chi
def exact(case,x,n):
 D=case['ndim'];s=x[:,:D]/L
 if case['family']=='quadratic_manufactured':
  B,_=material(case,x)
  return B-BSTAR*((.1+.2*s)@n[:D])/10+BSTAR*.2*np.sum(n[:D]**2)/100
 t=np.full(len(x),np.inf)
 for d in range(D):t=np.minimum(t,(x[:,d] if n[d]>0 else x[:,d]-L)/n[d])
 if case['family']=='linear_chi_isothermal':
  # Integral chi(x-n*u) du from u=0 to the nearest incoming boundary.
  depth=.7/L*((1+.2*s.mean(axis=1))*t-.1*np.sum(n[:D])/D/L*t*t)
 else:depth=t/L
 return BSTAR*(-np.expm1(-np.maximum(depth,0)))
def points(case,ids):
 D=case['ndim'];N=case['shape'][0];a=N+2;x=np.zeros((len(ids),3));q=ids.copy()
 for d in range(D):
  j=q%a;q=q//a;x[:,d]=np.where(j==0,0,np.where(j==N+1,L,(j-.5)*L/N))
 return x

def generate(case,directory):
 directory.mkdir(parents=True,exist_ok=False);D=case['ndim'];N=case['shape'][0];size=(N+2)**D;shape=tuple([N+2]*D+[1]*(3-D))[::-1];ns,ws=angles()
 with h5py.File(directory/'medium.h5','x') as f:
  T=f.create_dataset('T',(1,)+shape,dtype='f8');chi=f.create_dataset('chi',(1,)+shape,dtype='f8');boundary=f.create_dataset('boundary',(24,1)+shape,dtype='f8',fillvalue=0)
  # Slabs avoid a full D3N128 angular temporary.
  plane=shape[-1]*shape[-2]
  for z in range(shape[0]):
   x=points(case,np.arange(z*plane,(z+1)*plane));B,c=material(case,x)
   T[0,z]=(PI*B/SIGMA).reshape(shape[1:])**.25;chi[0,z]=c.reshape(shape[1:])
   if case['family']=='quadratic_manufactured':
    for q,n in enumerate(ns):boundary[q,0,z]=exact(case,x,n).reshape(shape[1:])
 config={k:case[k] for k in ['ndim','ncomp','shape','block_shape','lower_cm','upper_cm']}
 config.update(format='map.rt.input.v2',medium_h5='medium.h5',quadrature={'rule':'LSE_S4','polar':4},periodic_axes=[False]*D,packs_per_rank=case['packs'],angle_batch_size=case['batch'],output_intensity=True,shared_face_heating=True)
 (directory/'input.json').write_text(json.dumps(config,indent=2)+'\n')
 return dict(id=case['id'],input=str(directory/'input.json'),input_sha256=sha(directory/'input.json'),medium_sha256=sha(directory/'medium.h5'),nodes=size,raw_angular_bytes=8*24*size*(1+D),memory_estimate_bytes=8*size*(60+24*(2+D)))
def run_case(case,inputs,run,preset,binary=None):
 if run.exists() or (run.parent/(run.name+'.receipt.json')).exists():raise FileExistsError('retain previous evidence; select a new campaign root: '+str(run))
 cmd=[str(ROOT/'scripts/run-rt'),'--preset',preset,'--ndim',str(case['ndim']),'--ncomp',str(case['ncomp']),'--ranks',str(case['ranks']),'--input',str(inputs/'input.json'),'--run-dir',str(run)]
 name=preset+f"-{case['ndim']}d{case['ncomp']}v";exe=Path(binary) if binary else ROOT/'build/step2'/name/'map_rt'
 if binary:cmd+=['--binary',str(exe)]
 receipt=dict(command=cmd,binary_sha256=sha(exe),input_sha256=sha(inputs/'input.json'),medium_sha256=sha(inputs/'medium.h5'),source_sha256=subprocess.check_output([sys.executable,str(ROOT/'scripts/source_hash.py'),str(ROOT/'solver')],text=True).strip())
 t=time.monotonic();p=subprocess.run(cmd,text=True,capture_output=True);receipt.update(returncode=p.returncode,seconds=time.monotonic()-t,stdout=p.stdout,stderr=p.stderr)
 receipt['memory_measurement']='raw solver summary/metrics peak_process_memory_bytes (no system time wrapper)' 
 run.parent.mkdir(parents=True,exist_ok=True);(run.parent/(run.name+'.receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n')
 return receipt

def audit(case,run):
 summary=json.loads((run/'summary.json').read_text());D=case['ndim'];ns,ws=angles();stats={};faceids=set();nodeids=set()
 def norm(key,actual,ref,scale,weight=None):
  err=np.abs(actual-ref)/scale
  if not np.isfinite(err).all():raise ValueError('nonfinite '+key)
  if weight is None:total=float(err.sum());count=err.size
  else:total=float(np.sum(err*weight));count=float(np.broadcast_to(weight,err.shape).sum())
  old=stats.setdefault(key,[0.,0.,0.]);old[0]+=total;old[1]+=count;old[2]=max(old[2],float(err.max(initial=0)))
 for shard in summary['shards']:
  path=run/shard['file']
  if sha(path)!=shard['sha256']:raise ValueError('shard hash')
  with h5py.File(path) as f:
   ids=f['global_node_ids'][:];valid=f['material_center_valid'][:].astype(bool);xyz=f['coordinates_cm'][:][valid];B,chi=material(case,xyz)
   if nodeids.intersection(ids[valid].tolist()):raise ValueError('duplicate centers')
   nodeids.update(ids[valid].tolist());J=np.zeros(len(xyz));F=np.zeros((len(xyz),3))
   for q,n in enumerate(ns):
    ref=exact(case,xyz,n);norm('I',f['I'][q,:][valid],ref,BSTAR,ws[q]/(4*PI));J+=ws[q]*ref/(4*PI);F+=ws[q]*ref[:,None]*n
   norm('J',f['J'][:][valid],J,BSTAR);norm('F',f['F'][:][valid,:D],F[:,:D],4*PI*BSTAR)
   Q=4*PI*chi*(J-B)
   for key in ['Qabs','Qface','Qrad']:norm(key,f[key][:][valid],Q,4*PI*BSTAR/L)
   fids=f['face_id'][:]
   if faceids.intersection(fids.tolist()):raise ValueError('duplicate owner face')
   faceids.update(fids.tolist());fx=f['face_position_cm'][:];normal=f['face_normal'][:];flux=np.zeros(len(fx))
   for q,n in enumerate(ns):
    ref=exact(case,fx,n);norm('Iface',f['Iface'][q,:],ref,BSTAR,ws[q]/(4*PI));flux+=ws[q]*n[normal]*ref
   norm('Fface',f['Fface'][:],flux,4*PI*BSTAR)
 if len(nodeids)!=math.prod(case['shape']):raise ValueError('center coverage')
 if len(faceids)!=D*(case['shape'][0]+1)*case['shape'][0]**(D-1):raise ValueError('owner face coverage')
 return dict(id=case['id'],family=case['family'],ndim=D,N=case['shape'][0],norms={k:{'L1':s/c,'Linf':m} for k,(s,c,m) in stats.items()},center_count=len(nodeids),owner_face_count=len(faceids))
def campaign(results):
 orders={};passed=True
 for D in [1,2,3]:
  group=sorted([r for r in results if r['ndim']==D and r['family']=='quadratic_manufactured'],key=lambda r:r['N'])
  if len(group)!=4:passed=False;continue
  for key in group[0]['norms']:
   errors=[r['norms'][key]['L1'] for r in group];o=[math.log(a/b,2) if a>0 and b>0 else None for a,b in zip(errors,errors[1:])];orders[f'D{D}-{key}']=o
   passed &= all(x is not None and x>= (1.8 if D==1 else .9) for x in o) and errors[-1]<=.001
 return dict(status='pass' if passed else 'failure',orders=orders,cases=results)
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','run','audit']);p.add_argument('--root',type=Path,required=True);p.add_argument('--case');p.add_argument('--preset',default='cpu-serial-debug');p.add_argument('--binary');p.add_argument('--approval',type=Path);a=p.parse_args();cases=frozen('space_transport',a.approval)['cases'];cases=[c for c in cases if not a.case or c['id']==a.case];results=[]
 for c in cases:
  inp=a.root/'inputs'/c['id'];run=a.root/'runs'/c['id']
  if a.action=='generate':results.append(generate(c,inp))
  elif a.action=='run':results.append(run_case(c,inp,run,a.preset,a.binary))
  else:results.append(audit(c,run))
 out=campaign(results) if a.action=='audit' and not a.case else results
 a.root.mkdir(parents=True,exist_ok=True);path=a.root/(a.action+('-'+a.case if a.case else '')+'.json');path.write_text(json.dumps(out,indent=2)+'\n');print(path)
 if (a.action=='run' and any(r['returncode'] for r in results)) or (isinstance(out,dict) and out.get('status')=='failure'):raise SystemExit(2)
if __name__=='__main__':main()
