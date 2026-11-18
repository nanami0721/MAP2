#!/usr/bin/env python3
"""Raw owner-face/material energy accounting for the frozen physical refinements."""
import argparse,json,math,subprocess,time
from pathlib import Path
from spatial_qualification import ROOT,PI,SIGMA,L,BSTAR,np,h5py,sha,frozen

def config(case):
 D=case['ndim'];N=case['shape'][0];c=dict(ndim=D,ncomp=case['ncomp'],packs_per_rank=case['packs'],physics='euler',problem='radiation_thermal',eos='ideal_gas',gamma=5/3,unit_density=case['rho_cgs'],unit_length=L,unit_velocity=1e6,velocity_x=0,radiation='gray_lte',radiation_mode='thermal_only',opacity_model='constant',opacity_kappa=case['kappa_cgs'],opacity_mean='planck',radiation_mu=case['mu'],radiation_boundary='fixed_blackbody',radiation_boundary_temperature=case['T_bath_K'],radiation_temperature=case['T_initial_K'],radiation_wave_mode=0,perturb_amplitude=0,radiation_quadrature='LSE_S4',radiation_batch=case['batch'],radiation_safety=.1,t_end=case['physical_endpoint_seconds']/100,radiation_fixed_dt=case['fixed_dt_seconds']/100,output_times='0,'+str(case['physical_endpoint_seconds']/100),radiation_audit='stages' if N<=32 else 'moments')
 for d in range(D):c.update({f'n{"xyz"[d]}':N,f'block_n{"xyz"[d]}':8,f'boundary_{"xyz"[d]}':'outflow'})
 return c

def generate(case,directory):
 directory.mkdir(parents=True,exist_ok=False);c=config(case);p=directory/'input.ini';p.write_text('\n'.join(f'{k} = {str(v).lower() if isinstance(v,bool) else v}' for k,v in c.items())+'\n')
 N=case['shape'][0];D=case['ndim'];count=(N+2)**D;faces=D*(N+1)*N**(D-1)
 per_rhs=8*(count*(18+(24 if N<=32 else 0))+faces*(6+(24 if N<=32 else 0)))
 return dict(id=case['id'],input=str(p),input_sha256=sha(p),config=c,nominal_steps=10,raw_audit_estimate_bytes=20*per_rhs,memory_estimate_bytes=8*count*(60+24*(2+D)))
def run_case(case,inputs,run,preset,binary=None):
 if run.exists() or (run.parent/(run.name+'.receipt.json')).exists():raise FileExistsError('retain previous evidence; select a new campaign root: '+str(run))
 cmd=[str(ROOT/'scripts/run'),'--preset',preset,'--ndim',str(case['ndim']),'--ncomp',str(case['ncomp']),'--ranks',str(case['ranks']),'--input',str(inputs/'input.ini'),'--run-dir',str(run)]
 name=preset+f"-{case['ndim']}d{case['ncomp']}v";exe=Path(binary) if binary else ROOT/'build/step2'/name/'map_solver'
 if binary:cmd+=['--binary',str(exe)]
 receipt=dict(command=cmd,binary_sha256=sha(exe),input_sha256=sha(inputs/'input.ini'),source_sha256=subprocess.check_output(['python3',str(ROOT/'scripts/source_hash.py'),str(ROOT/'solver')],text=True).strip())
 start=time.monotonic();p=subprocess.run(cmd,text=True,capture_output=True);receipt.update(returncode=p.returncode,seconds=time.monotonic()-start,stdout=p.stdout,stderr=p.stderr)
 receipt['memory_measurement']='raw solver summary/metrics peak_process_memory_bytes (no system time wrapper)' 
 run.parent.mkdir(parents=True,exist_ok=True);(run.parent/(run.name+'.receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n');return receipt

def raw_budget(directory,D,N):
 manifest=json.loads((directory/'manifest.json').read_text());volume=(L/N)**D;area=(L/N)**(D-1);source=absolute=flux=aflux=internal=0.;faces=set();nodes=set()
 for shard in manifest['shards']:
  path=directory/shard['file']
  if 'sha256' in shard and sha(path)!=shard['sha256']:raise ValueError('raw shard hash mismatch')
  with h5py.File(path) as f:
   if ('I' in f)!=(N<=32) or ('Iface' in f)!=(N<=32):raise ValueError('frozen angular audit mode mismatch')
   for field in ['Qrad','internal_energy_cgs','Fface','face_position_cm']:
    if not np.isfinite(f[field][:]).all():raise ValueError('nonfinite raw '+field)
   valid=f['material_center_valid'][:].astype(bool);ids=f['global_node_ids'][:][valid]
   if nodes.intersection(ids.tolist()):raise ValueError('duplicate centers')
   nodes.update(ids.tolist());internal+=float(f['internal_energy_cgs'][:][valid].sum())*volume;q=f['Qrad'][:][valid];source+=float(q.sum())*volume;absolute+=float(abs(q).sum())*volume
   fids=f['face_id'][:]
   if faces.intersection(fids.tolist()):raise ValueError('duplicate owner faces')
   faces.update(fids.tolist());x=f['face_position_cm'][:];normal=f['face_normal'][:];F=f['Fface'][:];p=x[np.arange(len(x)),normal]
   sign=np.where(p==0,-1,np.where(p==L,1,0));out=F*sign*area;flux+=float(out.sum());aflux+=float(abs(out).sum())
 if len(nodes)!=N**D:raise ValueError('incomplete material centers')
 if len(faces)!=D*(N+1)*N**(D-1):raise ValueError('incomplete unique owner faces')
 S=absolute+aflux;floor=1e-30*L**D*4*PI*(1/L)*BSTAR;defect=source+flux
 return dict(material_energy_cgs=internal,volume_source_cgs=source,absolute_source_cgs=absolute,boundary_flux_cgs=flux,absolute_boundary_flux_cgs=aflux,signed_defect_cgs=defect,absolute_defect_cgs=abs(defect),normalization_cgs=S,normalized_defect=abs(defect)/max(S,floor),material_count=len(nodes),owner_face_count=len(faces))
def audit(case,run):
 D=case['ndim'];N=case['shape'][0];steps=[json.loads(x) for x in (run/'radiation_steps.jsonl').read_text().splitlines()];records=[];cum=scale=abscum=gas=source=absheat=0.;time_elapsed=0.
 for line in steps:
  dt=line['dt_seconds'];time_elapsed+=dt;gas+=line['gas_delta_cgs'];source+=line['source_integral_cgs']
  for stage in line['stages']:
   directory=run/'radiation_audit'/f"step_{stage['state_version']}_attempt_{line['attempt']}"/f"stage_{stage['stage']}"
   # Driver records attempt/retry identity; never select stages by glob ordering.
   if not directory.exists():
    matches=list((run/'radiation_audit').glob(f"step_{stage['state_version']}_attempt_*/stage_{stage['stage']}"))
    matches=[p for p in matches if json.loads((p.parent/'attempt_status.json').read_text())['status']=='accepted']
    if len(matches)!=1:raise ValueError('accepted stage identity ambiguous')
    directory=matches[0]
   if json.loads((directory.parent/'attempt_status.json').read_text())['status']!='accepted':raise ValueError('rejected stage in accepted budget')
   raw=raw_budget(directory,D,N)
   for key in ['volume_source_cgs','absolute_source_cgs','boundary_flux_cgs','absolute_boundary_flux_cgs']:
    if abs(raw[key]-stage[key])>1e-10*max(raw['normalization_cgs'],1e-300):raise ValueError('raw vs reported stage mismatch '+key)
   cum+=dt*.5*raw['signed_defect_cgs'];scale+=dt*.5*raw['normalization_cgs'];abscum+=dt*.5*raw['absolute_defect_cgs'];absheat+=dt*.5*raw['absolute_source_cgs'];records.append(dict(directory=str(directory),dt_weight_seconds=dt*.5,**raw))
 endpoint=case['physical_endpoint_seconds']
 if not math.isclose(time_elapsed,endpoint,rel_tol=1e-12,abs_tol=1e-18):raise ValueError('endpoint mismatch')
 # Accepted-state audit must exist for final, rather than using the last RK stage.
 outputs=[]
 for manifest in (run/'radiation_accepted').glob('state_*/manifest.json'):
  metadata=json.loads(manifest.read_text());outputs.append((metadata['state_version'],manifest.parent))
 if len(outputs)<2:raise ValueError('initial/final accepted-state raw face audits missing')
 outputs.sort()
 if outputs[0][0]!=0 or outputs[-1][0]!=steps[-1]['step']:raise ValueError('accepted-state endpoint version mismatch')
 initial=raw_budget(outputs[0][1],D,N);final=raw_budget(outputs[-1][1],D,N)
 actual_gas=final['material_energy_cgs']-initial['material_energy_cgs'];raw_source=sum(r['dt_weight_seconds']*r['volume_source_cgs'] for r in records)
 return dict(id=case['id'],ndim=D,N=N,initial=initial,final=final,cumulative_signed_defect_cgs=cum,cumulative_absolute_defect_cgs=abs(cum),cumulative_normalization_cgs=scale,cumulative_normalized_defect=abs(cum)/max(scale,1e-30*L**D*4*PI/L*BSTAR*endpoint),cumulative_absolute_stage_defects_cgs=abscum,gas_delta_cgs=actual_gas,reported_step_gas_delta_cgs=gas,rk_source_cgs=raw_source,reported_rk_source_cgs=source,algebraic_energy_scaled=abs(actual_gas-raw_source)/max(absheat,1e-300),steps=len(steps),physical_endpoint_seconds=time_elapsed,min_actual_dt_seconds=min(s['dt_seconds'] for s in steps),max_actual_dt_seconds=max(s['dt_seconds'] for s in steps),stages=records)
def campaign(results):
 checks={};passed=True
 for D in [1,2,3]:
  rows=sorted([r for r in results if r['ndim']==D],key=lambda r:r['N'])
  if len(rows)!=4:passed=False;continue
  for field in ['initial','final','cumulative']:
   v=[r[field]['normalized_defect'] if field!='cumulative' else r['cumulative_normalized_defect'] for r in rows];ok=all(a>b for a,b in zip(v,v[1:])) and v[-1]<=.01;checks[f'D{D}-{field}']=dict(values=v,pass_gate=ok);passed &=ok
 passed &= all(r['algebraic_energy_scaled']<=1e-10 for r in results)
 return dict(status='pass' if passed else 'failure',checks=checks,cases=results)
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','run','audit']);p.add_argument('--root',type=Path,required=True);p.add_argument('--case');p.add_argument('--preset',default='cpu-serial-debug');p.add_argument('--binary');p.add_argument('--approval',type=Path);a=p.parse_args();cases=[c for c in frozen('physical_energy_refinement',a.approval)['cases'] if not a.case or c['id']==a.case];out=[]
 for c in cases:
  inp=a.root/'inputs'/c['id'];run=a.root/'runs'/c['id']
  out.append(generate(c,inp) if a.action=='generate' else run_case(c,inp,run,a.preset,a.binary) if a.action=='run' else audit(c,run))
 result=campaign(out) if a.action=='audit' and not a.case else out;a.root.mkdir(parents=True,exist_ok=True);p=a.root/(a.action+('-'+a.case if a.case else '')+'.json');p.write_text(json.dumps(result,indent=2)+'\n');print(p)
 if (a.action=='run' and any(r['returncode'] for r in out)) or (isinstance(result,dict) and result.get('status')=='failure'):raise SystemExit(2)
if __name__=='__main__':main()
