#!/usr/bin/env python3
"""Synthetic C1 normal-entry/ledger/restart integration; not opacity physics.

The exact-polynomial table and synthetic acceptance fixtures live only under a
fresh evidence directory. They must never enter a physical accepted-data ledger.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
import h5py
import numpy as np
from opacity_reference import OpacityReference, SCHEMA_SHA
from nd_metrics import assemble,events
from final_qualification import execute_command


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')


def replay_existing(root,out,report_path=None):
 rows=json.load(open(out/'actual-runs.json'));checks=[]
 source=subprocess.check_output([sys.executable,str(root/'scripts/source_hash.py'),str(root/'solver')],text=True).strip()
 table=out/'SYNTHETIC_TEST_ONLY_table.h5';ref=OpacityReference(table,sha(table))
 manifest=out/'SYNTHETIC_TEST_ONLY_model.json'
 model_identity=hashlib.sha256(json.dumps(json.load(open(manifest)),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if ref.metadata['identity']['continuum_model_sha256']!=model_identity:raise ValueError('synthetic canonical model mismatch')
 for row in rows:
  folder=Path(row['run'])
  if row['returncode']!=row['expected'] or row['source_sha256']!=source or sha(folder.parent/'input.ini')!=row['input_sha256']:
   raise ValueError('actual execution/input/source receipt mismatch')
  if row['expected']==0:
   v=subprocess.run([str(root/'scripts/validate'),'--run-dir',str(folder)],capture_output=True,text=True,timeout=120)
   if v.returncode:raise ValueError('retained actual run no longer validates')
  elif (folder/'run_summary.json').exists():raise ValueError('rejected identity published summary')
 for mean in ['planck','rosseland']:
  full=out/(mean+'-full')/'run';restart=out/(mean+'-restart-MPI4-empty')/'run'
  af=assemble(max(events(full),key=lambda p:json.load(open(p))['clock']['time']))
  ar=assemble(max(events(restart),key=lambda p:json.load(open(p))['clock']['time']))
  error=float(np.max(abs(af['U']-ar['U']))/max(float(np.max(abs(af['U']))),1.))
  maximum=0.;histories={};count=0
  for path in full.glob('radiation_audit/step_*/stage_*/manifest.json'):
   for shard in json.load(open(path))['shards']:
    file=path.parent/shard['file']
    if sha(file)!=shard['sha256']:raise ValueError('actual raw shard changed')
    with h5py.File(file) as f:
     rho,T,chi=f['rho'][:],f['T'][:],f['chi'][:]
     maximum=max(maximum,float(np.max(abs(ref.evaluate(rho,T,mean)['chi']/chi-1))));count+=1
     valid=f['material_center_valid'][:].astype(bool)
     for gid,r,t in zip(f['global_node_ids'][:][valid],rho[valid],T[valid]):
      q=histories.setdefault(int(gid),[r,r,t,t]);q[:]=[min(q[0],r),max(q[1],r),min(q[2],t),max(q[3],t)]
  crossings=[int(sum(v[0]<1e-7<v[1] for v in histories.values())),int(sum(v[2]<6000<v[3] for v in histories.values())),int(sum(v[0]<1e-7<v[1] and v[2]<6000<v[3] for v in histories.values()))]
  if error>1e-9 or maximum>1e-12 or not all(crossings):raise ValueError('synthetic restart/query/trajectory gate failed')
  checks.append(dict(mean=mean,restart_scaled_max=error,raw_shards=count,chi_relative_max=maximum,density_trajectory_crossings=crossings[0],temperature_trajectory_crossings=crossings[1],joint_trajectory_crossings=crossings[2]))
 report=Path(report_path) if report_path else out/'SYNTHETIC_C1_ENTRYPOINT_REPLAY.json'
 if report.exists():raise ValueError('preserve previous replay report')
 write(report,dict(status='pass',scope='synthetic mathematical integration only; not physical opacity acceptance',analysis='read-only replay after original summary serialization failure; no native rerun',source_sha256=source,replay_harness_sha256=sha(__file__),table_sha256=sha(table),model_identity=model_identity,model_file_sha256=sha(manifest),runs=len(rows),checks=checks))
 print(json.dumps(checks,indent=2))


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--eos-table',type=Path,required=True);p.add_argument('--audit-existing',action='store_true');p.add_argument('--replay-report',type=Path);a=p.parse_args()
 root=a.source_root.resolve();out=a.out.resolve()
 if a.audit_existing:
  replay_existing(root,out,a.replay_report);return
 if out.exists():p.error('choose fresh evidence directory')
 out.mkdir(parents=True)
 source=subprocess.check_output([sys.executable,str(root/'scripts/source_hash.py'),str(root/'solver')],text=True).strip()
 build=json.load(open(root/'build/step2/cpu-serial-release-1d1v/build_parameters.json'))
 if build['source_sha256']!=source:p.error('immutable source/build mismatch')
 with h5py.File(a.eos_table) as f:em=json.loads(bytes(f['metadata'][:]))
 manifest=out/'SYNTHETIC_TEST_ONLY_model.json';write(manifest,dict(purpose='exact log polynomial integration test; not physical opacity',schema_sha256=SCHEMA_SHA))
 model_identity=hashlib.sha256(json.dumps(json.load(open(manifest)),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 identity=dict(em['identity'],eos_table_sha256=sha(a.eos_table),continuum_model_sha256=model_identity)
 x=np.log([1e-8,1e-7,1e-6]);y=np.log([5000.,6000.,7000.]);jets=np.empty((2,3,3,4))
 for m in range(2):
  for i,X in enumerate(x):
   for j,Y in enumerate(y):
    u=X-np.log(1e-7);v=Y-np.log(6000.)
    jets[m,i,j]=[.2*m+.3*u-.7*v+.04*u*v+.02*v*v,.3+.04*v,-.7+.04*u+.04*v,.04]
 meta=dict(format='map_continuum_opacity_logbicubic_hermite_v1',coordinates='natural_log_rho_T',
  units=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1'),shape=[3,3],means=['planck','rosseland'],
  jet_order=['F','Fx','Fy','Fxy'],numerical_schema_sha256=SCHEMA_SHA,mixed_jet_protocol_sha256='5'*64,
  qualification_status='parent_frozen_candidate',identity=identity,purpose='SYNTHETIC MATHEMATICAL INTEGRATION FIXTURE; NOT PHYSICAL DATA')
 table=out/'SYNTHETIC_TEST_ONLY_table.h5'
 with h5py.File(table,'w') as f:
  f['metadata']=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8);f['logrho']=x;f['logT']=y;f['log_jets']=jets
  f['valid_cell']=np.ones((2,2),dtype=np.uint8);f['mask_reason_flags']=np.zeros((2,2),dtype=np.uint16);f['jet_status']=np.ones((3,3),dtype=np.uint8)
 report=out/'SYNTHETIC_TEST_ONLY_report.txt';report.write_text('Exact-polynomial software test fixture only. No physical opacity data acceptance.\n')
 ledger=out/'SYNTHETIC_TEST_ONLY_ledger.json';write(ledger,dict(format='map.opacity.acceptance.v1',status='accepted',table_sha256=sha(table),identity=identity,
   independent_report=dict(path=report.name,sha256=sha(report))))
 base=dict(ndim=1,ncomp=1,nx=16,block_nx=8,packs_per_rank=2,physics='euler',problem='radiation_flow',
  eos='solar_free_energy_table',eos_table=str(a.eos_table.resolve()),eos_table_sha256=sha(a.eos_table),gamma=5/3,
  unit_density=1e-7,unit_length=1e8,unit_velocity=1e6,velocity_x=.3,cfl=.3,riemann='hllc_general',
  radiation='gray_lte',radiation_mode='coupled',radiation_density=1.+1e-10,radiation_temperature=6000.01,radiation_mu=.6,
  radiation_wave_mode=1,perturb_amplitude=1e-5,radiation_phase=.17,opacity_model='continuum_table',
  opacity_table=str(table),opacity_table_sha256=sha(table),opacity_model_sha256=model_identity,opacity_qualification=0,
  opacity_acceptance=str(ledger),opacity_acceptance_sha256=sha(ledger),opacity_mean='planck',
  radiation_boundary='fixed_blackbody',radiation_boundary_temperature=5000.,radiation_quadrature='LSE_S4',radiation_batch=3,
  radiation_safety=.1,radiation_fixed_dt=.00001,radiation_audit='stages',boundary_x='outflow',t_end=.0002,
  output_times='0,.0001,.0002',checkpoint_times='.0001,.0002')
 rows=[]
 env=dict(os.environ,OMPI_MCA_btl='self,tcp',OMPI_MCA_pml='ob1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
 def run(name,c,ranks=2,extra=None,expected=0):
  folder=out/name;folder.mkdir();inp=folder/'input.ini'
  inp.write_text('# Synthetic C1 integration fixture only\n'+''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in c.items()))
  cmd=[str(root/'scripts/run'),'--preset','cpu-serial-release','--ndim','1','--ncomp','1','--ranks',str(ranks),'--input',str(inp),'--run-dir',str(folder/'run'),'--no-vtk',*(extra or [])]
  r=execute_command(cmd,str(root),env,folder/'launcher.log',120)
  if r['timed_out']:raise RuntimeError(name+' MPI timeout is a failure')
  row=dict(id=name,returncode=r['returncode'],expected=expected,input_sha256=sha(inp),run=str(folder/'run'),source_sha256=source)
  if r['returncode']!=expected:raise RuntimeError(name+' unexpected exit '+str(r['returncode']))
  if expected==0:
   v=subprocess.run([str(root/'scripts/validate'),'--run-dir',str(folder/'run')],env=env,text=True,capture_output=True,timeout=120)
   (folder/'validation.log').write_text(v.stdout+v.stderr)
   if v.returncode:raise RuntimeError(name+' normal validation failed')
   row['validation']=json.loads(v.stdout)
  elif (folder/'run/run_summary.json').exists():raise RuntimeError('identity rejection published success')
  rows.append(row);write(out/'actual-runs.json',rows);return folder/'run'
 references=OpacityReference(table,sha(table));checks=[]
 for mean in ['planck','rosseland']:
  c=dict(base,opacity_mean=mean);full=run(mean+'-full',c)
  checkpoints=sorted(p for p in full.glob('event_*/manifest.json') if json.load(open(p))['kind']=='checkpoint')
  if not checkpoints:raise RuntimeError('schema5 checkpoint missing')
  restart=run(mean+'-restart-MPI4-empty',dict(c,block_nx=16,packs_per_rank=1),ranks=4,extra=['--restart',str(checkpoints[0])])
  af=assemble(max(events(full),key=lambda p:json.load(open(p))['clock']['time']))
  ar=assemble(max(events(restart),key=lambda p:json.load(open(p))['clock']['time']))
  err=float(np.max(abs(af['U']-ar['U']))/max(float(np.max(abs(af['U']))),1.))
  if err>1e-9:raise RuntimeError('cross-layout restart differs')
  maximum=0.;allrho=[];allT=[]
  # Read every actual RHS raw shard, including boundary nodes. Reconstruct
  # chi independently from raw rho,T rather than trusting stored stage chi.
  rhs=0;histories={}
  for path in full.glob('radiation_audit/step_*/stage_*/manifest.json'):
   m=json.load(open(path))
   for shard in m.get('shards',[]):
    with h5py.File(path.parent/shard['file']) as f:
     if not all(k in f for k in ['rho','T','chi']):continue
     rho,T,chi=f['rho'][:],f['T'][:],f['chi'][:];q=references.evaluate(rho,T,mean)
     maximum=max(maximum,float(np.max(abs(q['chi']/chi-1))));allrho.extend(rho.tolist());allT.extend(T.tolist());rhs+=1
     valid=f['material_center_valid'][:].astype(bool)
     for gid,r,t in zip(f['global_node_ids'][:][valid],rho[valid],T[valid]):
      old=histories.setdefault(int(gid),[r,r,t,t]);old[0]=min(old[0],r);old[1]=max(old[1],r);old[2]=min(old[2],t);old[3]=max(old[3],t)
  if rhs==0:raise RuntimeError('actual RHS raw query validation found no stages')
  if maximum>1e-12:raise RuntimeError('actual stage opacity differs from coefficient reference')
  checks.append(dict(mean=mean,restart_scaled_max=err,raw_shards=rhs,chi_relative_max=maximum,
    rho_range=[min(allrho),max(allrho)],T_range=[min(allT),max(allT)],sampled_rho_knot_both_sides=min(allrho)<1e-7<max(allrho),sampled_T_knot_both_sides=min(allT)<6000<max(allT),
    density_trajectory_crossings=int(sum(v[0]<1e-7<v[1] for v in histories.values())),temperature_trajectory_crossings=int(sum(v[2]<6000<v[3] for v in histories.values())),
    joint_trajectory_crossings=int(sum(v[0]<1e-7<v[1] and v[2]<6000<v[3] for v in histories.values()))))
  if not all(checks[-1][k]>0 for k in ['density_trajectory_crossings','temperature_trajectory_crossings','joint_trajectory_crossings']):raise RuntimeError('synthetic trajectories did not cross both knot families')
  for key,value in [('opacity_table_sha256','0'*64),('opacity_model_sha256','0'*64),('opacity_acceptance_sha256','0'*64)]:
   run(mean+'-reject-'+key,dict(c,**{key:value}),expected=2)
  run(mean+'-reject-mean-restart',dict(c,opacity_mean='rosseland' if mean=='planck' else 'planck'),extra=['--restart',str(checkpoints[0])],expected=2)
 write(out/'SYNTHETIC_C1_ENTRYPOINT_RESULT.json',dict(status='pass',scope='synthetic mathematical C1 fixture only, not physical opacity qualification',source_sha256=source,binary_sha256=build['binary_sha256'],harness_sha256=sha(__file__),table_sha256=sha(table),model_identity=model_identity,model_file_sha256=sha(manifest),checks=checks,runs=len(rows)))
 print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
