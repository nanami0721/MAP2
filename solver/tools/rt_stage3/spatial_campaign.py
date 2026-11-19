#!/usr/bin/env python3
"""Materialize and audit the final spatial/energy qualification bindings.

Preparation never runs a solver. Native execution remains scripts/run[-rt] and
scripts/validate[-rt]. Audit commands recompute numerical gates from new raw
outputs and refuse old source, input, binary or run-location identities.
The embedded D1 oracle is limited to the approved positive-chi MMS, not vacuum.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

DEFAULT_SOURCE = Path(__file__).resolve().parents[3]
GROUP_HASHES = {
 'space_transport':'bd5fad705283d1e032e3e8641bec9d6d9c49bf72b7f7b590d739bbdd846362c6',
 'physical_energy_refinement':'706f0cea07ecd50fbaec5ef1d6821ace5a0e0ab9755735b973b95d49dde0dc9b',
}
GATES = ['space_nonQrad_original','limited_MMS_Qrad_asymptotic','physical_energy_refinement']
REFERENCE_D1_SHA = '8cd4b3730e548113ca0b1334145d99b6cf16d8318b5bf723ee228cc02e4cca92'
REFERENCE_SCALAR_SHA = '523a30ee471c8cf610412b7e68d1cac04a3018d7dfffcf8fac8eff8fab4ff069'


def read(path):
 return json.loads(Path(path).read_text())

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def canonical(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def pin(path):
 p=Path(path).resolve()
 return dict(path=str(p),sha256=sha(p))

def checked(value):
 p=Path(value['path'])
 if not p.is_file() or sha(p)!=value['sha256']:raise ValueError('frozen artifact changed: '+str(p))
 return p

def write_new(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():
  if read(p)!=value:raise FileExistsError('retain previous report; choose fresh output: '+str(p))
  return
 with p.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')

def source_sha(root):
 return subprocess.check_output([sys.executable,str(root/'scripts/source_hash.py'),str(root/'solver')],text=True).strip()

def expected_source(root,wanted):
 if not re.fullmatch('[0-9a-f]{64}',wanted):raise ValueError('expected source must be an explicit SHA256')
 if source_sha(root)!=wanted:raise ValueError('source differs from final expected source; development outputs cannot be promoted')

def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
 sys.modules[name]=module;spec.loader.exec_module(module);return module

def readers(root):
 deps=Path(os.environ.get('MAP_DEPENDENCY_ROOT',root/'build/step2')).resolve()
 os.environ.setdefault('MAP_DEPENDENCY_ROOT',str(deps));sys.path.insert(0,str(deps/'validation-python'))
 import numpy as np
 import h5py
 folder=root/'solver/tools/rt_stage3'
 previous=sys.modules.get('spatial_qualification')
 spatial=load_module('spatial_qualification',folder/'spatial_qualification.py')
 energy=load_module('_campaign_energy',folder/'energy_qualification.py')
 if previous is not None:sys.modules['spatial_qualification']=previous
 return spatial,energy,np,h5py

def definitions(plan,approval=None):
 groups={g['id']:g for g in plan['groups']}
 for key,digest in GROUP_HASHES.items():
  if canonical(groups[key])!=digest:raise ValueError('frozen physical case group changed: '+key)
 if approval is not None:
  approved={e['group']['id']:e for e in approval['groups']}
  if not any(x in approval.get('status','') for x in ['frozen','approved']):raise ValueError('subgroup approval is not frozen')
  for key,digest in GROUP_HASHES.items():
   if approved[key]['sha256']!=digest or canonical(approved[key]['group'])!=digest:raise ValueError('parent subgroup approval mismatch')
 norms=plan['norms']
 if (norms['manufactured_orders']!={'D1':1.8,'D2':.9,'D3':.9} or norms['finest_transport_scaled_max']!=.001 or
     norms['physical_energy_finest_max']!=.01 or norms['algebraic_energy_scaled_max']!=1e-10):raise ValueError('unchanged numerical standards changed')
 return groups

def supplement_definition(approval):
 if not any(x in approval.get('status','') for x in ['frozen','approved']):raise ValueError('supplement approval is not frozen')
 p=approval['plan'];n=p['norms']
 if (p['independent_reference']['sha256']!=REFERENCE_D1_SHA or n['discrete_reference_scaled_Linf_max_proposal']!=1e-10 or
     n['asymptotic_D1_Qrad_order_min']!=1.8 or n['asymptotic_D1_Qface_order_min']!=1.8 or n['finest_continuum_L1_max']!=.001 or
     sorted(c['N'] for c in p['cases'])!=[256,512,1024]):raise ValueError('limited MMS supplement definition changed')
 return p

def all_cases(groups,supplement):
 rows=[]
 for group in GROUP_HASHES:
  for case in groups[group]['cases']:
   rows.append(dict(task_id=group+':'+case['id'],group=group,case=copy.deepcopy(case)))
 base=next(c for c in groups['space_transport']['cases'] if c['ndim']==1 and c['family']=='quadratic_manufactured')
 for approved in sorted(supplement['cases'],key=lambda c:c['N']):
  N=approved['N'];case=copy.deepcopy(base);case.update(id=approved['id'],shape=[N])
  rows.append(dict(task_id=f'MMS_supplement:D1:N{N}',group='MMS_supplement',case=case))
 if len(rows)!=51 or len({r['task_id'] for r in rows})!=51:raise ValueError('required 36+12+3 case coverage changed')
 return rows

def prepare(a):
 root=a.source_root.resolve();dest=a.root.resolve()
 if dest.exists():raise FileExistsError('fresh recipe root required; retain previous inputs')
 plan_path=(a.plan or root/'docs/RT_STAGE3_QUALIFICATION_PLAN.json').resolve();plan=read(plan_path)
 approval_path=a.approval
 if approval_path is None and (root/'docs/RT_STAGE3_QUALIFICATION_APPROVED.json').exists():approval_path=root/'docs/RT_STAGE3_QUALIFICATION_APPROVED.json'
 groups=definitions(plan,read(approval_path) if approval_path else None)
 supplement_path=a.supplement_approval.resolve();supplement=supplement_definition(read(supplement_path))
 cases=all_cases(groups,supplement)
 if a.select:
  if set(a.select)-{c['task_id'] for c in cases}:raise ValueError('unknown selected preparation case')
  cases=[c for c in cases if c['task_id'] in a.select]
 spatial,energy,np,h5py=readers(root);dest.mkdir(parents=True)
 frozen=dest/'frozen';frozen.mkdir()
 originals=[('physical-plan.json',plan_path),('supplement-approval.json',supplement_path)]
 if approval_path:originals.append(('subgroup-approval.json',Path(approval_path).resolve()))
 artifacts=[]
 for filename,path in originals:
  target=frozen/filename;target.write_bytes(path.read_bytes());artifacts.append(pin(target))
 refs=[]
 for filename,text,digest in [('reference_1d.py',REFERENCE_D1_SOURCE,REFERENCE_D1_SHA),('scalar_oracle.py',REFERENCE_SCALAR_SOURCE,REFERENCE_SCALAR_SHA)]:
  target=dest/'references'/filename;target.parent.mkdir(exist_ok=True);target.write_text(text)
  if sha(target)!=digest:raise ValueError('approved independent reference payload differs')
  refs.append(pin(target))
 for row in cases:
  folder=dest/'inputs'/row['group']/row['case']['id']
  generated=(energy.generate if row['group']=='physical_energy_refinement' else spatial.generate)(row['case'],folder)
  row['input']=pin(generated['input']);row['medium']=pin(folder/'medium.h5') if row['group']!='physical_energy_refinement' else None
  row['generated_details']=generated
 recipe=dict(format='map.rt.stage3.spatial_campaign.recipe.v1',status='prepared_inputs_only_no_numerical_pass',complete_matrix=len(cases)==51,
  source_root_at_preparation=str(root),dependency_root=str(Path(os.environ['MAP_DEPENDENCY_ROOT']).resolve()),generator_files={rel:sha(root/rel) for rel in ['solver/tools/rt_stage3/spatial_campaign.py','solver/tools/rt_stage3/spatial_qualification.py','solver/tools/rt_stage3/energy_qualification.py']},
  artifacts=artifacts,references=refs,reference_scope='Approved smooth nonperiodic positive-chi MMS only (chiL=10); D1 local Decimal 70-digit evaluation then FP64 angular fields before moment sums.',groups_sha256=GROUP_HASHES,cases=cases,scope='36 static +12 physical-energy +3 approved D1 MMS. Old development output locations are never imported.',
  approval_scope='Qrad transition interpretation only; first D1 Qface coarse pair only. Original component and energy thresholds retained; original strict numerical failures remain separately reported.')
 write_new(dest/'recipe.json',recipe)
 print(json.dumps(dict(status='prepared',recipe=str(dest/'recipe.json'),recipe_sha256=sha(dest/'recipe.json'),cases=len(cases),complete_matrix=recipe['complete_matrix'])))

def verify_recipe(path,root,complete=False):
 recipe=read(path)
 if recipe.get('format')!='map.rt.stage3.spatial_campaign.recipe.v1':raise ValueError('wrong recipe format')
 if complete and (not recipe['complete_matrix'] or len(recipe['cases'])!=51):raise ValueError('partial development recipe cannot bind final aggregate gates')
 for rel,digest in recipe['generator_files'].items():
  if sha(root/rel)!=digest:raise ValueError('generation tool changed; prepare a fresh recipe: '+rel)
 for p in recipe['artifacts']+recipe['references']:checked(p)
 frozen={Path(p['path']).name:read(checked(p)) for p in recipe['artifacts']}
 groups=definitions(frozen['physical-plan.json'],frozen.get('subgroup-approval.json'))
 approved=all_cases(groups,supplement_definition(frozen['supplement-approval.json']))
 expected={row['task_id']:row for row in approved}
 if recipe['complete_matrix'] and set(row['task_id'] for row in recipe['cases'])!=set(expected):raise ValueError('complete recipe lost mandatory cases')
 for row in recipe['cases']:
  if row['task_id'] not in expected or row['group']!=expected[row['task_id']]['group'] or row['case']!=expected[row['task_id']]['case']:raise ValueError('recipe case differs from frozen physical definition')
  checked(row['input'])
  if row['medium']:checked(row['medium'])
 if len({c['task_id'] for c in recipe['cases']})!=len(recipe['cases']):raise ValueError('duplicate case IDs')
 return recipe

def paths(run_root,task):
 key=hashlib.sha256(task.encode()).hexdigest()[:20];base=Path(run_root).resolve()
 return dict(run=base/'native'/key,case_report=base/'case_reports'/(key+'.json'),launch=base/'launch_receipts'/(key+'.json'),reference=base/'independent_fields'/(key+'.npz'))

def command(argv,role,timeout):return dict(argv=[str(x) for x in argv],expect=0,role=role,timeout_seconds=timeout)

def independent_case(row):
 c=row['case'];return row['group']!='physical_energy_refinement' and c['family']=='quadratic_manufactured' and (c['ndim']==1 or c['shape'][0]==16)

def binding_bundle(recipe_path,recipe,root,run_root,expected,preset,partial=False):
 if not re.fullmatch('[0-9a-f]{64}',expected):raise ValueError('explicit expected final source SHA256 required')
 if not recipe['complete_matrix'] and not partial:raise ValueError('partial recipe may only be bound with explicit development --allow-partial')
 tool=root/'solver/tools/rt_stage3/spatial_campaign.py';tasks={}
 environment={'MAP_DEPENDENCY_ROOT':recipe.get('dependency_root',str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',root/'build/step2')).resolve())),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'}
 common=['--recipe',str(Path(recipe_path).resolve()),'--run-root',str(Path(run_root).resolve()),'--expected-source',expected,'--source-root',str(root),'--preset',preset]
 for row in recipe['cases']:
  p=paths(run_root,row['task_id']);c=row['case'];static=row['group']!='physical_energy_refinement';launcher=root/'scripts'/('run-rt' if static else 'run');validator=root/'scripts'/('validate-rt' if static else 'validate')
  argv=[launcher,'--preset',preset,'--ndim',c['ndim'],'--ncomp',c['ncomp'],'--ranks',c['ranks'],'--input',row['input']['path'],'--run-dir',p['run']]
  if not static:argv+=['--no-vtk','--diagnostics','every-step']
  audit=[sys.executable,tool,'case-audit',*common,'--task',row['task_id']]
  artifacts=[str(p['case_report']),str(Path(recipe_path).resolve())]
  if row.get('medium'):artifacts.append(row['medium']['path'])
  if static:artifacts.append(str(p['launch']))
  if independent_case(row):artifacts.append(str(p['reference']))
  tasks[row['task_id']]=dict(commands=[command(argv,'launch',14400),command([validator,'--run-dir',p['run']],'validate',3600),command(audit,'validate',7200)],
   input=row['input'],run_summary=str(p['run']/('summary.json' if static else 'run_summary.json')),artifacts=artifacts,
   gate_report=str(p['case_report']),raw_receipt_paths=[str(p['run'])],environment=environment)
  if static:tasks[row['task_id']]['launch_receipt']=str(p['launch'])
 if recipe['complete_matrix']:
  for gate in GATES:
   selected=[r for r in recipe['cases'] if (r['group']=='physical_energy_refinement')==(gate=='physical_energy_refinement')]
   output=Path(run_root).resolve()/'gates'/(gate+'.json')
   known=[pin(recipe_path),*recipe.get('artifacts',[]),*recipe.get('references',[])]
   for r in selected:
    known.append(r['input'])
    if r.get('medium'):known.append(r['medium'])
   tasks['gate:'+gate]=dict(commands=[command([sys.executable,tool,'aggregate',*common,'--gate',gate],'validate',10800)],artifacts=[str(output)],gate_report=str(output),raw_receipts=known,raw_receipt_paths=[str(paths(run_root,r['task_id'])['run']) for r in selected],environment=environment)
 return dict(format='map.rt.stage3.spatial_bindings.v1',status='bound_commands_not_executed',tasks=tasks,recipe=pin(recipe_path),expected_source_sha256=expected,
  complete_matrix=recipe['complete_matrix'],source_root=str(root),run_root=str(Path(run_root).resolve()))

def commands(a):
 root=a.source_root.resolve();recipe=verify_recipe(a.recipe,root)
 bundle=binding_bundle(a.recipe,recipe,root,a.run_root,a.expected_source,a.preset,a.allow_partial)
 if a.output:write_new(a.output,bundle)
 print(json.dumps(bundle))

def runtime_command(summary,input_path,run):
 argv=summary.get('command',[])
 for flag,wanted in [('--input',input_path),('--run-dir',run)]:
  if flag not in argv or Path(argv[argv.index(flag)+1]).resolve()!=Path(wanted).resolve():raise ValueError('runtime command does not belong to newly bound input/run: '+flag)

def provenance(row,run,root,preset,wanted):
 static=row['group']!='physical_energy_refinement';summary=read(run/('summary.json' if static else 'run_summary.json'))
 if summary.get('source_sha256')!=wanted:raise ValueError('raw source is not final expected source')
 runtime_command(summary,row['input']['path'],run)
 c=row['case'];name=preset if (c['ndim'],c['ncomp'])==(2,3) else preset+f"-{c['ndim']}d{c['ncomp']}v"
 build=root/'build/step2'/name;receipt=read(build/'build_parameters.json');binary=build/('map_rt' if static else 'map_solver');key='map_rt_binary_sha256' if static else 'binary_sha256'
 if receipt['source_sha256']!=wanted or receipt[key]!=sha(binary) or summary['binary_sha256']!=sha(binary):raise ValueError('raw executable does not match frozen native build')
 if not static and summary['input_sha256']!=row['input']['sha256']:raise ValueError('runtime energy input mismatch')
 launch=None
 if static:
  native=read(run/'launch.json')
  if native['returncode']!=0 or native['current_source_sha256']!=wanted:raise ValueError('normal static launcher source/status mismatch')
  runtime_command(native,row['input']['path'],run)
  if summary['input_medium_sha256']!=row['medium']['sha256']:raise ValueError('static medium identity mismatch')
  launch=dict(input_sha256=row['input']['sha256'],source_sha256=wanted,binary_sha256=summary['binary_sha256'],command=native['command'],returncode=native['returncode'],normal_launch_receipt=pin(run/'launch.json'),run_summary=pin(run/'summary.json'))
 return summary,receipt,launch

def compare_fields(actual,expected,scale,np):
 actual=np.asarray(actual);expected=np.asarray(expected)
 if actual.shape!=expected.shape:raise ValueError('independent field shape mismatch; broadcasting is prohibited')
 err=np.abs(actual-expected)/scale
 if not np.isfinite(err).all():raise ValueError('nonfinite independent comparison')
 return dict(L1=float(err.mean()),Linf=float(err.max()),elements=int(err.size))

def independent_reference(row,run,recipe,output,np,h5py):
 refs={Path(p['path']).name:checked(p) for p in recipe['references']};c=row['case'];D=c['ndim'];summary=read(run/'summary.json')
 if D==1:
  module=load_module('_approved_D1_reference',refs['reference_1d.py']);reference=module.solve(row['input']['path']);size=c['shape'][0]+2;center_ids=np.arange(1,size-1);oracle=None
 else:
  module=load_module('_approved_scalar_reference',refs['scalar_oracle.py']);oracle=module.ScalarOracle(row['input']['path']);size=oracle.total;center_ids=oracle.center_ids;reference=None
 fields={k:np.empty((24,size)) if k=='I' else np.empty((size,3)) if k=='F' else np.empty(size) for k in ['I','J','F','Qabs','Qface','Qrad']};faces={k:[] for k in ['face_id','face_normal','face_position_cm','Iface','Fface']};seen=np.zeros(size,dtype=int)
 for shard in summary['shards']:
  path=run/shard['file']
  if sha(path)!=shard['sha256']:raise ValueError('raw shard changed')
  with h5py.File(path) as f:
   ids=f['global_node_ids'][:];seen[ids]+=1
   for key in fields:
    if key=='I':fields[key][:,ids]=f[key][:]
    else:fields[key][ids]=f[key][:]
   for key in faces:faces[key].append(f[key][:])
 if not np.all(seen==1):raise ValueError('independent reference node coverage')
 faces={k:np.concatenate(v,axis=1 if k=='Iface' else 0) for k,v in faces.items()}
 if D==1:
  order=np.argsort(faces['face_position_cm'][:,0]);faces['Iface']=faces['Iface'][:,order];faces['Fface']=faces['Fface'][order]
  expected={k:reference[k] for k in ['I','J','F','Qabs','Qface','Qrad','Iface','Fface']};actual={k:fields[k][:,center_ids] if k=='I' else fields[k][center_ids,0] if k=='F' else fields[k][center_ids] for k in fields};actual.update(Iface=faces['Iface'],Fface=faces['Fface']);extras={}
 else:
  oracle.sweep();reference=oracle.faces(faces['face_normal'].astype(int),faces['face_position_cm']);expected={k:reference[k][:,center_ids] if k=='I' else reference[k][center_ids] for k in fields};expected.update(Iface=reference['Iface'],Fface=reference['Fface']);actual={k:fields[k][:,center_ids] if k=='I' else fields[k][center_ids] for k in fields};actual.update(Iface=faces['Iface'],Fface=faces['Fface']);extras={k:compare_fields(fields[k],reference[k],23391973617.67053 if k in ['I','J'] else 4*math.pi*23391973617.67053 if k=='F' else 4*math.pi*23391973617.67053/1e8,np) for k in ['I','J','F','Qabs']}
 B=23391973617.67053;errors={k:compare_fields(actual[k],expected[k],B if k in ['I','J','Iface'] else 4*math.pi*B if k in ['F','Fface'] else 4*math.pi*B/1e8,np) for k in actual}
 output.parent.mkdir(parents=True,exist_ok=True)
 if output.exists():
  with np.load(output,allow_pickle=False) as old:
   if set(old.files)!=set(expected) or any(not np.array_equal(old[k],expected[k]) for k in expected):raise ValueError('retain changed independent reference; choose fresh evidence root')
 else:np.savez(output,**expected)
 return dict(status='pass' if all(v['Linf']<=1e-10 for v in list(errors.values())+list(extras.values())) else 'failure',scaled_errors=errors,all_augmented_extra_checks=extras,tolerance=1e-10,reference_fields=pin(output),reference_code=pin(refs['reference_1d.py' if D==1 else 'scalar_oracle.py']),precision='D1 local Decimal 70 digits then FP64 I/Iface and high-precision moment sums; D2/D3 independent FP64 scalar sweep',scope=dict(ndim=D,N=c['shape'][0],physical_centers=len(center_ids),unique_owner_faces=len(faces['Fface']),angles=24))

def raw_integrity(directory,manifest,case,np,h5py):
 """Check every numeric dataset and every augmented-node/owner-face ID."""
 D=case['ndim'];shape=case['shape'];aug=[n+2 for n in shape]+[1]*(3-D)
 if 'augmented_shape' in manifest and list(manifest['augmented_shape'])!=aug:raise ValueError('raw augmented shape differs from frozen mesh')
 total=math.prod(aug);nodes=np.zeros(total,dtype=np.uint8);faces=np.zeros(D*total,dtype=np.uint8)
 count_faces=0
 for shard in manifest['shards']:
  path=Path(directory)/shard['file']
  if 'sha256' in shard and sha(path)!=shard['sha256']:raise ValueError('raw integrity shard SHA mismatch')
  with h5py.File(path) as f:
   for name in f:
    ds=f[name]
    if not hasattr(ds,'dtype') or ds.dtype.kind not in 'biufc':continue
    if not ds.shape:
     if not np.isfinite(ds[()]).all():raise ValueError('nonfinite raw dataset '+name)
     continue
    per_row=max(1,math.prod(ds.shape[1:])*ds.dtype.itemsize);step=max(1,(16*1024*1024)//per_row)
    for start in range(0,ds.shape[0],step):
     if not np.isfinite(ds[start:start+step]).all():raise ValueError('nonfinite raw dataset '+name)
   ids=f['global_node_ids'][:];fids=f['face_id'][:]
   for values,seen,limit,label in [(ids,nodes,total,'augmented node'),(fids,faces,D*total,'owner face')]:
    if values.dtype.kind not in 'iu' or np.any(values<0) or np.any(values>=limit) or len(np.unique(values))!=len(values) or np.any(seen[values]):raise ValueError('invalid/duplicate '+label+' IDs')
    seen[values]=1
   count_faces+=len(fids)
 if not np.all(nodes):raise ValueError('incomplete augmented node coverage')
 expected=sum((shape[d]+1)*math.prod(shape[k] for k in range(D) if k!=d) for d in range(D))
 if count_faces!=expected:raise ValueError('incomplete owner face coverage')
 return dict(directory=str(directory),augmented_nodes=total,unique_owner_faces=count_faces,all_numeric_datasets_finite=True)


def audit_one(recipe_path,recipe,row,root,run_root,wanted,preset):
 expected_source(root,wanted);p=paths(run_root,row['task_id']);run=p['run']
 summary,build,launch=provenance(row,run,root,preset,wanted);spatial,energy,np,h5py=readers(root)
 if row['group']=='physical_energy_refinement':
  integrity=[raw_integrity(path.parent,read(path),row['case'],np,h5py) for path in sorted(list((run/'radiation_audit').glob('*/stage_*/manifest.json'))+list((run/'radiation_accepted').glob('state_*/manifest.json')))]
  if not integrity:raise ValueError('energy case has no immutable raw RHS/accepted-state audits')
 else:integrity=[raw_integrity(run,summary,row['case'],np,h5py)]
 numerical=(energy.audit if row['group']=='physical_energy_refinement' else spatial.audit)(row['case'],run)
 independent=independent_reference(row,run,recipe,p['reference'],np,h5py) if independent_case(row) else None
 passed=(numerical['algebraic_energy_scaled']<=1e-10 if row['group']=='physical_energy_refinement' else True) and (independent is None or independent['status']=='pass')
 raw_pins=[pin(path) for path in sorted(run.rglob('*')) if path.is_file()]
 expected_source(root,wanted)
 report=dict(status='pass' if passed else 'failure',source_sha256=wanted,task_id=row['task_id'],recipe=pin(recipe_path),input=row['input'],medium=row['medium'],run_summary=pin(run/('run_summary.json' if row['group']=='physical_energy_refinement' else 'summary.json')),binary_sha256=summary['binary_sha256'],build=build,numerical=numerical,raw_integrity=integrity,independent_discrete_reference=independent,newraw_paths=[str(run)],raw_files=raw_pins,normal_validation='Actual normal validator command is separately mandatory and JSON-pass checked by final_qualification; this report does not replace it.')
 if launch is not None:write_new(p['launch'],launch)
 write_new(p['case_report'],report)
 return report

def case_audit(a):
 root=a.source_root.resolve();recipe=verify_recipe(a.recipe,root);row=next((c for c in recipe['cases'] if c['task_id']==a.task),None)
 if row is None:raise ValueError('unknown prepared native case')
 report=audit_one(a.recipe,recipe,row,root,a.run_root,a.expected_source,a.preset);print(json.dumps(report))
 if report['status']!='pass':raise SystemExit(2)

def load_reports(recipe_path,recipe,root,run_root,wanted,groups):
 expected_source(root,wanted);rows=[]
 for row in recipe['cases']:
  if row['group'] not in groups:continue
  p=paths(run_root,row['task_id']);report=read(p['case_report'])
  if (report['status']!='pass' or report['source_sha256']!=wanted or report['task_id']!=row['task_id'] or report['recipe']!=pin(recipe_path) or report['input']!=row['input'] or report['newraw_paths']!=[str(p['run'])]):raise ValueError('numerical case report not from this final source/recipe/run')
  checked(report['run_summary'])
  for artifact in report['raw_files']:checked(artifact)
  if report['independent_discrete_reference'] is not None:
   checked(report['independent_discrete_reference']['reference_fields']);checked(report['independent_discrete_reference']['reference_code'])
  rows.append((row,report))
 return rows

def order_values(values):
 if any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('nonpositive/nonfinite refinement error; cannot infer an order')
 return [math.log(a/b,2) for a,b in zip(values,values[1:])]

def original_space(rows):
 cases=[report['numerical'] for row,report in rows if row['group']=='space_transport'];checks={};strict_failures={};orders={};passed=len(cases)==36
 for D in [1,2,3]:
  mms=sorted([r for r in cases if r['ndim']==D and r['family']=='quadratic_manufactured'],key=lambda r:r['N'])
  if [r['N'] for r in mms]!=[16,32,64,128]:raise ValueError('missing frozen manufactured ladder')
  threshold=1.8 if D==1 else .9
  for field in ['I','J','F','Qabs','Qface','Iface','Fface','Qrad']:
   values=[r['norms'][field]['L1'] for r in mms];o=order_values(values);key=f'D{D}-{field}';orders[key]=o
   original_ok=all(v>=threshold for v in o)
   if not original_ok:strict_failures[key]=o
   if field=='Qrad':continue
   accepted_order=o[1:] if D==1 and field=='Qface' else o
   ok=all(v>=threshold for v in accepted_order) and values[-1]<=.001;passed &=ok
   checks[key]=dict(L1=values,orders=o,original_strict_order_pass=original_ok,pass_gate=ok,approved_exception='D1 Qface first coarse pair only' if D==1 and field=='Qface' else None)
 return passed,dict(component_checks=checks,original_strict_failed_orders_retained=strict_failures,all_original_orders=orders,nonsmooth_cube_errors=[r for r in cases if r['family']!='quadratic_manufactured'])

def limited_mms(rows):
 by_id={row['task_id']:report for row,report in rows};passed=True;checks={}
 for D in [1,2,3]:
  original=sorted([report['numerical'] for row,report in rows if row['group']=='space_transport' and row['case']['family']=='quadratic_manufactured' and row['case']['ndim']==D],key=lambda r:r['N'])
  if [r['N'] for r in original]!=[16,32,64,128]:raise ValueError('missing original MMS fields')
  for r in original:
   if r['N']==16:
    task=f"space_transport:{r['id']}";ref=by_id[task]['independent_discrete_reference']
    if ref is None or ref['status']!='pass':raise ValueError('complete independent N16 discrete solution missing')
  values=[r['norms']['Qrad']['L1'] for r in original]
  checks[f'D{D}-transition']=dict(N=[16,32,64,128],L1=values,orders_retained=order_values(values),finest_pass=values[-1]<=.001,independent_reference_N=16)
  passed &=values[-1]<=.001
 fine=[]
 for N in [256,512,1024]:
  report=by_id[f'MMS_supplement:D1:N{N}'];ref=report['independent_discrete_reference']
  if ref is None or ref['status']!='pass':raise ValueError('independent supplemental field comparison missing')
  fine.append(report['numerical'])
 for field in ['I','J','F','Qabs','Qface','Qrad','Iface','Fface']:
  values=[r['norms'][field]['L1'] for r in fine];o=order_values(values);ok=all(v>=1.8 for v in o) and values[-1]<=.001;passed &=ok
  checks['D1-fine-'+field]=dict(N=[256,512,1024],L1=values,orders=o,pass_gate=ok)
 base=sorted([report['numerical'] for row,report in rows if row['group']=='space_transport' and row['case']['ndim']==1 and row['case']['family']=='quadratic_manufactured'],key=lambda r:r['N'])
 qf=[base[-1]['norms']['Qface']['L1']]+[r['norms']['Qface']['L1'] for r in fine];qfo=order_values(qf);passed &=all(v>=1.8 for v in qfo)
 checks['D1-Qface-N128-onward']=dict(N=[128,256,512,1024],orders=qfo,pass_gate=all(v>=1.8 for v in qfo))
 return passed,dict(checks=checks,component_asymptotic_bound={'epsilon':'h/L=1/N','p':'D1:2; D2/D3:1 for this smooth nonperiodic fixed-chi MMS','inequality':'||e_Qrad|| <= w||e_Qabs|| + beta||e_Qface||','face_derivative_worst_bound':'E_Fface<=C_F epsilon^p implies E_Qface<=2D C_F epsilon^(p-1); exact MMS F is linear so its discrete face divergence is exact.','mixing_bound':'beta<=10000 epsilon^2 at chiL=10,tau_switch=.1; hence E_Qrad<=C_abs epsilon^p+20000D C_F epsilon^(p+1).','scope':'Finite-grid transition order failures are retained; only the user-approved interpretation changes. Independent D2/D3 SC/face verification is complete at N16, not claimed for every larger grid.'})

def aggregate_report(a,recipe):
 root=a.source_root.resolve();gate=a.gate;groups=['physical_energy_refinement'] if gate=='physical_energy_refinement' else ['space_transport','MMS_supplement']
 rows=load_reports(a.recipe,recipe,root,a.run_root,a.expected_source,groups)
 if gate=='physical_energy_refinement':
  spatial,energy,np,h5py=readers(root);numerical=energy.campaign([r['numerical'] for _,r in rows]);passed=numerical['status']=='pass' and len(rows)==12
 elif gate=='space_nonQrad_original':passed,numerical=original_space(rows)
 else:
  component_pass,components=original_space(rows);passed,numerical=limited_mms(rows);passed &=component_pass;numerical['unchanged_component_gates']=components
 expected_source(root,a.expected_source)
 report=dict(status='pass' if passed else 'failure',source_sha256=a.expected_source,gate=gate,recipe=pin(a.recipe),newraw_paths=[str(paths(a.run_root,row['task_id'])['run']) for row,_ in rows],case_reports=[pin(paths(a.run_root,row['task_id'])['case_report']) for row,_ in rows],numerical=numerical,scope='New source-checked raw results only; no development pass or old failure is relabelled as final.')
 write_new(Path(a.run_root).resolve()/'gates'/(gate+'.json'),report)
 return report

def aggregate(a):
 recipe=verify_recipe(a.recipe,a.source_root.resolve(),True);report=aggregate_report(a,recipe);print(json.dumps(report))
 if report['status']!='pass':raise SystemExit(2)

def audit(a):
 recipe=verify_recipe(a.recipe,a.source_root.resolve(),True)
 for row in recipe['cases']:
  report=audit_one(a.recipe,recipe,row,a.source_root.resolve(),a.run_root,a.expected_source,a.preset)
  if report['status']!='pass':raise ValueError('native numerical case failed')
 gates=[]
 for gate in GATES:a.gate=gate;gates.append(aggregate_report(a,recipe))
 report=dict(status='pass' if all(g['status']=='pass' for g in gates) else 'failure',source_sha256=a.expected_source,newraw_paths=sorted({p for g in gates for p in g['newraw_paths']}),gates=gates)
 if a.output:write_new(a.output,report)
 print(json.dumps(report))
 if report['status']!='pass':raise SystemExit(2)

def main():
 parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
 p=sub.add_parser('prepare');p.add_argument('--root',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--approval',type=Path);p.add_argument('--supplement-approval',type=Path,required=True);p.add_argument('--select',nargs='*');p.set_defaults(function=prepare)
 for name,fn in [('commands',commands),('case-audit',case_audit),('aggregate',aggregate),('audit',audit)]:
  p=sub.add_parser(name);p.add_argument('--recipe',type=Path,required=True);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--expected-source',required=True);p.add_argument('--preset',choices=['cpu-serial-debug','cpu-serial-release'],default='cpu-serial-release');p.set_defaults(function=fn)
  if name=='commands':p.add_argument('--output',type=Path);p.add_argument('--allow-partial',action='store_true')
  if name=='case-audit':p.add_argument('--task',required=True)
  if name=='aggregate':p.add_argument('--gate',choices=GATES,required=True)
  if name=='audit':p.add_argument('--output',type=Path)
 for p in sub.choices.values():p.add_argument('--source-root',type=Path,default=DEFAULT_SOURCE)
 a=parser.parse_args()
 try:a.function(a)
 except Exception as error:
  print(json.dumps(dict(status='fail',error=str(error),action=a.action)))
  raise SystemExit(2)

# Exact approved independent-reference payloads follow; preparation materializes
# these readable standalone modules and verifies their original SHA256 values.

REFERENCE_D1_SOURCE = r'''#!/usr/bin/env python3
"""Independent high-precision 1D nonperiodic linear-source SC/face oracle.

Uses frozen input material and incoming angular arrays. No production kernels,
weights implementation, parent reference implementation, or raw solution fields
are imported. Decimal exponential expressions are evaluated at 70 digits.
"""
import json,math,os,sys
from decimal import Decimal,localcontext
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['MAP_DEPENDENCY_ROOT'])/'validation-python'))
import h5py
import numpy as np
PI=math.pi;SIGMA=5.670374419e-5

def d(x):return Decimal.from_float(float(x))
def coeff(t):
 e=(-t).exp();f=(1-e)/t
 return e,f-e,1-f

def solve(input_path):
 input_path=Path(input_path);c=json.loads(input_path.read_text());N=c['shape'][0]
 if c['ndim']!=1 or c.get('periodic_axes')!=[False]:raise ValueError('oracle is explicitly nonperiodic D1')
 with h5py.File(input_path.parent/c['medium_h5']) as f:
  T=f['T'][:].ravel();chi=f['chi'][:].ravel();boundary=f['boundary'][:].reshape(24,N+2)
 a=math.sqrt((5-math.sqrt(10))/15);b=math.sqrt((5+2*math.sqrt(10))/15)
 directions=np.array([[(b if k==axis else a)*(1 if mask&(1<<k) else -1) for k in range(3)] for axis in range(3) for mask in range(8)])
 I=np.zeros((24,N+2));face=np.zeros((24,N+1))
 with localcontext() as context:
  context.prec=70;L=d(c['upper_cm'][0])-d(c['lower_cm'][0]);h=L/N
  x=[Decimal(0)]+[(Decimal(i)+Decimal('.5'))*h for i in range(N)]+[L]
  B=[d(SIGMA)/d(PI)*d(t)**4 for t in T];C=[d(v) for v in chi]
  # Exact expressions, not solver polynomial/Taylor approximations.
  for q,n in enumerate(directions):
   mu=d(n[0]);sign=1 if mu>0 else -1;order=range(1,N+2) if sign>0 else range(N,-1,-1)
   vals=[Decimal(0)]*(N+2);first=0 if sign>0 else N+1;vals[first]=d(boundary[q,first])
   cache={}
   def advance(iu,bu,bt,cu,ct,ds):
    tau=(cu+ct)*ds/2
    if tau not in cache:cache[tau]=coeff(tau)
    at,up,down=cache[tau];return at*iu+up*bu+down*bt
   for i in order:
    j=i-sign;vals[i]=advance(vals[j],B[j],B[i],C[j],C[i],abs(x[i]-x[j])/abs(mu))
   I[q]=[float(v) for v in vals]
   for f in range(N+1):
    if (f==0 and sign>0) or (f==N and sign<0):value=d(boundary[q,0 if f==0 else N+1])
    else:
     up=f if sign>0 else f+1
     targetB=B[0] if f==0 else B[N+1] if f==N else (B[f]+B[f+1])/2
     targetC=C[0] if f==0 else C[N+1] if f==N else (C[f]+C[f+1])/2
     value=advance(vals[up],B[up],targetB,C[up],targetC,h/(2*abs(mu)))
    face[q,f]=float(value)
  # Reduce moments in high precision as well, avoiding cancellation in Fface.
  weight=d(4*PI/24);fourpi=d(4*PI)
  J=[sum(weight*d(I[q,i]) for q in range(24))/fourpi for i in range(1,N+1)]
  Fc=[sum(weight*d(directions[q,0])*d(I[q,i]) for q in range(24)) for i in range(1,N+1)]
  Ff=[sum(weight*d(directions[q,0])*d(face[q,f]) for q in range(24)) for f in range(N+1)]
  qa=[fourpi*C[i]*(J[i-1]-B[i]) for i in range(1,N+1)]
  qf=[-(Ff[i+1]-Ff[i])/h for i in range(N)]
  w=[(-(C[i]*h/Decimal('.1'))**2).exp() for i in range(1,N+1)]
  qr=[w[i]*qa[i]+(1-w[i])*qf[i] for i in range(N)]
 return {'I':I[:,1:-1],'Iface':face,'J':np.array(J,dtype=float),'F':np.array(Fc,dtype=float),
         'Fface':np.array(Ff,dtype=float),'Qabs':np.array(qa,dtype=float),'Qface':np.array(qf,dtype=float),
         'Qrad':np.array(qr,dtype=float),'mixing_w':np.array(w,dtype=float),'angles':directions}

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 fields=solve(a.input);a.output.parent.mkdir(parents=True,exist_ok=True);np.savez(a.output,**fields);print(a.output)
'''

REFERENCE_SCALAR_SOURCE = r'''#!/usr/bin/env python3
"""Independent scalar nonperiodic SC and closest-plane face reconstruction.

Only material/incident input arrays and physical geometry are consumed. No
production stencils, coefficients, intensities, or parent oracle are imported.
"""
import bisect,itertools,json,math,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['MAP_DEPENDENCY_ROOT'])/'validation-python'))
import h5py
import numpy as np
PI=math.pi;SIGMA=5.670374419e-5

def ray_set():
 a=math.sqrt((5-math.sqrt(10))/15);b=math.sqrt((5+2*math.sqrt(10))/15)
 return np.array([[(b if d==axis else a)*(1 if mask&(1<<d) else -1) for d in range(3)] for axis in range(3) for mask in range(8)]),np.full(24,4*PI/24)

def source_weights(t):
 if t==0:return 1.,0.,0.
 e=math.exp(-t);integral=-math.expm1(-t)/t
 return e,integral-e,1-integral

class ScalarOracle:
 def __init__(self,input_path):
  self.input_path=Path(input_path);self.c=json.loads(self.input_path.read_text());self.D=self.c['ndim'];self.shape=self.c['shape'];self.n=[v+2 for v in self.shape];self.total=math.prod(self.n)
  if self.c.get('periodic_axes')!=[False]*self.D:raise ValueError('this oracle explicitly tests only the frozen nonperiodic MMS')
  self.lo=self.c['lower_cm'];self.h=[(b-a)/N for a,b,N in zip(self.lo,self.c['upper_cm'],self.shape)]
  self.axes=[[a]+[a+(i+.5)*h for i in range(N)]+[a+N*h] for a,h,N in zip(self.lo,self.h,self.shape)]
  self.indices=list(itertools.product(*[range(n) for n in self.n]));self.ids={v:self.index(v) for v in self.indices};self.coordinates=np.array([[self.axes[d][v[d]] for d in range(self.D)] for v in sorted(self.indices,key=self.index)])
  with h5py.File(self.input_path.parent/self.c['medium_h5']) as f:
   self.T=f['T'][:].ravel();self.chi=f['chi'][:].ravel();self.incident=f['boundary'][:].reshape(24,self.total)
  self.B=SIGMA/PI*self.T**4;self.rays,self.weights=ray_set();self.I=np.full((24,self.total),np.nan);self.seen=np.zeros(self.total,dtype=bool)
  self.center_ids=np.array([self.index(v) for v in self.indices if all(0<v[d]<self.n[d]-1 for d in range(self.D))]);self.center_ids.sort()
  self.geometry_checks={'stencils':0,'max_weight_sum_error':0.,'minimum_weight':1.,'normal_face_tangential_upstream_count':0}
 def index(self,v):
  value=0;stride=1
  for d in range(self.D):value+=v[d]*stride;stride*=self.n[d]
  return value
 def incoming(self,v,n):
  return any((v[d]==0 and n[d]>0) or (v[d]==self.n[d]-1 and n[d]<0) for d in range(self.D))
 def bracket(self,axis,value):
  grid=self.axes[axis];j=bisect.bisect_left(grid,value);limit=64*np.finfo(float).eps*(grid[-1]-grid[0])
  if j==0:
   if value<grid[0]-limit:raise ValueError('upstream ray left domain')
   return [(0,1.)]
  if j==len(grid):
   if value>grid[-1]+limit:raise ValueError('upstream ray left domain')
   return [(len(grid)-1,1.)]
  if grid[j]==value:return [(j,1.)]
  high=(value-grid[j-1])/(grid[j]-grid[j-1]);return [(j-1,1-high),(j,high)]
 def upstream(self,position,n):
  candidates=[]
  for d in range(self.D):
   if n[d]>0:j=bisect.bisect_left(self.axes[d],position[d])-1
   elif n[d]<0:j=bisect.bisect_right(self.axes[d],position[d])
   else:continue
   if 0<=j<self.n[d]:
    ds=(position[d]-self.axes[d][j])/n[d]
    if ds<=0:raise ValueError('plane is not strictly upstream')
    candidates.append((ds,d,j))
  if not candidates:raise ValueError('no upstream plane')
  # Exact distance ordering, followed by axis index for exact ties only.
  ds,chosen,j=min(candidates);point=[position[d]-n[d]*ds for d in range(self.D)];point[chosen]=self.axes[chosen][j]
  brackets=[[(j,1.)] if d==chosen else self.bracket(d,point[d]) for d in range(self.D)];links=[]
  for choice in itertools.product(*brackets):
   wt=math.prod(z[1] for z in choice)
   if wt:links.append((self.index(tuple(z[0] for z in choice)),wt))
  err=abs(sum(w for _,w in links)-1);self.geometry_checks['stencils']+=1;self.geometry_checks['max_weight_sum_error']=max(self.geometry_checks['max_weight_sum_error'],err);self.geometry_checks['minimum_weight']=min(self.geometry_checks['minimum_weight'],min(w for _,w in links))
  if err>1e-13 or any(w<0 for _,w in links):raise ValueError('nonconvex independent interpolation')
  return ds,chosen,links
 def formal(self,q,ds,links,Btarget,ctarget):
  if not all(self.seen[i] for i,_ in links):raise ValueError('independent sweep is not topological')
  iu=sum(w*self.I[q,i] for i,w in links);bu=sum(w*self.B[i] for i,w in links);cu=sum(w*self.chi[i] for i,w in links);tau=.5*(cu+ctarget)*ds
  at,up,down=source_weights(tau);return at*iu+up*bu+down*Btarget
 def sweep(self):
  for q,n in enumerate(self.rays):
   self.seen[:]=False
   for v in self.indices:
    if self.incoming(v,n):
     i=self.index(v);self.I[q,i]=self.incident[q,i];self.seen[i]=True
   order=sorted(self.indices,key=lambda v:(sum((1 if n[d]>0 else -1)*v[d] for d in range(self.D)),self.index(v)))
   for v in order:
    i=self.index(v)
    if self.seen[i]:continue
    ds,axis,links=self.upstream(self.coordinates[i],n);self.I[q,i]=self.formal(q,ds,links,self.B[i],self.chi[i]);self.seen[i]=True
   if not np.isfinite(self.I[q]).all():raise ValueError('incomplete independent intensity')
  self.J=np.zeros(self.total);self.F=np.zeros((self.total,3))
  for q,n in enumerate(self.rays):self.J+=self.weights[q]*self.I[q]/(4*PI);self.F+=self.weights[q]*self.I[q,:,None]*n
  return self
 def face_key(self,normal,position):
  f=round((position[normal]-self.lo[normal])/self.h[normal]);v=[]
  if not 0<=f<=self.shape[normal]:raise ValueError('face outside mesh')
  for d in range(self.D):
   if d==normal:v.append(f)
   else:
    j=round((position[d]-self.lo[d])/self.h[d]+.5)
    if not 1<=j<=self.shape[d]:raise ValueError('face tangent is not a material center')
    v.append(j)
  expected=[self.lo[d]+(v[d] if d==normal else v[d]-.5)*self.h[d] for d in range(self.D)]
  if max(abs(expected[d]-position[d]) for d in range(self.D))>1e-13*max(self.h):raise ValueError('face coordinate mismatch')
  return (normal,tuple(v))
 def faces(self,normals,positions):
  nf=len(normals);faceI=np.zeros((24,nf));keys=[self.face_key(int(a),p) for a,p in zip(normals,positions)]
  if len(set(keys))!=nf:raise ValueError('duplicate physical face')
  expected=sum((self.shape[d]+1)*math.prod(self.shape[k] for k in range(self.D) if k!=d) for d in range(self.D))
  if nf!=expected:raise ValueError('face coverage incomplete')
  for f,(normal,loc) in enumerate(keys):
   normal_index=loc[normal];boundary=normal_index in [0,self.shape[normal]];target=list(loc)
   if boundary:target[normal]=0 if normal_index==0 else self.n[normal]-1;Btarget=self.B[self.index(tuple(target))];ctarget=self.chi[self.index(tuple(target))]
   else:
    low=list(loc);high=list(loc);high[normal]+=1;Btarget=.5*(self.B[self.index(tuple(low))]+self.B[self.index(tuple(high))]);ctarget=.5*(self.chi[self.index(tuple(low))]+self.chi[self.index(tuple(high))])
   for q,n in enumerate(self.rays):
    incoming=boundary and ((normal_index==0 and n[normal]>0) or (normal_index==self.shape[normal] and n[normal]<0))
    if incoming:faceI[q,f]=self.incident[q,self.index(tuple(target))]
    else:
     self.seen[:]=True;ds,axis,links=self.upstream(positions[f,:self.D],n)
     if axis!=normal:self.geometry_checks['normal_face_tangential_upstream_count']+=1
     faceI[q,f]=self.formal(q,ds,links,Btarget,ctarget)
  Fface=np.zeros(nf)
  for q,n in enumerate(self.rays):Fface+=self.weights[q]*n[normals]*faceI[q]
  lookup={k:Fface[i] for i,k in enumerate(keys)};Qface=np.zeros(self.total)
  for i in self.center_ids:
   v=next_v=None
   # Decode x-fast global center ID independently of output face IDs.
   left=int(i);v=[]
   for width in self.n:v.append(left%width);left//=width
   for d in range(self.D):
    low=v.copy();low[d]-=1;Qface[i]-=(lookup[(d,tuple(v))]-lookup[(d,tuple(low))])/self.h[d]
  Qabs=4*PI*self.chi*(self.J-self.B);z=(self.chi*max(self.h)/.1)**2;w=np.exp(-z);beta=-np.expm1(-z);Qrad=w*Qabs+beta*Qface
  return dict(I=self.I,J=self.J,F=self.F,Qabs=Qabs,Qface=Qface,mixing_w=w,Qrad=Qrad,Iface=faceI,Fface=Fface,geometry_checks=self.geometry_checks)
'''

if __name__=='__main__':main()
