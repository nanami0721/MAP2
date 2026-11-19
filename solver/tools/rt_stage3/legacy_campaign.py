#!/usr/bin/env python3
"""Normal-entry legacy regression and genuine schema3/4 restore adapters.

Only new final-source native output is accepted. Schema3 fixtures are explicitly
labelled compatible projections of a new ideal/default-unit native checkpoint;
root and embedded HDF metadata and every shard checksum are updated together.
This is not a historical-source bitwise baseline claim.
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
import shutil
import signal
import subprocess
import sys
from spatial_campaign import read,sha,pin,checked,write_new,source_sha,expected_source,load_module

ROOT=Path(__file__).resolve().parents[3]
DVS=[(1,1),(1,2),(1,3),(2,2),(2,3),(3,3)]
SUITES=['EOS','MHD','static_RT','radiation_off_legacy']
CLOCK_KEYS=['time','dt','nstep','rejected','retries','next_event']
EOS_KEYS=['eos','unit_density','unit_length','unit_velocity','eos_table_sha256','eos_atomic_sha256','eos_abundance_sha256','eos_energy_zero']


def libraries(root):
 deps=Path(os.environ.get('MAP_DEPENDENCY_ROOT',root/'build/step2')).resolve();os.environ.setdefault('MAP_DEPENDENCY_ROOT',str(deps));sys.path.insert(0,str(deps/'validation-python'));sys.path.insert(0,str(root/'scripts'))
 import numpy as np
 import h5py
 nd=load_module('_legacy_nd_metrics',root/'scripts/nd_metrics.py')
 return np,h5py,nd

def config(path):
 return dict(line.split('=',1) for line in (x.strip() for x in Path(path).read_text().splitlines()) if line and not line.startswith('#'))

def ini_changes(text,changes):
 remaining=dict(changes);out=[]
 for raw in text.splitlines():
  key=raw.split('=',1)[0].strip() if '=' in raw and not raw.lstrip().startswith('#') else None
  if key in remaining:out.append(key+'='+str(remaining.pop(key)))
  else:out.append(raw)
 out.extend(k+'='+str(v) for k,v in remaining.items());return '\n'.join(out)+'\n'

def option(argv,key):return argv[argv.index(key)+1]
def build_dir(root,preset,D,V):return root/'build/step2'/(preset if (D,V)==(2,3) else f'{preset}-{D}d{V}v')
def key(value):return hashlib.sha256(value.encode()).hexdigest()[:20]

def loc(run_root,ident):
 base=Path(run_root).resolve();return dict(run=base/'native'/key(ident),receipt=base/'launch_receipts'/(key(ident)+'.json'))

def schema_paths(run_root,schema):
 base=Path(run_root).resolve()/f'schema{schema}'
 return dict(base=base/'base',zero=base/'zero-step',continuation=base/'continuation',reject=base/'RT-enabled-rejected',fixture=base/'compatible-checkpoint',receipt=base/'fixture-receipt.json',stop_input=base/'generated-stop.ini',root=base)

def materialize(source,target,expected,eos_override,data):
 if sha(source)!=expected:raise ValueError('original frozen regression input changed: '+str(source))
 target.parent.mkdir(parents=True,exist_ok=True)
 if source.suffix=='.json':
  c=read(source);medium=(source.parent/c['medium_h5']).resolve();data[str(medium)]=pin(medium);c['medium_h5']=str(medium);target.write_text(json.dumps(c,indent=2)+'\n')
 else:
  text=source.read_text();c=config(source)
  if c.get('radiation','off')!='off':raise ValueError('legacy input unexpectedly enables radiation')
  if 'eos_table' in c:
   table=Path(eos_override).resolve() if eos_override else (source.parent/c['eos_table']).resolve()
   if not table.is_file() or sha(table)!=c['eos_table_sha256']:raise ValueError('legacy EOS data identity mismatch')
   data[str(table)]=pin(table);text=ini_changes(text,{'eos_table':str(table)})
  target.write_text(text)
 return pin(target)

def prepare(a):
 root=a.source_root.resolve();dest=a.root.resolve()
 if dest.exists():raise FileExistsError('fresh legacy preparation root required')
 plan=read(a.regression_plan);oldroot=Path(plan['builds'][0]['command'][0]).parents[1]
 if len(plan['builds'])!=12 or len(plan['normal_entry'])!=48 or len(plan['extra_normal_cases'])!=18:raise ValueError('old reviewed regression scope changed')
 dest.mkdir(parents=True);frozen=dest/'frozen-plan.json';frozen.write_bytes(a.regression_plan.read_bytes());data={};cases=[]
 for entry in plan['normal_entry']+plan['extra_normal_cases']:
  ident=entry['id'];argv=entry['command'];D=int(option(argv,'--ndim'));V=int(option(argv,'--ncomp'));preset=option(argv,'--preset');ranks=int(option(argv,'--ranks'))
  original=Path(entry['input']);relative=original.relative_to(oldroot);source=root/relative
  suite='static_RT' if ident.endswith('-static-rt-v1') else 'MHD' if ident.endswith('-nd-mhd') or '-solar2d-' in ident else 'EOS'
  if (D,V) not in DVS or preset not in ['cpu-serial-debug','cpu-serial-release']:raise ValueError('unqualified legacy build target')
  if source.suffix=='.json':
   medium=(source.parent/read(source)['medium_h5']).resolve()
   if sha(medium)!=entry['medium_sha256']:raise ValueError('original frozen RT medium changed')
  input_pin=materialize(source,dest/'inputs'/(ident+source.suffix),entry['input_sha256'],a.eos_table,data)
  cases.append(dict(id=ident,suite=suite,ndim=D,ncomp=V,preset=preset,ranks=ranks,input=input_pin,origin_relative=str(relative),origin_sha256=entry['input_sha256'],restart_qualified='restart' in entry))
 counts={s:sum(c['suite']==s for c in cases) for s in SUITES[:3]}
 if counts!={'EOS':30,'MHD':24,'static_RT':12} or sum(c['restart_qualified'] for c in cases)!=24:raise ValueError('legacy suite coverage mismatch')
 controls={}
 for schema,relative in [(3,'solver/inputs/nd/entropy-1d1v.ini'),(4,'solver/inputs/eos/solar_free_energy/solar_free_energy_table-entropy-1d1v.ini')]:
  source=root/relative;expected=next(c['origin_sha256'] for c in cases if c['origin_relative']==relative);base=dest/f'inputs/schema{schema}-base-off.ini';base_pin=materialize(source,base,expected,a.eos_table,data);enabled=dest/f'inputs/schema{schema}-RT-enabled.ini';enabled.write_text(ini_changes(base.read_text(),{'radiation':'gray_lte','radiation_mode':'coupled','radiation_mu':.6,'opacity_model':'constant','opacity_kappa':1,'radiation_audit':'none'}))
  controls[str(schema)]=dict(base_input=base_pin,enabled_input=pin(enabled),origin_relative=relative,origin_sha256=expected,fixture_scope='explicit compatibility projection of a newly generated native checkpoint; not a historical archive')
 recipe=dict(format='map.rt.stage3.legacy_recipe.v1',status='prepared_commands_no_native_pass',source_root_at_preparation=str(root),generator_sha256=sha(Path(__file__)),regression_plan=pin(frozen),dependency_root=str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',root/'build/step2')).resolve()),cases=cases,data=list(data.values()),schema_controls=controls,scope='Existing final-source normal-entry EOS/MHD/static RT plus radiation-off continuations and schema3/4 restores. No protected baseline source is built or edited; no cross-source bitwise comparison claimed.')
 write_new(dest/'recipe.json',recipe);print(json.dumps(dict(status='prepared',recipe=str(dest/'recipe.json'),native_cases=len(cases),restart_cases=24,contracts=[3,4])))

def verify_recipe(path,root):
 r=read(path)
 if r['format']!='map.rt.stage3.legacy_recipe.v1' or sha(Path(__file__))!=r['generator_sha256'] or sha(root/'solver/tools/rt_stage3/legacy_campaign.py')!=r['generator_sha256']:raise ValueError('legacy generator/source-root changed; prepare fresh recipe')
 plan=read(checked(r['regression_plan']));oldroot=Path(plan['builds'][0]['command'][0]).parents[1]
 expected={e['id']:e for e in plan['normal_entry']+plan['extra_normal_cases']}
 if set(c['id'] for c in r['cases'])!=set(expected):raise ValueError('legacy recipe lost frozen input coverage')
 for c in r['cases']:
  entry=expected[c['id']];argv=entry['command'];suite='static_RT' if c['id'].endswith('-static-rt-v1') else 'MHD' if c['id'].endswith('-nd-mhd') or '-solar2d-' in c['id'] else 'EOS'
  if (c['ndim'],c['ncomp'],c['preset'],c['ranks'],c['suite'],c['restart_qualified'])!=(int(option(argv,'--ndim')),int(option(argv,'--ncomp')),option(argv,'--preset'),int(option(argv,'--ranks')),suite,'restart' in entry) or c['origin_relative']!=str(Path(entry['input']).relative_to(oldroot)) or c['origin_sha256']!=entry['input_sha256']:raise ValueError('legacy recipe changes frozen case definition')
  checked(c['input'])
  original=root/c['origin_relative']
  if sha(original)!=c['origin_sha256']:raise ValueError('frozen source input changed')
  if original.suffix=='.json':
   old=read(original);new=read(c['input']['path']);locator=new.pop('medium_h5');old.pop('medium_h5')
   if old!=new or sha(locator)!=entry['medium_sha256']:raise ValueError('materialized RT case changed')
  else:
   old=config(original);new=config(c['input']['path'])
   if 'eos_table' in old:
    old.pop('eos_table');locator=new.pop('eos_table')
    if sha(locator)!=old['eos_table_sha256']:raise ValueError('materialized EOS data changed')
   if old!=new:raise ValueError('materialized legacy physical input changed')
 for p in r['data']:checked(p)
 for control in r['schema_controls'].values():
  checked(control['base_input']);checked(control['enabled_input'])
  if sha(root/control['origin_relative'])!=control['origin_sha256']:raise ValueError('legacy control source input changed')
  expected_on=ini_changes(Path(control['base_input']['path']).read_text(),{'radiation':'gray_lte','radiation_mode':'coupled','radiation_mu':.6,'opacity_model':'constant','opacity_kappa':1,'radiation_audit':'none'})
  if hashlib.sha256(expected_on.encode()).hexdigest()!=control['enabled_input']['sha256']:raise ValueError('RT-on control changes unapproved non-radiation parameters')
 if len(r['cases'])!=66 or len({c['id'] for c in r['cases']})!=66:raise ValueError('missing legacy input scope')
 return r

def checkpoint(run):
 choices=[p for p in sorted(Path(run).glob('event_*/manifest.json')) if read(p).get('kind')=='checkpoint']
 if not choices:raise ValueError('normal source run has no scheduled checkpoint')
 return choices[0]

def runtime_input_command(summary,input_path,run):
 argv=summary['command']
 for flag,wanted in [('--input',input_path),('--run-dir',run)]:
  if flag not in argv or Path(argv[argv.index(flag)+1]).resolve()!=Path(wanted).resolve():raise ValueError('old input/run cannot be relabelled as new legacy output')

def native_identity(root,case,run,input_pin,wanted,static=False):
 s=read(Path(run)/('summary.json' if static else 'run_summary.json'))
 if s['source_sha256']!=wanted:raise ValueError('legacy native source mismatch')
 runtime_input_command(s,input_pin['path'],run)
 build=build_dir(root,case['preset'],case['ndim'],case['ncomp']);b=read(build/'build_parameters.json');binary=build/('map_rt' if static else 'map_solver');name='map_rt_binary_sha256' if static else 'binary_sha256'
 if b['source_sha256']!=wanted or b[name]!=sha(binary) or s['binary_sha256']!=sha(binary):raise ValueError('legacy native build/binary mismatch')
 if not static and s['input_sha256']!=input_pin['sha256']:raise ValueError('legacy native input mismatch')
 if static:
  launch=read(Path(run)/'launch.json')
  if launch['current_source_sha256']!=wanted or launch['returncode']!=0:raise ValueError('legacy static launcher mismatch')
 else:
  if (Path(run)/'current-source.sha256').read_text().strip()!=wanted:raise ValueError('legacy normal launcher source mismatch')
 return s

def launch_spec(recipe,ident,run_root):
 if ident.startswith('schema'):
  match=re.fullmatch(r'schema([34]):(base|zero|continuation|reject)',ident)
  if not match:raise ValueError('unknown schema launch')
  schema=int(match[1]);mode=match[2];p=schema_paths(run_root,schema);case=dict(id=ident,ndim=1,ncomp=1,preset='cpu-serial-release',ranks=1 if mode=='base' else 2,suite='schema');input_pin=recipe['schema_controls'][str(schema)]['enabled_input'] if mode=='reject' else recipe['schema_controls'][str(schema)]['base_input'];extra=[]
  if mode!='base':
   receipt=read(p['receipt']);checked(receipt['fixture_manifest'])
   if mode=='zero':input_pin=receipt['stop_input'];checked(input_pin)
   extra=['--restart',str(p['fixture']/'manifest.json')]
  return case,input_pin,p[mode],p['root']/('launch-'+mode+'.json'),extra
 restart=ident.startswith('restart:');name=ident[len('restart:'):] if restart else ident;case=next((c for c in recipe['cases'] if c['id']==name),None)
 if case is None:raise ValueError('unknown legacy native case')
 p=loc(run_root,ident);extra=[]
 if restart:
  if not case['restart_qualified']:raise ValueError('no frozen restart control for this case')
  case=dict(case,ranks=2);extra=['--restart',str(checkpoint(loc(run_root,name)['run']))]
 return case,case['input'],p['run'],p['receipt'],extra

def native_argv(root,case,input_pin,run,extra):
 static=case['suite']=='static_RT';argv=[str(root/'scripts'/('run-rt' if static else 'run')),'--preset',case['preset'],'--ndim',str(case['ndim']),'--ncomp',str(case['ncomp']),'--ranks',str(case['ranks']),'--input',input_pin['path'],'--run-dir',str(run)]
 if not static:argv+=['--no-vtk','--diagnostics','every-step']
 return argv+extra

def launch(a):
 root=a.source_root.resolve();r=verify_recipe(a.recipe,root);expected_source(root,a.expected_source);case,inp,run,receipt,extra=launch_spec(r,a.case,a.run_root);checked(inp)
 if run.exists() or receipt.exists():raise FileExistsError('retain old native attempt; fresh legacy run root required')
 build=build_dir(root,case['preset'],case['ndim'],case['ncomp']);b=read(build/'build_parameters.json');binary=build/('map_rt' if case['suite']=='static_RT' else 'map_solver');bk='map_rt_binary_sha256' if case['suite']=='static_RT' else 'binary_sha256'
 if b['source_sha256']!=a.expected_source or b[bk]!=sha(binary):raise ValueError('legacy launch needs final-source native build')
 argv=native_argv(root,case,inp,run,extra);timed_out=False
 proc=subprocess.Popen(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
 try:stdout,stderr=proc.communicate(timeout=1800);code=proc.returncode
 except subprocess.TimeoutExpired:
  timed_out=True;os.killpg(proc.pid,signal.SIGTERM)
  try:stdout,stderr=proc.communicate(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);stdout,stderr=proc.communicate()
  code=124
 row=dict(status='native_exit_recorded',source_sha256=a.expected_source,recipe=pin(a.recipe),id=a.case,input=inp,native_command=argv,native_returncode=code,timed_out=timed_out,stdout=stdout,stderr=stderr,binary_sha256=sha(binary),run_directory=str(run))
 write_new(receipt,row);expected_source(root,a.expected_source);print(json.dumps(row));raise SystemExit(code)

def launch_identity(recipe_path,recipe,ident,root,run_root,wanted,exit_code=0):
 case,inp,run,path,extra=launch_spec(recipe,ident,run_root);row=read(path)
 binary=build_dir(root,case['preset'],case['ndim'],case['ncomp'])/('map_rt' if case['suite']=='static_RT' else 'map_solver')
 if (row['source_sha256']!=wanted or row['recipe']!=pin(recipe_path) or row['id']!=ident or row['input']!=inp or
     row['native_command']!=native_argv(root,case,inp,run,extra) or row['native_returncode']!=exit_code or row['timed_out'] or
     row['binary_sha256']!=sha(binary) or row['run_directory']!=str(run)):
  raise ValueError('actual normal-entry launch receipt mismatch')
 return row


def no_radiation(run,np,h5py):
 s=read(Path(run)/'run_summary.json')
 if s.get('schema_version') not in [3,4] or 'radiation' in s['config'] or s.get('radiation_performance_by_rank') is not None or s.get('radiation_cumulative_budget') is not None or s.get('radiation_source_budget_solver',0)!=0:raise ValueError('legacy radiation-off semantics changed')
 if any((Path(run)/x).exists() for x in ['radiation_steps.jsonl','radiation_audit','radiation_accepted']):raise ValueError('radiation-off run evaluated/wrote radiation')
 for p in list(Path(run).glob('event_*/manifest.json'))+list(Path(run).glob('snapshot_final/manifest.json')):
  m=read(p)
  if m['schema_version'] not in [3,4] or 'radiation' in m['config'] or 'radiation_identity_sha256' in m:raise ValueError('legacy event carries radiation identity')
  for sh in m['shards']:
   with h5py.File(p.parent/sh['file']) as f:
    if 'radiation_diagnostics' in f:raise ValueError('legacy event carries radiation fields')
 return dict(status='pass',schema=s['schema_version'],radiation_RHS_absent=True)

def all_fields(manifest,np,h5py):
 m=read(manifest);c=m['config'];shape=list(c['global_shape']);block=list(c['block_shape']);nb=[shape[d]//block[d] for d in range(3)];arrays={};seen_blocks=set();names=None
 for sh in m['shards']:
  path=Path(manifest).parent/sh['file']
  if sha(path)!=sh['sha256']:raise ValueError('checkpoint field shard checksum mismatch')
  with h5py.File(path) as f:
   embedded=read_metadata(f)
   if embedded!={k:v for k,v in m.items() if k!='shards'}:raise ValueError('root/embedded checkpoint metadata mismatch')
   current={k for k in f if k not in ['metadata','block_ids'] and f[k].dtype.kind in 'biufc'}
   if names is None:names=current
   if current!=names:raise ValueError('checkpoint numerical dataset names differ')
   ids=f['block_ids'][:].tolist()
   if ids!=sh['block_ids'] or len(set(ids))!=len(ids) or any(type(i) is not int or not 0<=i<math.prod(nb) or i in seen_blocks for i in ids):raise ValueError('checkpoint block identity/uniqueness mismatch')
   seen_blocks.update(ids)
   for name in names:
    raw=f[name][:]
    if raw.shape[0]!=len(ids) or raw.ndim not in [4,5] or not np.isfinite(raw).all():raise ValueError('illegal raw numerical field '+name)
    axis='xyz'.find(name[1]) if name in ['BxFace','ByFace','BzFace'] else -1;gn=shape.copy();local=block.copy()
    if axis>=0:gn[axis]+=1;local[axis]+=1
    prefix=raw.shape[1:-3]
    if list(raw.shape[-3:])!=list(reversed(local)):raise ValueError('raw field block shape mismatch')
    if name not in arrays:arrays[name]=np.full(prefix+tuple(reversed(gn)),np.nan)
    for slot,bid in enumerate(ids):
     x=bid%nb[0]*block[0];y=bid//nb[0]%nb[1]*block[1];z=bid//(nb[0]*nb[1])*block[2]
     dest=arrays[name][(...,slice(z,z+local[2]),slice(y,y+local[1]),slice(x,x+local[0]))];mask=np.isfinite(dest)
     if not np.array_equal(dest[mask],raw[slot][mask]):raise ValueError('conflicting shared numerical field')
     dest[:]=raw[slot]
 if len(seen_blocks)!=math.prod(nb) or not arrays or any(not np.isfinite(a).all() for a in arrays.values()):raise ValueError('incomplete canonical field coverage')
 return m,arrays

def read_metadata(file):return json.loads(bytes(file['metadata'][:]))

def compare_fields(left,right,np,bitwise=False):
 if set(left)!=set(right):raise ValueError('full numerical field names differ')
 report={}
 for name,a in left.items():
  b=right[name]
  if a.shape!=b.shape:raise ValueError('full numerical field shape mismatch')
  prefix=a.shape[:-3];indices=list(np.ndindex(prefix)) if prefix else [()];errors=[]
  for idx in indices:
   x=a[idx] if idx else a;y=b[idx] if idx else b;delta=float(np.max(abs(x-y)));scale=max(float(np.max(abs(x))),float(np.max(abs(y))));errors.append(delta/scale if scale else (0. if delta==0 else float('inf')))
  same=np.array_equal(a,b);error=max(errors)
  if (bitwise and not same) or error>3e-11:raise ValueError('actual raw field comparison failed: '+name)
  report[name]=dict(shape=list(a.shape),bitwise_equal=same,max_scaled_difference=error)
 return report

def compare_clock(a,b,bitwise=False):
 out={}
 for k in CLOCK_KEYS:
  x=a[k];y=b[k]
  if k in ['nstep','rejected','retries','next_event']:
   if type(x) is not int or type(y) is not int or x!=y:raise ValueError('restored clock integer differs: '+k)
  elif not math.isfinite(x) or not math.isfinite(y) or (x!=y if bitwise else not math.isclose(x,y,rel_tol=3e-13,abs_tol=2e-14)):raise ValueError('restored clock float differs: '+k)
  out[k]=dict(reference=x,actual=y)
 return out

def last_manifest(run):
 events=sorted(Path(run).glob('event_*/manifest.json'));events+=list(Path(run).glob('snapshot_final/manifest.json'))
 if not events:raise ValueError('no actual committed output')
 return events[-1]

def normal_validate(root,run,static=False,reference=None,initial=None):
 argv=[str(root/'scripts'/('validate-rt' if static else 'validate')),'--run-dir',str(run)]
 if reference is not None:argv+=['--suite','restart','--reference',str(reference),'--initial-manifest',str(initial)]
 p=subprocess.run(argv,text=True,capture_output=True,timeout=1800)
 try:report=json.loads(p.stdout)
 except Exception as e:raise ValueError('normal validator did not return JSON') from e
 if p.returncode or report.get('status')!='pass':raise ValueError('normal numerical validator failed: '+p.stdout)
 return dict(command=argv,result=report)

def fixture(a):
 root=a.source_root.resolve();r=verify_recipe(a.recipe,root);expected_source(root,a.expected_source);np,h5py,nd=libraries(root);s=a.schema;p=schema_paths(a.run_root,s);control=dict(ndim=1,ncomp=1,preset='cpu-serial-release');native_identity(root,control,p['base'],r['schema_controls'][str(s)]['base_input'],a.expected_source);original=checkpoint(p['base']);launch_identity(a.recipe,r,f'schema{s}:base',root,a.run_root,a.expected_source)
 receipt=convert_fixture(original,p['fixture'],s,a.expected_source,np,h5py)
 stop=p['stop_input'];stop.write_text(ini_changes(Path(r['schema_controls'][str(s)]['base_input']['path']).read_text(),{'max_steps':receipt['clock']['nstep']}));receipt.update(stop_input=pin(stop),source_sha256=a.expected_source,recipe=pin(a.recipe));write_new(p['receipt'],receipt);expected_source(root,a.expected_source);print(json.dumps(dict(status='fixture_prepared',schema=s,source_sha256=a.expected_source,receipt=str(p['receipt']))))

def convert_fixture(source,dest,schema,wanted,np,h5py):
 source=Path(source).resolve();dest=Path(dest).resolve();m=read(source)
 if dest.exists():raise FileExistsError('retain prior fixture')
 if schema not in [3,4] or m['schema_version']!=4 or m['kind']!='checkpoint' or m['source_sha256']!=wanted or 'radiation' in m['config']:raise ValueError('requires a new final-source radiation-off native schema4 checkpoint')
 if schema==3 and (m['config'].get('eos','ideal_gas')!='ideal_gas' or any(m['config'].get(k,1)!=1 for k in ['unit_density','unit_length','unit_velocity'])):raise ValueError('schema3 compatibility fixture requires ideal/default-unit native data')
 if schema==4 and any(k not in m['config'] for k in EOS_KEYS):raise ValueError('schema4 fixture must retain its complete original EOS identity')
 old,fields_before=all_fields(source,np,h5py);converted=copy.deepcopy(m);converted['schema_version']=schema
 if schema==3:
  for k in EOS_KEYS:converted['config'].pop(k,None)
 converted['compatibility_fixture']=dict(kind=f'explicit_native4_to_compatible_schema{schema}',source_manifest=pin(source),numeric_fields_unchanged=True,historical_archive=False)
 embedded={k:v for k,v in converted.items() if k!='shards'};text=json.dumps(embedded,sort_keys=True,separators=(',',':')).encode();dest.mkdir(parents=True)
 for sh in converted['shards']:
  rel=Path(sh['file'])
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('unsafe fixture shard locator')
  target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source.parent/rel,target)
  with h5py.File(target,'r+') as f:
   del f['metadata'];f.create_dataset('metadata',data=np.frombuffer(text,dtype='u1'))
  sh['sha256']=sha(target)
 write_new(dest/'manifest.json',converted);new,fields_after=all_fields(dest/'manifest.json',np,h5py);comparison=compare_fields(fields_before,fields_after,np,True);compare_clock(old['clock'],new['clock'],True)
 return dict(status='fixture_prepared_not_yet_restored',fixture_manifest=pin(dest/'manifest.json'),original_manifest=pin(source),schema=schema,clock=new['clock'],numeric_copy_check=comparison,all_fixture_files=[pin(p) for p in sorted(dest.rglob('*')) if p.is_file()])

def audit_suite(a):
 root=a.source_root.resolve();r=verify_recipe(a.recipe,root);expected_source(root,a.expected_source);np,h5py,nd=libraries(root);rows=[];raw=[]
 if a.suite=='radiation_off_legacy':
  cases=[c for c in r['cases'] if c['restart_qualified']]
  for c in cases:
   original=loc(a.run_root,c['id']);restart=loc(a.run_root,'restart:'+c['id']);launch_identity(a.recipe,r,c['id'],root,a.run_root,a.expected_source);launch_identity(a.recipe,r,'restart:'+c['id'],root,a.run_root,a.expected_source);native_identity(root,c,original['run'],c['input'],a.expected_source);native_identity(root,c,restart['run'],c['input'],a.expected_source);no_radiation(original['run'],np,h5py);no_radiation(restart['run'],np,h5py);cp=checkpoint(original['run']);validation=normal_validate(root,restart['run'],reference=original['run'],initial=cp);left,fields=all_fields(last_manifest(original['run']),np,h5py);right,actual=all_fields(last_manifest(restart['run']),np,h5py);rows.append(dict(id=c['id'],validation=validation,fields=compare_fields(fields,actual,np),clock=compare_clock(left['clock'],right['clock'])));raw+=[str(original['run']),str(restart['run']),str(original['receipt']),str(restart['receipt'])]
  if len(rows)!=24:raise ValueError('missing all-six-build/EOS restart coverage')
 else:
  for c in r['cases']:
   if c['suite']!=a.suite:continue
   p=loc(a.run_root,c['id']);launch_identity(a.recipe,r,c['id'],root,a.run_root,a.expected_source);s=native_identity(root,c,p['run'],c['input'],a.expected_source,a.suite=='static_RT');validation=normal_validate(root,p['run'],a.suite=='static_RT');off=None if a.suite=='static_RT' else no_radiation(p['run'],np,h5py);rows.append(dict(id=c['id'],source_sha256=s['source_sha256'],binary_sha256=s['binary_sha256'],input=c['input'],validation=validation,radiation_off=off));raw+=[str(p['run']),str(p['receipt'])]
  if len(rows)!={'EOS':30,'MHD':24,'static_RT':12}[a.suite]:raise ValueError('missing normal-entry legacy coverage')
 expected_source(root,a.expected_source);report=dict(status='pass',source_sha256=a.expected_source,suite=a.suite,recipe=pin(a.recipe),cases=rows,newraw_paths=raw,cross_source_baseline_comparison=False,scope='Actual final-source normal-entry regression/legacy semantics, not a claim of old-source bitwise baseline equality.');write_new(Path(a.run_root)/'reports'/(a.suite+'.json'),report);print(json.dumps(report))

def audit_schema(a):
 root=a.source_root.resolve();r=verify_recipe(a.recipe,root);expected_source(root,a.expected_source);np,h5py,nd=libraries(root);p=schema_paths(a.run_root,a.schema);receipt=read(p['receipt'])
 if receipt['source_sha256']!=a.expected_source or receipt['recipe']!=pin(a.recipe):raise ValueError('schema fixture source/recipe mismatch')
 for artifact in receipt['all_fixture_files']+[receipt['stop_input']]:checked(artifact)
 case=dict(ndim=1,ncomp=1,preset='cpu-serial-release');base=r['schema_controls'][str(a.schema)]['base_input'];native_identity(root,case,p['base'],base,a.expected_source);zero=native_identity(root,case,p['zero'],receipt['stop_input'],a.expected_source);continued=native_identity(root,case,p['continuation'],base,a.expected_source)
 for name in ['base','zero','continuation']:
  launch_identity(a.recipe,r,f'schema{a.schema}:{name}',root,a.run_root,a.expected_source);no_radiation(p[name],np,h5py)
 normal_validate(root,p['zero']);normal_validate(root,p['continuation'],reference=p['base'],initial=p['fixture']/'manifest.json')
 fixture_meta,fields=all_fields(p['fixture']/'manifest.json',np,h5py);zero_meta,zero_fields=all_fields(last_manifest(p['zero']),np,h5py);end,expected_fields=all_fields(last_manifest(p['base']),np,h5py);actual,actual_fields=all_fields(last_manifest(p['continuation']),np,h5py)
 if zero['new_accepted_steps']!=0:raise ValueError('zero-step restore actually evolved')
 zero_comparison=compare_fields(fields,zero_fields,np,True);zero_clock=compare_clock(fixture_meta['clock'],zero_meta['clock'],True);endpoint_comparison=compare_fields(expected_fields,actual_fields,np);endpoint_clock=compare_clock(end['clock'],actual['clock'])
 expected_stop=ini_changes(Path(base['path']).read_text(),{'max_steps':fixture_meta['clock']['nstep']})
 if hashlib.sha256(expected_stop.encode()).hexdigest()!=receipt['stop_input']['sha256']:raise ValueError('zero-step input differs from mechanical checkpoint-step control')
 failed=launch_identity(a.recipe,r,f'schema{a.schema}:reject',root,a.run_root,a.expected_source,2)
 if failed['native_returncode']!=2 or failed['timed_out'] or failed['source_sha256']!=a.expected_source or failed['recipe']!=pin(a.recipe) or failed['input']!=r['schema_controls'][str(a.schema)]['enabled_input']:raise ValueError('RT-enable mismatch native failure not proven')
 if (p['reject']/'run_summary.json').exists() or list(p['reject'].glob('event_*')) or (p['reject']/'radiation_steps.jsonl').exists():raise ValueError('RT-enable mismatch published/evolved accepted state')
 if 'checkpoint radiation enablement mismatch (schema3/4 mean radiation off)' not in (p['reject']/'run.log').read_text():raise ValueError('RT-on rejection has wrong cause')
 if (p['reject']/'current-source.sha256').read_text().strip()!=a.expected_source:raise ValueError('RT-on failed launcher source mismatch')
 for artifact in receipt['all_fixture_files']:checked(artifact)
 expected_source(root,a.expected_source);report=dict(status='pass',source_sha256=a.expected_source,schema=a.schema,recipe=pin(a.recipe),fixture=receipt,zero_step_fields=zero_comparison,zero_step_clock=zero_clock,continuation_fields=endpoint_comparison,continuation_clock=endpoint_clock,RT_enable_mismatch=dict(native_exit=2,expected_cause_present=True,no_accepted_output=True,fixture_unchanged=True),newraw_paths=[str(p['root'])],scope='Explicit compatible fixture built from a new native checkpoint; not a historical checkpoint-source regression claim.');write_new(Path(a.run_root)/'reports'/f'schema{a.schema}.json',report);print(json.dumps(report))

def aggregate(a):
 root=a.source_root.resolve();r=verify_recipe(a.recipe,root);expected_source(root,a.expected_source);reports=[];raw=[]
 for name in SUITES+['schema3','schema4']:
  p=Path(a.run_root)/'reports'/(name+'.json');row=read(p)
  if row['status']!='pass' or row['source_sha256']!=a.expected_source or row['recipe']!=pin(a.recipe) or not row['newraw_paths']:raise ValueError('legacy aggregate lacks actual final-source numerical/restore proof')
  reports.append(pin(p));raw+=row['newraw_paths']
 report=dict(status='pass',source_sha256=a.expected_source,recipe=pin(a.recipe),reports=reports,newraw_paths=sorted(set(raw)),cross_source_baseline_comparison=False,scope='Four final-source legacy suites and schema3/4 actual off restores and RT-on rejection; all original numerical validators retained.');write_new(Path(a.run_root)/'reports/legacy_regressions.json',report);print(json.dumps(report))

def command(argv,role='launch',expect=0):return dict(argv=[str(x) for x in argv],expect=expect,role=role,timeout_seconds=14400)

def commands(a):
 root=a.source_root.resolve();r=verify_recipe(a.recipe,root)
 if not re.fullmatch('[0-9a-f]{64}',a.expected_source):raise ValueError('explicit final source SHA required')
 tool=root/'solver/tools/rt_stage3/legacy_campaign.py';common=['--recipe',str(a.recipe.resolve()),'--run-root',str(a.run_root.resolve()),'--expected-source',a.expected_source,'--source-root',str(root)];tasks={};environment={'MAP_DEPENDENCY_ROOT':r['dependency_root'],'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'};known=[pin(a.recipe),r['regression_plan'],*r['data'],*[c['input'] for c in r['cases']],*[p for control in r['schema_controls'].values() for p in [control['base_input'],control['enabled_input']]]]
 for suite in SUITES:
  cmds=[];raw=[];cases=[c for c in r['cases'] if c['restart_qualified']] if suite=='radiation_off_legacy' else [c for c in r['cases'] if c['suite']==suite]
  for c in cases:
   ident='restart:'+c['id'] if suite=='radiation_off_legacy' else c['id'];p=loc(a.run_root,ident);cmds.append(command([sys.executable,tool,'launch',*common,'--case',ident]));validator=[root/'scripts'/('validate-rt' if suite=='static_RT' else 'validate'),'--run-dir',p['run']]
   if suite=='radiation_off_legacy':
    original=loc(a.run_root,c['id']);cfg=config(c['input']['path']);times=[float(x) for x in cfg['output_times'].split(',')];t=float(cfg['checkpoint_times'].split(',')[0]);cp=original['run']/f'event_{times.index(t):04d}/manifest.json';validator+=['--suite','restart','--reference',original['run'],'--initial-manifest',cp];raw+=[str(original['run']),str(original['receipt'])]
   cmds.append(command(validator,'validate'));raw+=[str(p['run']),str(p['receipt'])]
  cmds.append(command([sys.executable,tool,'audit-suite',*common,'--suite',suite],'validate'));report=a.run_root.resolve()/'reports'/(suite+'.json');tasks['legacy:'+suite]=dict(commands=cmds,artifacts=[str(report)],gate_report=str(report),raw_receipts=known,raw_receipt_paths=raw,environment=environment)
 for schema in [3,4]:
  p=schema_paths(a.run_root,schema);cmds=[command([sys.executable,tool,'launch',*common,'--case',f'schema{schema}:base']),command([root/'scripts/validate','--run-dir',p['base']],'validate'),command([sys.executable,tool,'fixture',*common,'--schema',schema])]
  for mode in ['zero','continuation','reject']:
   cmds.append(command([sys.executable,tool,'launch',*common,'--case',f'schema{schema}:{mode}'],expect=2 if mode=='reject' else 0))
   if mode!='reject':cmds.append(command([root/'scripts/validate','--run-dir',p[mode]],'validate'))
  cmds.append(command([sys.executable,tool,'audit-schema',*common,'--schema',schema],'validate'));report=a.run_root.resolve()/'reports'/f'schema{schema}.json';tasks[f'failure_contract:schema{schema}-radiation-off']=dict(commands=cmds,artifacts=[str(report)],gate_report=str(report),raw_receipts=known,raw_receipt_paths=[str(p['root'])],environment=environment)
 report=a.run_root.resolve()/'reports/legacy_regressions.json';raw=[str(loc(a.run_root,c['id'])['run']) for c in r['cases']]+[str(loc(a.run_root,'restart:'+c['id'])['run']) for c in r['cases'] if c['restart_qualified']]+[str(schema_paths(a.run_root,s)['root']) for s in [3,4]]+[str(a.run_root.resolve()/'reports'/(s+'.json')) for s in SUITES+['schema3','schema4']]
 tasks['gate:legacy_regressions']=dict(commands=[command([sys.executable,tool,'aggregate',*common],'validate')],artifacts=[str(report)],gate_report=str(report),raw_receipts=known,raw_receipt_paths=raw,environment=environment)
 bundle=dict(format='map.rt.stage3.legacy_bindings.v1',status='prepared_not_executed',tasks=tasks,recipe=pin(a.recipe),dependency_note='legacy:radiation_off_legacy requires legacy:EOS from the same new campaign; catalog order satisfies this. Schema contracts are independent and may run first.')
 if a.output:write_new(a.output,bundle)
 print(json.dumps(bundle))

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
 a=sub.add_parser('prepare');a.add_argument('--root',type=Path,required=True);a.add_argument('--regression-plan',type=Path,required=True);a.add_argument('--eos-table',type=Path);a.set_defaults(function=prepare)
 for name,fn in [('commands',commands),('launch',launch),('fixture',fixture),('audit-suite',audit_suite),('audit-schema',audit_schema),('aggregate',aggregate)]:
  a=sub.add_parser(name);a.add_argument('--recipe',type=Path,required=True);a.add_argument('--run-root',type=Path,required=True);a.add_argument('--expected-source',required=True);a.set_defaults(function=fn)
  if name=='commands':a.add_argument('--output',type=Path)
  if name=='launch':a.add_argument('--case',required=True)
  if name in ['fixture','audit-schema']:a.add_argument('--schema',type=int,choices=[3,4],required=True)
  if name=='audit-suite':a.add_argument('--suite',choices=SUITES,required=True)
 for a in sub.choices.values():a.add_argument('--source-root',type=Path,default=ROOT)
 a=p.parse_args()
 try:a.function(a)
 except Exception as e:print(json.dumps(dict(status='fail',action=a.action,error=str(e))));raise SystemExit(2)
if __name__=='__main__':main()
