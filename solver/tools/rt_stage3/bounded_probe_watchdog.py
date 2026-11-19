#!/usr/bin/env python3
"""Parent-released bounded parameter probes; never final qualification.

A separate exact-SHA release is required before launching anything. Wall time
and sampled total descendant RSS are enforced for both native and normal raw
validation commands. Missing process monitoring fails closed. Different MPI
process groups are followed through PPID/start-time identity, without touching
unrelated source jobs. Fixed-step and final temporal gates remain separate.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

LIMIT=2*1024**3

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def read(path):return json.loads(Path(path).read_text())
def check(p):
 if sha(p['path'])!=p['sha256']:raise ValueError('frozen artifact changed: '+p['path'])
 return Path(p['path'])
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def config(path):return {k.strip():v.strip() for line in Path(path).read_text().splitlines() if '=' in line and not line.lstrip().startswith('#') for k,v in [line.split('=',1)]}
def finite(value,positive=False):
 if isinstance(value,bool):raise ValueError('boolean is not a numeric clock/step')
 value=float(value)
 if not math.isfinite(value) or (positive and value<=0):raise ValueError('nonfinite/nonpositive clock or step')
 return value

def parse_processes(text):
 records={}
 for line in text.splitlines():
  if not line.strip():continue
  values=line.split(None,4)
  if len(values)!=5:raise ValueError('incomplete process RSS/start-time row')
  pid,ppid,pgid,rss=map(int,values[:4])
  if pid in records or min(pid,ppid,pgid,rss)<0:raise ValueError('invalid process snapshot')
  records[pid]=dict(pid=pid,ppid=ppid,pgid=pgid,rss_bytes=rss*1024,start=values[4])
 if not records:raise ValueError('empty RSS process snapshot')
 return records

def processes():
 p=subprocess.run(['ps','-axo','pid=,ppid=,pgid=,rss=,lstart='],capture_output=True,text=True,timeout=3,env=dict(os.environ,LC_ALL='C'))
 if p.returncode:raise RuntimeError('RSS monitoring unavailable; no unguarded execution: '+p.stderr.strip())
 return parse_processes(p.stdout)

def owned_processes(root,records,known):
 # Keep identities for reparented MPI children; a reused PID is never inherited.
 found={pid for pid,r in records.items() if (pid,r['start']) in known}
 root_seen=any(pid==root for pid,start in known)
 root_live=root in records and (not root_seen or (root,records[root]['start']) in known)
 if root_live:
  found.add(root)
  found.update(pid for pid,r in records.items() if r['pgid']==root)
 while True:
  more={pid for pid,r in records.items() if r['ppid'] in found}
  if more<=found:break
  found|=more
 return {pid:records[pid] for pid in found},known|{(pid,records[pid]['start']) for pid in found}

def stop_processes(proc,owned):
 # Never signal a historical PID or process group. MPI children can outlive
 # their launcher; each TERM/KILL round re-identifies the live descendants.
 known={(pid,row['start']) for pid,row in owned.items()};signals=[]
 def fresh():
  nonlocal known
  records=processes()
  if not known and proc.returncode is not None:
   return {} # No recorded identity, and the original root was already reaped.
  live,known=owned_processes(proc.pid,records,known)
  return live
 def signal_round(sig):
  live=fresh()
  # Root last, so a reparented MPI rank can still be stopped independently.
  for pid in sorted(live,key=lambda pid:(pid==proc.pid,-pid)):
   if pid in (os.getpid(),1):continue
   try:
    os.kill(pid,sig)
    signals.append(dict(pid=pid,start=live[pid]['start'],signal=sig))
   except ProcessLookupError:pass
 signal_round(signal.SIGTERM)
 try:proc.wait(timeout=2)
 except subprocess.TimeoutExpired:pass
 signal_round(signal.SIGKILL)
 try:proc.wait(timeout=3)
 except subprocess.TimeoutExpired:pass
 remaining=fresh()
 if remaining:raise RuntimeError('verified descendants remain after resource-stop signals')
 return dict(status='verified_processes_stopped',signals=signals,process_groups_signalled=False)

def guarded(argv,cwd,env,folder,wall,rss_limit=LIMIT,poll=.1):
 if not math.isfinite(wall) or wall<=0 or wall>360 or rss_limit!=LIMIT:raise ValueError('unapproved command resource bounds')
 processes() # A permission failure must occur before Popen, not after native starts.
 folder.mkdir(parents=True,exist_ok=False);started=time.monotonic();peak=0;known=set();owned={};reason=None;cleanup=None
 with (folder/'stdout.log').open('x') as stdout,(folder/'stderr.log').open('x') as stderr:
  proc=subprocess.Popen(argv,cwd=cwd,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
  try:
   while True:
    records=processes();owned,known=owned_processes(proc.pid,records,known)
    rss=sum(r['rss_bytes'] for r in owned.values());peak=max(peak,rss)
    if rss>rss_limit:raise RuntimeError('MPI process-tree RSS limit exceeded')
    if time.monotonic()-started>wall:raise RuntimeError('command wall-time limit exceeded')
    code=proc.poll()
    if code is not None:
     # A launcher exiting while descendants survive is not a completed run.
     records=processes();owned,known=owned_processes(proc.pid,records,known)
     if any(pid!=proc.pid for pid in owned):
      time.sleep(poll)
      records=processes();owned,known=owned_processes(proc.pid,records,known)
      if any(pid!=proc.pid for pid in owned):raise RuntimeError('launcher exited with surviving descendants')
     break
    time.sleep(poll)
  except BaseException as error:
   reason=str(error)
   try:cleanup=stop_processes(proc,owned)
   except Exception as cleanup_error:cleanup=dict(status='cleanup_unresolved_no_unverified_signals',error=str(cleanup_error))
   code=proc.returncode
 result=dict(status='pass' if reason is None and code==0 else 'fail',argv=argv,returncode=code,reason=reason,
  cleanup=cleanup,elapsed_seconds=time.monotonic()-started,peak_observed_process_tree_RSS_bytes=peak,RSS_limit_bytes=rss_limit,
  sampling_seconds=poll,RSS_scope='sum of launcher and descendant start-time identities, including MPI children in separate groups; sampled guard, not an instantaneous allocation limit',
  stdout=pin(folder/'stdout.log'),stderr=pin(folder/'stderr.log'))
 write(folder/'COMMAND_REPORT.json',result)
 if result['status']!='pass':raise RuntimeError('guarded command failed: '+str(reason or code))
 return result

def prefix_history(probe):
 run=Path(probe['run']);summary=read(run/'run_summary.json');given=config(check(probe['input']));unit=finite(given['unit_length'],True)/finite(given['unit_velocity'],True)
 n=summary['nstep']
 if type(n) is not int or not 1<=n<=32 or summary['new_accepted_steps']!=n:raise ValueError('invalid bounded accepted-step count')
 if any(summary[k]!=0 for k in ['retry_count','rejected_attempts']):raise ValueError('preflight retry/rollback is unresolved')
 if int(given['max_steps'])!=32 or finite(given['radiation_fixed_dt'])!=0:raise ValueError('preflight maxsteps/automatic dt changed')
 end=finite(given['t_end'],True)
 if any(abs(finite(summary['config'][k],True)/finite(given[k],True)-1)>1e-10 for k in ['unit_length','unit_velocity']):raise ValueError('actual/input time units mismatch')
 fixed=[];history=run/('radiation_steps.jsonl' if probe['rad'] else 'diagnostics_online.csv')
 if probe['rad']:
  with history.open() as f:rows=[json.loads(line) for line in f]
  if len(rows)!=n:raise ValueError('accepted radiation history missing steps')
  for index,row in enumerate(rows):
   if row['step']!=index+1 or row['attempt']!=0 or [s['stage'] for s in row['stages']]!=[0,1] or any(s['state_version']!=index or s['attempt']!=0 for s in row['stages']):raise ValueError('accepted RK history identity mismatch')
   dt=finite(row['dt_solver'],True)
   if abs(finite(row['dt_seconds'],True)/(dt*unit)-1)>1e-10:raise ValueError('accepted dt unit mismatch')
   fixed.append((index+1,finite(row['time_start']),finite(row['time_end']),dt))
 else:
  with history.open() as f:rows=list(csv.DictReader(f))
  if len(rows)!=n+1 or int(rows[0]['nstep'])!=0 or finite(rows[0]['time'])!=0 or finite(rows[0]['dt'])!=0:raise ValueError('off complete every-step history required')
  for index,row in enumerate(rows):
   if int(row['nstep'])!=index or any(finite(row[k])!=0 for k in ['retry_count_total','rejected_attempts_total']):raise ValueError('off accepted/retry history mismatch')
   if index:fixed.append((index,finite(rows[index-1]['time']),finite(row['time']),finite(row['dt'],True)))
 events={end}
 for name in ['output_times','checkpoint_times']:
  events.update(finite(x) for x in given.get(name,'').split(',') if x.strip())
 def close(a,b):return abs(a-b)<=32*sys.float_info.epsilon*max(1,abs(b))
 previous=0.;ordinary=[];excluded=[]
 for step,start,stop,dt in fixed:
  if not close(start,previous) or not close(stop,start+dt) or stop>end+32*sys.float_info.epsilon*max(1,end):raise ValueError('accepted time continuity/endpoint mismatch')
  if any(t>0 and close(stop,t) for t in events):excluded.append(dict(step=step,dt_seconds=dt*unit,reason='output/checkpoint/endpoint event; not representative CFL'))
  else:ordinary.append(dict(step=step,dt_seconds=dt*unit))
  previous=stop
 if not close(previous,finite(summary['time'])):raise ValueError('summary/history clock mismatch')
 if n<32 and not close(previous,end):raise ValueError('probe stopped before32 steps without reaching endpoint')
 if not ordinary:raise ValueError('no ordinary accepted prefix step; candidate stays unresolved')
 cap=.5*max(s['dt_seconds'] for s in ordinary)
 return dict(status='candidate_parameter_only_not_final',accepted_steps=n,endpoint_reached=close(previous,end),achieved_time_seconds=previous*unit,
  complete_history=pin(history),ordinary_steps=ordinary,excluded_steps=excluded,time_unit_seconds=unit,
  candidate_dt_seconds=cap,candidate_dt_solver=cap/unit,scope='At most32 accepted steps, not a full trajectory, fixed-step reference pass, or final25%/12eps/energy qualification')

def validate_recipe(recipe_path,release_path,selected):
 recipe=read(recipe_path);release=read(release_path)
 if recipe['format']!='map.rt.bounded_parameter_probe_recipe.v1' or recipe['native_execution_authorized'] is not False:raise ValueError('wrong preparation recipe')
 if release.get('status')!='parent_authorized_bounded_parameter_preflight' or release.get('recipe_sha256')!=sha(recipe_path) or release.get('watchdog_sha256')!=sha(__file__):raise ValueError('exact parent release missing/mismatched')
 ids=[p['id'] for p in recipe['probes']]
 if len(ids)!=28 or len(set(ids))!=28 or not set(selected)<=set(release['allowed_probe_ids']) or not set(release['allowed_probe_ids'])<=set(ids):raise ValueError('unreleased or duplicate probe scope')
 check(recipe['snapshot_manifest']);check(recipe['EOS_table']);check(recipe['watchdog'])
 if recipe['watchdog']['sha256']!=sha(__file__):raise ValueError('recipe/watchdog bytes differ')
 snapshot=Path(recipe['source_root']);expected=recipe['source_sha256']
 actual=subprocess.check_output([sys.executable,str(snapshot/'scripts/source_hash.py'),str(snapshot/'solver')],text=True).strip()
 if actual!=expected:raise ValueError('snapshot source changed')
 for row in read(recipe['snapshot_manifest']['path'])['files']:check(dict(path=str(snapshot/row['path']),sha256=row['sha256']))
 for probe in recipe['probes']:
  check(probe['input']);check(probe['binary']);check(probe['build_receipt'])
  build=read(probe['build_receipt']['path'])
  if build['source_sha256']!=expected or build['binary_sha256']!=probe['binary']['sha256'] or (build['ndim'],build['ncomp'])!=(probe['ndim'],probe['ncomp']):raise ValueError('native build/source identity mismatch')
  given=config(probe['input']['path'])
  active={k:v for k,v in given.items() if k!='max_steps'}
  if hashlib.sha256(json.dumps(active,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=probe['active_config_sha256']:raise ValueError('active preflight configuration changed')
  if (int(given['ndim']),int(given['ncomp']))!=(probe['ndim'],probe['ncomp']) or (given['radiation']=='gray_lte')!=probe['rad']:raise ValueError('probe target/radiation mode mismatch')
  if int(given['max_steps'])!=32 or finite(given['radiation_fixed_dt'])!=0 or '__' in Path(probe['input']['path']).read_text():raise ValueError('probe input unbound/changed')
  if given.get('eos')=='solar_free_energy_table' and (given['eos_table_sha256']!=recipe['EOS_table']['sha256'] or Path(given['eos_table']).resolve()!=Path(recipe['EOS_table']['path']).resolve()):raise ValueError('probe EOS identity mismatch')
  if probe['rad'] and given['opacity_model'] not in ['constant','power_law']:raise ValueError('unaccepted physical C1 probe cannot execute')
 return recipe

def run(recipe_path,release_path,out,only):
 recipe0=read(recipe_path);release=read(release_path);selected=only or release.get('allowed_probe_ids',[])
 recipe=validate_recipe(recipe_path,release_path,selected)
 if not selected or len(selected)!=len(set(selected)):raise ValueError('empty/duplicate selected probe IDs')
 out.mkdir(parents=True,exist_ok=False);rows=[];source=Path(recipe['source_root'])
 report=dict(status='running_bounded_preflight_not_final',recipe=pin(recipe_path),release=pin(release_path),watchdog=pin(__file__),source_sha256=recipe['source_sha256'],rows=rows)
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',LC_ALL='C',MAP_DEPENDENCY_ROOT=recipe['dependency_root'])
 try:
  for probe in recipe['probes']:
   if probe['id'] not in selected:continue
   runpath=Path(probe['run'])
   if runpath.exists():raise FileExistsError('old native output preserved; use a separately frozen new recipe')
   check(probe['input']);check(probe['binary']);check(probe['build_receipt'])
   base=out/probe['id'];base.mkdir()
   argv=[str(source/'scripts/run'),'--preset','cpu-serial-release','--ndim',str(probe['ndim']),'--ncomp',str(probe['ncomp']),'--ranks','1','--input',probe['input']['path'],'--run-dir',str(runpath),'--no-vtk','--diagnostics','every-step']
   launch=guarded(argv,str(source),env,base/'native',probe['wall_seconds'])
   summary=read(runpath/'run_summary.json')
   if summary['source_sha256']!=recipe['source_sha256'] or summary['binary_sha256']!=probe['binary']['sha256'] or summary['input_sha256']!=probe['input']['sha256']:raise ValueError('actual native input/source/binary mismatch')
   validation=guarded([str(source/'scripts/validate'),'--run-dir',str(runpath)],str(source),env,base/'normal-validation',120)
   if read(validation['stdout']['path']).get('status')!='pass':raise ValueError('normal raw validator did not pass')
   candidate=prefix_history(probe)
   raw=[pin(p) for p in sorted(runpath.rglob('*')) if p.is_file()]
   row=dict(id=probe['id'],token_aliases=probe['token_aliases'],launch=launch,normal_validation=validation,candidate=candidate,raw=raw)
   write(base/'PROBE_REPORT.json',row);rows.append(row)
  check(report['recipe']);check(report['release']);check(report['watchdog']);check(recipe['EOS_table'])
  if subprocess.check_output([sys.executable,str(source/'scripts/source_hash.py'),str(source/'solver')],text=True).strip()!=recipe['source_sha256']:raise ValueError('snapshot changed during probes')
  report['status']='bounded_parameter_candidates_not_final_acceptance'
 except BaseException as e:
  report.update(status='stopped_on_first_failure_or_unresolved',error=str(e));write(out/'REPORT.json',report);raise
 write(out/'REPORT.json',report);return report

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recipe',type=Path,required=True);p.add_argument('--release',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--only',nargs='*');a=p.parse_args()
 try:report=run(a.recipe,a.release,a.out,a.only)
 except Exception as e:print(json.dumps(dict(status='fail',error=str(e))));raise SystemExit(2)
 print(json.dumps(report,allow_nan=False))
if __name__=='__main__':main()
