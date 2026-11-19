#!/usr/bin/env python3
"""Guard tests use synthetic process records and traces; no native/MPI launch."""
import csv
import importlib.util
import json
import signal
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('watchdog_tested',ROOT/'solver/tools/rt_stage3/bounded_probe_watchdog.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def record(pid,ppid,pgid,rss=100,start='old'):
 return dict(pid=pid,ppid=ppid,pgid=pgid,rss_bytes=rss,start=start)

class Guard(unittest.TestCase):
 def test_process_tree_tracks_MPI_groups_and_reparenting_without_source_worker(self):
  processes={10:record(10,1,10),11:record(11,10,11),12:record(12,11,12),900:record(900,1,900),901:record(901,900,901)}
  owned,known=m.owned_processes(10,processes,set());self.assertEqual(set(owned),{10,11,12})
  after={11:record(11,1,11),12:record(12,1,12),900:processes[900]};owned,known=m.owned_processes(10,after,known);self.assertEqual(set(owned),{11,12})
  reused={10:record(10,1,10,start='new'),11:record(11,1,11,start='new'),12:after[12],900:after[900]}
  owned,_=m.owned_processes(10,reused,known);self.assertEqual(set(owned),{12})
 def test_ps_schema_and_RSS_units_are_fail_closed(self):
  a=m.parse_processes('10 1 10 1024 Thu Nov 19 12:00:00 2026\n');self.assertEqual(a[10]['rss_bytes'],1024**2)
  for bad in ['', '10 1 10 unknown Thu 2026','10 1 10 1','10 1 10 1 stamp\n10 1 10 1 stamp\n']:
   with self.assertRaises(ValueError):m.parse_processes(bad)
 def test_missing_monitor_prevents_Popen(self):
  with tempfile.TemporaryDirectory() as directory,patch.object(m,'processes',side_effect=RuntimeError('monitor unavailable')),patch.object(m.subprocess,'Popen') as spawn:
   with self.assertRaises(RuntimeError):m.guarded(['never_native'],directory,{},Path(directory)/'out',120)
   spawn.assert_not_called()
 def test_RSS_breach_stops_only_owned_children(self):
  proc=types.SimpleNamespace(pid=10,returncode=None,poll=lambda:None)
  data={10:record(10,1,10,100),11:record(11,10,11,m.LIMIT+1),900:record(900,1,900,9999999999)}
  def stop(p,owned):
   self.assertEqual(set(owned),{10,11});p.returncode=-9
  with tempfile.TemporaryDirectory() as directory,patch.object(m,'processes',return_value=data),patch.object(m.subprocess,'Popen',return_value=proc),patch.object(m,'stop_processes',side_effect=stop) as killed:
   out=Path(directory)/'out'
   with self.assertRaises(RuntimeError):m.guarded(['never_native'],directory,{},out,120)
   self.assertEqual(killed.call_count,1);self.assertIn('RSS limit',m.read(out/'COMMAND_REPORT.json')['reason'])
 def test_timeout_is_fatal(self):
  proc=types.SimpleNamespace(pid=10,returncode=None,poll=lambda:None)
  with tempfile.TemporaryDirectory() as directory,patch.object(m,'processes',return_value={10:record(10,1,10)}),patch.object(m.subprocess,'Popen',return_value=proc),patch.object(m,'stop_processes',side_effect=lambda p,o:setattr(p,'returncode',-9)),patch.object(m.time,'monotonic',side_effect=[0.,121.,122.]):
   out=Path(directory)/'out'
   with self.assertRaises(RuntimeError):m.guarded(['never_native'],directory,{},out,120)
   self.assertIn('wall-time',m.read(out/'COMMAND_REPORT.json')['reason'])
 def test_success_rechecks_process_tree_after_launcher_exit(self):
  proc=types.SimpleNamespace(pid=10,returncode=0,poll=lambda:0)
  snapshots=[{900:record(900,1,900)},{10:record(10,1,10),11:record(11,10,11)},{900:record(900,1,900)}]
  with tempfile.TemporaryDirectory() as directory,patch.object(m,'processes',side_effect=snapshots),patch.object(m.subprocess,'Popen',return_value=proc),patch.object(m,'stop_processes') as stop:
   result=m.guarded(['never_native'],directory,{},Path(directory)/'out',120)
   self.assertEqual(result['status'],'pass');stop.assert_not_called()
 def test_monitor_loss_after_launch_stops_command(self):
  proc=types.SimpleNamespace(pid=10,returncode=None,poll=lambda:None)
  with tempfile.TemporaryDirectory() as directory,patch.object(m,'processes',side_effect=[{900:record(900,1,900)},RuntimeError('monitor lost')]),patch.object(m.subprocess,'Popen',return_value=proc),patch.object(m,'stop_processes',side_effect=lambda p,o:setattr(p,'returncode',-9)) as stop:
   out=Path(directory)/'out'
   with self.assertRaises(RuntimeError):m.guarded(['never_native'],directory,{},out,120)
   stop.assert_called_once();self.assertIn('monitor lost',m.read(out/'COMMAND_REPORT.json')['reason'])
 def test_stop_rechecks_PID_identity_between_TERM_and_KILL(self):
  proc=types.SimpleNamespace(pid=10,returncode=0,wait=lambda **k:0)
  old={10:record(10,1,10,start='original-root'),11:record(11,10,11,start='original-rank')}
  reused={10:record(10,1,10,start='unrelated-new-root'),11:record(11,1,11,start='unrelated-new-worker')}
  with patch.object(m,'processes',side_effect=[old,reused,reused]),patch.object(m.os,'kill') as kill,patch.object(m.os,'killpg') as group:
   report=m.stop_processes(proc,old)
   self.assertEqual(kill.call_args_list,[unittest.mock.call(11,signal.SIGTERM),unittest.mock.call(10,signal.SIGTERM)])
   self.assertFalse(report['process_groups_signalled']);group.assert_not_called()
 def test_stop_surviving_rank_when_original_root_already_exited(self):
  proc=types.SimpleNamespace(pid=10,returncode=0,wait=lambda **k:0)
  old={10:record(10,1,10,start='oldroot'),11:record(11,10,11,start='rank')}
  live={11:record(11,1,11,start='rank'),10:record(10,1,10,start='reusedroot'),900:record(900,1,900,start='source-worker')}
  with patch.object(m,'processes',side_effect=[live,live,{900:live[900]}]),patch.object(m.os,'kill') as kill,patch.object(m.os,'killpg') as group:
   m.stop_processes(proc,old)
   self.assertEqual(kill.call_args_list,[unittest.mock.call(11,signal.SIGTERM),unittest.mock.call(11,signal.SIGKILL)])
   group.assert_not_called()
 def test_stop_without_fresh_monitor_never_sends_blind_signals(self):
  proc=types.SimpleNamespace(pid=10,returncode=None,wait=lambda **k:None)
  with patch.object(m,'processes',side_effect=RuntimeError('monitor unavailable')),patch.object(m.os,'kill') as kill,patch.object(m.os,'killpg') as group:
   with self.assertRaises(RuntimeError):m.stop_processes(proc,{10:record(10,1,10)})
   kill.assert_not_called();group.assert_not_called()
 def test_wrong_release_cannot_launch(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);recipe=root/'recipe.json';release=root/'release.json';recipe.write_text(json.dumps(dict(format='map.rt.bounded_parameter_probe_recipe.v1',native_execution_authorized=False)));release.write_text(json.dumps(dict(status='not_parent_authorized')))
   with self.assertRaises(ValueError):m.validate_recipe(recipe,release,[])

class Prefix(unittest.TestCase):
 def fixture(self,folder,rad):
  inp=folder/'input.ini';inp.write_text('unit_length=10\nunit_velocity=2\nmax_steps=32\nradiation_fixed_dt=0\nt_end=0.3\noutput_times=0,0.3\ncheckpoint_times=0.3\n')
  summary=dict(config=dict(unit_length=10,unit_velocity=2),nstep=3,new_accepted_steps=3,retry_count=0,rejected_attempts=0,time=.3);(folder/'run_summary.json').write_text(json.dumps(summary))
  probe=dict(run=str(folder),input=m.pin(inp),rad=rad);ends=[.1,.25,.3];dts=[.1,.15,.05]
  if rad:
   rows=[dict(step=i+1,attempt=0,time_start=0 if i==0 else ends[i-1],time_end=ends[i],dt_solver=dts[i],dt_seconds=5*dts[i],stages=[dict(stage=j,state_version=i,attempt=0) for j in [0,1]]) for i in range(3)];path=folder/'radiation_steps.jsonl'
   path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
  else:
   rows=[dict(nstep=i,time=t,dt=0 if i==0 else dts[i-1],retry_count_total=0,rejected_attempts_total=0) for i,t in enumerate([0]+ends)];path=folder/'diagnostics_online.csv';self.csv(path,rows)
  return probe,summary,rows,path
 def csv(self,path,rows):
  with path.open('w') as f:
   w=csv.DictWriter(f,fieldnames=['nstep','time','dt','retry_count_total','rejected_attempts_total']);w.writeheader();w.writerows(rows)
 def test_ordinary_dt_excludes_terminal_event(self):
  for rad in [True,False]:
   with tempfile.TemporaryDirectory() as directory:
    probe,_,_,_=self.fixture(Path(directory),rad);r=m.prefix_history(probe);self.assertEqual([x['step'] for x in r['ordinary_steps']],[1,2]);self.assertEqual([x['step'] for x in r['excluded_steps']],[3]);self.assertAlmostEqual(r['candidate_dt_seconds'],.375)
 def test_missing_rollback_units_clock_nan_history_stop_unresolved(self):
  for kind in ['missing','rollback','units','clock','nan','early_stop']:
   with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
    folder=Path(directory);probe,s,rows,p=self.fixture(folder,True)
    if kind=='missing':rows.pop(1)
    if kind=='rollback':s['retry_count']=1
    if kind=='units':rows[0]['dt_seconds']*=2
    if kind=='clock':rows[1]['time_start']=.11
    if kind=='nan':rows[0]['dt_solver']=float('nan')
    if kind=='early_stop':
     inputpath=Path(probe['input']['path']);inputpath.write_text(inputpath.read_text().replace('t_end=0.3','t_end=1'));probe['input']=m.pin(inputpath)
    p.write_text(''.join(json.dumps(r)+'\n' for r in rows));(folder/'run_summary.json').write_text(json.dumps(s))
    with self.assertRaises(ValueError):m.prefix_history(probe)
 def test_sparse_off_history_fails(self):
  with tempfile.TemporaryDirectory() as directory:
   probe,_,rows,path=self.fixture(Path(directory),False);self.csv(path,[rows[0],rows[-1]])
   with self.assertRaises(ValueError):m.prefix_history(probe)

if __name__=='__main__':unittest.main()
