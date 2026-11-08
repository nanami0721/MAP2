"""Negative tests use copies of real outputs; original evidence stays unchanged."""
import copy,json,pathlib,shutil,tempfile,subprocess,sys
from metrics import assemble,events,compare_runs,smooth_error
base=pathlib.Path(sys.argv[1]);reports=[]
with tempfile.TemporaryDirectory(prefix='step2-negative-')as tmp:
 dst=pathlib.Path(tmp)/'run';shutil.copytree(base,dst)
 path=events(dst)[-1];original=json.loads(path.read_text())
 for name,mutate in [('top_time',lambda m:m.update(time=m['time']+.1)),('top_step',lambda m:m.update(nstep=m['nstep']+1)),('top_event',lambda m:m.update(output_event_id=m['output_event_id']+1)),('metadata_hash',lambda m:m.update(metadata_sha256='0'*64)),('missing_shard',lambda m:m['shards'][0].update(path='missing.h5')),('duplicate_shard',lambda m:m['shards'].append(m['shards'][0]))]:
  m=copy.deepcopy(original);mutate(m);path.write_text(json.dumps(m))
  try:assemble(path);reports.append(dict(case=name,status='fail',reason='false acceptance'))
  except Exception as e:reports.append(dict(case=name,status='pass',rejection=str(e)))
 path.write_text(json.dumps(original))
 # Different final time is rejected before norm calculation, even for a uniform state.
 # Keep raw HDF5 metadata untouched: this also exercises top-level integrity before comparison.
 m=copy.deepcopy(original);m['time']+=.1;path.write_text(json.dumps(m))
 try:compare_runs(dst,base);reports.append(dict(case='different_time_compare',status='fail'))
 except Exception as e:reports.append(dict(case='different_time_compare',status='pass',rejection=str(e)))
print(json.dumps(dict(status='pass'if all(r['status']=='pass'for r in reports)else'fail',cases=reports),indent=2));sys.exit(0 if all(r['status']=='pass'for r in reports)else 1)
