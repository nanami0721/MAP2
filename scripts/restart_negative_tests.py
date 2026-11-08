import hashlib,json,pathlib,subprocess,sys,tempfile,shutil
root=pathlib.Path(__file__).resolve().parent.parent;source=root/'solver/inputs/khi256.ini';manifest=pathlib.Path(sys.argv[1]).resolve();reports=[]
base=source.read_text();cases={
'block_nondivisor':base.replace('block_nx=32','block_nx=30'),
'block_too_small':base.replace('block_nx=32','block_nx=1'),
'block_too_large':base.replace('block_nx=32','block_nx=512'),
'global_grid_changed':base.replace('nx=256','nx=512'),
'gamma_changed':base.replace('gamma=1.6666666666666667','gamma=1.4'),
'cfl_changed':base.replace('cfl=0.3','cfl=0.2'),
'boundary_changed':base.replace('boundary_x=periodic','boundary_x=outflow'),
'initial_condition_changed':base.replace('shear_a=0.025','shear_a=0.03'),
'algorithm_changed':base.replace('reconstruction=mc_plm','reconstruction=other'),
'checkpoint_not_output':base.replace('checkpoint_times=1','checkpoint_times=1.037'),
'end_shortened':base.replace('t_end=2','t_end=1.5'),
}
old=[n*.05 for n in range(41)]
for name,seq in [('old_future_deleted',[x for x in old if abs(x-1.5)>1e-14]),('past_event_added',sorted(old+[.975])),('current_event_duplicate',sorted(old+[1.]))]:cases[name]=base.replace('output_dt=0.05','output_times='+','.join(map(repr,seq)))
with tempfile.TemporaryDirectory(prefix='restart-negative-',dir=root/'build/step2')as tmp:
 temp=pathlib.Path(tmp)
 def attempt(name,input_text,checkpoint):
  inp=temp/(name+'.ini');inp.write_text(input_text);run=temp/(name+'-run');cmd=[str(root/'scripts/run'),'--preset','cpu-serial-release','--ranks','2','--input',str(inp),'--run-dir',str(run),'--restart',str(checkpoint),'--no-vtk']
  try:r=subprocess.run(cmd,timeout=30);log=(run/'run.log').read_text(errors='replace')if(run/'run.log').exists()else'';passed=r.returncode!=0 and 'RUN FINISHED'not in log;reports.append(dict(case=name,status='pass'if passed else'fail',exit=r.returncode,rejection='\n'.join(x for x in log.splitlines()if 'ERROR rank='in x)))
  except subprocess.TimeoutExpired:reports.append(dict(case=name,status='fail',reason='hung >30s'))
 for name,text in cases.items():attempt(name,text,manifest)
 for kind in ['top_time','top_nstep','top_event','metadata_hash','missing_shard','damaged_shard','incomplete_manifest','snapshot_kind']:
  copied=temp/kind;shutil.copytree(manifest.parent,copied);p=copied/'manifest.json';m=json.loads(p.read_text())
  if kind.startswith('top_'):key={'top_time':'time','top_nstep':'nstep','top_event':'output_event_id'}[kind];m[key]+=1
  elif kind=='metadata_hash':m['metadata_sha256']='0'*64
  elif kind=='missing_shard':(copied/m['shards'][0]['path']).unlink()
  elif kind=='damaged_shard':f=copied/m['shards'][0]['path'];f.write_bytes(f.read_bytes()+b'x')
  elif kind=='snapshot_kind':m['kind']='snapshot'
  if kind=='incomplete_manifest':p.unlink()
  else:p.write_text(json.dumps(m))
  attempt(kind,base,p)
result=dict(test='T07-negative',status='pass'if all(r['status']=='pass'for r in reports)else'fail',cases=reports);print(json.dumps(result,indent=2));sys.exit(0 if result['status']=='pass'else 1)
