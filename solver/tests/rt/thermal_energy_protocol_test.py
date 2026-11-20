"""Real HDF5 event-snap and accepted-output regressions, with corruption controls."""
import pathlib,sys,json,hashlib,tempfile,unittest,copy,math
import numpy as np,h5py
ROOT=pathlib.Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts'))
from nd_metrics import EOS_DEFAULTS,assemble
from radiation_clock import event_snap
from radiation_fluid_metrics import checked_output_shards
from radiation_metrics import stage_identity,accepted_output_context,stage_fields
class ClockProtocolTest(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name)
  self.row=dict(step=1,time_start=0.,dt_solver=math.nextafter(1.,0.),time_end=math.nextafter(1.,0.))
  c={**EOS_DEFAULTS,**dict(ndim=1,ncomp=1,physics='euler',gamma=5/3,global_shape=[2,1,1],block_shape=[2,1,1],bounds=[0,1,0,1,0,1],boundary=['periodic']*3,output_times=[0.,1.],radiation=dict(tau_switch=.1,ideal_mu=.6))}
  ids={k:str(i)*64 for i,k in enumerate(['source_sha256','dependency_sha256','binary_sha256','input_sha256'],1)}
  self.m=dict(schema_version=5,config=c,build=dict(backend='Serial'),clock=dict(nstep=1,time=1.,dt=self.row['dt_solver'],next_event=2,retries=0,rejected=0),fields=[dict(name='rho',index=0,centering='Cell'),dict(name='mx',index=1,centering='Cell'),dict(name='E',index=2,centering='Cell')],radiation_diagnostic_state_version=1,radiation_identity_sha256=hashlib.sha256(json.dumps(c['radiation'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),**ids)
  self.summary={k:copy.deepcopy(self.m[k]) for k in ['config','build',*ids]}
 def tearDown(self):self.tmp.cleanup()
 def make(self,mutate=None):
  m=copy.deepcopy(self.m)
  if mutate:mutate(m)
  p=self.root/'event_0001';p.mkdir(exist_ok=True)
  with h5py.File(p/'rank.h5','w') as f:
   f['metadata']=np.frombuffer(json.dumps(m).encode(),dtype=np.uint8);f['block_ids']=np.array([0],dtype=np.int32)
   u=np.ones((1,3,1,1,2));u[:,1]=0;u[:,2]=2;f['U']=u
   cv=1.380649e-16/(.6*1.6735575e-24*(5/3-1));T=2/cv;rad=np.zeros((1,10,1,1,2));rad[:,0]=T;rad[:,2]=5.670374419e-5/np.pi*T**4;rad[:,5]=1;rad[:,8]=cv;f['radiation_diagnostics']=rad
  m['shards']=[dict(file='rank.h5',block_ids=[0],sha256=hashlib.sha256((p/'rank.h5').read_bytes()).hexdigest())];(p/'manifest.json').write_text(json.dumps(m));return p/'manifest.json'
 def test_real_raw_output_and_configured_snap(self):
  p=self.make();self.assertEqual(assemble(p)['radiation_diagnostics'].shape,(10,1,1,2));r=event_snap(self.root,self.summary,self.row,1.);self.assertEqual(r['state_version'],1)
 def test_no_general_clock_tolerance(self):
  self.make()
  with self.assertRaisesRegex(ValueError,'next configured'):event_snap(self.root,self.summary,self.row,math.nextafter(1.,2.))
  row=copy.deepcopy(self.row);row['time_end']=1.
  with self.assertRaisesRegex(ValueError,'actual pre-snap'):event_snap(self.root,self.summary,row,1.)
 def test_snap_needs_actual_committed_output(self):
  with self.assertRaisesRegex(ValueError,'committed output'):event_snap(self.root,self.summary,self.row,1.)
 def test_wrong_output_state_cursor_dt_or_input(self):
  for mutate in [lambda m:m['clock'].update(nstep=2),lambda m:m['clock'].update(next_event=1),lambda m:m['clock'].update(dt=.1),lambda m:m.update(input_sha256='a'*64)]:
   self.make(mutate)
   with self.assertRaises(ValueError):event_snap(self.root,self.summary,self.row,1.)
 def test_shard_omission_and_tamper(self):
  p=self.make();m=json.loads(p.read_text());m['shards'][0]['block_ids']=[1];p.write_text(json.dumps(m))
  with self.assertRaises(ValueError):event_snap(self.root,self.summary,self.row,1.)
 def test_output_schema_without_rank_has_authenticated_shards(self):
  p=self.make();m=json.loads(p.read_text());self.assertNotIn('rank',m['shards'][0]);self.assertEqual(len(list(checked_output_shards(p.parent,m))),1)
  bad=copy.deepcopy(m);bad['shards'][0]['block_ids']=[0.]
  p.write_text(json.dumps(bad))
  with self.assertRaises(ValueError):list(checked_output_shards(p.parent,bad))
 def test_accepted_role_needs_same_run_actual_output_and_zero_attempt(self):
  p=self.make();folder=self.root/'radiation_accepted'/'state_1';folder.mkdir(parents=True)
  m=dict(state_version=1,stage=-1,attempt=0)
  self.assertEqual(accepted_output_context(folder,m,p)['metadata']['clock']['nstep'],1)
  for bad,context in [({**m,'attempt':1},p),({**m,'attempt':False},p),({**m,'state_version':2},p),(m,None)]:
   with self.subTest(bad=bad,context=context),self.assertRaises(ValueError):accepted_output_context(folder,bad,context)
  with self.assertRaisesRegex(ValueError,'directory'):accepted_output_context(folder.with_name('state_2'),m,p)
 def test_accepted_shard_attempt_and_identity_rejected(self):
  p=self.make();folder=self.root/'radiation_accepted'/'state_1';folder.mkdir(parents=True)
  for key,value in [('attempt',1),('attempt',False),('accepted_state',False),('state_version',2),('config',{**self.m['config'],'gamma':1.4}),('build',{'backend':'Cuda'})]:
   meta=dict(format='map.radiation.rhs.audit.v1',state_version=1,stage=-1,attempt=0,rank=0,accepted_state=True,config=self.m['config'],build=self.m['build']);meta[key]=value
   with h5py.File(folder/'rank.h5','w') as f:f['metadata']=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8)
   manifest=dict(format=meta['format'],status='success',state_version=1,stage=-1,attempt=0,shards=[dict(file='rank.h5',rank=0,sha256=hashlib.sha256((folder/'rank.h5').read_bytes()).hexdigest())]);(folder/'manifest.json').write_text(json.dumps(manifest))
   with self.subTest(key=key),self.assertRaises(ValueError):stage_fields(folder,True,accepted_context=p)
 def test_accepted_stage_has_a_separate_explicit_role(self):
  row=dict(state_version=1,attempt=0,stage=-1)
  with self.assertRaises(ValueError):stage_identity(row)
  stage_identity(row,accepted_output=True)
  for stage in [False,0,1,-1.]:
   with self.assertRaises(ValueError):stage_identity({**row,'stage':stage},accepted_output=True)
if __name__=='__main__':unittest.main()
