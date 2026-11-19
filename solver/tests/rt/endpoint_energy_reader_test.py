"""Real raw-schema fixtures for accepted terminal energy discovery."""
import hashlib,json,pathlib,sys,tempfile,unittest,copy
import h5py,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from radiation_fluid_metrics import read_endpoint_energy
class EndpointEnergyTest(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name)
  self.c=dict(ndim=1,ncomp=1,physics='euler',gamma=5/3,global_shape=[2,1,1],block_shape=[1,1,1],bounds=[0,1,0,1,0,1],boundary=['periodic']*3,unit_density=1.,unit_length=1.,unit_velocity=1.)
  self.build=dict(backend='Serial',ndim=1,ncomp=1)
  self.identities={k:str(i)*64 for i,k in enumerate(['source_sha256','dependency_sha256','binary_sha256','input_sha256'],1)}
  self.summary=dict(time=.2,nstep=2,retry_count=0,rejected_attempts=0,**self.identities);self.save_summary()
  self.ref=dict(config=self.c,build=self.build,state_version=1)
 def tearDown(self):self.tmp.cleanup()
 def save_summary(self):(self.root/'run_summary.json').write_text(json.dumps(self.summary))
 def make(self,name='snapshot_final',mutate=None,values=(2.,2.),shape=None,ids=(0,1)):
  folder=self.root/name;folder.mkdir(exist_ok=True)
  m=dict(schema_version=3,config=copy.deepcopy(self.c),build=self.build,clock=dict(time=.2,dt=.1,nstep=2,retries=0,rejected=0),fields=[dict(name='rho',index=0,centering='Cell'),dict(name='mx',index=1,centering='Cell'),dict(name='E',index=2,centering='Cell')],**self.identities)
  if mutate:mutate(m)
  with h5py.File(folder/'rank0.h5','w') as h:
   h['metadata']=np.frombuffer(json.dumps(m).encode(),dtype=np.uint8);h['block_ids']=np.array(ids,dtype=np.int64)
   u=np.ones((len(ids),3,1,1,1));u[:,1]=0;u[:,2,0,0,0]=values
   h['U']=u if shape is None else np.ones(shape)
  m['shards']=[dict(file='rank0.h5',block_ids=list(ids),sha256=hashlib.sha256((folder/'rank0.h5').read_bytes()).hexdigest())]
  (folder/'manifest.json').write_text(json.dumps(m));return folder
 def read(self):return read_endpoint_energy(self.root,self.ref,.2)
 def test_committed_snapshot_and_scheduled_event(self):
  for name in ['snapshot_final','event_0001']:
   self.make(name);self.assertTrue(np.array_equal(self.read(),np.full((1,1,2),2.)))
 def test_disagreeing_duplicate_energy(self):
  self.make();self.make('event_0001',values=(2.,3.))
  with self.assertRaisesRegex(ValueError,'candidates disagree'):self.read()
 def test_disagreeing_duplicate_clock(self):
  self.make();self.make('event_0001',mutate=lambda m:m['clock'].update(dt=.09))
  with self.assertRaisesRegex(ValueError,'candidates disagree'):self.read()
 def test_exact_clock_required(self):
  self.make(mutate=lambda m:m['clock'].update(time=.2+1e-14))
  with self.assertRaises(ValueError):self.read()
 def test_final_wrong_clock_cannot_hide_behind_valid_event(self):
  self.make('event_0001')
  for time in [.2+1e-14,float('nan'),True]:
   with self.subTest(time=time):
    self.make(mutate=lambda m:m['clock'].update(time=time))
    with self.assertRaisesRegex(ValueError,'snapshot_final'):self.read()
 def test_identity_and_accepted_clock_tampering(self):
  for field in ['source_sha256','binary_sha256','input_sha256','nstep','retries','config','build']:
   with self.subTest(field=field):
    def change(m):
     if field in ['nstep','retries']:m['clock'][field]+=1
     elif field=='config':m[field]['block_shape']=[2,1,1]
     elif field=='build':m[field]=dict(backend='other')
     else:m[field]='x'*64
    self.make(mutate=change)
    with self.assertRaises(ValueError):self.read()
 def test_shard_sha(self):
  p=self.make()/'rank0.h5';p.write_bytes(p.read_bytes()+b'x')
  with self.assertRaisesRegex(ValueError,'SHA'):self.read()
 def test_shape_and_coverage(self):
  for kw in [dict(ids=(0,0)),dict(ids=(0,),values=(2.,)),dict(shape=(2,3,1,1,2))]:
   with self.subTest(kw=kw):
    self.make(**kw)
    with self.assertRaises(ValueError):self.read()
 def test_embedded_metadata(self):
  folder=self.make()
  with h5py.File(folder/'rank0.h5','r+') as h:
   m=json.loads(bytes(h['metadata'][:]));m['clock']['dt']=.9;del h['metadata'];h['metadata']=np.frombuffer(json.dumps(m).encode(),dtype=np.uint8)
  p=folder/'manifest.json';m=json.loads(p.read_text());m['shards'][0]['sha256']=hashlib.sha256((folder/'rank0.h5').read_bytes()).hexdigest();p.write_text(json.dumps(m))
  with self.assertRaisesRegex(ValueError,'metadata'):self.read()
if __name__=='__main__':unittest.main()
