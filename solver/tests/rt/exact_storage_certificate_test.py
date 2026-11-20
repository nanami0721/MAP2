"""Exact certificate rejects omitted terms and locally cancelling state errors."""
import copy, pathlib, sys, unittest, math
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from radiation_exact_certificate import exact_storage_certificate as certify

class ExactStorageTest(unittest.TestCase):
 def fixture(self):
  c=dict(ndim=1,ncomp=1,physics='euler',boundary=['outflow']*3,global_shape=[4,1,1],unit_density=1.,unit_velocity=1.,unit_length=1.)
  q=np.array([1.,2.,-1.,-2.]).reshape(1,1,4)/16
  flux=np.array([0.,1.,0.,-1.,0.]).reshape(1,1,5)/16
  a=dict(raw_rt_volume=1.,config=c,build={'backend':'Serial'},E=np.ones((1,1,4)),raw_Q=q,raw_flux={0:flux},dx=[1.],hydro_rhs_zero=False,stage=0,state_version=0,attempt=0,volume=1.,energy_unit=1.)
  b=copy.deepcopy(a);b['stage']=1
  rhs=q-np.diff(flux,axis=2);b['E']=a['E']+rhs
  return a,b,a['E']+rhs
 def test_exact_raw_cgs_budget_and_normalizer(self):
  a,b,e=self.fixture();r=certify(a,b,e,1.,original_limit_cgs=1e-10*.375,dt_seconds=1.,normalization_cgs=.375)
  self.assertEqual(r['exact_raw_cgs_residual'],0.)
  with self.assertRaisesRegex(ValueError,'normalization'):
   certify(a,b,e,1.,original_limit_cgs=1e-10*.375,dt_seconds=1.,normalization_cgs=.1)
 def test_no_narrowed_q_or_endpoint_proof(self):
  a,b,e=self.fixture();a['raw_Q']=a['raw_Q'].astype('f4')
  with self.assertRaisesRegex(ValueError,'binary64'):certify(a,b,e,1.)
  a,b,e=self.fixture()
  with self.assertRaisesRegex(ValueError,'binary64'):certify(a,b,e.astype('f4'),1.)
 def test_subnormal_and_overflow_scope_fails_closed(self):
  a,b,e=self.fixture();a['raw_Q'][0,0,0]=np.nextafter(0.,1.)
  with self.assertRaisesRegex(ValueError,'subnormal'):certify(a,b,e,1.)
  a,b,e=self.fixture();a['energy_unit']=float('inf')
  with self.assertRaisesRegex(ValueError,'scale'):certify(a,b,e,1.)
 def test_complete(self):
  a,b,e=self.fixture();r=certify(a,b,e,1.);self.assertEqual(r['cells'],4);self.assertGreater(r['storage_bound_cgs'],0)
 def test_omitted_radiation_source(self):
  a,b,e=self.fixture();a['raw_Q']*=0
  with self.assertRaisesRegex(ValueError,'predictor'):certify(a,b,e,1.)
 def test_omitted_flux_axis(self):
  a,b,e=self.fixture();a['raw_flux']={}
  with self.assertRaisesRegex(ValueError,'omitted flux'):certify(a,b,e,1.)
 def test_injected_local_cancellation(self):
  a,b,e=self.fixture();old=float(np.sum(e));e[0,0,1]+=2**-40;e[0,0,2]-=2**-40
  self.assertEqual(float(np.sum(e)),old)
  with self.assertRaisesRegex(ValueError,'final'):certify(a,b,e,1.)
 def test_predictor_injection(self):
  a,b,e=self.fixture();b['E'][0,0,0]=math.nextafter(b['E'][0,0,0],math.inf)
  with self.assertRaisesRegex(ValueError,'predictor'):certify(a,b,e,1.)
 def test_final_source_omission(self):
  a,b,e=self.fixture();b['raw_Q']*=0
  with self.assertRaisesRegex(ValueError,'final'):certify(a,b,e,1.)
 def test_identity_and_coverage_fail_closed(self):
  for mutate in [lambda b:b.update(stage=0),lambda b:b.update(attempt=1),lambda b:b.update(raw_Q=np.ones((1,1,3))),lambda b:b['raw_flux'].update({0:np.ones((1,1,4))})]:
   a,b,e=self.fixture();mutate(b)
   with self.assertRaises(ValueError):certify(a,b,e,1.)
 def test_nearest_even_tie(self):
  a,b,e=self.fixture()
  for s in [a,b]:s['raw_flux'][0]*=0;s['raw_Q'][:]=2**-53
  b['E']=a['E'].copy();e=a['E'].copy()
  self.assertEqual(certify(a,b,e,1.)['final_nearest_even_cells'],4)
  e[0,0,0]=math.nextafter(1.,math.inf)
  with self.assertRaisesRegex(ValueError,'final'):certify(a,b,e,1.)
class RawAuthenticationTest(unittest.TestCase):
 def setUp(self):
  import tempfile, json, h5py
  self.tmp=tempfile.TemporaryDirectory();self.folder=pathlib.Path(self.tmp.name)
  self.c=dict(ndim=1,ncomp=1,physics='euler',global_shape=[2,1,1],block_shape=[1,1,1],bounds=[0.,2.,0.,1.,0.,1.],boundary=['outflow']*3,unit_density=1.,unit_length=1.,unit_velocity=1.)
  self.meta=dict(config=self.c,build={'backend':'Serial'},stage=0,state_version=0,attempt=0,augmented_shape=[4,1,1],periodic_axes=[False]*3,lower_cm=[0.,0.,0.],upper_cm=[2.,1.,1.])
  self.c['radiation']={'mode':'coupled'}
  self.fm={**self.meta,'format':'map.radiation.fluid.rhs.audit.v1','rank':0,'hydro_rhs_zero':False,'fluid_reconstruction_mode':'mc_plm'}
  with h5py.File(self.folder/'fluid.h5','w') as f:
   f['metadata']=np.frombuffer(json.dumps(self.fm).encode(),dtype=np.uint8);f['block_ids']=np.array([0,1]);f['U']=np.ones((2,3,1,1,1));f['fluid_flux_x']=np.ones((2,3,1,1,2))
  self.manifest=dict(format='map.radiation.fluid.rhs.audit.v1',status='success',state_version=0,stage=0,attempt=0,fluid_reconstruction_mode='mc_plm',shards=[dict(file='fluid.h5',rank=0,sha256='')]);self.rehash()
  self.fields={'Qrad':np.zeros(4)}
 def tearDown(self):self.tmp.cleanup()
 def rehash(self):
  import hashlib,json
  self.manifest['shards'][0]['sha256']=hashlib.sha256((self.folder/'fluid.h5').read_bytes()).hexdigest()
  (self.folder/'fluid_manifest.json').write_text(json.dumps(self.manifest))
 def read(self):
  from radiation_fluid_metrics import read_stage_energy
  return read_stage_energy(self.folder,self.fields,self.meta,retain_raw=True)
 def edit(self,fn,rehash=True):
  import h5py
  with h5py.File(self.folder/'fluid.h5','r+') as f:fn(f)
  if rehash:self.rehash()
 def test_valid(self):self.assertEqual(self.read()['E'].size,2)
 def test_hash_tamper(self):
  self.edit(lambda f:f['U'].__setitem__((0,2,0,0,0),2.),False)
  with self.assertRaisesRegex(ValueError,'SHA'):self.read()
 def test_authenticated_duplicate_cells(self):
  self.edit(lambda f:f['block_ids'].__setitem__(1,0))
  with self.assertRaisesRegex(ValueError,'ownership'):self.read()
 def test_authenticated_nan_face(self):
  self.edit(lambda f:f['fluid_flux_x'].__setitem__((0,2,0,0,0),float('nan')))
  with self.assertRaisesRegex(ValueError,'nonfinite'):self.read()
 def test_authenticated_one_ulp_shared_face(self):
  self.edit(lambda f:f['fluid_flux_x'].__setitem__((1,2,0,0,0),math.nextafter(1.,math.inf)))
  with self.assertRaisesRegex(ValueError,'shared'):self.read()
 def test_authenticated_shard_stage(self):
  import json
  self.fm['stage']=1
  def modify(f):
   del f['metadata'];f['metadata']=np.frombuffer(json.dumps(self.fm).encode(),dtype=np.uint8)
  self.edit(modify)
  with self.assertRaisesRegex(ValueError,'stage identity'):self.read()
 def test_omitted_q_cell(self):
  self.fields['Qrad']=np.zeros(3)
  with self.assertRaises(ValueError):self.read()

class LedgerCompletenessTest(unittest.TestCase):
 def setUp(self):
  import tempfile,json,hashlib
  self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name)
  self.input=self.root/'input.ini';self.input.write_text('radiation_audit = none\n')
  self.summary=dict(new_accepted_steps=1,nstep=1,time=1.,restart_parent=None,config=dict(unit_density=1.,unit_velocity=1.,unit_length=1.,ndim=1),command=['solver','--input',str(self.input)],input_sha256=hashlib.sha256(self.input.read_bytes()).hexdigest())
  self.row=dict(step=1,attempt=0,time_start=0.,time_end=1.,dt_solver=1.,dt_seconds=1.,gas_delta_cgs=1.,source_integral_cgs=1.,fluid_boundary_integral_solver=0.,stages=[dict(state_version=0,stage=k,attempt=0,volume_source_cgs=1.,absolute_source_cgs=1.,boundary_flux_cgs=0.,absolute_boundary_flux_cgs=0.) for k in (0,1)])
 def tearDown(self):self.tmp.cleanup()
 def run_audit(self,rows=None):
  import json
  from radiation_metrics import audit_radiation
  (self.root/'run_summary.json').write_text(json.dumps(self.summary))
  (self.root/'radiation_steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in ([self.row] if rows is None else rows)))
  return audit_radiation(self.root)
 def test_explicit_legacy_ledger_only(self):
  r=self.run_audit();self.assertEqual(r['evidence_mode'],'ledger_only');self.assertEqual(r['raw_RHS_stages'],0);self.assertEqual(r['exact_storage_certificate_branch'],[])
 def test_missing_required_audit(self):
  import hashlib
  self.input.write_text('radiation_audit = moments\n');self.summary['input_sha256']=hashlib.sha256(self.input.read_bytes()).hexdigest()
  with self.assertRaisesRegex(ValueError,'required.*raw audits'):self.run_audit()
 def test_missing_or_hash_mismatched_input_no_downgrade(self):
  self.input.write_text('radiation_audit = stages\n')
  with self.assertRaisesRegex(ValueError,'hash'):self.run_audit()
 def test_empty_and_truncated_ledger(self):
  with self.assertRaisesRegex(ValueError,'coverage'):self.run_audit([])
  self.summary.update(new_accepted_steps=2,nstep=2,time=2.)
  with self.assertRaisesRegex(ValueError,'coverage'):self.run_audit()
 def test_zero_steps_initial_and_restart(self):
  self.summary.update(new_accepted_steps=0,nstep=0,time=0.)
  self.assertEqual(self.run_audit([])['evidence_mode'],'zero_step_no_rhs')
  self.summary.update(nstep=4,time=2.,restart_parent=dict(nstep=4,time=2.))
  self.assertEqual(self.run_audit([])['accepted_steps'],0)
 def test_restarted_range(self):
  self.summary.update(nstep=5,time=3.,restart_parent=dict(nstep=4,time=2.))
  self.row.update(step=5,time_start=2.,time_end=3.)
  for stage in self.row['stages']:stage['state_version']=4
  self.assertEqual(self.run_audit()['accepted_steps'],1)
 def test_bad_range_and_terminal_clock(self):
  for field,value in [('step',2),('time_start',.1),('time_end',float('nan'))]:
   row=copy.deepcopy(self.row);row[field]=value
   with self.subTest(field=field),self.assertRaises(ValueError):self.run_audit([row])
 def test_nonfinite_ledger_and_boolean_quantities(self):
  for key in ['gas_delta_cgs','source_integral_cgs','fluid_boundary_integral_solver','dt_solver','time_start','time_end']:
   for value in [float('nan'),float('inf'),True]:
    row=copy.deepcopy(self.row);row[key]=value
    with self.subTest(key=key,value=value),self.assertRaises(ValueError):self.run_audit([row])
  for key in ['volume_source_cgs','absolute_source_cgs','boundary_flux_cgs','absolute_boundary_flux_cgs']:
   row=copy.deepcopy(self.row);row['stages'][0][key]=float('nan')
   with self.subTest(stage_field=key),self.assertRaises(ValueError):self.run_audit([row])
 def test_malformed_stage_identity_and_count(self):
  for key,value in [('stage',False),('state_version',0.),('attempt',True)]:
   row=copy.deepcopy(self.row);row['stages'][0][key]=value
   with self.subTest(key=key),self.assertRaises(ValueError):self.run_audit([row])
  row=copy.deepcopy(self.row);row['stages'].pop()
  with self.assertRaises(ValueError):self.run_audit([row])

class RadiationShardIdentityTest(unittest.TestCase):
 def setUp(self):
  import tempfile
  self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def fixture(self,rank=0,ids=None,qdtype='f8',name='rank.h5',format='map.radiation.rhs.audit.v1'):
  import h5py,json,hashlib
  meta=dict(state_version=0,stage=0,attempt=0,rank=rank,format=format,config={},augmented_shape=[2,1,1])
  with h5py.File(self.root/'rank.h5','w') as f:
   f['metadata']=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8);f['global_node_ids']=np.array([0,1] if ids is None else ids);f['Qrad']=np.ones(2,dtype=qdtype)
  manifest=dict(state_version=0,stage=0,attempt=0,format='map.radiation.rhs.audit.v1',status='success',shards=[dict(file=name,rank=0,sha256=hashlib.sha256((self.root/'rank.h5').read_bytes()).hexdigest())])
  (self.root/'manifest.json').write_text(json.dumps(manifest))
 def read(self):
  from radiation_metrics import stage_fields
  return stage_fields(self.root)
 def test_rank_format_and_path(self):
  for kw in [dict(rank=True),dict(rank=1),dict(format='bogus'),dict(name='../rank.h5')]:
   self.fixture(**kw)
   with self.subTest(kw=kw),self.assertRaises(ValueError):self.read()
 def test_fractional_node_ids_rejected(self):
  self.fixture(ids=[0.,1.5])
  with self.assertRaisesRegex(ValueError,'integral dataset'):self.read()
 def test_narrowed_q_rejected(self):
  self.fixture(qdtype='f4')
  with self.assertRaisesRegex(ValueError,'binary64'):self.read()

if __name__=='__main__':unittest.main()
