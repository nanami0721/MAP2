#!/usr/bin/env python3
"""Qualification integrity checks; no solver or large grid is launched."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]
PATH=ROOT/'solver/tools/rt_stage3/spatial_campaign.py'
spec=importlib.util.spec_from_file_location('spatial_campaign_under_test',PATH)
campaign=importlib.util.module_from_spec(spec);spec.loader.exec_module(campaign)


def supplement():
 return {'status':'test_fixture_parent_frozen_approved','plan':{
  'independent_reference':{'sha256':campaign.REFERENCE_D1_SHA},
  'norms':{'discrete_reference_scaled_Linf_max_proposal':1e-10,'asymptotic_D1_Qrad_order_min':1.8,'asymptotic_D1_Qface_order_min':1.8,'finest_continuum_L1_max':.001},
  'cases':[{'N':N,'id':f'approved-MMS-D1-N{N}'} for N in [256,512,1024]]}}


class Integrity(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.plan=campaign.read(ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json')
  cls.groups=campaign.definitions(cls.plan)
  cls.cases=campaign.all_cases(cls.groups,campaign.supplement_definition(supplement()))

 def test_approved_reference_payloads_are_byte_exact(self):
  self.assertEqual(hashlib.sha256(campaign.REFERENCE_D1_SOURCE.encode()).hexdigest(),'8cd4b3730e548113ca0b1334145d99b6cf16d8318b5bf723ee228cc02e4cca92')
  self.assertEqual(hashlib.sha256(campaign.REFERENCE_SCALAR_SOURCE.encode()).hexdigest(),'523a30ee471c8cf610412b7e68d1cac04a3018d7dfffcf8fac8eff8fab4ff069')

 def test_changed_physical_group_is_rejected(self):
  altered=copy.deepcopy(self.plan)
  next(g for g in altered['groups'] if g['id']=='space_transport')['cases'][0]['shape']=[32]
  with self.assertRaisesRegex(ValueError,'physical case group changed'):campaign.definitions(altered)

 def test_bindings_cover_exact_native_catalog_and_real_validators(self):
  recipe={'complete_matrix':True,'cases':copy.deepcopy(self.cases)}
  for row in recipe['cases']:row['input']={'path':'/nonexecuted/frozen-input','sha256':'b'*64}
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory)/'recipe.json';p.write_text(json.dumps(recipe))
   b=campaign.binding_bundle(p,recipe,ROOT,'/nonexecuted/newrun','a'*64,'cpu-serial-release')
  self.assertEqual(len(b['tasks']),54)
  for row in recipe['cases']:
   task=b['tasks'][row['task_id']];static=row['group']!='physical_energy_refinement'
   self.assertEqual(task['commands'][0]['argv'][0],str(ROOT/'scripts'/('run-rt' if static else 'run')))
   self.assertEqual(task['commands'][1]['argv'],[str(ROOT/'scripts'/('validate-rt' if static else 'validate')),'--run-dir',str(Path(task['run_summary']).parent)])
   self.assertTrue(all(c['expect']==0 and c['timeout_seconds']>0 for c in task['commands']))
   self.assertTrue(all(c['role'] in ['launch','validate'] for c in task['commands']))
   self.assertNotIn('sha256',str(task['raw_receipt_paths']))
  self.assertEqual({k for k in b['tasks'] if k.startswith('gate:')},{'gate:'+g for g in campaign.GATES})

 def test_wrong_input_or_output_path_cannot_relabel_an_old_run(self):
  old={'command':['native','--input','/old/input.json','--run-dir','/old/development']}
  with self.assertRaisesRegex(ValueError,'newly bound'):campaign.runtime_command(old,'/new/input.json','/new/final')

 def test_old_pass_report_is_rejected_before_raw_validation(self):
  with tempfile.TemporaryDirectory() as directory:
   row=copy.deepcopy(self.cases[0]);row['input']={'path':'/unused','sha256':'b'*64};recipe={'cases':[row]}
   p=campaign.paths(directory,row['task_id'])['case_report'];campaign.write_new(p,{'status':'pass','source_sha256':'a'*64,'task_id':row['task_id']})
   with patch.object(campaign,'expected_source'):
    with self.assertRaisesRegex(ValueError,'not from this final source'):campaign.load_reports('/unused/recipe',recipe,ROOT,directory,'c'*64,['space_transport'])

 def test_partial_prepare_never_becomes_final_and_tamper_is_caught(self):
  with tempfile.TemporaryDirectory() as directory:
   base=Path(directory);approval=base/'approval.json';approval.write_text(json.dumps(supplement()))
   output=base/'prepared';task=self.cases[0]['task_id']
   args=types.SimpleNamespace(source_root=ROOT,root=output,plan=ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json',approval=None,supplement_approval=approval,select=[task])
   with contextlib.redirect_stdout(io.StringIO()):campaign.prepare(args)
   recipe_path=output/'recipe.json';recipe=campaign.verify_recipe(recipe_path,ROOT)
   self.assertFalse(recipe['complete_matrix']);self.assertEqual(len(recipe['cases']),1)
   with self.assertRaisesRegex(ValueError,'partial'):campaign.binding_bundle(recipe_path,recipe,ROOT,base/'newrun','a'*64,'cpu-serial-release')
   Path(recipe['cases'][0]['input']['path']).write_text('corrupt input')
   with self.assertRaisesRegex(ValueError,'artifact changed'):campaign.verify_recipe(recipe_path,ROOT)

 def test_real_numerical_component_failure_is_not_hidden_by_amendment(self):
  rows=[]
  for row in self.cases:
   if row['group']!='space_transport':continue
   c=row['case'];D=c['ndim'];N=c['shape'][0];value=.01/N**(2 if D==1 else 1)
   numerical={'id':c['id'],'family':c['family'],'ndim':D,'N':N,'norms':{k:{'L1':value,'Linf':value} for k in ['I','J','F','Qabs','Qface','Qrad','Iface','Fface']}}
   rows.append((row,{'numerical':numerical}))
  self.assertTrue(campaign.original_space(rows)[0])
  bad=next(report['numerical'] for row,report in rows if row['case']['ndim']==2 and row['case']['shape'][0]==64 and row['case']['family']=='quadratic_manufactured')
  bad['norms']['I']['L1']=.1
  self.assertFalse(campaign.original_space(rows)[0])

 def test_field_shape_mismatch_never_broadcasts_to_a_false_pass(self):
  _,_,np,_=campaign.readers(ROOT)
  with self.assertRaisesRegex(ValueError,'broadcasting is prohibited'):
   campaign.compare_fields(np.zeros((3,1)),np.zeros(3),1.,np)

 def test_duplicate_raw_ids_and_nonfinite_fields_are_rejected(self):
  _,_,np,h5py=campaign.readers(ROOT)
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory)/'rank.h5'
   with h5py.File(p,'w') as f:
    f['global_node_ids']=np.array([0,1,2],dtype='i8');f['face_id']=np.array([0,1],dtype='i8');f['F']=np.zeros((3,3))
   manifest={'augmented_shape':[3,1,1],'shards':[{'file':p.name,'sha256':campaign.sha(p)}]};case={'ndim':1,'shape':[1]}
   self.assertTrue(campaign.raw_integrity(directory,manifest,case,np,h5py)['all_numeric_datasets_finite'])
   with h5py.File(p,'r+') as f:f['global_node_ids'][:]=[0,1,1]
   manifest['shards'][0]['sha256']=campaign.sha(p)
   with self.assertRaisesRegex(ValueError,'invalid/duplicate augmented node'):
    campaign.raw_integrity(directory,manifest,case,np,h5py)
   with h5py.File(p,'r+') as f:f['global_node_ids'][:]=[0,1,2];f['F'][2,1]=float('nan')
   manifest['shards'][0]['sha256']=campaign.sha(p)
   with self.assertRaisesRegex(ValueError,'nonfinite raw dataset F'):
    campaign.raw_integrity(directory,manifest,case,np,h5py)

 def test_missing_independent_SC_cannot_pass_limited_MMS_gate(self):
  rows=[]
  for row in self.cases:
   c=row['case']
   if row['group']=='physical_energy_refinement':continue
   numerical={'id':c['id'],'ndim':c['ndim'],'N':c['shape'][0],'family':c['family'],'norms':{'Qrad':{'L1':1e-5}}}
   rows.append((row,{'numerical':numerical,'independent_discrete_reference':None}))
  with self.assertRaisesRegex(ValueError,'independent N16 discrete solution missing'):campaign.limited_mms(rows)

if __name__=='__main__':unittest.main()
