#!/usr/bin/env python3
"""Fast negative controls for legacy metadata, field and clock proofs."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
spec=importlib.util.spec_from_file_location('legacy_campaign_under_test',ROOT/'solver/tools/rt_stage3/legacy_campaign.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def native_fixture(folder,np,h5py):
 folder.mkdir();source='a'*64
 config={'ndim':1,'ncomp':1,'global_shape':[2,1,1],'block_shape':[1,1,1],'physics':'ideal_mhd','eos':'ideal_gas','unit_density':1,'unit_length':1,'unit_velocity':1,'eos_table_sha256':'none','eos_atomic_sha256':'none','eos_abundance_sha256':'none','eos_energy_zero':'ideal-gas-thermal-zero'}
 clock={'time':.02,'dt':.01,'nstep':2,'rejected':0,'retries':0,'next_event':2,'origin':None,'restart_parent':None}
 meta={'schema_version':4,'kind':'checkpoint','config':config,'clock':clock,'source_sha256':source,'fields':[]}
 p=folder/'rank_0.h5'
 with h5py.File(p,'w') as f:
  f['metadata']=np.frombuffer(json.dumps(meta).encode(),dtype='u1');f['block_ids']=np.array([0,1],dtype='i4');f['U']=np.array([[[[[1.]]],[[[.1]]],[[[2.5]]]],[[[[1.]]],[[[.1]]],[[[2.5]]]]]);f['BxFace']=np.full((2,1,1,1,2),.1);f['Bcell_derived']=np.full((2,1,1,1,1),.1);f['pressure_derived']=np.ones((2,1,1,1))
 manifest=dict(meta,shards=[{'file':p.name,'sha256':m.sha(p),'block_ids':[0,1]}]);(folder/'manifest.json').write_text(json.dumps(manifest));return folder/'manifest.json'


class LegacyIntegrity(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.np,cls.h5py,cls.nd=m.libraries(ROOT)

 def test_schema3_conversion_updates_embedded_metadata_and_checksum(self):
  with tempfile.TemporaryDirectory() as directory:
   d=Path(directory);source=native_fixture(d/'source',self.np,self.h5py);before=m.sha(source.parent/'rank_0.h5');receipt=m.convert_fixture(source,d/'schema3',3,'a'*64,self.np,self.h5py);j,fields=m.all_fields(d/'schema3/manifest.json',self.np,self.h5py)
   self.assertEqual(j['schema_version'],3);self.assertNotIn('eos',j['config']);self.assertFalse(j['compatibility_fixture']['historical_archive']);self.assertNotEqual(before,j['shards'][0]['sha256']);self.assertEqual(j['shards'][0]['sha256'],m.sha(d/'schema3/rank_0.h5'));self.assertEqual(receipt['clock'],m.read(source)['clock']);self.assertTrue(all(v['bitwise_equal'] for v in receipt['numeric_copy_check'].values()));self.assertIn('BxFace',fields)
   with self.h5py.File(d/'schema3/rank_0.h5') as f:self.assertEqual(m.read_metadata(f),{k:v for k,v in j.items() if k!='shards'})

 def test_manifest_only_schema_edit_is_not_a_valid_fixture(self):
  with tempfile.TemporaryDirectory() as directory:
   p=native_fixture(Path(directory)/'source',self.np,self.h5py);j=m.read(p);j['schema_version']=3;p.write_text(json.dumps(j))
   with self.assertRaisesRegex(ValueError,'embedded checkpoint metadata mismatch'):m.all_fields(p,self.np,self.h5py)

 def test_schema4_keeps_EOS_identity_and_source_file_untouched(self):
  with tempfile.TemporaryDirectory() as directory:
   d=Path(directory);p=native_fixture(d/'source',self.np,self.h5py);before=m.pin(p);row=m.convert_fixture(p,d/'schema4',4,'a'*64,self.np,self.h5py);self.assertEqual(m.pin(p),before);self.assertEqual(m.read(d/'schema4/manifest.json')['config']['eos'],'ideal_gas');self.assertEqual(row['schema'],4)

 def test_corrupt_shard_hash_cannot_be_converted(self):
  with tempfile.TemporaryDirectory() as directory:
   d=Path(directory);p=native_fixture(d/'source',self.np,self.h5py);j=m.read(p);j['shards'][0]['sha256']='b'*64;p.write_text(json.dumps(j))
   with self.assertRaisesRegex(ValueError,'checksum mismatch'):m.convert_fixture(p,d/'bad',3,'a'*64,self.np,self.h5py)

 def test_nondefault_physical_units_are_not_falsely_projected_to_schema3(self):
  with tempfile.TemporaryDirectory() as directory:
   d=Path(directory);p=native_fixture(d/'source',self.np,self.h5py);j=m.read(p);j['config']['unit_density']=1e-7;p.write_text(json.dumps(j))
   with self.assertRaisesRegex(ValueError,'ideal/default-unit'):m.convert_fixture(p,d/'bad',3,'a'*64,self.np,self.h5py)

 def test_all_face_fields_are_compared_not_only_cell_averages(self):
  a={'U':self.np.zeros((3,1,1,2)),'BxFace':self.np.full((1,1,1,3),.1),'Bcell_derived':self.np.full((1,1,1,2),.1)};b={k:v.copy() for k,v in a.items()};b['BxFace'][0,0,0,1]+=.01
  with self.assertRaisesRegex(ValueError,'raw field comparison failed: BxFace'):m.compare_fields(a,b,self.np)

 def test_zero_restore_clock_is_exact_and_counter_types_are_checked(self):
  a={'time':.02,'dt':.01,'nstep':2,'rejected':0,'retries':0,'next_event':2};b=dict(a,nstep=3)
  with self.assertRaisesRegex(ValueError,'clock integer differs'):m.compare_clock(a,b,True)
  b=dict(a,time=float(self.np.nextafter(.02,1)))
  with self.assertRaisesRegex(ValueError,'clock float differs'):m.compare_clock(a,b,True)

 def test_shapes_cannot_broadcast_in_full_field_comparison(self):
  with self.assertRaisesRegex(ValueError,'field shape mismatch'):m.compare_fields({'U':self.np.zeros((3,1,1,2))},{'U':self.np.zeros((3,1,2))},self.np)

 def test_old_native_command_paths_cannot_be_relabelled(self):
  with self.assertRaisesRegex(ValueError,'cannot be relabelled'):m.runtime_input_command({'command':['binary','--input','/old/input','--run-dir','/old/run']},'/new/input','/new/run')

 def test_preexisting_attempt_cannot_be_skipped_as_a_pass(self):
  with tempfile.TemporaryDirectory() as directory:
   d=Path(directory);run=d/'oldrun';run.mkdir()
   args=types.SimpleNamespace(source_root=ROOT,recipe=d/'unused',case='case',run_root=d,expected_source='a'*64)
   with patch.object(m,'verify_recipe',return_value={}),patch.object(m,'expected_source'),patch.object(m,'launch_spec',return_value=({}, {'path':str(d/'inp'),'sha256':'b'*64},run,d/'receipt',[])),patch.object(m,'checked'):
    with self.assertRaisesRegex(FileExistsError,'retain old native attempt'):m.launch(args)

if __name__=='__main__':unittest.main()
