"""Actual synthetic cert/raw/pop/HDF fixture; no physical-source generation."""
import copy,importlib.util,json,os,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
import h5py,numpy as np
sys.path.insert(0,str(ROOT/'solver/tools/opacity'))
from c1_assemble_flat_refinement import assemble_flat_arrays,flat_sources,raw_namespaces,geometry_contract,adaptive_geometry_contract,lineage_fields,publish_flat_prototype,pin,read_pin
spec=importlib.util.spec_from_file_location('flat3_shared_fixture',ROOT/'solver/tests/rt/composite_lineage_test.py');fixture_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture_module)

def context(folder,fourth=False):
 c=fixture_module.fixture(Path(folder),third=True,fourth=fourth);lineage=json.loads(c['lineage_path'].read_text());rows=[json.loads(s) for s in c['proof'].read_text().splitlines()];newcert={tuple(r['target']['key']):r['certificate'] for r in rows if r['owner']==('adaptive54_new_refinement' if fourth else 'new_refinement')}
 return c,lineage,newcert

class FlatAssemblyTests(unittest.TestCase):
 def test_flat3_reproduces_actual_table_and_preserves_prior_owners(self):
  with tempfile.TemporaryDirectory() as td:
   c,l,certs=context(td);prior=read_pin(l['prior_lineage']);before=copy.deepcopy(prior['sources']);arrays,rows,sources=assemble_flat_arrays(l['prior_lineage'],l['prior_assembly'],l['sources']['new_refinement'],certs)
   with h5py.File(c['table']) as h:
    for name,data in arrays.items():np.testing.assert_array_equal(data.view('u1'),h[name][...].view('u1'))
   self.assertEqual({o:sum(r['owner']==o for r in rows) for o in sources},dict(old=4,new=2,new_refinement=2));self.assertEqual({o:sources[o] for o in ('old','new')},before)
   out=Path(td)/'assembled-proof.jsonl';out.write_text(''.join(json.dumps(r)+'\n' for r in rows));result=lineage_fields(l['prior_lineage'],l['prior_assembly'],sources,pin(out),rows)
   self.assertEqual(set(result['sources']),{'old','new','new_refinement'});self.assertEqual(result['grid']['nested_input'],l['sources']['new']['input']);self.assertEqual(result['grid']['refined_input'],l['sources']['new_refinement']['input']);self.assertEqual(result['owner_counts'],l['owner_counts'])
   with h5py.File(c['table']) as h:metadata=json.loads(bytes(h['metadata'][...]))
   paths=publish_flat_prototype(l['prior_lineage'],l['prior_assembly'],l['sources']['new_refinement'],Path(td)/'published',certs,metadata)
   report=json.loads(paths['report'].read_text());self.assertFalse(report['accuracy_gates_executed']);self.assertEqual(report['status'],'assembled_unqualified_prototype')
   checked=dict(c);checked.update(lineage_path=paths['lineage'],assembly_path=paths['assembly'],table=paths['table'],proof=paths['proof'],data=dict(c['data'],opacity_table=pin(paths['table'])),generation=dict(identity_scope='composite_lineage_v1',lineage_receipt=pin(paths['lineage']),assembly_receipt=pin(paths['assembly'])))
   fixture_module.check(checked)
   partial=copy.deepcopy(l['sources']['new_refinement']);ip=Path(partial['index']['path']);index=json.loads(ip.read_text());index['status']='awaiting_parent_first_batch_review';ip.write_text(json.dumps(index));partial['index']=pin(ip)
   with self.assertRaisesRegex(ValueError,'completion'):publish_flat_prototype(l['prior_lineage'],l['prior_assembly'],partial,Path(td)/'partial-not-published',certs,metadata)
   self.assertFalse((Path(td)/'partial-not-published.h5').exists())
 def test_no_historical_resigning_recursive_source_or_raw_overlap(self):
  with tempfile.TemporaryDirectory() as td:
   c,l,certs=context(td);prior=read_pin(l['prior_lineage']);third=copy.deepcopy(l['sources']['new_refinement']);third['generation']['identity_scope']='composite_lineage_v1'
   with self.assertRaisesRegex(ValueError,'recursive'):flat_sources(prior,third)
   cases={o:read_pin(s['input']) for o,s in l['sources'].items()};cases['new_refinement']['states'][0]['key']=cases['old']['states'][0]['key']
   with self.assertRaisesRegex(ValueError,'overlap'):raw_namespaces(cases)
   sources=flat_sources(prior,l['sources']['new_refinement']);sources['old']['generation']['commit']='invented-new-commit'
   with self.assertRaisesRegex(ValueError,'historical'):lineage_fields(l['prior_lineage'],l['prior_assembly'],sources,l['node_provenance'],[])
 def test_prior_actual_bits_checked_after_coherent_hdf_repin(self):
  with tempfile.TemporaryDirectory() as td:
   c,l,certs=context(td);ap=Path(l['prior_assembly']['path']);assembly=json.loads(ap.read_text());table=Path(assembly['table']['path'])
   with h5py.File(table,'r+') as h:h['log_jets'][0,0,0,0]+=1e-7
   assembly['table']=pin(table);ap.write_text(json.dumps(assembly));newpin=pin(ap)
   with self.assertRaisesRegex(ValueError,'actual node bits'):assemble_flat_arrays(l['prior_lineage'],newpin,l['sources']['new_refinement'],certs)
 def test_actual_raw_key_not_only_declared_input_is_checked(self):
  with tempfile.TemporaryDirectory() as td:
   c,l,certs=context(td);source=copy.deepcopy(l['sources']['new_refinement']);index_path=Path(source['index']['path']);index=json.loads(index_path.read_text());entry=index['completed'][0];receipt_path=index_path.parent/entry['receipt'];receipt=json.loads(receipt_path.read_text());raw=index_path.parent/receipt['raw'];rows=[json.loads(r) for r in raw.read_text().splitlines()];rows[0]['state']['key']=['wrong-key','wrong-T'];raw.write_text(''.join(json.dumps(r)+'\n' for r in rows));receipt['raw_sha256']=pin(raw)['sha256'];receipt_path.write_text(json.dumps(receipt));entry['receipt_sha256']=pin(receipt_path)['sha256'];index_path.write_text(json.dumps(index));source['index']=pin(index_path)
   with self.assertRaisesRegex(ValueError,'exact input/state ID'):assemble_flat_arrays(l['prior_lineage'],l['prior_assembly'],source,certs)
 def test_cached_overlap_is_recomputed_not_inherited_zero_label(self):
  with tempfile.TemporaryDirectory() as td:
   c,l,certs=context(td);prior=read_pin(l['prior_lineage']);sources=flat_sources(prior,l['sources']['new_refinement']);path=Path(sources['new_refinement']['input']['path']);case=json.loads(path.read_text());row=json.loads(Path(prior['cached_references']['samples']['path']).read_text().splitlines()[0]);case['states'][0]['key']=[float(row['logrho']).hex(),float(row['logT']).hex()];path.write_text(json.dumps(case));sources['new_refinement']['input']=pin(path)
   with self.assertRaisesRegex(ValueError,'cached reference overlaps'):lineage_fields(l['prior_lineage'],l['prior_assembly'],sources,l['node_provenance'],[])
 def test_mask_and_rho_axis_change_rejected_without_new_source(self):
  with tempfile.TemporaryDirectory() as td:
   c,l,certs=context(td);cases={o:read_pin(s['input']) for o,s in l['sources'].items()};pa=read_pin(l['prior_assembly'])
   with h5py.File(pa['table']['path']) as h:prior={k:h[k][...] for k in ('logrho','logT','valid_cell','mask_reason_flags')}
   final=copy.deepcopy(cases['new_refinement']);final['valid_cell'][0][0]=0;final['mask_reason_flags'][0][0]=8
   with self.assertRaisesRegex(ValueError,'mask'):geometry_contract(cases['old'],cases['new'],final,prior)
   final=copy.deepcopy(cases['new_refinement']);final['logrho']=[0.,.5,1.];final['valid_cell']*=2;final['mask_reason_flags']*=2;final['physical_parent_cell']*=2
   with self.assertRaisesRegex(ValueError,'rho axis'):geometry_contract(cases['old'],cases['new'],final,prior)

 def test_flat4_complete_publication_preserves_all_three_prior_sources(self):
  with tempfile.TemporaryDirectory() as td:
   c,l,certs=context(td,fourth=True);fourth=l['sources']['adaptive54_new_refinement'];prior=read_pin(l['prior_lineage']);arrays,rows,sources=assemble_flat_arrays(l['prior_lineage'],l['prior_assembly'],fourth,certs)
   with h5py.File(c['table']) as h:
    for name,value in arrays.items():np.testing.assert_array_equal(value.view('u1'),h[name][...].view('u1'))
    metadata=json.loads(bytes(h['metadata'][...]))
   self.assertEqual({o:sources[o] for o in prior['sources']},prior['sources'])
   self.assertEqual({o:sum(r['owner']==o for r in rows) for o in sources},dict(old=4,new=2,new_refinement=2,adaptive54_new_refinement=2))
   paths=publish_flat_prototype(l['prior_lineage'],l['prior_assembly'],fourth,Path(td)/'flat4',certs,metadata)
   emitted=read_pin(pin(paths['lineage']));self.assertEqual(emitted['grid']['adaptive_input'],fourth['input']);self.assertEqual(emitted['grid']['refined_input'],prior['grid']['refined_input']);self.assertEqual(emitted['union_training']['adaptive54_new_refinement_states'],26)
   checked=dict(c,lineage_path=paths['lineage'],assembly_path=paths['assembly'],table=paths['table'],proof=paths['proof'],data=dict(c['data'],opacity_table=pin(paths['table'])),generation=dict(identity_scope='composite_lineage_v1',lineage_receipt=pin(paths['lineage']),assembly_receipt=pin(paths['assembly'])))
   self.assertEqual(fixture_module.check(checked)['consumed_nodes'],10)
 def test_adaptive_midpoint_mapping_and_feedback_epoch_are_exact(self):
  with tempfile.TemporaryDirectory() as td:
   c,l,certs=context(td,fourth=True);previous=read_pin(l['sources']['new_refinement']['input']);final=read_pin(l['sources']['adaptive54_new_refinement']['input']);adaptive_geometry_contract(previous,final)
   for field in ('logT','prior_T_node_new_indices','prior_cell_j','feedback_epoch','split_prior_T_intervals'):
    bad=copy.deepcopy(final)
    if field=='logT':bad[field][1]+=.001
    elif field=='feedback_epoch':bad[field]='prefix5040'
    elif field=='split_prior_T_intervals':bad[field]=[0,0]
    else:bad[field][1]+=1
    with self.subTest(field=field),self.assertRaises(ValueError):adaptive_geometry_contract(previous,bad)

 def test_flat4_missing_duplicate_owner_and_old_bits_failclosed(self):
  for defect in ('missing_owner','duplicate_raw_owner','prior_bits','source_identity','diagnostic_pilot','rho_axis','mask'):
   with self.subTest(defect=defect),tempfile.TemporaryDirectory() as td:
    c,l,certs=context(td,fourth=True);fourth=copy.deepcopy(l['sources']['adaptive54_new_refinement']);prior=read_pin(l['prior_lineage'])
    if defect=='missing_owner':
     prior['sources'].pop('new_refinement')
     with self.assertRaises(ValueError):flat_sources(prior,fourth)
     continue
    if defect=='duplicate_raw_owner':
     cases={o:read_pin(z['input']) for o,z in l['sources'].items()};cases['adaptive54_new_refinement']=cases['new_refinement']
     with self.assertRaisesRegex(ValueError,'overlap'):raw_namespaces(cases)
     continue
    ap=Path(l['prior_assembly']['path']);assembly=read_pin(l['prior_assembly'])
    if defect=='prior_bits':
     with h5py.File(assembly['table']['path'],'r+') as h:h['log_jets'][0,0,1,0]+=1e-7
     assembly['table']=pin(assembly['table']['path']);ap.write_text(json.dumps(assembly))
    if defect=='diagnostic_pilot':
     ip=Path(fourth['input']['path']);case=read_pin(fourth['input']);case['source_namespace']='adaptive54_interval93_diagnostic_only';ip.write_text(json.dumps(case));fourth['input']=pin(ip)
     with self.assertRaisesRegex(ValueError,'namespace'):flat_sources(prior,fourth)
     continue
    if defect=='source_identity':
     fourth['generation']['identity']['runner_sha256']='0'*64
    if defect in ('rho_axis','mask'):
     case=read_pin(fourth['input']);original=read_pin(l['sources']['old']['input']);previous=read_pin(l['sources']['new_refinement']['input'])
     with h5py.File(assembly['table']['path']) as h:actual={k:h[k][...] for k in ('logrho','logT','valid_cell','mask_reason_flags')}
     if defect=='rho_axis':case['logrho'][1]=1.01
     else:case['valid_cell'][0][0]=0;case['mask_reason_flags'][0][0]=8
     with self.assertRaises(ValueError):geometry_contract(original,previous,case,actual)
     continue
    with self.assertRaises(ValueError):assemble_flat_arrays(l['prior_lineage'],pin(ap),fourth,certs)

if __name__=='__main__':unittest.main()
