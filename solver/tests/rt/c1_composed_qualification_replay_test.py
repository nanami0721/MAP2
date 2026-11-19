#!/usr/bin/env python3
"""Real synthetic HDF queries/source journals; no physics solves or random draw."""
import copy,json,math,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/opacity'))
sys.path.insert(0,str(ROOT/'solver/tests/rt'))
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
import numpy as np
import h5py
import c1_composed_qualification_replay as cq
from composite_lineage_test import fixture,pin,write,read,sha,json_dataset
from opacity_reference import OpacityReference


def full_reference(point):
    x,y=point['x'],point['y'];F=.2*x+.3*y+.01*x*y;D=[[.2+.01*y,.3+.01*x]]*2
    high=dict(means=dict(planck=math.exp(F),rosseland=math.exp(F+.1)),log_derivatives=D,response_h_halving_change=[[0.,0.],[0.,0.]],UV_envelope=dict(planck=0.,rosseland=0.),KKT={f'{a}:{h}':dict(weighted_Hessian_min_eigenvalue=1.,relative_constraint_residual=0.,KKT_active_residual=0.,composition_response_norm=0.) for a in ['rho','T'] for h in [2e-5,1e-5]},equilibrium_residuals={k:0. for k in ['element_residual','charge_residual','moment_residual','chemical_macro_reaction_residual']})
    return dict(order4=dict(fine=high,coarse_forcing=high),order2=dict(fine=high))


def synthetic(base):
    c=fixture(base,third=True);lineage=read(c['lineage_path']);table=OpacityReference(c['table'],sha(c['table']));template=read(lineage['sources']['new']['input']['path']);allpoints=[]
    for j in range(3):
        for slot in range(4):
            x=.15+.2*slot;y=table.y[j]+(.1+.2*slot)*(table.y[j+1]-table.y[j]);allpoints.append(dict(x=x,y=float(y),key=[float(x).hex(),float(y).hex()],rho=math.exp(x),T=math.exp(y),i=0,j=j,sample=slot))
    sources=[];entries=[]
    for source_id,points in [(cq.IDS[0],allpoints[:8]),(cq.IDS[1],allpoints[8:])]:
        folder=base/source_id;folder.mkdir();points=copy.deepcopy(points)
        for sid,p in enumerate(points):p['state_id']=sid
        case={k:copy.deepcopy(template[k]) for k in ['identity','logrho','logT','valid_cell','mask_reason_flags']};case.update(nodes=[],states=points,format='map.opacity.composed_random_supplement_input.v1',selected_on_table=pin(c['table']))
        inp=folder/'input.json';write(inp,case);auth=read(lineage['sources']['new']['authorization']['path']);auth['input_sha256']=sha(inp);auth['generator_dependencies']=c['deps'];ap=folder/'auth.json';write(ap,auth)
        ref=Path(lineage['sources']['new']['reference_acceptance']['path']);identity=dict(input_sha256=sha(inp),runner_sha256=auth['runner_sha256'],authorization_sha256=sha(ap),reference_acceptance_sha256=sha(ref));groups=[]
        for gid,p in enumerate(points):
            raw=folder/f'T{gid:04d}.states.jsonl';raw.write_text(json.dumps(dict(state=p,reference=full_reference(p),controls=dict(passed=True)))+'\n');pop=folder/f'T{gid:04d}.populations.h5'
            with h5py.File(pop,'w') as f:
                json_dataset(f,'metadata',dict(identity=identity));f['state_id']=[p['state_id']];f['rho']=[p['rho']];f['T']=[p['T']];f['solved']=np.ones(1,dtype='u1');f['resolved_n']=np.ones((1,2))
            receipt=folder/f'T{gid:04d}.json';write(receipt,dict(status='complete',identity=identity,states=1,raw=raw.name,raw_sha256=sha(raw),populations=pop.name,populations_sha256=sha(pop)))
            groups.append(dict(key=p['key'][1],receipt=receipt.name,receipt_sha256=sha(receipt),states=1))
            role=('validation_informed' if p['state_id']==0 else 'existing_frozen_not_yet_scored') if source_id==cq.IDS[0] else 'new_supplement'
            entries.append(dict(target_cell=[p['i'],p['j']],slot=p['sample'],source_id=source_id,source_state_id=p['state_id'],key=p['key'],reference_role=role))
        index=folder/'index.json';write(index,dict(status='all_raw_states_and_mixed_jets_complete_not_opacity_table',identity=identity,cause=None,completed=groups))
        continuation=folder/'continue.json';write(continuation,dict(status='parent_accepted_first_c1_batch_continue',authorization_sha256=sha(ap)))
        sources.append(dict(id=source_id,input=pin(inp),index=pin(index),authorization=pin(ap),reference_acceptance=pin(ref),continuation_receipts=[pin(continuation)]))
    return c,table,sources,entries


def independent32_fixture(base,table,table_path):
    folder=base/'parent32';folder.mkdir();protected=[];source=dict(id='parent1024',points={},references={})
    for pid in range(32):
        x=.1+.8*(pid+.5)/32;y=1.1;p=dict(id=pid,stratum='synthetic',key=[float(x).hex(),float(y).hex()],x=x,y=y,rho=math.exp(x),T=math.exp(y),original_cell=[0,0],independent_integral_and_FD_check=True)
        protected.append(p);source['points'][pid]=dict(p,state_id=pid);high=full_reference(p)['order4']['fine'];source['references'][tuple(p['key'])]=(np.array([high['means'][m] for m in ['planck','rosseland']]),np.array(high['log_derivatives']),{})
    pp=folder/'points.json';write(pp,dict(seed=2026111802,points=protected))
    checker=folder/'review_c1_fresh_integrals.py';checker.write_text('# synthetic test method, never production evidence\n')
    helpers=[]
    for name in ['opacity_reference.py','potential_reference.py','john_reference.py']:
        h=folder/name;h.write_text('# synthetic test helper\n');helpers.append(h)
    release=folder/'release.json';write(release,dict(status='parent_released_independent_C1_fresh_integrals',points=str(pp),table=str(table_path),files=[pin(v) for v in [checker,pp,table_path,*helpers]]))
    rows=[]
    for p in protected:
        coords=[(p['rho'],p['T'])]
        for h in [2e-4,1e-4]:coords.extend([(p['rho']*np.exp(h),p['T']),(p['rho']*np.exp(-h),p['T']),(p['rho'],p['T']*np.exp(h)),(p['rho'],p['T']*np.exp(-h))])
        raw=[];values=[]
        for rho,T in coords:
            x,y=math.log(rho),math.log(T);F=.2*x+.3*y+.01*x*y;v=[math.exp(F),math.exp(F+.1)];values.append(v);raw.append(dict(rho=rho,T=T,result=dict(planck=v[0],rosseland=v[1],component_planck=dict(synthetic=v[0]),intervals=1)))
        values=np.array(values);Ds=[]
        for start,h in [(1,2e-4),(5,1e-4)]:Ds.append(np.stack([(np.log(values[start])-np.log(values[start+1]))/(2*h),(np.log(values[start+2])-np.log(values[start+3]))/(2*h)],axis=-1))
        D=Ds[1];actual=[table.evaluate(p['rho'],p['T'],m) for m in ['planck','rosseland']];savedtable=[dict(kappa=float(q['kappa']),dlogrho=float(q['dlogk_dlogrho']),dlogT=float(q['dlogk_dlogT'])) for q in actual];k=np.array([q['kappa'] for q in actual]);dd=np.array([[q['dlogk_dlogrho'],q['dlogk_dlogT']] for q in actual])
        result=dict(point=p,raw=raw,reference_derivatives=D.tolist(),FD_change=abs(Ds[0]-D).tolist(),FD_budget=(.001*np.maximum(abs(D),.1)).tolist(),table=savedtable,kappa_error=abs(k/values[0]-1).tolist(),derivative_error=abs(dd-D).tolist(),derivative_budget=(.01*np.maximum(abs(D),.1)).tolist(),status='pass')
        path=folder/('point-%04d.json'%p['id']);write(path,result);rows.append(dict(id=p['id'],path=path.name,sha256=sha(path)))
    report=folder/'REPORT.json';write(report,dict(status='pass',release_sha256=sha(release),rows=rows))
    return dict(parent32_report=pin(report),parent32_release=pin(release),parent32_checker=pin(checker),protected_input=pin(pp),table=pin(table_path)),protected,source


class ComposedTest(unittest.TestCase):
    def load(self,c,table,records):return [cq.load_source(r,table,root=c['root']) for r in records]

    def test_flat4_training_set_requires_every_unique_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=fixture(Path(tmp),fourth=True);lineage=read(c['lineage_path']);table=OpacityReference(c['table'],sha(c['table']));manifest=dict(training_lineage=pin(c['lineage_path']),training_inputs=[v['input'] for v in lineage['sources'].values()])
            self.assertEqual(len(cq.training_keys(manifest,table)),130)
            for bad in (manifest['training_inputs'][:-1],manifest['training_inputs'][:-1]+manifest['training_inputs'][:1]):
                with self.assertRaises(ValueError):cq.training_keys(dict(manifest,training_inputs=bad),table)

    def test_adaptive_epoch_requires_full_feedback_and_exact_four_source_geometry(self):
        for defect in ('none','prefix_epoch','prefix_index','wrong_index','feedback','geometry','source','epoch'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp);c=fixture(base,fourth=True);lineage=read(c['lineage_path']);table=OpacityReference(c['table'],sha(c['table']))
                geometry=base/'reviewed-geometry.json';write(geometry,dict(logrho=table.x.tolist(),logT=table.y.tolist(),valid_cell=table.valid.tolist()))
                feedback=base/'full-feedback.json';write(feedback,dict(source_complete=True,status='parent_refined_interpolation_failed',families=[dict(count=30324)]))
                index=dict(status='all_raw_states_and_mixed_jets_complete_not_opacity_table',identity=dict(input_sha256=cq.FROZEN['input_sha256']),completed=[dict(states=61 if n<84 else 60) for n in range(504)])
                epoch=dict(candidate_epoch='adaptive54-full30324-v1',feedback_epoch='full30324-complete-validation-informed-99c72f4c-v1',complete_original_flow_used_for_refinement=True,original_source_at_candidate_freeze=dict(sha256='a'*64),original_feedback_report_sha256=sha(feedback),geometry=pin(geometry))
                original=dict(index=dict(sha256='a'*64));manifest=dict(training_lineage=pin(c['lineage_path']),original_feedback_report=pin(feedback))
                constants=dict(ADAPTIVE_ORIGINAL_INDEX_SHA='a'*64,ADAPTIVE_FEEDBACK_SHA=sha(feedback),ADAPTIVE_GEOMETRY_SHA=sha(geometry),ADAPTIVE_INPUT_SHA=lineage['sources']['adaptive54_new_refinement']['input']['sha256'])
                if defect=='prefix_epoch':epoch['complete_original_flow_used_for_refinement']=False
                if defect=='prefix_index':index['status']='failed_raw_evidence_preserved';index['completed']=index['completed'][:80]
                if defect=='wrong_index':original['index']['sha256']='b'*64
                if defect=='feedback':write(feedback,dict(source_complete=True,status='parent_refined_interpolation_failed',families=[dict(count=30323)]));manifest['original_feedback_report']=pin(feedback);constants['ADAPTIVE_FEEDBACK_SHA']=sha(feedback);epoch['original_feedback_report_sha256']=sha(feedback)
                if defect=='geometry':table.x=table.x.copy();table.x[0]-=.1
                if defect=='source':constants['ADAPTIVE_INPUT_SHA']='c'*64
                if defect=='epoch':epoch['candidate_epoch']='T16_prefix5040_v1'
                with patch.multiple(cq,**constants):
                    if defect=='none':cq.adaptive_feedback_contract(manifest,epoch,index,original,table)
                    else:
                        with self.assertRaises(ValueError):cq.adaptive_feedback_contract(manifest,epoch,index,original,table)

    def test_actual_hdf_queries_preserve_all_raw_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,table,records,entries=synthetic(Path(tmp));sources=self.load(c,table,records);before=copy.deepcopy([s['case']['states'] for s in sources])
            summary,journal=cq.evaluate_coverage(entries,sources,table,{0})
            self.assertTrue(summary['numerical_gates_pass']);self.assertEqual(summary['scored_points'],12);self.assertEqual(summary['observed_slots_per_cell_histogram'],{'4':3});self.assertLess(np.max(summary['maximum_derivative_budget_ratio']),1e-10)
            self.assertEqual(before,[s['case']['states'] for s in sources]);self.assertEqual(journal[0]['original_point'],sources[0]['points'][0])
            # Change the actual queried table, without any saved-score shortcut.
            table.jets[...,0]+=.02
            summary2,_=cq.evaluate_coverage(entries,sources,table,{0})
            self.assertFalse(summary2['numerical_gates_pass']);self.assertEqual(len(summary2['failed_identities']),12)

    def test_wrong_slots_cells_keys_sources_roles_missing_or_duplicate_rejected(self):
        defects=['cell','slot','key','source','id','role','missing','duplicate']
        for defect in defects:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                c,table,records,entries=synthetic(Path(tmp));sources=self.load(c,table,records)
                if defect=='cell':entries[0]['target_cell']=[0,2]
                if defect=='slot':entries[0]['slot']=4
                if defect=='key':entries[0]['key']=entries[1]['key']
                if defect=='source':entries[0]['source_id']='not_original'
                if defect=='id':entries[0]['source_state_id']=99
                if defect=='role':entries[0]['reference_role']='new_supplement'
                if defect=='missing':entries.pop()
                if defect=='duplicate':entries[-1]=copy.deepcopy(entries[0])
                with self.assertRaises(ValueError):cq.evaluate_coverage(entries,sources,table,{0})

    def test_stopped_partial_source_wrong_identity_or_duplicate_group_rejected(self):
        for defect in ['stopped','awaiting','identity','group']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                c,table,records,entries=synthetic(Path(tmp));record=records[0];path=Path(record['index']['path']);index=read(path)
                if defect=='stopped':index['status']='failed_raw_evidence_preserved';index['cause']='KeyboardInterrupt()'
                if defect=='awaiting':index['status']='awaiting_parent_first_batch_review'
                if defect=='identity':index['identity']['input_sha256']='0'*64
                if defect=='group':index['completed'][0]['key']=index['completed'][1]['key']
                write(path,index);record['index']=pin(path)
                with self.assertRaises(ValueError):cq.load_source(record,table,root=c['root'])

    def test_negative_population_and_unresolved_reference_block(self):
        for defect in ['negative','unsolved','reference']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                c,table,records,entries=synthetic(Path(tmp));record=records[0];idxpath=Path(record['index']['path']);index=read(idxpath);rp=idxpath.parent/index['completed'][0]['receipt'];receipt=read(rp)
                if defect in ['negative','unsolved']:
                    pp=idxpath.parent/receipt['populations']
                    with h5py.File(pp,'r+') as f:
                        if defect=='negative':f['resolved_n'][0,0]=-1.
                        else:f['solved'][0]=0
                    receipt['populations_sha256']=sha(pp)
                else:
                    raw=idxpath.parent/receipt['raw'];row=json.loads(raw.read_text());row['reference']['order4']['fine']['KKT']['rho:2e-05']['weighted_Hessian_min_eigenvalue']=-1.;raw.write_text(json.dumps(row)+'\n');receipt['raw_sha256']=sha(raw)
                write(rp,receipt);index['completed'][0]['receipt_sha256']=sha(rp);write(idxpath,index);record['index']=pin(idxpath)
                with self.assertRaises(ValueError):cq.load_source(record,table,root=c['root'])

    def test_formal_cli_blocks_replaced_frozen_inputs_for_all_families(self):
        for family in ['composed_random','mapped_targeted','mapped_parent']:
            with self.subTest(family=family),tempfile.TemporaryDirectory() as tmp:
                c,table,records,entries=synthetic(Path(tmp));manifest=dict(table=pin(c['table']))
                if family=='composed_random':manifest.update(format='map.opacity.composed_random_coverage.v1',geometry=dict(logrho=table.x.tolist(),logT=table.y.tolist(),valid_cell=table.valid.tolist()),sources=records)
                else:manifest.update(format='map.opacity.mapped_reference_coverage.v1',point_family=family,protected_input=records[0]['input'])
                path=Path(tmp)/'manifest.json';write(path,manifest);out=Path(tmp)/'blocked'
                with self.assertRaisesRegex(ValueError,'input replaced'):
                    cq.main(['--family',family,'--coverage-manifest',str(path),'--coverage-manifest-sha256',sha(path),'--table',str(c['table']),'--table-sha256',sha(c['table']),'--out',str(out)])
                result=read(out/'REPORT.json');self.assertEqual(result['status'],'blocked_integrity_or_reference_failure');self.assertFalse(result['source_or_native_execution'])

    def test_training_inputs_must_be_actual_flat_lineage_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,table,records,entries=synthetic(Path(tmp));lineage=read(c['lineage_path']);manifest=dict(training_lineage=pin(c['lineage_path']),training_inputs=[s['input'] for s in lineage['sources'].values()])
            self.assertTrue(cq.training_keys(manifest,table))
            manifest['training_inputs'][-1]=records[0]['input']
            with self.assertRaisesRegex(ValueError,'actual lineage'):cq.training_keys(manifest,table)

    def test_saved_summary_or_journal_cannot_replace_actual_queries(self):
        for defect in ['max','query','identity','missing','extra','actual_fail']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                c,table,records,entries=synthetic(Path(tmp));sources=self.load(c,table,records);summary,journal=cq.evaluate_coverage(entries,sources,table,{0});report=copy.deepcopy(summary);saved=copy.deepcopy(journal)
                if defect=='max':report['maximum_derivative_budget_ratio'][0][1]=.2
                if defect=='query':saved[0]['table_means'][0]*=1.01
                if defect=='identity':saved[0]['original_point']['state_id']=99
                if defect=='missing':saved.pop()
                if defect=='extra':saved.append(saved[0])
                if defect=='actual_fail':
                    table.jets[...,0]+=.02;summary,journal=cq.evaluate_coverage(entries,sources,table,{0})
                path=Path(tmp)/'saved-journal.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in saved));report['scored_points_file']=pin(path)
                with self.assertRaises(ValueError):cq.compare_result(report,summary,journal)

    def test_existing_parent32_nine_integral_schema_and_actual_arithmetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,table,records,entries=synthetic(Path(tmp));manifest,protected,source=independent32_fixture(Path(tmp),table,c['table'])
            result=cq.parent32_checks(manifest,protected,source,table)
            self.assertEqual(result['independent_parent32_points'],32);self.assertLess(max(result['maximum_independent32_spectral_relative_error']),1e-10)

    def test_parent32_coefficient_roundoff_uses_original_value_arithmetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,table,records,entries=synthetic(Path(tmp));manifest,protected,source=independent32_fixture(Path(tmp),table,c['table']);rp=Path(manifest['parent32_report']['path']);report=read(rp);path=rp.parent/report['rows'][0]['path'];r=read(path)
            r['table'][0]['dlogT']+=3e-13;r['derivative_error'][0][1]=abs(r['table'][0]['dlogT']-r['reference_derivatives'][0][1]);write(path,r);report['rows'][0]['sha256']=sha(path);write(rp,report);manifest['parent32_report']=pin(rp)
            self.assertEqual(cq.parent32_checks(manifest,protected,source,table)['independent_parent32_points'],32)
            r['derivative_error'][0][1]+=.0001;write(path,r);report['rows'][0]['sha256']=sha(path);write(rp,report);manifest['parent32_report']=pin(rp)
            with self.assertRaisesRegex(ValueError,'saved arithmetic'):cq.parent32_checks(manifest,protected,source,table)

    def test_parent32_partial_changed_perturbation_and_reference_disagreement_block(self):
        for defect in ['partial','coordinate','FD','spectral']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                c,table,records,entries=synthetic(Path(tmp));manifest,protected,source=independent32_fixture(Path(tmp),table,c['table']);reportpath=Path(manifest['parent32_report']['path']);report=read(reportpath)
                if defect=='partial':report['rows'].pop()
                else:
                    path=reportpath.parent/report['rows'][0]['path'];r=read(path)
                    if defect=='coordinate':r['raw'][1]['rho']*=1.0000001
                    if defect=='FD':r['raw'][5]['result']['planck']*=1.001;r['raw'][5]['result']['component_planck']['synthetic']=r['raw'][5]['result']['planck']
                    if defect=='spectral':
                        r['raw'][0]['result']['planck']*=1.0002;r['raw'][0]['result']['component_planck']['synthetic']=r['raw'][0]['result']['planck'];r['kappa_error'][0]=abs(r['table'][0]['kappa']/r['raw'][0]['result']['planck']-1)
                    write(path,r);report['rows'][0]['sha256']=sha(path)
                write(reportpath,report);manifest['parent32_report']=pin(reportpath)
                with self.assertRaises(ValueError):cq.parent32_checks(manifest,protected,source,table)

    def test_mapped_old_axis_points_use_explicit_actual_final_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,table,records,entries=synthetic(Path(tmp));source=self.load(c,table,records)[0];source['id']='targeted675';protected=list(copy.deepcopy(source['points']).values());mapped=[]
            # Source labels remain legacy labels; they are not final table cells.
            for point in source['points'].values():point['j']+=10
            for p in protected:
                mapped.append(dict(target_cell=[0,p['j']],source_id=source['id'],source_state_id=p['state_id'],key=p['key'],protected_id=p['state_id'],protected_point=p,reference_role='validation_informed_targeted'))
            summary,journal=cq.evaluate_mapped(mapped,source,protected,table,'validation_informed_targeted')
            self.assertTrue(summary['numerical_gates_pass']);self.assertEqual(journal[0]['original_point']['j'],10)
            mapped[0]['target_cell']=[0,2]
            with self.assertRaises(ValueError):cq.evaluate_mapped(mapped,source,protected,table,'validation_informed_targeted')

    def test_mapped_parent_protected_id_cannot_be_remapped_or_relabelled(self):
        for defect in ['protected','id','source','role']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                c,table,records,entries=synthetic(Path(tmp));source=self.load(c,table,records)[1];source['id']='parent1024';protected=[dict(p,id='p'+str(p['state_id'])) for p in source['points'].values()]
                for p in protected:p.pop('state_id')
                mapped=[dict(target_cell=[p['i'],p['j']],source_id=source['id'],source_state_id=i,key=p['key'],protected_id=p['id'],protected_point=p,reference_role='independent_parent_holdout') for i,p in enumerate(protected)]
                if defect=='protected':mapped[0]['protected_point']=dict(protected[0],stratum='changed')
                if defect=='id':mapped[0]['protected_id']=mapped[1]['protected_id']
                if defect=='source':mapped[0]['source_state_id']=1
                if defect=='role':mapped[0]['reference_role']='validation_informed_targeted'
                with self.assertRaises(ValueError):cq.evaluate_mapped(mapped,source,protected,table,'independent_parent_holdout')

if __name__=='__main__':unittest.main()
