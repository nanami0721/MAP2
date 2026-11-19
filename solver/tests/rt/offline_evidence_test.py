#!/usr/bin/env python3
"""Negative identity tests for physical evidence vs later runtime source."""
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
import offline_evidence as oe
from final_qualification import read,write,sha,canonical


class OfflineEvidenceTest(unittest.TestCase):
    def fixture(self,folder):
        root=folder/'source';root.mkdir();entries=[]
        # Synthetic source tree, no physical numerical acceptance inferred.
        for relative in oe.CORE:
            p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('"""identity fixture"""\n')
        p=root/'solver/tools/opacity/continuum.py';p.write_text('from local_support import helper\n')
        q=p.with_name('local_support.py');q.write_text('def helper(): return 1\n')
        for relative in sorted(oe.closure(root,['solver/tools/opacity/continuum.py'])):
            entries.append(dict(path=relative,sha256=sha(root/relative)))
        for relative in oe.BUNDLES:
            p=root/relative;p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text('{}\n' if relative.endswith('.json') else 'fixture\n')
        inventory=root/'solver/data/opacity/source-inventory-v1.json';inventory.parent.mkdir(parents=True,exist_ok=True)
        raw=folder/'actual-cross-section.dat';raw.write_text('fixture raw data\n')
        write(inventory,dict(sources={'cross-section.dat':dict(sha256=sha(raw))}))
        data={}
        for name in ['eos_table','opacity_table','model_manifest','numerical_schema','mixed_protocol']:
            p=folder/(name+'.json');write(p,dict(kind=name));data[name]=dict(path=str(p),sha256=sha(p))
        snapshot=folder/'generation.json';write(snapshot,dict(commit='1'*40,source_sha256='2'*64,generator_dependencies=entries))
        originals=[]
        for name,digest in oe.required_data(root).items():
            originals.append(dict(name=name,path=str(raw) if name.startswith('opacity_source:') else name,sha256=digest,source_relative=not name.startswith('opacity_source:')))
        checker=folder/'checker.py';checker.write_text('# independent checker fixture\n')
        env=folder/'environment.json';write(env,dict(numpy='fixture'))
        evidence=folder/'scored-reference.json';write(evidence,dict(status='pass',scope='synthetic identity control'))
        report=folder/'report.json';write(report,dict(format='map.opacity.offline_evidence.v1',status='pass',gate='opacity_global_values_derivatives',
            generation=dict(commit='1'*40,source_sha256='2'*64,snapshot_receipt=dict(path=str(snapshot),sha256=sha(snapshot))),
            identities=dict(table_sha256=data['opacity_table']['sha256'],eos_table_sha256=data['eos_table']['sha256'],model_identity_sha256=canonical(read(data['model_manifest']['path'])),
                model_manifest_file_sha256=data['model_manifest']['sha256'],numerical_schema_sha256=data['numerical_schema']['sha256'],mixed_protocol_sha256=data['mixed_protocol']['sha256']),
            generator_entrypoints=['solver/tools/opacity/continuum.py'],generator_dependencies=entries,original_data=originals,
            validation_dependencies=[dict(path=str(checker),sha256=sha(checker)),dict(path=str(env),sha256=sha(env))],raw_evidence=[dict(path=str(evidence),sha256=sha(evidence))]))
        return root,data,report

    def test_later_runtime_only_source_change_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));original=read(report)
            p=root/'solver/src/rt/driver.hpp';p.parent.mkdir(parents=True);p.write_text('// later runtime/qualification change\n')
            pins=oe.validate(report,root,data,'opacity_global_values_derivatives')
            self.assertTrue(pins);self.assertEqual(read(report),original)

    def test_readonly_cli_retains_generation_and_rejects_changed_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));binding=Path(tmp)/'data.json';write(binding,data)
            original=report.read_bytes();arguments=['--source-root',str(root),'--data-bindings',str(binding),
                '--data-bindings-sha256',sha(binding),'--report',str(report),'--report-sha256',sha(report),
                '--gate','opacity_global_values_derivatives']
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):oe.main(arguments)
            self.assertEqual(json.loads(stream.getvalue())['status'],'pass');self.assertEqual(report.read_bytes(),original)
            Path(data['opacity_table']['path']).write_text('changed table bytes\n')
            with self.assertRaises(ValueError):oe.main(arguments)
            report.write_bytes(original+b' ')
            with self.assertRaises(ValueError):oe.main(arguments)

    def test_generator_change_or_missing_transitive_dependency_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));r=read(report)
            r['generator_dependencies']=[x for x in r['generator_dependencies'] if not x['path'].endswith('local_support.py')];write(report,r)
            with self.assertRaisesRegex(ValueError,'closure incomplete'):oe.validate(report,root,data,r['gate'])
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));(root/oe.CORE[0]).write_text('# changed formula\n')
            with self.assertRaisesRegex(ValueError,'dependency changed'):oe.validate(report,root,data,'opacity_global_values_derivatives')

    def test_unrecorded_tree_keeps_honest_component_only_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));r=read(report)
            snapshot=Path(r['generation']['snapshot_receipt']['path'])
            original=Path(tmp)/'original-authorization.json';write(original,dict(status='authorized',component_bytes=r['generator_dependencies']))
            write(snapshot,dict(components=[dict(path=p['path'].removeprefix('solver/'),sha256=p['sha256']) for p in r['generator_dependencies']],scope='historical full tree not recorded'))
            r['generation']=dict(identity_scope='components_only_tree_unrecorded',commit=None,source_sha256=None,
                snapshot_receipt=dict(path=str(snapshot),sha256=sha(snapshot)),original_receipts=[dict(path=str(original),sha256=sha(original))])
            write(report,r)
            self.assertTrue(oe.validate(report,root,data,r['gate']))
            r['generation']['commit']='7'*40;write(report,r)
            with self.assertRaisesRegex(ValueError,'later git/source identity'):oe.validate(report,root,data,r['gate'])

    def test_retagged_snapshot_wrong_model_and_missing_data_rejected(self):
        for defect in ['snapshot','model','data','pending']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                root,data,report=self.fixture(Path(tmp));r=read(report)
                if defect=='snapshot':r['generation']['source_sha256']='3'*64
                if defect=='model':r['identities']['model_identity_sha256']=data['model_manifest']['sha256']
                if defect=='data':r['original_data'].pop()
                if defect=='pending':r['status']='pending'
                write(report,r)
                with self.assertRaises(ValueError):oe.validate(report,root,data,'opacity_global_values_derivatives')


class FinalScoredEvidenceTest(unittest.TestCase):
    def fixture(self,folder):
        import os
        sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
        import h5py
        import numpy as np
        from offline_scored_evidence import validate_final_scored_reports
        self.validate=validate_final_scored_reports
        table=folder/'table.h5'
        with h5py.File(table,'w') as f:
            f['logrho']=[0.,1.];f['logT']=[0.,1.];f['valid_cell']=np.ones((1,1),dtype='i1');f['mask_reason_flags']=np.zeros((1,1),dtype='u2');f['log_jets']=np.zeros((2,2,2,4));f['jet_status']=np.ones((2,2),dtype='u1')
            f['metadata']=np.frombuffer(json.dumps(dict(format='map_continuum_opacity_logbicubic_hermite_v1',coordinates='natural_log_rho_T',shape=[2,2],means=['planck','rosseland'],units=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1'),jet_order=['F','Fx','Fy','Fxy'],numerical_schema_sha256='e6c1f1cf95a9f3320923b6f5ea48dd77894d486b5ac162f80dda993794a0c6a3',mixed_jet_protocol_sha256='0'*64)).encode(),dtype='u1')
        self.pin=lambda p:dict(path=str(p),sha256=sha(p))
        def pinner(pin):
            oe.checked_pin(pin);return Path(pin['path'])
        self.pinner=pinner;data={'opacity_table':self.pin(table)}
        points=[dict(key=[float(v).hex(),float(v).hex()],x=v,y=v,rho=float(np.exp(v)),T=float(np.exp(v)),i=0,j=0,state_id=i,sample=i) for i,v in enumerate([.1,.3,.6,.9])]
        case=folder/'input.json';write(case,dict(states=points,logrho=[0.,1.],logT=[0.,1.],valid_cell=[[1]]))
        index=folder/'index.json';identity=dict(input_sha256=sha(case));completed=[]
        high=dict(means={'planck':1.,'rosseland':1.},log_derivatives=[[0.,0.],[0.,0.]],response_h_halving_change=[[0.,0.],[0.,0.]],UV_envelope={'planck':0.,'rosseland':0.},KKT={f'{axis}:{h}':dict(weighted_Hessian_min_eigenvalue=1.,relative_constraint_residual=0.,KKT_active_residual=0.,composition_response_norm=0.) for axis in ['rho','T'] for h in [2e-5,1e-5]},equilibrium_residuals={k:0. for k in ['element_residual','charge_residual','moment_residual','chemical_macro_reaction_residual']})
        reference=dict(order4=dict(fine=high,coarse_forcing=high),order2=dict(fine=high))
        for i,point in enumerate(points):
            raw=folder/f'R{i}.jsonl';raw.write_text(json.dumps(dict(state=point,controls=dict(passed=True),reference=reference))+'\n')
            receipt=folder/f'R{i}.json';write(receipt,dict(status='complete',identity=identity,raw=raw.name,raw_sha256=sha(raw),states=1))
            completed.append(dict(key=point['key'][1],receipt=receipt.name,receipt_sha256=sha(receipt),states=1))
        write(index,dict(status='all_raw_states_and_mixed_jets_complete_not_opacity_table',cause=None,identity=identity,completed=completed))
        journal=folder/'scores.jsonl';journal.write_text(''.join(json.dumps(dict(point=p,passed=True,reference_controls=dict(spectral_mean_relative_change=0.,spectral_derivative_change=[[0.,0.],[0.,0.]],forcing_derivative_change=[[0.,0.],[0.,0.]]),mean_relative_error=[0.,0.],derivative_absolute_error=[[0.,0.],[0.,0.]],derivative_budget_ratio=[[0.,0.],[0.,0.]],reference_means=[1.,1.],table_means=[1.,1.],reference_log_derivatives=[[0.,0.],[0.,0.]],table_log_derivatives=[[0.,0.],[0.,0.]]))+'\n' for p in points))
        records=[]
        for family in ['random','targeted']:
            report=folder/(family+'.json');write(report,dict(checker=self.pin(Path(__file__)),pins=[],table=data['opacity_table'],input=self.pin(case),status='full_'+family+'_points_pass_not_production_acceptance',mode='full',point_family=family,numerical_gates_pass=True,failed_state_ids=[],source_index_status='all_raw_states_and_mixed_jets_complete_not_opacity_table',source_index_cause=None,observed_index_path=str(index),raw_index_snapshot=self.pin(index),scored_points=4,expected_total_points=4,completed_T_groups=4,expected_total_T_groups=4,complete_final_random_coverage=family=='random',observed_cells=1,observed_points_per_cell_histogram={'4':1},maximum_mean_relative_error=[0.,0.],maximum_derivative_absolute_error=[[0.,0.],[0.,0.]],maximum_derivative_budget_ratio=[[0.,0.],[0.,0.]],scored_points_file=self.pin(journal)))
            records.append(dict(role=family,table=data['opacity_table'],input=self.pin(case),report=self.pin(report)))
        return data,dict(final_scored_reports=records)

    def test_full_journals_follow_actual_candidate_cell_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,envelope=self.fixture(Path(tmp));self.validate(envelope,data,'opacity_global_values_derivatives',self.pinner)

    def test_partial_stopped_missing_keys_failed_or_wrong_table_cannot_be_wrapped(self):
        defects=['partial','stopped','missing','numeric','failids','wrongtable','counts','geometry','journal','pilot','raw_input','raw_group','pointidentity','reportmax']
        for defect in defects:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                data,envelope=self.fixture(Path(tmp));record=envelope['final_scored_reports'][0];path=Path(record['report']['path']);r=read(path)
                if defect=='partial':r['mode']='partial-not-final';r['status']='partial_points_pass_not_final'
                if defect=='stopped':r['source_index_status']='failed_raw_evidence_preserved';r['source_index_cause']='KeyboardInterrupt()'
                if defect=='missing':r.pop('numerical_gates_pass')
                if defect=='numeric':r['maximum_derivative_budget_ratio']=[[1.01,0],[0,0]]
                if defect=='failids':r['failed_state_ids']=[0]
                if defect=='wrongtable':r['table']=dict(path='other.h5',sha256='0'*64)
                if defect=='counts':r['scored_points']=3
                if defect=='pilot':r['status']='cached_direct_screen_passed_fresh_executor_and_parent_holdouts_still_required'
                if defect=='journal':
                    journal=Path(r['scored_points_file']['path']);journal.write_text(journal.read_text().splitlines()[0]+'\n');r['scored_points_file']=self.pin(journal)
                if defect in ['raw_input','raw_group']:
                    index=Path(r['raw_index_snapshot']['path']);v=read(index)
                    if defect=='raw_input':v['identity']['input_sha256']='0'*64
                    else:v['completed'][0]['key']=v['completed'][1]['key']
                    write(index,v);r['raw_index_snapshot']=self.pin(index)
                if defect=='pointidentity':
                    journal=Path(r['scored_points_file']['path']);entries=[json.loads(v) for v in journal.read_text().splitlines()];entries[0]['point']['state_id']=99;journal.write_text(''.join(json.dumps(v)+'\n' for v in entries));r['scored_points_file']=self.pin(journal)
                if defect=='reportmax':r['maximum_mean_relative_error']=[.0001,0.]
                if defect=='geometry':
                    case=Path(record['input']['path']);c=read(case);c['states'][0]['i']=1;write(case,c);record['input']=self.pin(case);r['input']=record['input']
                write(path,r);record['report']=self.pin(path)
                with self.assertRaises((ValueError,KeyError)):self.validate(envelope,data,'opacity_global_values_derivatives',self.pinner)

    def test_final_entry_requires_reports_even_when_outer_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,envelope=self.fixture(Path(tmp))
            for gate in ['opacity_global_values_derivatives','opacity_spectral_cutoffs']:
                with self.assertRaisesRegex(ValueError,'missing final_scored_reports'):self.validate(dict(status='pass'),data,gate,self.pinner)

    def test_external_tail_reuse_requires_exact_original_index_and_identity(self):
        from offline_scored_evidence import tail_receipt
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);old_identity=dict(input_sha256='a'*64,raw_index_sha256='b'*64,runner_sha256='c'*64)
            receipt=folder/'T0000.json';write(receipt,dict(status='pass',failed_keys=[],identity=old_identity))
            old=folder/'old-index.json';write(old,dict(identity=old_identity,completed=[dict(T_key='T0',receipt=receipt.name,receipt_sha256=sha(receipt))]))
            group=dict(T_key='T0',receipt=receipt.name,receipt_sha256=sha(receipt),provenance='external_cached_unchanged',original_identity=old_identity,original_index=dict(path=str(old),sha256=sha(old)))
            index=dict(identity=dict(old_identity,runner_sha256='d'*64))
            tail_receipt(group,index,folder/'new-index.json',lambda pin:oe.checked_pin(pin))
            group['original_identity']=dict(old_identity,runner_sha256='d'*64)
            with self.assertRaisesRegex(ValueError,'original identity'):tail_receipt(group,index,folder/'new-index.json',lambda pin:oe.checked_pin(pin))

    def test_full_tail_journal_and_numeric_failure(self):
        from offline_scored_evidence import tail
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);data,_=self.fixture(folder)
            keys=[[float(i).hex(),float(1).hex()] for i in range(24)]
            source_input=folder/'tail-source-input.json';write(source_input,dict(states=[dict(key=k) for k in keys]))
            case=folder/'tail-input.json';write(case,dict(mode='full',training_input_sha256=sha(source_input),state_keys=keys,separate_monolithic_same_backend_keys=keys))
            source=folder/'source.json';write(source,dict(status='all_raw_states_and_mixed_jets_complete_not_opacity_table',identity=dict(input_sha256=sha(source_input)),completed=[dict(states=24)]))
            identity=dict(input_sha256=sha(case),raw_index_sha256=sha(source))
            journal=folder/'T0000.states.jsonl'
            entries=[dict(key=k,passed=True,relative_cutoff_change=[0.,0.],tail_quadrature_control=[0.,0.],integrals_below_envelope=True,source_envelope=dict(planck_relative_upper=0.,rosseland_relative_upper=0.),separate_monolithic_same_backend=dict(passed=True,relative_to_tail_addition=[0.,0.],quadrature_relative_change=[0.,0.])) for k in keys]
            journal.write_text(''.join(json.dumps(r)+'\n' for r in entries))
            receipt=folder/'T0000.json';write(receipt,dict(status='pass',failed_keys=[],identity=identity,states=24,keys=keys,states_sha256=sha(journal)))
            index=folder/'tail-index.json';write(index,dict(status='all_finite_cutoff_tail_checks_passed_not_production_acceptance',cause=None,identity=identity,completed=[dict(receipt=receipt.name,receipt_sha256=sha(receipt),states=24)]))
            record=dict(table=data['opacity_table'],input=self.pin(case),report=self.pin(index),source_raw_index=self.pin(source),source_input=self.pin(source_input))
            self.assertEqual(tail(record,data,self.pinner),sha(source))
            entries[0]['relative_cutoff_change']=[.001,0.]
            journal.write_text(''.join(json.dumps(r)+'\n' for r in entries));r=read(receipt);r['states_sha256']=sha(journal);write(receipt,r);r=read(index);r['completed'][0]['receipt_sha256']=sha(receipt);write(index,r);record['report']=self.pin(index)
            with self.assertRaisesRegex(ValueError,'numeric failure'):tail(record,data,self.pinner)

    def test_tail_pilot_partial_wrong_source_or_failed_numeric_rejected(self):
        from offline_scored_evidence import tail
        for defect in ['pilot','partial','source','numeric']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp);data,envelope=self.fixture(folder)
                case=folder/'tail-input.json';write(case,dict(mode='pilot' if defect=='pilot' else 'full',state_keys=[],separate_monolithic_same_backend_keys=[]))
                source=folder/'source.json';write(source,dict(status='running' if defect=='source' else 'all_raw_states_and_mixed_jets_complete_not_opacity_table'))
                index=folder/'tail.json';write(index,dict(status='finite_cutoff_failed_raw_evidence_preserved' if defect=='partial' else 'all_finite_cutoff_tail_checks_passed_not_production_acceptance',cause=None,identity=dict(input_sha256=sha(case),raw_index_sha256=sha(source))))
                record=dict(table=data['opacity_table'],input=self.pin(case),report=self.pin(index),source_raw_index=self.pin(source))
                with self.assertRaises((ValueError,KeyError)):tail(record,data,self.pinner)


if __name__=='__main__':unittest.main()
