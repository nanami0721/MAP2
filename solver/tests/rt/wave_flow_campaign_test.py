#!/usr/bin/env python3
"""Coverage and failure controls for fresh final-source wave/flow adapters."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'solver/tools/rt_stage3'))
spec = importlib.util.spec_from_file_location('wave_flow_campaign_tested', ROOT/'solver/tools/rt_stage3/wave_flow_campaign.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import final_qualification as final
from write_short_control_inputs import CASES


def fixture():
    plan = m.read(ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json')
    thermal = m.read(ROOT/'docs/RT_STAGE3_THERMAL_CASE_PLAN.json')
    tasks = final.catalog(plan, thermal)
    for i, t in enumerate(tasks):
        t['input'] = dict(path=f'/inputs/{i}.ini', sha256='a'*64)
        t['run_summary'] = f'/raw/{i}/run_summary.json'
        t['commands'] = [dict(role='launch', expect=0, argv=[str(ROOT/'scripts/run'),
            '--input', t['input']['path'], '--run-dir', str(Path(t['run_summary']).parent)])]
    return dict(source_root=str(ROOT), source_sha256='b'*64, tasks=tasks), plan


class Coverage(unittest.TestCase):
    def setUp(self): self.b, self.plan = fixture()

    def test_exact_required_native_coverage(self):
        result = m.coverage(self.b, self.plan)
        self.assertEqual({k:len(v) for k,v in result.items()}, dict(plane_wave_ladders=72,
            oblique_wave_ladders=12, flow_profiles_time=512, short_control_profiles_time=32,
            shock_control_volumes=48))
        self.assertTrue(all(t['radiation'] and t['id'].endswith(':rad') for t in result['shock_control_volumes']))

    def test_missing_and_duplicate_native_tasks_fail(self):
        for mode in ['missing','duplicate']:
            b = copy.deepcopy(self.b)
            index = next(i for i,t in enumerate(b['tasks']) if t['id'].startswith('short:'))
            if mode == 'missing': b['tasks'].pop(index)
            else: b['tasks'].append(copy.deepcopy(b['tasks'][index]))
            with self.assertRaises(ValueError): m.coverage(b, self.plan)

    def test_unexpected_native_task_fails(self):
        b = copy.deepcopy(self.b); b['tasks'].append(dict(id='flow:invented', kind='run'))
        with self.assertRaises(ValueError): m.coverage(b, self.plan)

    def test_only_approved_radiating_replacements(self):
        tasks = m.coverage(self.b, self.plan)['flow_profiles_time']
        base, temporal = m.flow_lists(tasks)
        self.assertEqual((len(base),len(temporal)), (384,96))
        self.assertEqual(sum(r['id'].startswith('short:') for r in base),16)
        self.assertEqual(sum(r['id'].startswith('short:') for r in temporal),4)
        self.assertTrue(all(r['radiation'] and r['base_case'] in CASES for r in base+temporal if r['id'].startswith('short:')))
        self.assertEqual(sum(not r['radiation'] for r in base),192)
        self.assertTrue(all(r['N']==128 and r['id'].endswith(':refined') for r in temporal if r['id'].startswith('short:')))
        # Originals remain mandatory and are not silently removed from raw audits.
        self.assertEqual(sum(t['id'].startswith('flow:') for t in tasks),384)

    def test_short_all32_but_only_approved_reference_budget(self):
        tasks = m.coverage(self.b,self.plan)['short_control_profiles_time']
        base, temporal = m.flow_lists(tasks,True)
        self.assertEqual((len(tasks),len(base),len(temporal)),(32,16,4))
        self.assertEqual({r['N'] for r in base},{16,32,64,128})
        self.assertEqual({r['N'] for r in temporal},{128})

    def test_launch_relabelled_input_or_run_rejected(self):
        task = m.coverage(self.b,self.plan)['plane_wave_ladders'][0]
        m.launch_contract(task,ROOT)
        for flag in ['--input','--run-dir']:
            changed=copy.deepcopy(task);argv=changed['commands'][0]['argv'];argv[argv.index(flag)+1]='/old/development'
            with self.assertRaises(ValueError): m.launch_contract(changed,ROOT)

    def test_scientific_failure_incomplete_and_nonfinite_rejected(self):
        valid=dict(numerical_gates_pass=True,complete_frozen_matrix=True,ladders=[{}]*4,rows=[{}]*12,time_refinement=[{}]*4)
        m.scientific_pass(valid,4,12,4)
        for key, value in [('numerical_gates_pass',False),('complete_frozen_matrix',False),('rows',[]),('time_refinement',[])]:
            changed=copy.deepcopy(valid);changed[key]=value
            with self.assertRaises(ValueError): m.scientific_pass(changed,4,12,4)
        valid['x']=float('nan')
        with self.assertRaises(ValueError): m.scientific_pass(valid,4,12,4)

    def test_existing_output_never_read_as_fresh_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'old';out.mkdir();(out/'report.json').write_text('{"status":"pass"}')
            with self.assertRaises(FileExistsError): m.audit(Path('/unused'),m.GATES[0],out)
            self.assertEqual(m.read(out/'report.json'),dict(status='pass'))

    def test_commands_fixed_future_bundle_no_future_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);plan=d/'plan.json';plan.write_text(json.dumps(self.plan));bundle=d/'seed.json'
            b=copy.deepcopy(self.b);b['plan']=m.pin(plan);bundle.write_text(json.dumps(b))
            fake=types.SimpleNamespace(verify_bundle=lambda *a,**k:b, checked_pin=lambda p:Path(p['path']))
            output=d/'bindings.json';target=d/'future.json'
            with patch.object(m,'driver',return_value=fake): result=m.commands(bundle,target,output)
            self.assertFalse(target.exists());self.assertEqual(result['native_runs_executed'],0)
            bindings=m.read(output)['tasks'];self.assertEqual(len(bindings),5)
            for binding in bindings.values():
                cmd=binding['commands'][0]
                self.assertEqual(cmd['argv'][cmd['argv'].index('--bundle')+1],str(target.resolve()))
                self.assertEqual(cmd['role'],'validate');self.assertGreater(cmd['timeout_seconds'],0)
                self.assertNotIn('sha256',binding['gate_report'])
                self.assertFalse(Path(binding['gate_report']).exists())
                self.assertTrue(all(Path(p['path']).exists() or p['path'].startswith('/inputs/') for p in binding['raw_receipts']))

    def test_structural_preparation_marker_survives_in_binding_file(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);plan=d/'plan.json';plan.write_text(json.dumps(self.plan));bundle=d/'seed.json'
            b=copy.deepcopy(self.b);b.update(template_only=True,status='STRUCTURAL_TEMPLATE_SEED_NOT_EXECUTABLE',physical_data=None,
                plan=m.pin(plan),thermal_plan=m.pin(plan));bundle.write_text(json.dumps(b))
            fake=types.SimpleNamespace(catalog=lambda *args:b['tasks'],checked_pin=lambda p:Path(p['path']))
            output=d/'bindings.json'
            with patch.object(m,'driver',return_value=fake):m.commands(bundle,d/'future.json',output)
            self.assertTrue(m.read(output)['template_only'])

    def test_audit_rejects_wrong_source_or_input_and_records_failure(self):
        for failure in ['source','input']:
            with tempfile.TemporaryDirectory() as directory:
                d=Path(directory);bundle=d/'bundle.json';plan=d/'plan.json';plan.write_text(json.dumps(self.plan))
                b=copy.deepcopy(self.b);b['plan']=m.pin(plan);b['physical_data']={};bundle.write_text(json.dumps(b))
                def verify(*args,**kwargs):
                    if failure=='source': raise ValueError('frozen source changed')
                    return b
                def native(*args): raise ValueError('native run input mismatch')
                fake=types.SimpleNamespace(verify_bundle=verify, checked_pin=lambda p:Path(p['path']),native_checks=native)
                with patch.object(m,'driver',return_value=fake):
                    with self.assertRaises(ValueError): m.audit(bundle,m.GATES[0],d/'out')
                if failure=='input':
                    self.assertEqual(m.read(d/'out/report.json')['status'],'fail')
                else:self.assertFalse((d/'out').exists())

    def test_structural_seed_cannot_enter_final_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);b=d/'seed.json'
            b.write_text(json.dumps(dict(template_only=True,status='STRUCTURAL_TEMPLATE_SEED_NOT_EXECUTABLE')))
            with self.assertRaisesRegex(ValueError,'not executable'):
                m.audit(b,m.GATES[0],d/'out')
            self.assertFalse((d/'out').exists())

    def test_native_validator_failure_is_not_promoted(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            with self.assertRaises(ValueError):
                m.invoke([sys.executable,'-c','raise SystemExit(2)'],d,'failed')
            self.assertTrue((d/'failed.stderr').exists())
            self.assertFalse((d/'report.json').exists())

    def test_cv_off_run_rejected_before_raw_reader(self):
        class NoAudit:
            def audit(self,*args): raise AssertionError('must reject before reading off-run ledger')
        with tempfile.TemporaryDirectory() as directory:
            b=dict(source_root=str(ROOT),physical_data=dict(eos_table=dict(path='x'),opacity_table=dict(path='y')))
            with patch.object(m,'module',return_value=NoAudit()):
                with self.assertRaises(ValueError): m.run_science(b,'shock_control_volumes',[dict(id='flow:shock:N16:off',radiation=False)],Path(directory))


class FixedStepEvidence(unittest.TestCase):
    def fixture(self, folder, rad=True, short=False):
        input_path=folder/'input.ini'
        values=dict(unit_length=10,unit_velocity=2,radiation_fixed_dt=.3,t_end=1,radiation='gray_lte' if rad else 'off')
        input_path.write_text(''.join(f'{k}={v}\n' for k,v in values.items()))
        summary=dict(config=dict(unit_length=10,unit_velocity=2),nstep=4,new_accepted_steps=4,
                     retry_count=0,rejected_attempts=0,time=1.)
        if rad: summary['config']['radiation']=dict(fixed_dt=.3)
        (folder/'run_summary.json').write_text(json.dumps(summary))
        task=dict(id='short:x:N128:refined' if short else 'flow_time_reference:x:'+('rad' if rad else 'off'),
                  group='short_controls' if short else 'flow_time_reference',
                  radiation=rad,input=m.pin(input_path),run_summary=str(folder/'run_summary.json'))
        starts=[0.,.3,.6,.9];ends=[.3,.6,.9,1.];dts=[.3,.3,.3,.1]
        if rad:
            rows=[dict(step=i+1,time_start=starts[i],time_end=ends[i],dt_solver=dts[i],dt_seconds=dts[i]*5,
                       requested_fixed_dt=.3,attempt=0,stages=[dict(stage=j,state_version=i,attempt=0) for j in [0,1]]) for i in range(4)]
            history=folder/'radiation_steps.jsonl'
            history.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        else:
            rows=[dict(nstep=i,time=t,dt=0 if i==0 else dts[i-1],retry_count_total=0,rejected_attempts_total=0) for i,t in enumerate([0]+ends)]
            history=folder/'diagnostics_online.csv';self.csv_write(history,rows)
        return task,dict(source_root=str(ROOT)),summary,rows,history

    def csv_write(self,path,rows):
        with path.open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=['nstep','time','dt','retry_count_total','rejected_attempts_total']);writer.writeheader();writer.writerows(rows)

    def test_complete_rad_off_and_short_allow_only_terminal_clip(self):
        for rad,short in [(True,False),(False,False),(True,True)]:
            with self.subTest(rad=rad,short=short),tempfile.TemporaryDirectory() as directory:
                task,bundle,_,_,history=self.fixture(Path(directory),rad,short)
                report=m.fixed_time_reference(task,bundle)
                self.assertEqual(report['accepted_steps'],4);self.assertEqual(report['terminal_truncated_steps'],[4])
                self.assertEqual(report['prescribed_dt_seconds'],1.5);self.assertEqual(report['accepted_history'],m.pin(history))

    def test_native_event_clock_snap_preserves_strict_step_check(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);task,bundle,summary,rows,history=self.fixture(folder)
            path=Path(task['input']['path']);path.write_text(path.read_text().replace('radiation_fixed_dt=0.3','radiation_fixed_dt=0.0003').replace('t_end=1','t_end=0.001'))
            task['input']=m.pin(path);summary['time']=.001;summary['config']['radiation']['fixed_dt']=.0003
            for row in rows:
                for key in ['time_start','time_end','dt_solver','dt_seconds','requested_fixed_dt']:row[key]*=.001
            rows[-1]['time_end']-=2.949029909160572e-17  # Actual 2000-step development ledger/snap gap.
            history.write_text(''.join(json.dumps(r)+'\n' for r in rows));(folder/'run_summary.json').write_text(json.dumps(summary))
            self.assertEqual(m.fixed_time_reference(task,bundle)['status'],'pass')
            good_end=rows[-1]['time_end'];rows[-1]['time_end']=.001-3e-12
            history.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):m.fixed_time_reference(task,bundle)
            rows[-1]['time_end']=good_end
            rows[0]['dt_solver']*=.999;rows[0]['dt_seconds']*=.999
            history.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):m.fixed_time_reference(task,bundle)

    def test_fixedstep_is_required_only_for_references_and_short_controls(self):
        self.assertIsNone(m.fixed_time_reference(dict(group='flows'),{}))

    def test_fixedstep_failure_prevents_otherwise_successful_science(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);bundle,plan=fixture();planfile=folder/'plan.json';planfile.write_text(json.dumps(plan))
            bundle.update(plan=m.pin(planfile),physical_data={});path=folder/'bundle.json';path.write_text(json.dumps(bundle))
            fake=types.SimpleNamespace(verify_bundle=lambda *a,**k:bundle,
                checked_pin=lambda p:Path(p['path']),native_checks=lambda *a:[])
            def contract(task,*args):
                if task.get('group')=='flow_time_reference':raise ValueError('actual fixed dt failed')
            with patch.object(m,'driver',return_value=fake),patch.object(m,'invoke'),patch.object(m,'fixed_time_reference',side_effect=contract),patch.object(m,'run_science',return_value=dict(status='pass')) as science:
                with self.assertRaisesRegex(ValueError,'actual fixed dt failed'):
                    m.audit(path,'flow_profiles_time',folder/'out')
                science.assert_not_called()
            self.assertEqual(m.read(folder/'out/report.json')['status'],'fail')

    def test_rad_shrink_rollbacks_missing_history_units_and_nonfinite_rejected(self):
        failures=['CFL_shrink','interior_clip','missing','duplicate','nan','retry','rejected','wrong_units','wrong_endpoint','wrong_requested','stage_attempt','stage_version','configured_cap','zero_seconds','empty','missing_file']
        for failure in failures:
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                folder=Path(directory);task,bundle,summary,rows,history=self.fixture(folder)
                if failure=='CFL_shrink':rows[0]['dt_solver']=.15;rows[0]['dt_seconds']=.75
                if failure=='interior_clip':rows[1]['dt_solver']=.1;rows[1]['dt_seconds']=.5
                if failure=='missing':rows.pop(1)
                if failure=='duplicate':rows[1]['step']=1
                if failure=='nan':rows[0]['dt_seconds']=float('nan')
                if failure=='retry':summary['retry_count']=1
                if failure=='rejected':summary['rejected_attempts']=1
                if failure=='wrong_units':rows[0]['dt_seconds']*=100
                if failure=='configured_cap':summary['config']['radiation']['fixed_dt']=.2
                if failure=='zero_seconds':rows[0]['dt_seconds']=0
                if failure=='wrong_endpoint':summary['time']=.9
                if failure=='wrong_requested':rows[0]['requested_fixed_dt']=.2
                if failure=='stage_attempt':rows[0]['stages'][0]['attempt']=1
                if failure=='stage_version':rows[0]['stages'][0]['state_version']=99
                if failure=='empty':rows=[]
                history.write_text(''.join(json.dumps(r)+'\n' for r in rows));(folder/'run_summary.json').write_text(json.dumps(summary))
                if failure=='missing_file':history.unlink()
                with self.assertRaises((ValueError,FileNotFoundError)):m.fixed_time_reference(task,bundle)

    def test_off_sparse_CSV_shrink_rollback_nan_and_units_rejected(self):
        for failure in ['sparse','duplicate','shrink','nan','rollback','units','wrong_clock','empty']:
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                folder=Path(directory);task,bundle,summary,rows,history=self.fixture(folder,False)
                if failure=='sparse':rows=[rows[0],rows[-1]]
                if failure=='duplicate':rows[2]['nstep']=1
                if failure=='shrink':rows[1]['dt']=.1
                if failure=='nan':rows[1]['dt']=float('nan')
                if failure=='rollback':rows[1]['retry_count_total']=1
                if failure=='units':summary['config']['unit_velocity']=20
                if failure=='wrong_clock':rows[1]['time']=.2
                if failure=='empty':rows=[]
                self.csv_write(history,rows);(folder/'run_summary.json').write_text(json.dumps(summary))
                with self.assertRaises(ValueError):m.fixed_time_reference(task,bundle)


if __name__=='__main__': unittest.main()
