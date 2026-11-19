#!/usr/bin/env python3
"""Coverage and failure controls for fresh final-source wave/flow adapters."""
import copy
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


if __name__=='__main__': unittest.main()
