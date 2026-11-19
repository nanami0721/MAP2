#!/usr/bin/env python3
"""Negative completeness controls and approved input-contract checks."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import os
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
import final_qualification as fq
from write_short_control_inputs import generate


class FinalQualificationTest(unittest.TestCase):
    def setUp(self):
        self.plan=ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json'
        self.thermal=ROOT/'docs/RT_STAGE3_THERMAL_CASE_PLAN.json'
        self.tasks=fq.catalog(fq.read(self.plan),fq.read(self.thermal))

    def test_catalog_requires_all_targets_and_repeats(self):
        builds=[t for t in self.tasks if t['kind']=='build']
        self.assertEqual({(t['preset'],t['ndim'],t['ncomp']) for t in builds},
                         {(p,d,v) for p in fq.PRESETS for d,v in fq.DVS})
        perf=[t for t in self.tasks if t['kind']=='performance']
        self.assertEqual(len(perf),10)
        for case in {t['case'] for t in perf}:
            self.assertEqual(sorted(t['repeat'] for t in perf if t['case']==case),[1,2,3,4,5])
        from collections import Counter
        groups=Counter(t.get('group') for t in self.tasks)
        self.assertEqual(groups['coupled_plane_waves'],72)
        self.assertEqual(groups['oblique_medium_coupling'],12)
        self.assertEqual(groups['flows'],384)
        self.assertEqual(groups['flow_time_reference'],96)
        self.assertEqual(groups['short_controls'],32)
        self.assertEqual(groups['partition'],216)
        self.assertEqual(groups['restart'],12)
        self.assertEqual(groups['failure'],64)
        self.assertEqual(groups['failure_contract'],21)
        # The failed-medium fixture is defined only for D2V3; the scalar
        # arithmetic helper and committed-endpoint reader cover every build.
        repair=[t for t in self.tasks if t.get('group')=='runtime_repair_regressions']
        periodic=[t for t in repair if t.get('test')=='rt_periodic_failed_medium_test']
        self.assertEqual({t['build'] for t in periodic},
                         {f'build:{p}:D2V3' for p in fq.PRESETS})
        arithmetic=[t for t in repair if t.get('test')=='rt_coupled_energy_arithmetic_test']
        self.assertEqual({t['build'] for t in arithmetic},{t['id'] for t in builds})
        self.assertEqual(sum(t.get('test')=='solver/tests/rt/endpoint_energy_reader_test.py'
                             for t in repair),1)
        self.assertEqual(len(repair),15)
        ids={t['id'] for t in self.tasks}
        _,mapping=fq.failure_contract()
        self.assertTrue(all(set(required)<=ids for required in mapping.values()))
        for rank in [0,1]:
            for stage in [0,1]:self.assertIn(f'rank{rank}:stage{stage}',mapping)
        one=next(t for t in self.tasks if t.get('group')=='partition' and (t['ndim'],t['ncomp'])==(1,1))
        self.assertEqual(one['required_CT_methods'],[])
        self.assertNotIn('MHD fastwave bothCT',one['required_case_families'])

    def test_changed_frozen_plan_rejected(self):
        plan=fq.read(self.plan);plan['groups'][0]['cases'].pop()
        with self.assertRaisesRegex(ValueError,'frozen plan group changed'):
            fq.catalog(plan,fq.read(self.thermal))

    def test_model_file_hash_is_distinct_from_canonical_identity(self):
        # The real C1 fixture follows the existing generate.py convention.
        # File serialization is frozen independently, never substituted for
        # the canonical physical/model identity expected by the table.
        path=ROOT/'solver/data/opacity/continuum-model-c1-v1.json'
        self.assertEqual(fq.canonical(fq.read(path)),
                         '6ca53116a0c023df397124d063e0c2112df718ad52afc2d7fd937d1188074f83')
        self.assertNotEqual(fq.sha(path),fq.canonical(fq.read(path)))
        with tempfile.TemporaryDirectory() as folder:
            copy=Path(folder)/'reserialized.json'
            copy.write_text(json.dumps(fq.read(path)))
            self.assertEqual(fq.canonical(fq.read(copy)),fq.canonical(fq.read(path)))
            self.assertNotEqual(fq.sha(copy),fq.sha(path))

    def test_timeout_is_failure_with_retained_output(self):
        with tempfile.TemporaryDirectory() as folder:
            log=Path(folder)/'timeout.log'
            result=fq.execute_command([sys.executable,'-c',"import time;print('before timeout',flush=True);time.sleep(60)"],
                                      folder,dict(os.environ),log,.1)
            self.assertTrue(result['timed_out'])
            self.assertNotEqual(result['returncode'],0)
            self.assertIn('before timeout',log.read_text())
            self.assertEqual(result['log']['sha256'],fq.sha(log))

    def test_failed_unit_or_validator_help_cannot_count_as_pass(self):
        with self.assertRaisesRegex(ValueError,'permanent tests must actually succeed'):
            fq.native_checks(dict(kind='unit',commands=[dict(argv=['test'],expect=1)]),{})
        with tempfile.TemporaryDirectory() as folder:
            log=Path(folder)/'help.log';log.write_text('usage: validate --run-dir RUN\n')
            with self.assertRaises(ValueError):
                fq.check_validation_log(dict(kind='run'),dict(role='validate'),log)
            fq.write(log,dict(status='fail'))
            with self.assertRaisesRegex(ValueError,'did not report pass'):
                fq.check_validation_log(dict(kind='run'),dict(role='validate'),log)

    def test_unbound_manifest_cannot_pass_or_run(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as folder:
            bundle=Path(folder)/'bundle.json'
            fq.prepare(SimpleNamespace(source_root=ROOT,plan=self.plan,thermal_plan=self.thermal,out=bundle,bindings=None))
            report=Path(folder)/'report.json'
            with self.assertRaises(SystemExit) as caught:
                fq.check(SimpleNamespace(bundle=bundle,out=Path(folder)/'evidence',report=report))
            self.assertEqual(caught.exception.code,2)
            result=fq.read(report)
            self.assertEqual(result['status'],'incomplete_or_failed')
            self.assertEqual(result['mandatory_tasks'],len(self.tasks))
            self.assertEqual(len(result['missing']),len(self.tasks))
            with self.assertRaisesRegex(ValueError,'unbound final tasks'):
                fq.verify_bundle(bundle,require_bound=True)
            # Dropping one repeat or one build must fail mandatory coverage.
            raw=fq.read(bundle);raw['tasks']=[t for t in raw['tasks'] if t['id']!='performance:thermal-solar-perf:repeat5'];fq.write(bundle,raw)
            with self.assertRaisesRegex(ValueError,'coverage mismatch'):fq.verify_bundle(bundle)

    def test_unresolved_tokens_cannot_enter_executable_freeze(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'template.ini';path.write_text('eos_table=__EOS_TABLE__\n')
            task=dict(kind='run',commands=[dict(argv=['/source/scripts/run'])],input=dict(path=str(path),sha256=fq.sha(path)))
            with self.assertRaisesRegex(ValueError,'input template'):fq.check_executable_binding(task)
            path.write_text('nx=4\n');task['input']['sha256']=fq.sha(path);fq.check_executable_binding(task)
            task['commands'][0]['argv'].append('__SOURCE_ROOT__')
            with self.assertRaisesRegex(ValueError,'command template'):fq.check_executable_binding(task)

    def test_short_inputs_preserve_physics_and_require_full_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            receipt=generate(self.plan,Path(folder)/'inputs')
            self.assertEqual(len(receipt['files']),32)
            for row in receipt['files']:
                path=Path(folder)/'inputs'/row['path'];c=fq.input_config(path)
                self.assertEqual(row['sha256'],fq.sha(path));self.assertEqual(c['radiation_audit'],'stages')
                self.assertEqual(c['physics'],'euler');self.assertEqual(c['eos'],'ideal_gas')
                dt=float(c['radiation_fixed_dt'])*float(c['unit_length'])/float(c['unit_velocity'])
                self.assertAlmostEqual(dt,row['physical_dt_seconds'],places=18)
            # An existing preparation cannot erase original/failure evidence.
            with self.assertRaisesRegex(ValueError,'preserve previous inputs'):
                generate(self.plan,Path(folder)/'inputs')


if __name__=='__main__':unittest.main()
