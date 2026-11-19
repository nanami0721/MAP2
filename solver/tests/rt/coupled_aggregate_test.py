#!/usr/bin/env python3
"""Negative controls for final-source aggregate clocks, counts and coverage."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
import coupled_aggregate as ca
from final_qualification import read,write,sha


class AggregateTest(unittest.TestCase):
    def test_commands_cover_exact_six_gates_without_native_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);seed=root/'seed.json';write(seed,dict(source_root=str(ROOT)))
            a=SimpleNamespace(bundle=seed,final_bundle=root/'final.json',run_root=root/'runs',output=root/'commands.json')
            ca.commands(a);document=read(a.output)
            self.assertEqual(set(document['tasks']),{'gate:'+name for name in ca.GATES})
            for binding in document['tasks'].values():
                self.assertEqual(len(binding['commands']),1)
                command=binding['commands'][0];self.assertEqual(command['role'],'validate')
                self.assertEqual(command['argv'][command['argv'].index('--bundle')+1],str(a.final_bundle.resolve()))
                self.assertGreater(command['timeout_seconds'],0)
            with self.assertRaises(ValueError):ca.commands(a)

    def test_template_seed_never_qualifies(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(ca,'verify_bundle',return_value=dict(template_only=True)):
                with self.assertRaisesRegex(ValueError,'frozen final source'):
                    ca.audit(SimpleNamespace(bundle=Path(folder)/'bundle',gate=ca.GATES[0],out=Path(folder)/'out'))

    def test_incomplete_suite_cannot_pass_aggregate(self):
        for gate in ['partition_comparison','cross_layout_restart','failure_rollback_endpoint']:
            with self.subTest(gate=gate),tempfile.TemporaryDirectory() as folder:
                b=dict(source_sha256='actual',tasks=[])
                with patch.object(ca,'verify_bundle',return_value=b),patch.object(ca,'source_sha',return_value='actual'):
                    with self.assertRaisesRegex(ValueError,'coverage incomplete'):
                        ca.audit(SimpleNamespace(bundle=Path(folder)/'bundle',gate=gate,out=Path(folder)/'out'))

    def test_ideal_thermal_actual_dt_clock_and_input_are_frozen(self):
        case=read(ROOT/'docs/RT_STAGE3_THERMAL_CASE_PLAN.json')['cases'][0]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);input=root/'input.ini'
            input.write_text(''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in case['config'].items()))
            task=dict(input=dict(path=str(input),sha256=sha(input)))
            n=round(case['physical_endpoint_seconds']/case['requested_dt_seconds'])
            summary=dict(rejected_attempts=0,nstep=n,time=case['config']['t_end']);write(root/'run_summary.json',summary)
            def steps(values):
                (root/'radiation_steps.jsonl').write_text(''.join(json.dumps(dict(dt_seconds=v))+'\n' for v in values))
            steps([case['requested_dt_seconds']]*n);ca.ideal_contract(task,case,root)
            steps([case['requested_dt_seconds']*.5]*(2*n))
            with self.assertRaisesRegex(ValueError,'fixed-step'):ca.ideal_contract(task,case,root)
            steps([case['requested_dt_seconds']]*n);summary['time']*=.5;write(root/'run_summary.json',summary)
            with self.assertRaisesRegex(ValueError,'endpoint'):ca.ideal_contract(task,case,root)
            input.write_text(input.read_text().replace('nx=4','nx=8'))
            with self.assertRaisesRegex(ValueError,'frozen input'):ca.ideal_contract(task,case,root)

    def test_ideal_temporal_status_cannot_hide_unresolved_or_flat_orders(self):
        cases={};rows=[]
        for i,error in enumerate([1e-4,2.5e-5,6.25e-6]):
            id='thin-dt'+str(i);cases[id]=dict(requested_dt_seconds=.01/2**i)
            rows.append(dict(id=id,L1_T_K=error,Linf_T_K=error,reference_refinement_K=1e-10 if i==0 else None,algebraic_energy_scaled=0.))
        detail=dict(status='pass',cases=rows)
        result=ca.ideal_temporal_result(detail,cases);self.assertEqual(result['thin']['orders'],[2.,2.])
        wrong=copy.deepcopy(detail);wrong['cases'][2]['L1_T_K']=1e-13
        with self.assertRaisesRegex(ValueError,'unresolved'):ca.ideal_temporal_result(wrong,cases)
        wrong=copy.deepcopy(detail);wrong['cases'][2]['L1_T_K']=2.5e-5
        with self.assertRaisesRegex(ValueError,'order failed'):ca.ideal_temporal_result(wrong,cases)
        wrong=copy.deepcopy(detail);wrong['cases'][0]['reference_refinement_K']=1e-4
        with self.assertRaisesRegex(ValueError,'unresolved'):ca.ideal_temporal_result(wrong,cases)
        equilibrium={'equilibrium-dt0':dict(requested_dt_seconds=.01)}
        row=dict(id='equilibrium-dt0',L1_T_K=0.,Linf_T_K=1e-9,reference_refinement_K=0.,algebraic_energy_scaled=0.)
        result=ca.ideal_temporal_result(dict(cases=[row]),equilibrium)
        self.assertEqual(result['equilibrium_temperature_errors'][0]['Linf_T_K'],1e-9)

    def test_performance_time_alone_cannot_prove_periodic_execution(self):
        row=dict(rhs_calls=4,EOS_queries=16,opacity_queries=16,periodic_solver=dict(successful_operator_calls=8),
            EOS_material_adapter_seconds=.1,opacity_query_seconds=.2,RHS_total_seconds=.4,
            transport_inclusive_breakdown={key:.1 for key in ['center_sweep_seconds','shared_face_seconds','periodic_closure_seconds','MPI_wait_seconds','MPI_reduction_seconds','medium_exchange_seconds']})
        summary=dict(rejected_attempts=0,nstep=4,radiation_performance_by_rank=[row],peak_process_memory_by_rank=[dict(peak_process_memory_bytes=1024)],
            **{key:.5 for key in ['compute_seconds','initialization_seconds','io_seconds','loop_seconds','accepted_attempt_seconds','rejected_attempt_seconds']})
        self.assertEqual(ca.performance_metrics(summary)['peak_process_memory_bytes'],1024)
        for count in [0,float('nan'),1.5,True]:
            wrong=copy.deepcopy(summary);wrong['radiation_performance_by_rank'][0]['periodic_solver']['successful_operator_calls']=count
            with self.assertRaisesRegex(ValueError,'periodic operator'):ca.performance_metrics(wrong)
        wrong=copy.deepcopy(summary);wrong['compute_seconds']=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite'):ca.performance_metrics(wrong)
        wrong=copy.deepcopy(summary);wrong['rejected_attempts']=1
        with self.assertRaisesRegex(ValueError,'retries'):ca.performance_metrics(wrong)

    def test_nonfinite_oracle_detail_cannot_become_pass(self):
        for value in [dict(error=float('nan')),dict(cases=[dict(error=float('inf'))])]:
            with self.assertRaisesRegex(ValueError,'nonfinite'):ca.finite_tree(value)


if __name__=='__main__':unittest.main()
