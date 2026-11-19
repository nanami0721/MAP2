#!/usr/bin/env python3
"""Legal input layouts, strict comparison failure controls and oracle parity."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
import numpy as np
from final_qualification import read,DVS
from partition_suite import configs,scaled_difference
from restart_suite import prepare_rows,check_execution
from real_thermal_audit import operator,SIGMA,PI
from thermal_audit import operator as constant_operator
from formal_suite_report import inspect_failure_raw
from final_qualification import write,sha


class HelpersTest(unittest.TestCase):
    def test_all_layout_inputs_are_legal_and_scope_is_explicit(self):
        plan=read(ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json')
        for D,V in DVS:
            rows=configs(D,V,4,2,3,plan)
            self.assertEqual(len(rows),5 if (D,V)==(1,1) else 6)
            for row in rows:
                c=row['config'];self.assertEqual((c['ndim'],c['ncomp']),(D,V))
                self.assertEqual(c['packs_per_rank'],2);self.assertEqual(c['radiation_batch'],3)
                for axis in 'xyz'[D:]:self.assertNotIn('boundary_'+axis,c)
                for axis in 'xyz'[V:]:self.assertNotIn('magnetic_'+axis,c);self.assertNotIn('velocity_'+axis,c)
            if (D,V)==(1,1):
                mhd=next(r for r in rows if r['id']=='mhd_longitudinal')
                self.assertEqual(mhd['config']['magnetic_x'],.3)
                self.assertEqual(mhd['config']['problem'],'radiation_flow')
                self.assertIn('longitudinal',mhd['family'])

    def test_nonfinite_empty_or_broadcastable_shape_mismatch_cannot_pass(self):
        for a,b in [(np.array([np.nan]),np.array([0.])),(np.array([np.inf]),np.array([np.inf])),
                    (np.zeros((2,1)),np.zeros((1,2))),(np.array([]),np.array([]))]:
            with self.assertRaises(ValueError):scaled_difference(a,b,'negative')
        self.assertEqual(scaled_difference(np.array([1.,2.]),np.array([1.,2.]),'same'),0.)

    def test_restart_includes_explicit_empty_rank_fixture_and_exact_shapes(self):
        plan=read(ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json')
        with tempfile.TemporaryDirectory() as folder:
            r=prepare_rows(Path(folder)/'inputs',3,3,'MPI4-Pack1-block4-emptyrank',plan)
            self.assertTrue(any(p['empty_rank'] for p in r['pairs']))
            self.assertEqual(len(r['pairs']),4)
            self.assertEqual(len(r['files']),8)

    def test_restart_metadata_interior_checkpoint_and_actual_advance(self):
        import copy
        config=dict(ndim='1',ncomp='1',nx='4',block_nx='2',packs_per_rank='2',radiation_batch='3',
            physics='euler',radiation_fixed_dt='.001',unit_length='100',unit_velocity='1',t_end='.02')
        summary=dict(config=dict(ndim=1,ncomp=1,global_shape=[4,1,1],block_shape=[2,1,1],packs_per_rank=2,physics='euler'),
            peak_process_memory_by_rank=[{},{}],time=.02,nstep=20)
        steps=[dict(dt_seconds=.1)]*10;clock=dict(time=.01,nstep=10)
        check_execution(summary,config,steps,2,1,1,clock)
        for key,value in [('packs_per_rank',1),('global_shape',[2,1,1]),('block_shape',[4,1,1]),('ncomp',2)]:
            wrong=copy.deepcopy(summary);wrong['config'][key]=value
            with self.assertRaisesRegex(ValueError,'D/V/Pack/block/ranks'):check_execution(wrong,config,steps,2,1,1,clock)
        for start in [0.,.02,float('nan')]:
            with self.assertRaisesRegex(ValueError,'interior'):check_execution(summary,config,steps,2,1,1,dict(time=start,nstep=10))
        with self.assertRaisesRegex(ValueError,'new-step count'):check_execution(summary,config,steps[:-1],2,1,1,clock)
        wrong=copy.deepcopy(summary);wrong['nstep']=10
        with self.assertRaisesRegex(ValueError,'accepted step count'):check_execution(wrong,config,steps,2,1,1,clock)

    def test_variable_chi_operator_reduces_to_independent_constant_reference(self):
        B=np.array([.9,1.2,.8,1.1])*SIGMA/PI*6000**4;h=1e8/4;bath=SIGMA/PI*5000**4
        for chi in [1e-12,1e-8,1e-5]:
            actual=operator(B,bath,np.full(4,chi),h);reference=constant_operator(B,bath,chi,h,False)
            self.assertLess(float(np.max(abs(actual-reference)))/max(1.,float(np.max(abs(reference)))),5e-14)

    def test_claimed_failure_without_actual_typed_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder);(path/'run.log').write_text('generic error label\n')
            row=dict(case=dict(id='EOS-one-shot-stage0',expected='success',reference='control',reason=None),pass_=True)
            write(path/'radiation_material_failure_step_0_attempt_0_stage_0.json',dict(EOS_status_name='ok',rank=1,stage=0))
            with self.assertRaisesRegex(ValueError,'actual EOS iteration exhaustion'):
                inspect_failure_raw(row,path)
        with tempfile.TemporaryDirectory() as folder:
            import h5py
            path=Path(folder);(path/'run.log').write_text('claimed RT failure\n')
            raw=path/'radiation_failed_medium_step_0_attempt_0_stage_0';raw.mkdir()
            with h5py.File(raw/'rank_1.h5','w') as f:f['chi']=np.array([1.])
            write(raw/'manifest.json',dict(shards=[dict(file='rank_1.h5',sha256=sha(raw/'rank_1.h5'))]))
            row=dict(case=dict(id='RT-one-shot-stage0',expected='success',reference='control',reason=None))
            with self.assertRaisesRegex(ValueError,'invalid-chi injection was not actually present'):
                inspect_failure_raw(row,path)


if __name__=='__main__':unittest.main()
