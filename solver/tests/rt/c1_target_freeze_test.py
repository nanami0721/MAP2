#!/usr/bin/env python3
"""Cached direct-reference controls preserve old interpolation failures."""
import copy
import os
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'solver/tools/opacity'))
from c1_target_freeze import cached_controls


def row():
    return dict(reference_log_derivatives=[[.05,.02],[.03,-.04]],reference_means=dict(planck=1.,rosseland=2.),response_h_halving_change=[[0.,0.],[0.,0.]],spectral_derivative_change=[[0.,0.],[0.,0.]],spectral_mean_relative_change=0.,reference_orders=[2,4],KKT={str(i):dict(weighted_Hessian_min_eigenvalue=1.,relative_constraint_residual=0.,KKT_active_residual=0.,composition_response_norm=0.) for i in range(4)},equilibrium_residuals=dict(element_residual=0.,charge_residual=0.,moment_residual=0.,chemical_macro_reaction_residual=0.),UV_envelope=dict(planck=0.,rosseland=0.),reference_pass=True,passed=False,failure_kinds=['old_bilinear_interpolation'])


class CachedControlTest(unittest.TestCase):
    def test_old_table_failure_is_not_a_failed_direct_reference(self):
        sample=row();before=copy.deepcopy(sample);means,D,controls=cached_controls(sample)
        self.assertTrue(controls['reference_pass']);self.assertEqual(sample,before);self.assertFalse(sample['passed'])

    def test_bad_original_source_controls_remain_failure(self):
        for mode in ['spectral','forcing','Hessian','UV','equilibrium','nonfinite','unaccepted']:
            with self.subTest(mode=mode):
                sample=row()
                if mode=='spectral':sample['spectral_derivative_change'][0][0]=.01
                if mode=='forcing':sample['response_h_halving_change'][0][0]=.01
                if mode=='Hessian':sample['KKT']['0']['weighted_Hessian_min_eigenvalue']=-1
                if mode=='UV':sample['UV_envelope']['planck']=.01
                if mode=='equilibrium':sample['equilibrium_residuals']['charge_residual']=1e-8
                if mode=='nonfinite':sample['reference_log_derivatives'][0][0]=float('nan')
                if mode=='unaccepted':sample['reference_pass']=False
                with self.assertRaises(ValueError):cached_controls(sample)


if __name__=='__main__':unittest.main()
