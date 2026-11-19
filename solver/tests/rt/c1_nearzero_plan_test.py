#!/usr/bin/env python3
"""Polynomial-only range/slice/subdomain proposal checks, no source solves."""
import os
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'solver/tools/opacity'))
import numpy as np
import c1_nearzero_plan as m


class PolynomialPlanTest(unittest.TestCase):
    def test_positive_nearzero_platform_is_selected_without_a_zero_root(self):
        p=np.zeros((3,4));p[0,0]=.05
        self.assertEqual(m.real_unit_roots([.05]),[])
        for family in ['fixed_T','fixed_rho']:
            candidate=m.slice_candidate(p,family);self.assertIsNotNone(candidate);self.assertEqual(candidate['table_derivative'],.05);self.assertEqual(candidate['kind'],'nearzero_slice')

    def test_whole_box_bernstein_bounds_and_affine_restriction(self):
        p=np.array([[.3,-.7,.2],[.4,.1,-.3],[-.1,.5,.2]])
        bounds=m.bernstein_range(p);box=(.13,.87,.09,.61);q=m.restrict(p,box)
        for u in np.linspace(0,1,11):
            for v in np.linspace(0,1,11):
                value=np.polynomial.polynomial.polyval2d(u,v,p);self.assertLessEqual(bounds[0],value);self.assertLessEqual(value,bounds[1])
                x=box[0]+u*(box[1]-box[0]);y=box[2]+v*(box[3]-box[2]);self.assertAlmostEqual(np.polynomial.polynomial.polyval2d(u,v,q),np.polynomial.polynomial.polyval2d(x,y,p),places=13)

    def test_subdomain_excludes_false_hull_and_locates_missed_small_region(self):
        false=np.array([[.601,-1.,1.],[-1.,0.,0.],[1.,0.,0.]])
        self.assertLess(m.bernstein_range(false)[0],.1)
        self.assertEqual(m.subdomain_probe(false)['classification'],'excluded_interpolant_nearzero_by_subdomain_hulls')
        small=np.array([[.095+2*100*.125**2,-25.,100.],[-25.,0.,0.],[100.,0.,0.]])
        self.assertIsNone(m.slice_candidate(small,'fixed_T'));self.assertIsNone(m.slice_candidate(small,'fixed_rho'))
        result=m.subdomain_probe(small);self.assertEqual(result['classification'],'located_nearzero_subdomain');self.assertLessEqual(abs(result['probe']['table_derivative']),.1)

    def test_depth_cap_keeps_conservative_unresolved_probe(self):
        result=m.subdomain_probe(np.array([[.1000000000002]]),max_depth=2)
        self.assertEqual(result['classification'],'unresolved_hull_with_conservative_probe');self.assertEqual(result['max_depth'],2);self.assertTrue(result['remaining_boxes']);self.assertEqual(result['probe']['kind'],'conservative_unresolved_hull_probe')

    def test_nonfinite_slice_cannot_create_a_plan(self):
        with self.assertRaises(ValueError):m.real_unit_roots([1.,float('nan')])


if __name__=='__main__':unittest.main()
