"""Source-level checks with published/source anchor values, not mock tables."""
import os
import unittest
from pathlib import Path
import numpy as np
from continuum import Continuum, FF_CONSTANT, john_coefficient
from sources import Curve, Gaunt, RY_EV


class SourceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=Path(os.environ['MAP_OPACITY_SOURCE_DIR'])
        cls.continuum=Continuum(cls.directory)

    def test_hydrogen_ground_anchor_and_complete_shells(self):
        h=self.continuum.hydrogen
        self.assertEqual(len(h),820)
        self.assertAlmostEqual(h[1,0].sigma[0]/1e-18,6.3041,places=6)
        for n in range(1,41):
            self.assertEqual(sum((2*l+1) for l in range(n)),n*n)
            for l in range(n):self.assertAlmostEqual(h[n,l].threshold*n*n/RY_EV,1,places=4)

    def test_frozen_NIST_mapping_is_complete(self):
        m=self.continuum
        self.assertEqual(len(m.mapping),189)
        for row in m.mapping:
            if row['symbol']=='He' and row['stage']==0 and row['kind']=='nist_low':
                self.assertIn(' J=',row['label'])
                self.assertNotEqual(row['source_label'][0],'Hshell')

    def test_gaunt_file_grid_anchor(self):
        g=Gaunt(self.directory/'gauntff.dat')
        self.assertAlmostEqual(g.evaluate(1e-6,1e-16),20.7575626,places=6)
        np.testing.assert_array_equal(g.evaluate(10**g.g[20:25],10**g.u[30]),g.values[30,20:25])
        with self.assertRaises(ValueError):g.evaluate(1e-7,1)

    def test_net_john_table_anchor(self):
        # John1988 Eq6/Table3a, theta=1 and lambda=1um:
        # independent decimal sum of the published coefficients is 684.022.
        self.assertAlmostEqual(john_coefficient(np.array([1.]),5040)[0]/1e-26,0.684022,places=6)
        self.assertGreater(john_coefficient(np.array([.1823]),1400)[0],0)
        with self.assertRaises(ValueError):john_coefficient(np.array([1.]),11000)
        self.assertGreater(FF_CONSTANT,3.69e8);self.assertLess(FF_CONSTANT,3.70e8)

    def test_bad_continuation_seed_retries_default_without_dropping_state(self):
        m=self.continuum
        initial=m.equilibrium(1.291549665014883e-11,10080.)
        continued=m.equilibrium(.00010000000000000009,10080.000000000005,initial['stationary_u'])
        direct=m.equilibrium(.00010000000000000009,10080.000000000005)
        np.testing.assert_allclose(continued['_n'],direct['_n'],rtol=1e-10,atol=1e-100)
        self.assertAlmostEqual(continued['ne']/direct['ne'],1.,places=10)
        self.assertIn('continuation_failure',continued)

    def test_threshold_alignment_and_hydrogenic_scaling(self):
        c=self.continuum.hydrogen[1,0]
        source=c.energy[:20]
        np.testing.assert_allclose(c.evaluate(source*4,threshold=c.threshold*4,scale=4),c.sigma[:20]/4,rtol=1e-14)
        self.assertEqual(float(c.evaluate(np.array([c.threshold-.01]))[0]),0.)
        with self.assertRaises(ValueError):Curve(np.array([1.,1.]),np.array([1.,2.]),1.,('bad',))


if __name__=='__main__':unittest.main()
