"""Analytic shared-vertex, hanging-edge and deterministic lookup regressions."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from c0_forest import Forest,PilotLimit


def analytic(x,y):
    return dict(logkappa=np.array([.7+.4*x-1.2*y,-.2+.8*x+.3*y]),
                log_derivatives=np.array([[.4,-1.2],[.8,.3]]))


def fixture():
    f=Forest([-3.,-2.,-1.],[8.,8.5,9.]);f.split([0],10000,12)
    f.split([f.nodes[0].children[3]],10000,12)
    f.split([f.nodes[f.nodes[0].children[3]].children[3]],10000,12)
    f.balance(10000,12)
    direct={k:analytic(*xy) for k,xy in f.vertices.items()};values,constraints=f.constrained_values(direct)
    return f,direct,values,constraints


class ForestTests(unittest.TestCase):
    def test_unique_cross_root_vertices_and_balance(self):
        f,d,v,c=fixture()
        self.assertGreater(f.balance_splits,0);self.assertGreater(len(c),0)
        for _,_,a,b,_,_ in f.neighbors():self.assertLessEqual(abs(f.nodes[a[2]].level-f.nodes[b[2]].level),1)
        self.assertEqual(Forest.axis_key(0,2,1),Forest.axis_key(1,0,0))
        self.assertEqual(Forest.axis_key(0,2,3),Forest.axis_key(0,1,2))

    def test_C0_every_seam_and_direct_derivative(self):
        f,d,v,c=fixture();report=f.c0_report(v);self.assertTrue(report['passed']);self.assertGreater(report['seam_sample_count'],0)
        for point,a,b in f.seam_points():
            for leaf in (a,b):
                value,derivative=f.evaluate_leaf(leaf,*point,v);expected=analytic(*point)
                np.testing.assert_allclose(value,expected['logkappa'],rtol=0,atol=1e-13)
                np.testing.assert_allclose(derivative,expected['log_derivatives'],rtol=0,atol=1e-12)

    def test_nonaffine_constraints_change_hanging_data_but_keep_C0(self):
        f,_,_,_=fixture()
        def nonaffine(x,y):
            return dict(logkappa=np.array([.7+.4*x-1.2*y+.2*x*x+.3*y*y+.05*x*y,
                                           -.2+.8*x+.3*y+.1*x*x+.15*y*y-.04*x*y]))
        direct={key:nonaffine(*point) for key,point in f.vertices.items()}
        values,constraints=f.constrained_values(direct)
        changed=max(np.max(abs(values[key]-direct[key]['logkappa'])) for key in constraints)
        self.assertGreater(changed,1e-6)
        report=f.c0_report(values);self.assertTrue(report['passed'])
        self.assertGreater(max(np.max(np.abs(row['normal_derivative_jump'])) for row in report['rows']),1e-4)
        for key,(a,b,w,owner) in constraints.items():
            np.testing.assert_allclose(values[key],(1-w)*values[a]+w*values[b],rtol=0,atol=1e-14)
        for point,a,b in f.seam_points():
            value_a,_=f.evaluate_leaf(a,*point,values);value_b,_=f.evaluate_leaf(b,*point,values)
            np.testing.assert_allclose(value_a,value_b,rtol=0,atol=5e-14)

    def test_exact_ties_closed_upper_and_domain(self):
        f,d,v,c=fixture()
        for x,y in [(-3.,8.),(-2.,8.5),(-1.,9.),(-2.5,8.25)]:
            leaf=f.locate(x,y);value,_=f.evaluate_leaf(leaf,x,y,v)
            np.testing.assert_allclose(value,analytic(x,y)['logkappa'],rtol=0,atol=1e-13)
        self.assertEqual(f.nodes[f.locate(-2.,8.5)].i,1);self.assertEqual(f.nodes[f.locate(-2.,8.5)].j,1)
        with self.assertRaises(ValueError):f.locate(-3.01,8.5)

    def test_explicit_budget_stop_not_mask(self):
        f=Forest([0.,1.],[0.,1.])
        with self.assertRaises(PilotLimit):f.split([0],1,12)
        self.assertEqual(f.leaves,{0})
        with self.assertRaises(PilotLimit):f.split([0],100,0)
        self.assertEqual(f.leaves,{0})

    def test_prototype_HDF_flat_layout(self):
        import h5py
        f,d,v,c=fixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'forest.h5';meta=f.write_hdf5(path,v,d,c,dict(model='analytic_power_control'))
            self.assertEqual(meta['qualification_status'],'prototype_only')
            with h5py.File(path) as h:
                self.assertEqual(h['leaf_values'].shape,(2,len(f.leaves),4))
                self.assertEqual(h['children'].shape,(len(f.nodes),4))
                self.assertTrue(np.all(h['valid_leaf'][...]==1))
                self.assertEqual(json.loads(bytes(h['metadata'][...]))['format'],'map_continuum_opacity_c0_forest_v1')


if __name__=='__main__':unittest.main()
