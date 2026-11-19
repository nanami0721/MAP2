"""Analytic coupled cubic fields validate all direction-patch reconstructions."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from c1_compare_direction_pilot import hermite_1d,evaluate_patch

class DirectionComparisonTests(unittest.TestCase):
    def test_vector_cubic_and_signed_endpoint_decomposition(self):
        c=np.array([[.5,.3,-.07,.01],[-.2,.8,.02,-.03]])
        f=lambda z:c@np.array([1,z,z*z,z**3]);d=lambda z:c@np.array([0,1,2*z,3*z*z])
        value,slope=hermite_1d(-.7,1.3,f(-.7),f(1.3),d(-.7),d(1.3),.41)
        np.testing.assert_allclose(value,f(.41),rtol=0,atol=1e-14);np.testing.assert_allclose(slope,d(.41),rtol=0,atol=1e-14)
        changed=slope+np.array([.001,-.002]);intrinsic=slope-d(.41);endpoint=changed-slope
        np.testing.assert_allclose(intrinsic+endpoint,changed-d(.41),rtol=0,atol=1e-16)

    def test_nonseparable_cubic_all_axis_variants_and_edges(self):
        coef=np.arange(1,33,dtype=float).reshape(2,4,4)/100
        def field(x,y):
            px=np.array([1,x,x*x,x**3]);py=np.array([1,y,y*y,y**3]);dx=np.array([0,1,2*x,3*x*x]);dy=np.array([0,1,2*y,3*y*y])
            return np.stack([np.einsum('mij,i,j->m',coef,a,b) for a,b in ((px,py),(dx,py),(px,dy),(dx,dy))],axis=1)
        x=np.array([-1.5,-.15,1.2]);y=np.array([.5,1.1,1.7]);jets=np.empty((2,3,3,4))
        for i in range(3):
            for j in range(3):jets[:,i,j,:]=field(x[i],y[j])
        for ix,iy in (([0,2],[0,2]),([0,1,2],[0,2]),([0,2],[0,1,2]),([0,1,2],[0,1,2])):
            patch=jets[:,ix,:,:][:,:,iy,:]
            for point in ((-1.5,.5),(1.2,1.7),(-.15,1.1),(-.9,.71),(.82,1.42),(-.15,1.5),(.1,1.1)):
                f,d=evaluate_patch(x[ix],y[iy],patch,point);exact=field(*point)
                np.testing.assert_allclose(f,exact[:,0],rtol=0,atol=2e-13);np.testing.assert_allclose(d,exact[:,1:3],rtol=0,atol=2e-13)
        with self.assertRaises(ValueError):evaluate_patch(x,y,jets,(-2.,1.))

if __name__=='__main__':unittest.main()
