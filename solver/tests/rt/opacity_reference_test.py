#!/usr/bin/env python3
"""Analytic controls for the independent coefficient opacity reader."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
import h5py
import numpy as np
from opacity_reference import OpacityReference, SCHEMA_SHA, BICUBIC, BILINEAR


class ReferenceTest(unittest.TestCase):
    def table(self, directory, cubic=True, masked=False):
        x,y=np.array([-2.,-1.,.5]),np.array([1.,1.5,3.])
        jets=np.empty((2,3,3,4))
        for m in range(2):
            for i,X in enumerate(x):
                for j,Y in enumerate(y):
                    a,b=X+1,Y-1.5
                    jets[m,i,j]=[m+.1*a**3*b**3-.2*a*a-.3*b*b,
                                 .3*a*a*b**3-.4*a,.3*a**3*b*b-.6*b,.9*a*a*b*b]
        valid=np.ones((2,2),dtype=np.uint8)
        if masked:valid[1,:]=0;valid[0,1]=0
        meta=dict(coordinates='natural_log_rho_T',units=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1'),format=BICUBIC if cubic else BILINEAR,shape=[3,3],means=['planck','rosseland'],jet_order=['F','Fx','Fy','Fxy'],numerical_schema_sha256=SCHEMA_SHA,mixed_jet_protocol_sha256='5'*64)
        path=directory/'table.h5'
        with h5py.File(path,'w') as f:
            f['metadata']=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8)
            f['logrho']=x;f['logT']=y;f['valid_cell']=valid;f['mask_reason_flags']=(1-valid).astype(np.uint16)
            if cubic:f['log_jets']=jets;f['jet_status']=np.ones((3,3),dtype=np.uint8)
            else:
                X,Y=np.meshgrid(x,y,indexing='ij');f['logkappa']=np.stack([m+.3*X-2.7*Y+.02*X*Y for m in range(2)])
        return path,hashlib.sha256(path.read_bytes()).hexdigest()

    def test_polynomial(self):
        with tempfile.TemporaryDirectory() as folder:
            ref=OpacityReference(*self.table(Path(folder)))
            # Whole domain, crossing all internal lines and their intersection.
            X,Y=np.meshgrid(np.linspace(-2,.5,33),np.linspace(1,3,35),indexing='ij')
            for mean,m in [('planck',0),('rosseland',1)]:
                got=ref.evaluate(np.exp(X),np.exp(Y),mean);a,b=X+1,Y-1.5
                np.testing.assert_allclose(np.log(got['kappa']),m+.1*a**3*b**3-.2*a*a-.3*b*b,atol=2e-14,rtol=2e-14)
                np.testing.assert_allclose(got['dlogk_dlogrho'],.3*a*a*b**3-.4*a,atol=2e-14,rtol=2e-14)
                np.testing.assert_allclose(got['dlogk_dlogT'],.3*a**3*b*b-.6*b,atol=2e-14,rtol=2e-14)

    def test_public_cell_coefficients_match_existing_horner_and_reject_invalid_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            ref=OpacityReference(*self.table(Path(folder)))
            for mean in ['planck','rosseland']:
                for i,j in np.ndindex(ref.valid.shape):
                    c=ref.polynomial(int(i),int(j),mean);hx=ref.x[i+1]-ref.x[i];hy=ref.y[j+1]-ref.y[j]
                    for u,v in [(.13,.71),(.5,.5),(.91,.27)]:
                        x=ref.x[i]+u*hx;y=ref.y[j]+v*hy;got=ref.evaluate(np.exp(x),np.exp(y),mean)
                        value=np.polynomial.polynomial.polyval2d(u,v,c);dx=np.polynomial.polynomial.polyval2d(u,v,np.polynomial.polynomial.polyder(c,axis=0))/hx;dy=np.polynomial.polynomial.polyval2d(u,v,np.polynomial.polynomial.polyder(c,axis=1))/hy
                        self.assertAlmostEqual(value,float(np.log(got['kappa'])),places=12);self.assertAlmostEqual(dx,float(got['dlogk_dlogrho']),places=12);self.assertAlmostEqual(dy,float(got['dlogk_dlogT']),places=12)
            for i,j,mean in [(-1,0,'planck'),(2,0,'planck'),(0,0,'invalid')]:
                with self.assertRaises(ValueError):ref.polynomial(i,j,mean)
            masked=Path(folder)/'masked';masked.mkdir();ref=OpacityReference(*self.table(masked,masked=True))
            with self.assertRaises(ValueError):ref.polynomial(1,0)

    def test_bilinear(self):
        with tempfile.TemporaryDirectory() as folder:
            ref=OpacityReference(*self.table(Path(folder),False))
            x,y=-.7,2.;got=ref.evaluate(np.exp(x),np.exp(y),'rosseland')
            self.assertAlmostEqual(float(np.log(got['kappa'])),1+.3*x-2.7*y+.02*x*y,places=13)
            self.assertAlmostEqual(float(got['dlogk_dlogrho']),.3+.02*y,places=13)
            self.assertAlmostEqual(float(got['dlogk_dlogT']),-2.7+.02*x,places=13)

    def test_mask_and_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path,sha=self.table(Path(folder),masked=True);ref=OpacityReference(path,sha)
            self.assertTrue(np.isfinite(ref.evaluate(np.exp(-1),np.exp(1.5))['kappa']))
            for rho,T in [(np.exp(-.9),np.exp(1.6)),(np.exp(-3),np.exp(1.2)),(float('nan'),3)]:
                with self.assertRaises(ValueError):ref.evaluate(rho,T)
            with self.assertRaises(ValueError):OpacityReference(path,'0'*64)


if __name__=='__main__':unittest.main()
