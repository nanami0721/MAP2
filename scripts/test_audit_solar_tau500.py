#!/usr/bin/env python3
"""Manufactured transfer, admissible paths, and frozen opacity identities."""

import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from audit_solar_tau500 import (
    DOMAIN_FORMAT, OBSERVABLE, TABLE_FORMAT, Opacity500, assess_columns,
    INVALID, MASKED, NO_CROSSING, OK, OUTSIDE, UNVERIFIED,
)
from nd_metrics import sha


class Tau500Test(unittest.TestCase):
    def test_top_down_stops_on_first_gap_or_crossing(self):
        class FakeOpacity:
            def lookup(self, rho, temperature, role):
                return rho, np.where(np.isnan(rho),MASKED,np.where(rho>0,OK,OUTSIDE))
        # Bottom-to-top storage. Later invalid cells in crossed columns are irrelevant.
        chi = np.array([[np.nan,2.,.2,np.nan,2.], [np.nan,np.nan,.2,.5,2.],
                        [2.,.25,.2,.5,-1.]])
        result,native = assess_columns(chi,np.ones_like(chi),np.arange(4.),FakeOpacity(),
                                       "extinction",include_opacity=True)
        np.testing.assert_array_equal(result["surface_status"],[OK,MASKED,NO_CROSSING,OK,OUTSIDE])
        np.testing.assert_array_equal(result["crossing_cell_z_index"],[2,-1,-1,1,-1])
        np.testing.assert_array_equal(result["first_unverified_cell_z_index"],[1,1,-1,0,2])
        np.testing.assert_allclose(result["z_tau1_cm"],[2.5,np.nan,np.nan,1.,np.nan])
        np.testing.assert_allclose(result["tau_at_last_contiguous_verified_lower_face"],[2.,.25,.6,1.,0.])
        np.testing.assert_array_equal(result["full_column_verified"],[False,False,True,False,False])
        np.testing.assert_allclose(result["tau_at_physical_bottom"],[np.nan,np.nan,.6,np.nan,np.nan])
        self.assertEqual(native["native_status"][0,1],OK)
        self.assertEqual(native["native_chi_cm_inverse"][0,1],2.)

    def test_frozen_extinction_and_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            eos = "f"*64
            path = root/"table.h5"
            axis = np.arange(3.)
            x,y = np.meshgrid(axis,axis,indexing="ij")
            values = np.stack((.2*x+.1*y+.05*x*y, .2+.05*y, .1+.05*x,
                               np.full_like(x,.05)),axis=-1)
            meta = {"format":TABLE_FORMAT,"coordinates":"natural_log_rho_T","units":"cm^2 g^-1",
                    "jet_order":["F","Fx","Fy","Fxy"],"shape":[3,3],
                    "identity":{"eos_table_sha256":eos},"wavelength_nm":500.,
                    "role_masks":{role:f"kappa500_{role}_valid_cell"
                                  for role in ("absorption","extinction")}}
            with h5py.File(path,"x") as table:
                table["metadata"] = np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8)
                table["logrho"] = table["logT"] = axis
                table["valid_cell"] = [[1,1],[0,1]]
                table["kappa500_extinction_valid_cell"] = [[1,1],[1,1]]
                table["kappa500_absorption_valid_cell"] = [[1,0],[1,1]]
                table["kappa500_extinction_log_jets"] = values
                table["kappa500_absorption_log_jets"] = np.zeros_like(values)
            domain = root/"domain.json"
            payload = {"format":DOMAIN_FORMAT,"status":"numerical_smoke_only",
                       "observable":OBSERVABLE,"table_sha256":sha(path),
                       "eos_table_sha256":eos,"verified_cells":{
                           "extinction":[[1,0],[1,1]],"absorption":[[1,1],[1,1]]}}
            domain.write_text(json.dumps(payload))
            args = (path,sha(path),domain,sha(domain),eos)
            with self.assertRaisesRegex(ValueError,"unqualified"):
                Opacity500(*args)
            model = Opacity500(*args,allow_numerical_smoke=True)
            # x=1 is exactly on a masked/validated incident-cell interface.
            x_test,y_test = np.array([.2,.2,1.2,1.,3.,np.nan]),np.array([.4,1.1,.3,.4,.2,.4])
            rho,T = np.exp(x_test),np.exp(y_test)
            ext,status = model.lookup(rho,T,"extinction")
            np.testing.assert_array_equal(status,[OK,UNVERIFIED,MASKED,OK,OUTSIDE,INVALID])
            accepted = status==OK
            np.testing.assert_allclose(ext[accepted],
                np.exp(x_test[accepted]+.2*x_test[accepted]+.1*y_test[accepted]+
                       .05*x_test[accepted]*y_test[accepted]),rtol=1e-15)
            self.assertTrue(np.isnan(ext[~accepted]).all())
            absorption, abs_status = model.lookup(rho,T,"absorption")
            np.testing.assert_array_equal(abs_status,[OK,MASKED,MASKED,OK,OUTSIDE,INVALID])
            np.testing.assert_allclose(absorption[abs_status==OK],rho[abs_status==OK])
            with self.assertRaisesRegex(ValueError,"EOS identity"):
                Opacity500(*args[:-1],"1"*64,allow_numerical_smoke=True)
            with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
                Opacity500(path,"a"*64,*args[2:],allow_numerical_smoke=True)
            evidence = root/"evidence.txt"
            evidence.write_text("detached manufactured test record")
            payload.update(status="qualified",evidence=[{"path":evidence.name,"sha256":sha(evidence)}])
            domain.write_text(json.dumps(payload))
            qualified = Opacity500(path,sha(path),domain,sha(domain),eos)
            self.assertEqual(qualified.domain_status,"qualified")
            evidence.write_text("changed")
            with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
                Opacity500(path,sha(path),domain,sha(domain),eos)


if __name__ == "__main__":
    unittest.main()
