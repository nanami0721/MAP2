#!/usr/bin/env python3
"""Numerical checks of window quadrature and the fixed-entropy bracket workflow."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from solar_convection_analysis import (
    SIGMA_SB, calibrate, centered_merged_vertical_flux, interval_weights,
    layered_normal_intensity, normal_emergent_intensity, optical_interpolate,
    photospheric_optical_depth,
)


class ConvectionAnalysisTest(unittest.TestCase):
    def test_partial_window_linear_interpolation(self):
        t = np.array([0.,1.,3.,6.])
        weights = interval_weights(t,.2,5.)
        self.assertAlmostEqual(np.sum(weights),4.8)
        self.assertAlmostEqual(weights @ (2.*t+3.), (5.**2+15.)-(.2**2+.6))

    def test_lateral_optical_coverage(self):
        tau = np.array([[.4,.04],[.1,.01]])
        value, coverage = optical_interpolate(tau,2.*np.log(tau),np.array([.01,.03,.3,1.]))
        np.testing.assert_allclose(value[:3],2.*np.log([.01,.03,.3]))
        np.testing.assert_array_equal(coverage,[.5,.5,.5,0.])
        self.assertTrue(np.isnan(value[-1]))

    def test_normal_ray_isothermal_slab(self):
        chi = np.full((6,3),.015)
        planck = np.broadcast_to([1.,2.,3.],chi.shape)
        np.testing.assert_allclose(normal_emergent_intensity(chi,planck,1.),planck[-1],rtol=2e-15)

    def test_layered_normal_ray_uses_cut_incident(self):
        nx,nz,cut,dz = 2,5,2,1.
        kappa = np.array([3.,7.])
        b0, gradient = np.array([2.,3.]), np.array([.17,-.08])
        positions = np.r_[np.arange(nz-cut)+.5,nz-cut]*dz
        planck = np.vstack((np.full((cut+1,nx),-1e6),b0+positions[:,None]*gradient))
        chi = np.vstack((np.zeros((cut+1,nx)),np.tile(kappa,(nz-cut+1,1))))
        fields = {"B":planck.ravel(),"chi":chi.ravel(),
                  "hybrid_cut_B_chi_gradB_cgs":np.column_stack(
                      (b0,kappa,[0.,0.],gradient,[0.,0.]))}
        expected = b0 + (nz-cut)*dz*gradient-gradient/kappa
        np.testing.assert_allclose(layered_normal_intensity(fields,nx,nz,cut,dz),
                                   expected,rtol=2e-15)
        # Adjusting the recorded matched incoming value leaves only its
        # exponentially attenuated contribution at the upper face.
        fields["hybrid_cut_B_chi_gradB_cgs"][:,3] -= kappa
        np.testing.assert_allclose(layered_normal_intensity(fields,nx,nz,cut,dz),
                                   expected+np.exp(-kappa*(nz-cut)*dz),rtol=2e-15)

    def test_layered_optical_depth_and_merged_flux(self):
        tau = photospheric_optical_depth(np.array([[0.,0.],[0.,0.],[1.,3.],[1.,3.]]),1.,2)
        np.testing.assert_array_equal(tau,[[1.5,4.5],[.5,1.5]])
        _, coverage = optical_interpolate(tau,np.ones_like(tau),np.array([.2,1.,4.,8.]))
        np.testing.assert_array_equal(coverage,[0.,.5,.5,0.])
        faces={"face_normal":np.r_[np.ones(6),np.zeros(2)],
               "face_anchor_global_id":np.r_[np.arange(5,-1,-1),[0,1]],
               "Fface":np.r_[np.arange(5,-1,-1),[999.,999.]]}
        np.testing.assert_array_equal(centered_merged_vertical_flux(faces,2,2),[[1.,2.],[3.,4.]])

    def test_bracket_interpolates_flux(self):
        # Unit-normalized synthetic rates isolate the calibration arithmetic.
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for i, temperature in enumerate((5500.,6100.)):
                folder = Path(temp)/str(i)
                folder.mkdir()
                paths.append(folder)
                config = {"ndim":2, "bounds":[0.,1.,-1.,1.], "unit_density":1.,
                          "unit_length":1., "unit_velocity":1., "radiation":{"mode":"coupled"},
                          "solar_column":{"vertical_axis":1,"lower":"entropy",
                                          "lower_entropy_cgs":1e9+i*1e8}}
                summary = {"source_sha256":"fixed source","dependency_sha256":"fixed dependencies",
                           "config":config,"nstep":1,"new_accepted_steps":1}
                record = {"step":1,"attempt":0,"time_start":0.,"dt_solver":1.,
                          "integrals":{"radiation_upper":SIGMA_SB*temperature**4},
                          "stages":[{"stage":j,"radiation_upper":SIGMA_SB*temperature**4}
                                    for j in (0,1)]}
                (folder/"run_summary.json").write_text(json.dumps(summary))
                (folder/"solar_steps.jsonl").write_text(json.dumps(record)+"\n")
            actual = calibrate(paths,.1,.9,5772.)
            expected = 1e9+1e8*(5772.**4-5500.**4)/(6100.**4-5500.**4)
            self.assertEqual(actual["status"],"bracketed")
            self.assertAlmostEqual(actual["solar_inflow_entropy_cgs"]/expected,1.)
            self.assertEqual(calibrate(paths,.1,.9,6500.)["status"],"needs_temperature_bracket")


if __name__ == "__main__":
    unittest.main()
