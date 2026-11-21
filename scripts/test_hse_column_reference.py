#!/usr/bin/env python3
"""Check both directions of the hydrostatic integrator against an exact solution."""

import unittest

import numpy as np

from hse_column_reference import integrate


class IdealEOS:
    def _evaluate(self, rho, log_temperature):
        gas_constant = 6.4e7
        temperature = np.exp(log_temperature)
        pressure_over_rho = gas_constant * temperature
        return dict(
            p=rho * pressure_over_rho, p_rho=pressure_over_rho,
            p_T=rho * gas_constant, e=1.5 * pressure_over_rho,
            ne=rho * 1e20, cs2=(5 / 3) * pressure_over_rho,
        )


class ReferenceColumnTest(unittest.TestCase):
    def test_piecewise_linear_ideal_gas(self):
        gravity = -27400.0
        z = np.array([-1e7, 0.0, 1e7])
        samples = np.linspace(z[0], z[-1], 41)
        temperatures = np.array([7000, 6500, 6500])
        rho_z0 = 3e-7
        column = integrate(IdealEOS(), z, temperatures, 0., rho_z0, samples,
                           gravity, 4e5, 2e-12)
        slope = (temperatures[1] - temperatures[0]) / (z[1] - z[0])
        T0 = temperatures[1]
        ratio = column["T_K"] / T0
        gas_constant = 6.4e7
        rho_expected = rho_z0 * np.where(
            samples < 0, ratio ** (gravity / (gas_constant * slope) - 1),
            np.exp(gravity * samples / (gas_constant * T0)),
        )
        np.testing.assert_allclose(column["rho_cgs"], rho_expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(column["p_cgs"], column["p_hse_cgs"], rtol=1e-12, atol=0)
        self.assertTrue(np.all(column["N2_per_s2"][samples >= 0] > 0))


if __name__ == "__main__":
    unittest.main()
