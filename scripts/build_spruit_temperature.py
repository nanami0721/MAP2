#!/usr/bin/env python3
"""Reconstruct a near-surface T(z) from VAL-C and Spruit's excess gradient."""

import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from hse_column_reference import integrate, load_reference_module, read_temperature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-root", type=Path, required=True)
    parser.add_argument("--eos", type=Path, required=True)
    parser.add_argument("--eos-sha256", required=True)
    parser.add_argument("--val-c", type=Path, required=True)
    parser.add_argument("--spruit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    gravity = -27400.0
    z_val, T_val = read_temperature(args.val_c, val_c=True)
    z, mean, adiabatic = np.loadtxt(args.spruit).T
    if (not (np.isfinite(z).all() and np.isfinite(mean).all() and
             np.isfinite(adiabatic).all()) or np.any(np.diff(z) >= 0) or
            np.any(mean < adiabatic)):
        raise ValueError("Invalid Spruit gradient input")
    z_join = z[0]
    if not z_val[0] <= z_join < 0 <= z_val[-1]:
        raise ValueError("VAL-C inputs must cover the join and surface anchor")

    reference, _ = load_reference_module(args.solver_root)
    eos = reference(args.eos, args.eos_sha256)
    join = integrate(eos, z_val, T_val, 0.0, 2.727e-7, np.array([z_join, 0.0]),
                     gravity, 5e4, 2e-12)
    # Use the actual MAP EOS adiabat at each layer and preserve only Δ∇ from
    # the historic atmosphere, avoiding dependence on its older EOS.
    def rhs(height, state):
        rho, temp = np.exp(state)
        model = eos._evaluate(np.array([rho]), np.array([np.log(temp)]))
        p, pr, pT, cs2 = (model[key][0] for key in ("p", "p_rho", "p_T", "cs2"))
        nabla_ad = (1 - pr / cs2) * p / (pT * temp)
        excess = np.interp(height, z[::-1], (mean - adiabatic)[::-1])
        dlog_temperature = (nabla_ad + excess) * rho * gravity / p
        return [(gravity - pT * temp * dlog_temperature / rho) / pr, dlog_temperature]

    heights, temperatures = [], []
    state = np.log([join["rho_cgs"][0], join["T_K"][0]])
    for first, last in zip(z, z[1:]):
        knots = np.linspace(first, last, int(np.ceil((first - last) / 1e5)) + 1)
        result = solve_ivp(rhs, (first, last), state, method="DOP853", t_eval=knots,
                           max_step=5e4, rtol=2e-12, atol=2e-14)
        if not result.success:
            raise ValueError(result.message)
        heights.extend(result.t[:-1])
        temperatures.extend(np.exp(result.y[1, :-1]))
        state = result.y[:, -1]
    heights.append(z[-1])
    temperatures.append(np.exp(state[1]))

    # Retain temperatures through the top guard of the photospheric box only.
    keep = (z_val > z_join) & (z_val <= 755e5)
    rows = np.column_stack([np.r_[heights[::-1], z_val[keep]],
                            np.r_[temperatures[::-1], T_val[keep]]])
    np.savetxt(args.output, rows, fmt="%.16e", header="z_cm temperature_K")


if __name__ == "__main__":
    main()
