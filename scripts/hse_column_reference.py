#!/usr/bin/env python3
"""Independent plane-parallel HSE reference with MAP's solar Helmholtz EOS."""

import argparse
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.integrate import solve_ivp


def load_reference_module(solver_root):
    sys.path.insert(0, str(solver_root / "scripts"))
    from free_energy_reference import FreeEnergyReference, stream_sha

    return FreeEnergyReference, stream_sha


def read_temperature(path, val_c=False):
    """Read CGS z,T knots, or columns 1 and 4 of the MANCHA3D VAL-C file."""
    values = np.loadtxt(path, usecols=(0, 3) if val_c else (0, 1), ndmin=2)
    if val_c:
        values[:, 0] *= 1e5
        values = values[::-1]
    z, temperature = values.T
    if (len(z) < 2 or not np.isfinite(values).all() or
            np.any(np.diff(z) <= 0) or np.any(temperature <= 0)):
        raise ValueError("Temperature profile requires increasing z and positive T")
    return z, temperature


def integrate(eos, z, temperature, anchor_z, anchor_rho, samples, gravity,
              step_cm, rtol):
    """Integrate log(rho) from HSE and independently log(p) for a closure check."""
    anchor_temperature = np.interp(anchor_z, z, temperature)
    anchor_p = eos._evaluate(np.array([anchor_rho]),
                             np.array([math.log(anchor_temperature)]))["p"][0]
    anchor_state = np.log([anchor_rho, anchor_p])
    result = np.empty((2, len(samples)))

    for limit in [samples[0], samples[-1]]:
        direction = np.sign(limit - anchor_z)
        if direction == 0:
            result[:, samples == anchor_z] = anchor_state[:, None]
            continue
        breaks = z[(z > min(limit, anchor_z)) & (z < max(limit, anchor_z))]
        if direction < 0:
            breaks = breaks[::-1]
        boundaries = [anchor_z, *breaks, limit]
        state = anchor_state
        for first, last in zip(boundaries, boundaries[1:]):
            low, high = sorted([first, last])
            center = (low + high) / 2
            panel = np.searchsorted(z, center) - 1
            slope = ((temperature[panel + 1] - temperature[panel]) /
                     (z[panel + 1] - z[panel]))

            def rhs(height, log_state):
                rho = np.exp(log_state[0])
                temp = temperature[panel] + slope * (height - z[panel])
                p = np.exp(log_state[1])
                model = eos._evaluate(np.array([rho]), np.array([np.log(temp)]))
                return [(gravity - model["p_T"][0] * slope / rho) /
                        model["p_rho"][0], gravity * rho / p]

            solution = solve_ivp(
                rhs, (first, last), state, method="DOP853", dense_output=True,
                max_step=step_cm, rtol=rtol, atol=rtol * 0.01,
            )
            if not solution.success:
                raise ValueError(solution.message)
            active = (samples >= low) & (samples <= high)
            if active.any():
                result[:, active] = solution.sol(samples[active])
            state = solution.y[:, -1]

    rho, pressure_hse = np.exp(result)
    t = np.interp(samples, z, temperature)
    model = eos._evaluate(rho, np.log(t))
    panel = np.clip(np.searchsorted(z, samples, side="right") - 1, 0, len(z) - 2)
    slope = np.diff(temperature)[panel] / np.diff(z)[panel]
    dlogrho = (gravity - model["p_T"] * slope / rho) / model["p_rho"]
    buoyancy_sq = -gravity * (gravity / model["cs2"] - dlogrho)
    return dict(z_cm=samples, rho_cgs=rho, T_K=t, p_cgs=model["p"],
                p_hse_cgs=pressure_hse, e_cgs=model["e"], ne_cgs=model["ne"],
                cs2_cgs=model["cs2"], N2_per_s2=buoyancy_sq)


def gray_cells(path, rho, temperature):
    with h5py.File(path) as table:
        x, y = table["logrho"][:], table["logT"][:]
        valid, mask = table["valid_cell"][:], table["mask_reason_flags"][:]
        metadata = json.loads(table["metadata"][:].tobytes())
    lr, lt = np.log(rho), np.log(temperature)
    inside = (lr >= x[0]) & (lr <= x[-1]) & (lt >= y[0]) & (lt <= y[-1])
    ix = np.clip(np.searchsorted(x, lr, side="right") - 1, 0, len(x) - 2)
    iy = np.clip(np.searchsorted(y, lt, side="right") - 1, 0, len(y) - 2)
    # A valid cell owns an exact shared knot if the right-first cell is masked.
    qualified = valid[ix, iy].astype(bool)
    for offset_x, offset_y in ((0, 1), (1, 0), (1, 1)):
        can_use_neighbor = ~qualified & inside
        if offset_x:
            can_use_neighbor &= (ix > 0) & (lr == x[ix])
        if offset_y:
            can_use_neighbor &= (iy > 0) & (lt == y[iy])
        indices = np.flatnonzero(can_use_neighbor)
        qualified[indices] = valid[ix[indices] - offset_x, iy[indices] - offset_y]
    # -1 means outside coordinate envelope, 0 masked, 1 eligible.
    status = np.where(inside, qualified, -1)
    return status, np.where(status == 0, mask[ix, iy], 0), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-root", type=Path, required=True)
    parser.add_argument("--eos", type=Path, required=True)
    parser.add_argument("--eos-sha256", required=True)
    parser.add_argument("--opacity", type=Path)
    thermal = parser.add_mutually_exclusive_group(required=True)
    thermal.add_argument("--temperature-cgs", type=Path)
    thermal.add_argument("--val-c", type=Path)
    thermal.add_argument("--isothermal-K", type=float)
    parser.add_argument("--bottom-km", type=float, required=True)
    parser.add_argument("--top-km", type=float, required=True)
    parser.add_argument("--anchor-km", type=float)
    parser.add_argument("--anchor-rho", type=float, required=True)
    parser.add_argument("--cells", type=int, default=128)
    parser.add_argument("--ghost-cells", type=int, default=0)
    parser.add_argument("--gravity", type=float, default=-27400.0)
    parser.add_argument("--max-step-km", type=float, default=4.0)
    parser.add_argument("--rtol", type=float, default=2e-12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    lo, hi = args.bottom_km * 1e5, args.top_km * 1e5
    anchor_z = lo if args.anchor_km is None else args.anchor_km * 1e5
    controls = np.array([lo, hi, anchor_z, args.anchor_rho, args.gravity,
                         args.max_step_km, args.rtol])
    if (not np.isfinite(controls).all() or hi <= lo or
            args.anchor_rho <= 0 or not lo <= anchor_z <= hi or
            args.cells < 2 or args.ghost_cells < 0 or
            args.gravity >= 0 or args.max_step_km <= 0 or args.rtol <= 0):
        parser.error("Invalid domain, grid, anchor or integration controls")

    dz = (hi - lo) / args.cells
    ghost = args.ghost_cells
    samples = lo + np.arange(-2 * ghost, 2 * (args.cells + ghost) + 1) * (dz / 2)
    samples[2 * ghost], samples[2 * (args.cells + ghost)] = lo, hi
    source_path = args.temperature_cgs or args.val_c
    if source_path:
        z, temperature = read_temperature(source_path, bool(args.val_c))
        if z[0] > samples[0] or z[-1] < samples[-1]:
            parser.error("Temperature profile does not cover all faces and ghosts")
    else:
        if not math.isfinite(args.isothermal_K) or args.isothermal_K <= 0:
            parser.error("Isothermal temperature must be positive and finite")
        z = samples[[0, -1]]
        temperature = np.full(2, args.isothermal_K)

    reference, stream_sha = load_reference_module(args.solver_root)
    eos = reference(args.eos, args.eos_sha256)
    column = integrate(eos, z, temperature, anchor_z, args.anchor_rho, samples,
                       args.gravity, args.max_step_km * 1e5, args.rtol)
    column["location_is_face"] = np.arange(len(samples)) % 2 == 0
    column["ghost"] = ((np.arange(len(samples)) < 2 * ghost) |
                       (np.arange(len(samples)) > 2 * (args.cells + ghost)))
    residual = abs(column["p_cgs"] / column["p_hse_cgs"] - 1)
    summary = dict(
        eos_sha256=args.eos_sha256, max_pointwise_pressure_residual=float(max(residual)),
        gravity_cgs=args.gravity, bottom_face_km=args.bottom_km,
        top_face_km=args.top_km, anchor_km=anchor_z / 1e5,
        anchor_rho_cgs=args.anchor_rho, bottom_rho_cgs=float(column["rho_cgs"][2 * ghost]),
        bottom_T_K=float(column["T_K"][2 * ghost]),
        top_rho_cgs=float(column["rho_cgs"][2 * (args.cells + ghost)]),
        top_T_K=float(column["T_K"][2 * (args.cells + ghost)]),
        min_N2_per_s2=float(min(column["N2_per_s2"])),
        max_N2_per_s2=float(max(column["N2_per_s2"])),
        temperature_source_sha256=stream_sha(source_path) if source_path else None,
        eos_solve_max_step_km=args.max_step_km, eos_solve_rtol=args.rtol,
    )
    if args.opacity:
        status, reason, metadata = gray_cells(args.opacity, column["rho_cgs"], column["T_K"])
        if metadata["identity"]["eos_table_sha256"] != args.eos_sha256:
            parser.error("Gray opacity table and EOS identities do not match")
        column["gray_status"] = status
        column["gray_mask_flags"] = reason
        summary["opacity_sha256"] = stream_sha(args.opacity)
        summary["gray_counts"] = dict(zip(
            ["out_of_rectangle", "masked", "eligible"],
            [int(np.sum(status == value)) for value in (-1, 0, 1)],
        ))
        failed = status != 1
        summary["gray_rejected_z_km"] = (
            [float(np.min(samples[failed])) / 1e5, float(np.max(samples[failed])) / 1e5]
            if failed.any() else None
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, np.column_stack(list(column.values())), delimiter=",",
               header=",".join(column), comments="", fmt="%.16e")
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
