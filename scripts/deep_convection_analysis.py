#!/usr/bin/env python3
"""Audit a deep-convection run and optionally compare cold-start controls.

Inventory and numerical face terms include the full horizontal area. Cell
moments and prescribed target fluxes are horizontal means in solver units.
The numerical budget includes gravitational potential energy; the sampled
convective enthalpy flux is a separate, cell-centered transport diagnostic.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from nd_metrics import assemble, events


def read_json(path):
    return json.loads(path.read_text())


def source_reference(z, identity):
    depth, width = identity["depth"], identity["dcool"]
    fstar = identity["mstar"] ** 3
    dz = z[1] - z[0]
    theta = 1 - z / 2.5
    pressure_integral = (1 - theta ** 3.5) / 1.4
    heat_primitive = pressure_integral - z * theta[-1] ** 2.5
    gaussian = np.exp(-((depth - z) / width) ** 2)
    cool_primitive = gaussian - gaussian[0]
    heat = fstar * np.diff(heat_primitive) / (dz * heat_primitive[-1])
    cool = -fstar * np.diff(cool_primitive) / (dz * cool_primitive[-1])
    if identity["forcing"] not in {"heat", "both"}:
        heat[:] = 0
    if identity["forcing"] not in {"cool", "both"}:
        cool[:] = 0
    return heat, cool


def forcing_audit(run, identity, nz):
    z = np.linspace(0, identity["depth"], nz + 1)
    heat, cool = source_reference(z, identity)
    with (run / "deep_forcing.csv").open() as stream:
        forcing = list(csv.DictReader(stream))
    if [int(row["layer"]) for row in forcing] != list(range(nz)):
        raise ValueError("forcing table does not cover all global layers")
    column = lambda name: np.asarray([float(row[name]) for row in forcing])
    dz = z[1] - z[0]
    target = np.r_[0, np.cumsum(dz * (heat + cool))]
    fstar = identity["mstar"] ** 3
    pairs = (("z_lower", z[:-1], 2e-14), ("z_upper", z[1:], 2e-14),
             ("Q_heat", heat, 5e-12 * fstar), ("Q_cool_signed", cool, 5e-12 * fstar),
             ("F_target_lower", target[:-1], 5e-12 * fstar),
             ("F_target_upper", target[1:], 5e-12 * fstar))
    for name, expected, tolerance in pairs:
        np.testing.assert_allclose(column(name), expected, rtol=5e-12, atol=tolerance)
    return heat, cool, dz, fstar


def compare_raw_history(data, row):
    rho, mz, energy = data["U"][[0, 3, 4]]
    cell_volume = np.prod(data["dx"])
    z = (np.arange(rho.shape[0]) + .5) * data["dx"][2]
    phi = -data["metadata"]["config"]["deep_convection"]["gravity_solver"] * z
    mass = rho.sum(axis=(1, 2)) * cell_volume
    potential = mass * phi
    total = energy.sum(axis=(1, 2)) * cell_volume + potential
    np.testing.assert_allclose(row["mass"], mass, rtol=5e-13, atol=2e-14)
    np.testing.assert_allclose(row["potential"], potential, rtol=5e-13, atol=2e-14)
    np.testing.assert_allclose(row["energy_plus_potential"], total, rtol=5e-13, atol=2e-14)
    vz = mz / rho
    vz_rms = np.sqrt(np.mean(vz ** 2, axis=(1, 2)))
    np.testing.assert_allclose([layer["vertical_speed_rms"] for layer in row["profile"]],
                               vz_rms, rtol=5e-13, atol=2e-14)
    faces = data.get("B_faces", [])
    if faces and np.any(faces[2][0] != 0):
        raise ValueError("bottom horizontal-field wall has nonzero normal magnetic field")
    fields = hashlib.sha256()
    for array in [data["U"], *faces]:
        fields.update(np.ascontiguousarray(array).view(np.uint8))
    return {"step": row["step"], "max_abs_B_face":
            max((float(np.max(np.abs(face))) for face in faces), default=0.),
            "divB_max": float(np.max(np.abs(data["div"]))),
            "conserved_and_magnetic_sha256": fields.hexdigest()}


def budget_delta(left, right, key):
    return np.asarray(right["cumulative"][key]) - np.asarray(left["cumulative"][key])


def budget_window(left, right, heat, cool, area, dz, fstar):
    elapsed = right["time"] - left["time"]
    if elapsed <= 0:
        raise ValueError("diagnostics time is not strictly increasing")
    scale = fstar * area * elapsed
    qheat = budget_delta(left, right, "heating_integral")
    qcool = budget_delta(left, right, "cooling_integral")
    dtype = np.finfo(float)
    for actual, rate, key in ((qheat, heat, "heating_integral"),
                              (qcool, cool, "cooling_integral")):
        clock_scale = np.max(np.abs(right["cumulative"][key]))
        # The last term allows cancellation when differencing a small window's
        # contribution from a long-lived, much larger checkpoint ledger.
        np.testing.assert_allclose(actual, rate * (area * dz * elapsed), rtol=5e-12,
                                   atol=5e-12 * scale + 8 * dtype.eps * clock_scale)
    f_mass = budget_delta(left, right, "mass_flux_integral")
    f_energy = budget_delta(left, right, "energy_flux_integral")
    if np.any(f_mass[[0, -1]] != 0.) or np.any(f_energy[[0, -1]] != 0.):
        raise ValueError("nonzero wall transfer in a closed deep box")
    mass = np.asarray(right["mass"]) - left["mass"]
    energy = np.asarray(right["energy_plus_potential"]) - left["energy_plus_potential"]
    mass_residual = mass + np.diff(f_mass)
    energy_residual = energy + np.diff(f_energy) - qheat - qcool
    mass_stock = float(np.sum(np.abs(left["mass"])))
    energy_stock = float(np.sum(np.abs(left["energy_plus_potential"])))
    one_way = float(max(np.sum(qheat), -np.sum(qcool)))
    transfer = float(np.sum(np.abs(qheat) + np.abs(qcool) +
                            np.abs(f_energy[1:]) + np.abs(f_energy[:-1])))
    max_energy_error = float(max(np.max(np.abs(energy_residual)), abs(np.sum(energy_residual))))
    max_mass_error = float(max(np.max(np.abs(mass_residual)), abs(np.sum(mass_residual))))
    if max_mass_error / mass_stock > 5e-12 or max_energy_error / energy_stock > 5e-12:
        raise ValueError("deep layer budget fails inventory-relative conservation")
    if one_way and max_energy_error / one_way > 1e-3:
        raise ValueError("deep layer energy closure exceeds 0.1% of one-way forcing")
    # This form also provides a direct face-by-face storage-corrected flux
    # comparison, including during the transient.
    budget_target = (f_energy[0] + np.r_[0., np.cumsum(qheat + qcool - energy)]) / (area * elapsed)
    actual_flux = f_energy / (area * elapsed)
    return {"start": left["time"], "end": right["time"], "heating": float(np.sum(qheat)),
            "cooling": float(np.sum(qcool)), "mass_relative_inventory": max_mass_error / mass_stock,
            "energy_relative_inventory": max_energy_error / energy_stock,
            "energy_relative_one_way_heat": max_energy_error / one_way if one_way else None,
            "energy_relative_absolute_exchange": max_energy_error / transfer if transfer else None,
            "max_storage_corrected_flux_error": float(np.max(np.abs(budget_target - actual_flux)))}


def state_metrics(row, depth):
    layer = row["profile"]
    mean = lambda key: float(np.mean([p[key] for p in layer]))
    uz = float(np.sqrt(np.mean([p["vertical_speed_rms"] ** 2 for p in layer])))
    return {"time": row["time"], "step": row["step"], "vertical_speed_rms": uz,
            "measured_turnover_time": depth / uz if uz else None,
            "vertical_fluctuation_kinetic_energy_density":
                mean("vertical_fluctuation_kinetic_energy_density"),
            "max_abs_mean_entropy_change_over_cp":
                max(abs(p["delta_entropy_over_cp_mean"]) for p in layer),
            "layer_rho_fluctuation_rms_max": max(p["rho_fluctuation_rms"] for p in layer),
            "layer_fluctuation_enthalpy_flux_min":
                min(p["fluctuation_enthalpy_flux"] for p in layer),
            "layer_fluctuation_enthalpy_flux_max":
                max(p["fluctuation_enthalpy_flux"] for p in layer)}


def audit(run, initial_manifest=None):
    run = Path(run)
    summary = read_json(run / "run_summary.json")
    config = summary["config"]
    identity = config["deep_convection"]
    nx, ny, nz = config["global_shape"]
    xmin, xmax, ymin, ymax, _, _ = config["bounds"]
    area = (xmax - xmin) * (ymax - ymin)
    heat, cool, dz, fstar = forcing_audit(run, identity, nz)
    parent = summary.get("restart_parent")
    if initial_manifest is None and parent:
        seed = summary.get("deep_seed")
        # A newly seeded child publishes a local event at its parent's time.
        # Only ordinary continuation starts with the remote parent inventory.
        if seed and seed["parent_manifest_sha256"] == parent["manifest_sha256"]:
            child = run / f"event_{seed['parent_event']:04d}" / "manifest.json"
            if read_json(child)["clock"]["deep_seed"] != seed:
                raise ValueError("magnetic child identity differs from run summary")
        else:
            initial_manifest = parent["manifest"]
    events_by_step = {}
    if next(run.glob("event_*/manifest.json"), None) or (run / "snapshot_final/manifest.json").exists():
        for manifest in events(run):
            step = read_json(manifest)["clock"]["nstep"]
            events_by_step.setdefault(step, []).append(manifest)
    previous = None
    raw, windows, state = [], [], []
    with (run / "deep_history.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if previous is not None:
                if row["step"] <= previous["step"]:
                    raise ValueError("deep diagnostics step is not strictly increasing")
                windows.append(budget_window(previous, row, heat, cool, area, dz, fstar))
            elif initial_manifest is not None:
                raw.append(compare_raw_history(assemble(initial_manifest), row))
            for manifest in events_by_step.pop(row["step"], []):
                data = assemble(manifest)
                clock = data["metadata"]["clock"]
                if clock["time"] != row["time"] or clock["deep_budget"] != row["cumulative"]:
                    raise ValueError("checkpoint cumulative ledger disagrees with online history")
                raw.append(compare_raw_history(data, row))
            state.append(state_metrics(row, identity["depth"]))
            previous = row
    if previous is None or (previous["step"], previous["time"]) != (summary["nstep"], summary["time"]):
        raise ValueError("history endpoint disagrees with run clock")
    if events_by_step:
        first_missing = min(events_by_step)
        raise ValueError(f"missing diagnostics for raw event at step {first_missing}")
    endpoint = read_json(run / "deep_budget.json")
    if endpoint["cumulative"] != previous["cumulative"]:
        raise ValueError("deep endpoint cumulative ledger disagrees with history")
    return {"config": config, "source": {"nominal_flux_one_way": fstar,
                                          "integrated_heat_per_area": float(dz * np.sum(heat)),
                                          "integrated_cool_per_area": float(dz * np.sum(cool))},
            "grid": [nx, ny, nz], "raw_fields": raw, "budget_windows": windows, "state": state}


def comparison(a, b):
    def identity(config):
        value = dict(config)
        value["deep_convection"] = dict(value["deep_convection"])
        value["deep_convection"].pop("forcing")
        return value
    if identity(a["config"]) != identity(b["config"]):
        raise ValueError("cold-start comparison requires otherwise identical configurations")
    if {a["config"]["deep_convection"]["forcing"], b["config"]["deep_convection"]["forcing"]} != {"both", "off"}:
        raise ValueError("cold-start comparison requires the both/off forcing pair")
    driven, off = (a, b) if a["config"]["deep_convection"]["forcing"] == "both" else (b, a)
    first_driven, first_off = driven["state"][0], off["state"][0]
    if any(row["step"] != 0 or row["time"] != 0 for row in (first_driven, first_off)):
        raise ValueError("cold-start comparison requires step-zero diagnostics")
    driven_raw, off_raw = [next((row for row in run["raw_fields"] if row["step"] == 0), None)
                          for run in (driven, off)]
    if driven_raw is not None and off_raw is not None:
        digest = "conserved_and_magnetic_sha256"
        if driven_raw[digest] != off_raw[digest]:
            raise ValueError("cold-start conserved and face fields differ")
    # Reductions of identical initial raw states can differ across layouts or devices.
    vstar = driven["config"]["deep_convection"]["mstar"]
    for key, scale in (("vertical_speed_rms", vstar),
                       ("vertical_fluctuation_kinetic_energy_density", vstar ** 2),
                       ("max_abs_mean_entropy_change_over_cp", 1.),
                       ("layer_rho_fluctuation_rms_max", 1.),
                       ("layer_fluctuation_enthalpy_flux_min", vstar),
                       ("layer_fluctuation_enthalpy_flux_max", vstar)):
        if not np.isclose(first_driven[key], first_off[key], rtol=5e-13,
                          atol=32 * np.finfo(float).eps * scale):
            raise ValueError(f"cold-start diagnostic differs: {key}")
    off_at = {row["time"]: row for row in off["state"]}
    return [{"time": row["time"],
             "vertical_speed_rms_driven": row["vertical_speed_rms"],
             "vertical_speed_rms_off": off_at[row["time"]]["vertical_speed_rms"],
             "vertical_fluctuation_kinetic_energy_density_driven":
                 row["vertical_fluctuation_kinetic_energy_density"],
             "vertical_fluctuation_kinetic_energy_density_off":
                 off_at[row["time"]]["vertical_fluctuation_kinetic_energy_density"],
             "max_Fh_fluctuation_driven": row["layer_fluctuation_enthalpy_flux_max"],
             "max_Fh_fluctuation_off": off_at[row["time"]]["layer_fluctuation_enthalpy_flux_max"]}
            for row in driven["state"] if row["time"] in off_at]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--initial-manifest", type=Path)
    parser.add_argument("--compare", type=Path, help="the same cold-start case with forcing switched")
    args = parser.parse_args()
    result = audit(args.run, args.initial_manifest)
    if args.compare:
        result["forcing_comparison"] = comparison(result, audit(args.compare))
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
