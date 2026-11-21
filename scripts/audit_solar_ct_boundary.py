#!/usr/bin/env python3
"""Check solar CT wall motion, mode reflection, and guarded radiation steps."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_solar_column import reached
from free_energy_reference import get_reference
from nd_metrics import audit, assemble, events


def footpoint_response(initial, final):
    config = initial["metadata"]["config"]
    vertical = config["solar_column"]["vertical_axis"]
    vaxis = 2 - vertical
    field = initial["B_faces"][vertical]
    reference = float(np.mean(field))
    actual = final["B_faces"][vertical] - field
    expected = np.zeros_like(field)
    amplitude = config["solar_column"]["velocity_amplitude_solver"]
    time = final["metadata"]["clock"]["time"]
    for horizontal in range(vertical):
        n = config["global_shape"][horizontal]
        width = initial["dx"][horizontal] * n
        phase = 2. * np.pi * (np.arange(n) + .5) / n
        b_change = -reference * amplitude * time * (2. * np.pi / width) * np.cos(phase)
        shape = [1, 1, 1]
        shape[2-horizontal] = n
        expected += b_change.reshape(shape)
    output = []
    for side in (0, -1):
        observed = np.take(actual, side, axis=vaxis)
        prediction = np.take(expected, side, axis=vaxis)
        relative = float(np.linalg.norm(observed - prediction) / np.linalg.norm(prediction))
        assert relative < .15, relative
        output.append(relative)
    return output


def reflected_mode(initial, data, acoustic):
    config = initial["metadata"]["config"]
    vertical = config["solar_column"]["vertical_axis"]
    axis = 2 - vertical
    en = 1 + config["ncomp"]
    density0 = initial["U"][0]
    if acoustic:
        cgs_density = config["unit_density"]
        cgs_v = config["unit_velocity"]
        eos = get_reference(initial["metadata"]["eos_table_locator"], config["eos_table_sha256"])
        kinetic0 = .5 * np.sum(initial["U"][1:en]**2, axis=0) / density0
        magnetic0 = .5 * np.sum(initial["B"]**2, axis=0)
        specific0 = (initial["U"][en] - kinetic0 - magnetic0) / density0
        cs = np.sqrt(eos.rho_e(density0*cgs_density, specific0*cgs_v**2)["cs2"]) / cgs_v
        dp = data["p"] - initial["p"]
        signal = data["U"][1+vertical] / data["U"][0] - dp / (density0 * cs)
    else:
        signal = data["U"][1] / data["U"][0] + data["B"][0] / np.sqrt(density0)
    upper = np.take(signal, range(2 * signal.shape[axis] // 3, signal.shape[axis]), axis=axis)
    return float(np.sqrt(np.mean(upper**2)))


def guarded_steps(directory):
    results = audit(directory)
    assert results["status"] == "pass", results
    rows = [json.loads(line) for line in (directory/"radiation_steps.jsonl").read_text().splitlines()]
    assert rows
    summary = json.loads((directory/"run_summary.json").read_text())
    headroom = summary["config"]["radiation"]["adaptive_predictor_headroom"]
    thermal_steps = 0
    for row in rows:
        assert row["requested_fixed_dt"] == 0.
        dt = row["dt_solver"]
        limits = [stage["timestep_limit_solver"] for stage in row["stages"]]
        assert all(limit is not None and dt <= limit*(1+1e-12) for limit in limits)
        thermal_steps += abs(dt - headroom * limits[0]) <= 1e-12*limits[0]
    return {"steps": len(rows), "limited_by_radiation_stage_1": thermal_steps,
            "retries": summary["retry_count"],
            "dt_solver_min": min(row["dt_solver"] for row in rows),
            "dt_solver_max": max(row["dt_solver"] for row in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_root
    final = {}
    for name in ("footpoint-2d", "footpoint-2d-mpi2", "footpoint-2d-contact", "footpoint-3d"):
        directory = root/name
        report = audit(directory)
        assert report["status"] == "pass", report
        head, end = assemble(events(directory)[0]), assemble(events(directory)[-1])
        budget = json.loads((directory/"solar_budget.json").read_text())["segment"]
        assert all(budget[key] == 0. for key in
                   ("mass_lower", "mass_upper", "gas_energy_lower", "gas_energy_upper"))
        final[name] = {"plane_flux": report["solar_budget"]["vertical_magnetic_flux"],
                       "divB_normalized": report["divB_normalized"],
                       "footpoint_early_time_relative_error": footpoint_response(head, end)}
    single = assemble(events(root/"footpoint-2d")[-1])
    mpi = assemble(events(root/"footpoint-2d-mpi2")[-1])
    assert np.array_equal(single["U"], mpi["U"])
    assert all(np.array_equal(a,b) for a,b in zip(single["B_faces"], mpi["B_faces"]))
    final["decomposition_bitwise_conservative_and_CT"] = True

    for name, times in (("acoustic", (.55, .75)), ("alfven", (.55, .7, .85, 1.))):
        modes = {}
        for kind in ("closed", "transmitting"):
            directory = root/f"{name}-{kind}"
            report = audit(directory)
            assert report["status"] == "pass", report
            initial = reached(directory, 0.)
            modes[kind] = [reflected_mode(initial, reached(directory, time), name == "acoustic")
                           for time in times]
        ratios = [a/b for a,b in zip(modes["transmitting"], modes["closed"])]
        assert all(ratio < .3 for ratio in ratios) if name == "acoustic" else all(
            .9 < ratio < 1.1 for ratio in ratios), (name, ratios)
        final[name] = {"times_solver": times, "reflected_mode_rms_solver": modes,
                       "transmitting_over_closed": ratios}
    for name in ("grey-adaptive", "grey-magnetic-adaptive"):
        final[name] = guarded_steps(root/name)
    assert final["grey-adaptive"]["limited_by_radiation_stage_1"] > 0

    report = json.dumps(final, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
