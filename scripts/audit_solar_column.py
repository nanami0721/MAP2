#!/usr/bin/env python3
"""Independently check archived normal-entry Phase 4.1 CPU runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from free_energy_reference import get_reference
from nd_metrics import assemble, events


def read_json(path):
    return json.loads(path.read_text())


def energy_state(data):
    rho, momentum, total = data["U"][:, 0, 0]
    v = momentum / rho
    return rho, v, total / rho - .5 * v**2


def maximum_relative(left, right, floor=1.0):
    return float(np.max(np.abs(left - right)) / max(floor, float(np.max(np.abs(right)))))


def reached(directory, time):
    for manifest in events(directory):
        record = read_json(manifest)
        if abs(record["clock"]["time"] - time) < 1e-12:
            return assemble(manifest)
    raise ValueError(f"missing state at {time} in {directory}")


def check_energy_ledger(directory, start, end):
    book = read_json(directory / "solar_budget.json")
    u0, u1 = start["U"][:, 0, 0], end["U"][:, 0, 0]
    dz = end["dx"][0]
    config = end["metadata"]["config"]
    run_info = read_json(directory / "run_summary.json")
    assert run_info["source_sha256"] == (directory / "current-source.sha256").read_text().strip()
    solar = config["solar_column"]
    g = solar["gravity_cgs"] * config["unit_length"] / config["unit_velocity"]**2
    potential = -g * dz * (np.arange(u0.shape[-1]) + .5)
    changes = (u1 - u0).sum(axis=1) * dz
    delta_phi = dz * np.dot(u1[0] - u0[0], potential)
    segment = book["segment"]
    mass = changes[0] + segment["mass_lower"] + segment["mass_upper"]
    gas = changes[-1] + segment["gas_energy_lower"] + segment["gas_energy_upper"] - (
        segment["radiation_heating"] + segment["gravity_work"]
    )
    phi = delta_phi + segment["potential_lower"] + segment["potential_upper"] + segment["gravity_work"]
    assert max(abs(mass), abs(gas), abs(phi)) < 1e-11, (directory.name, mass, gas, phi)

    with (directory / "solar_steps.jsonl").open() as trace:
        cumulative = {name: 0. for name in segment}
        count = 0
        max_inflow_entropy_error = 0.
        for line in trace:
            row = json.loads(line)
            stages = row["stages"]
            assert [stage["stage"] for stage in stages] == [0, 1]
            max_inflow_entropy_error = max(max_inflow_entropy_error,
                *(stage["lower_inflow_entropy_error_area"] for stage in stages))
            for name in cumulative:
                expected = .5 * row["dt_solver"] * sum(stage[name] for stage in stages)
                value = row["integrals"][name]
                assert abs(expected - value) < 1e-12 * max(1., abs(value)), name
                cumulative[name] += value
            count += 1
    for name in cumulative:
        assert abs(segment[name] - cumulative[name]) < 1e-11 * max(1., abs(segment[name])), name
    assert max_inflow_entropy_error <= 1e-10 * max(1., abs(solar["lower_entropy_cgs"]))
    return dict(mass=float(mass), gas=float(gas), potential=float(phi), accepted_steps=count,
                max_inflow_entropy_error_cgs=max_inflow_entropy_error,
                peak_vertical_velocity_cm_s=book["max_vertical_velocity_cm_s"])


def acoustic_amplitude(initial, data):
    _, v, _ = energy_state(data)
    rho0, _, e0 = energy_state(initial)
    meta = initial["metadata"]
    c = meta["config"]
    eos = get_reference(meta["eos_table_locator"], c["eos_table_sha256"])
    cs = np.sqrt(eos.rho_e(rho0 * c["unit_density"], e0 * c["unit_velocity"]**2)["cs2"])
    dp = (data["p"] - initial["p"])[0, 0]
    cs /= c["unit_velocity"]
    reflected = v - dp / (rho0 * cs)
    upper_third = reflected[2 * len(reflected) // 3:]
    return float(np.linalg.norm(upper_third) / np.sqrt(upper_third.size))


def run_audit(root):
    result = {"static": {}, "grey": {}}
    for name in ("closed32", "closed64", "closed128", "sourced"):
        case = root / name
        initial, final = reached(case, 0.), reached(case, 10.)
        balance = check_energy_ledger(case, initial, final)
        assert balance["peak_vertical_velocity_cm_s"] < 1e-4, balance
        result["static"][name] = balance

    fall = root / "free-fall"
    initial, final = reached(fall, 0.), reached(fall, .02)
    _, speed, thermal = energy_state(final)
    _, _, initial_thermal = energy_state(initial)
    center = slice(len(speed) // 4, 3 * len(speed) // 4)
    expected = -2.74 * .02
    velocity_error = float(np.max(np.abs(speed[center] / expected - 1.)))
    thermal_error = float(np.max(np.abs(thermal[center] / initial_thermal[center] - 1.)))
    assert velocity_error < 1e-7 and thermal_error < 1e-10, (velocity_error, thermal_error)
    result["free_fall"] = dict(solver_velocity_expected=expected, relative_velocity_error=velocity_error,
                               relative_thermal_error=thermal_error)

    transmitting, closed = root / "pulse-transmitting", root / "pulse-closed"
    initial = reached(transmitting, 0.)
    acoustic = {}
    for time in (.55, .75):
        acoustic[str(time)] = {
            "transmitting": acoustic_amplitude(initial, reached(transmitting, time)),
            "closed": acoustic_amplitude(initial, reached(closed, time)),
        }
    assert acoustic["0.55"]["transmitting"] < acoustic["0.55"]["closed"], acoustic
    result["reflected_acoustic_amplitude_solver"] = acoustic

    mono = root / "open"
    initial, final = reached(mono, 0.), reached(mono, 1.4)
    result["open"] = check_energy_ledger(mono, initial, final)
    for name in ("open-mpi2", "open-restart"):
        candidate = root / name
        own_initial = reached(candidate, 0.) if name == "open-mpi2" else reached(mono, .55)
        end = reached(candidate, 1.4)
        errors = [maximum_relative(left, right) for left, right in zip(end["U"], final["U"])]
        assert max(errors) < 1e-9, (name, errors)
        result[name] = {"conservative_field_errors": errors, "energy_ledger":
                        check_energy_ledger(candidate, own_initial, end)}
    rollback = read_json(root / "open-rollback" / "rollback_step_0_attempt_0.json")
    assert len(rollback) == 2
    assert all(row["before_sha256"] == row["after_sha256"] and row["changed_global"] == 0
               and all(value == 0 for value in row["solar_cumulative_budget"].values())
               for row in rollback)
    assert read_json(root / "open-rollback" / "run_summary.json")["retry_count"] >= 1
    result["rollback"] = {"ranks": len(rollback), "accepted_unchanged": True}

    for name in ("grey64", "grey128"):
        case = root / name
        initial, final = reached(case, 0.), reached(case, .004)
        budget = check_energy_ledger(case, initial, final)
        profiles = []
        for state in (initial, final):
            temperature, chi, _, _, _, _, heating = state["radiation_diagnostics"][:7, 0, 0]
            dz = state["dx"][0] * 1e8
            assert .5 * chi[-1] * dz < .1 and np.sum(chi) * dz > 1.
            assert heating.min() < 0. < heating.max()
            cooling_peak = int(np.argmin(heating))
            tau = (np.sum(chi[cooling_peak+1:]) + .5 * chi[cooling_peak]) * dz
            profiles.append(dict(bottom_tau=float(np.sum(chi) * dz),
                                 top_cell_tau=float(.5 * chi[-1] * dz),
                                 peak_cooling=float(heating[cooling_peak]), peak_cooling_tau=float(tau),
                                 min_temperature_K=float(temperature.min()),
                                 max_temperature_K=float(temperature.max())))
        radiation = read_json(case / "radiation_budget.json")
        relative_defect = abs(radiation["physical_defect_cgs"]) / radiation["absolute_source_cgs"]
        assert relative_defect < 1e-3, (name, relative_defect)
        segment = read_json(case / "solar_budget.json")["segment"]
        assert segment["radiation_lower"] < 0. < segment["radiation_upper"]
        result["grey"][name] = {"energy_ledger": budget, "endpoints": profiles,
                                "radiation_boundary_relative_defect": relative_defect}

    grey_restart = reached(root / "grey-restart", .004)
    grey_mono = reached(root / "grey64", .004)
    for field in ("U", "radiation_diagnostics"):
        errors = [maximum_relative(left, right) for left, right in
                  zip(grey_restart[field], grey_mono[field])]
        assert max(errors) < 1e-9, (field, errors)
        result.setdefault("grey_restart", {})[field] = errors
    rollback = read_json(root / "grey-rollback" / "rollback_step_0_attempt_0.json")
    assert len(rollback) == 2
    assert all(row["before_sha256"] == row["after_sha256"] and row["changed_global"] == 0
               and all(value == 0 for value in row["solar_cumulative_budget"].values())
               and all(value == 0 for value in row["radiation_cumulative_budget"].values())
               for row in rollback)
    assert read_json(root / "grey-rollback" / "run_summary.json")["retry_count"] >= 1
    result["grey_rollback"] = {"ranks": len(rollback), "accepted_unchanged": True}
    longer = root / "grey-longer"
    initial, final = reached(longer, 0.), reached(longer, .04)
    temperature = final["radiation_diagnostics"][0]
    result["grey_longer"] = {
        "energy_ledger": check_energy_ledger(longer, initial, final),
        "min_temperature_K": float(temperature.min()), "max_temperature_K": float(temperature.max())
    }
    hot = root / "grey-hot-invalid"
    failures = list(hot.glob("radiation_material_failure_*.json"))
    assert failures, hot
    failure = read_json(sorted(failures)[0])
    assert failure["phase"] == "opacity" and failure["invalid_nodes_global"] > 0
    result["deliberate_hot_rejection"] = failure
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run_audit(args.run_root), indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
