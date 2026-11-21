"""Validate the accepted solar SSPRK ledger against stored gas and mass fields."""

import json
from pathlib import Path

import numpy as np


def gravity_solver(config):
    velocity = config["unit_velocity"]
    return config["solar_column"]["gravity_cgs"] / (velocity * velocity / config["unit_length"])


def accepted_solar_steps(run, summary):
    trace = Path(run) / "solar_steps.jsonl"
    with trace.open() as stream:
        rows = [json.loads(line) for line in stream]
    first_step = summary["nstep"] - summary["new_accepted_steps"]
    if len(rows) != summary["new_accepted_steps"]:
        raise ValueError("solar accepted ledger coverage mismatch")
    for step, row in enumerate(rows, first_step + 1):
        stages = row.get("stages", [])
        if row.get("step") != step or [stage.get("stage") for stage in stages] != [0, 1]:
            raise ValueError("solar accepted stage identity mismatch")
        dt = row["dt_solver"]
        if not np.isfinite(dt) or dt <= 0 or row["attempt"] < 0:
            raise ValueError("invalid solar accepted stage parameters")
        if any(set(stage) - {"stage"} != set(row["integrals"]) for stage in stages):
            raise ValueError("solar stage term mismatch")
        for term, integral in row["integrals"].items():
            raw = [stage[term] for stage in stages]
            expected = .5 * dt * sum(raw)
            if not np.isfinite([*raw, integral, expected]).all():
                raise ValueError("nonfinite solar stage term " + term)
            if term.startswith("numerical_energy_flux_residual_"):
                side = term.rsplit("_", 1)[-1]
                terms = [row["integrals"][key + "_" + side] for key in
                         ("gas_energy", "advected_kinetic", "advected_enthalpy")]
                if integral != terms[0] - terms[1] - terms[2]:
                    raise ValueError("solar advected energy decomposition mismatch")
            elif abs(expected - integral) > 1e-12 * max(abs(expected), abs(integral), 1e-300):
                raise ValueError("solar stage quadrature mismatch " + term)
    return rows


def verify_vertical_magnetic_flux(initial, outputs, config):
    vertical = config["solar_column"]["vertical_axis"]
    axis = 2 - vertical
    horizontal = tuple(i for i in range(3) if i != axis)
    area = np.prod(initial["dx"][:config["ndim"]]) / initial["dx"][vertical]
    b0 = initial["B_faces"][vertical]
    reference = float(np.sum(np.take(b0, 0, axis=axis)) * area)
    scale = float(np.max(np.sum(np.abs(b0), axis=horizontal)) * area)
    worst = 0.
    for output in [initial, *outputs]:
        flux = np.sum(output["B_faces"][vertical], axis=horizontal) * area
        worst = max(worst, float(np.max(np.abs(flux - reference))))
    relative = worst / scale if scale else (0. if worst == 0. else float("inf"))
    if relative > 1e-12:
        raise ValueError("solar vertical CT plane flux is not conserved")
    return {"plane_flux_solver": reference, "max_relative_error": relative}


def solar_endpoint_budget(run, initial, final, summary):
    c = summary["config"]
    clock = final["metadata"]["clock"]
    initial_clock = initial["metadata"]["clock"]
    book = json.loads((Path(run) / "solar_budget.json").read_text())
    if book["cumulative"] != clock["solar_budget"]:
        raise ValueError("solar checkpoint cumulative budget mismatch")
    segment = book["segment"]
    cumulative = {term: 0. for term in segment}
    total = {term: 0. for term in segment}
    rows = accepted_solar_steps(run, summary)
    for row in rows:
        for term, value in row["integrals"].items():
            total[term] += value
            cumulative[term] += abs(value)
    for term in segment:
        if term.startswith("numerical_energy_flux_residual_"):
            continue
        prior = initial_clock["solar_budget"][term]
        stored = book["cumulative"][term]
        scale = max(cumulative[term], abs(prior), abs(stored), 1e-300)
        if abs(total[term]-segment[term]) > 1e-11 * scale or abs(prior+total[term]-stored) > 1e-11 * scale:
            raise ValueError("solar cumulative accepted budget mismatch " + term)
    if rows and (rows[0]["time_start"] != initial_clock["time"] or rows[-1]["step"] != clock["nstep"]):
        raise ValueError("solar ledger initial/final clock mismatch")

    rho0, rho1 = initial["U"][0], final["U"][0]
    en = 1 + c["ncomp"]
    dz = final["dx"][c["solar_column"]["vertical_axis"]]
    volume = np.prod(final["dx"][:c["ndim"]])
    axis = 2 - c["solar_column"]["vertical_axis"]
    coordinates = -gravity_solver(c) * (np.arange(rho0.shape[axis]) + .5) * dz
    shape = [1, 1, 1]
    shape[axis] = coordinates.size
    delta_phi = float(np.sum((rho1 - rho0) * coordinates.reshape(shape)) * volume)
    delta_mass = float(np.sum(rho1 - rho0) * volume)
    delta_gas = float(np.sum(final["U"][en] - initial["U"][en]) * volume)

    def boundary(quantity):
        return segment[quantity + "_lower"] + segment[quantity + "_upper"]

    mass = delta_mass + boundary("mass")
    gas = delta_gas + boundary("gas_energy") - (segment["gravity_work"] + segment["radiation_heating"])
    potential = delta_phi + boundary("potential") + segment["gravity_work"]
    total = gas + potential
    energy_scale = float(np.sum(np.abs(initial["U"][en])) * volume) + abs(boundary("gas_energy"))
    mass_scale = float(np.sum(rho0) * volume) + abs(boundary("mass"))
    if max(abs(mass)/mass_scale, abs(gas)/energy_scale, abs(potential)/energy_scale,
           abs(total)/energy_scale) > 1e-10:
        raise ValueError("solar raw mass/gas/potential conservation failure")
    if abs(boundary("mass") - summary["boundary_flux_budget"][0]) > 1e-11 * mass_scale:
        raise ValueError("solar mass and fluid boundary ledgers disagree")
    if abs(boundary("gas_energy") - summary["boundary_flux_budget"][en]) > 1e-11 * energy_scale:
        raise ValueError("solar gas and fluid boundary ledgers disagree")
    if abs(segment["radiation_heating"] - summary["radiation_source_budget_solver"]) > 1e-11 * energy_scale:
        raise ValueError("solar and radiation heating ledgers disagree")
    return {"mass": mass, "gas": gas, "potential": potential, "gas_plus_potential": total,
            "radiation_source_plus_boundary": segment["radiation_heating"] + boundary("radiation")}
