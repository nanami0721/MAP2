"""Equilibrium thermodynamics, data-boundary-safe KKT response, domain controls."""

import math

import numpy as np

from nonideal_chemistry import A0, EH, KB, PI, Q


def direct_thermo(model, rho, temperature, guess=None):
    state = model.solve(rho, temperature, guess=guess)
    derivatives = {}
    responses = {}
    for variable in ["rho", "T"]:
        response = model.constrained_response(state, variable)
        step = 2e-5
        axis = 0 if variable == "rho" else 1
        totals = dict(p=0.0, e=0.0)
        for offset, weight in response["derivative_stencil"]:
            coordinates = [rho, temperature]
            coordinates[axis] *= math.exp(offset * step)
            populations = response["y"] + offset * step * response["dy"]
            sample = model.microscopic(populations, model.prepared(*coordinates))
            for field in totals:
                totals[field] += weight * sample[field] / step
        scale = rho if variable == "rho" else temperature
        for field in totals:
            derivatives[field + "_" + variable] = totals[field] / scale
        electron_fraction = response["y"][-1]
        if variable == "rho":
            state["ne_rho"] = (
                state["ne"] * (1 + response["dy"][-1] / electron_fraction) / rho
            )
        else:
            state["ne_T"] = (
                state["ne"] * response["dy"][-1] / electron_fraction / temperature
            )
        responses[variable] = {
            name: response[name]
            for name in [
                "weighted_Hessian_min_eigenvalue",
                "relative_constraint_residual",
                "KKT_active_residual",
                "composition_response_norm",
                "derivative_stencil",
            ]
        }
    cv = derivatives["e_T"]
    pr, pt, er = (derivatives[name] for name in ["p_rho", "p_T", "e_rho"])
    cs2 = pr + pt * (state["p"] / rho**2 - er) / cv
    state.update(
        cv=cv,
        cs2=cs2,
        Gamma1=rho * cs2 / state["p"],
        derivatives=derivatives,
        Maxwell=(er - (state["p"] - temperature * pt) / rho**2)
        / ((abs(state["e"]) + abs(state["p"] / rho)) / rho),
        composition_responses=responses,
    )
    return state


def electron_series_errors(D):
    # The fugacity series converges rapidly throughout the approved D<=0.01.
    fugacity = D
    for _ in range(8):
        number = sum((-1) ** (k + 1) * fugacity**k / k**1.5 for k in range(1, 32))
        derivative = sum(
            (-1) ** (k + 1) * fugacity ** (k - 1) / k**0.5 for k in range(1, 32)
        )
        fugacity -= (number - D) / derivative
    pressure = sum((-1) ** (k + 1) * fugacity**k / k**2.5 for k in range(1, 32)) / D
    theta = sum((-1) ** (k + 1) * fugacity**k / k**0.5 for k in range(1, 32)) / D
    coefficient = 2**-2.5
    return dict(
        pressure=abs((1 + coefficient * D) / pressure - 1),
        theta=abs(1 / (1 + 2 * coefficient * D) / theta - 1),
        mu_over_kT=abs(math.log(D) + 2 * coefficient * D - math.log(fugacity)),
    )


def domain_controls(model, state):
    particles = state["_n"]
    ne = state["ne"]
    theta = state["electron_screen_theta"]
    charge_sum = state["screen_S"]
    count_charged = float(particles[model.z != 0].sum())
    count_positive = float(particles[model.z > 0].sum())
    common = (4 * PI / 3) ** (1 / 3) * Q**2 * charge_sum / (KB * state["T"])
    gamma = common / (count_charged + ne * theta) ** (2 / 3)
    positive_screen_sum = float(particles @ (model.z.clip(0) ** 2)) + ne * theta
    gamma_positive = (
        (4 * PI / 3) ** (1 / 3)
        * Q**2
        * positive_screen_sum
        / (KB * state["T"])
        / (count_positive + ne * theta) ** (2 / 3)
    )
    neutral_volume = (
        4 * PI / 3 * A0**3 * float(particles @ (model.neutral * model.r**3))
    )
    proxy_radius = np.zeros(len(particles))
    proxy_radius[(model.kind == "H2") | (model.kind == "H2plus")] = 3
    proxy_radius[model.kind == "Hminus"] = math.sqrt(
        EH / (2 * model.data["Hminus"]["electron_affinity_eV"])
    )
    proxy_volume = 4 * PI / 3 * A0**3 * float(particles @ proxy_radius**3)
    D = state["electron_degeneracy"]
    fd_errors = electron_series_errors(D) if D <= 0.01 else None
    reasons = []
    if D > 0.01 or (fd_errors and max(fd_errors.values()) > 1e-6):
        reasons.append("electron_virial")
    if gamma > 10 ** (-0.4):
        reasons.append("Coulomb_DH_branch")
    if neutral_volume > 0.01:
        reasons.append("neutral_volume")
    if proxy_volume > 0.01:
        reasons.append("molecular_negative_ion_proxy_volume")
    if (
        max(state["element_residual"], state["charge_residual"]) > 1e-10
        or state["chemical_macro_reaction_residual"] > 1e-9
    ):
        reasons.append("equilibrium_residual")
    if (
        min(state[key] for key in ["p", "e", "ne", "cv", "cs2"]) <= 0
        or min(state["derivatives"][key] for key in ["p_rho", "p_T"]) <= 0
    ):
        reasons.append("thermal_stability")
    if (
        min(
            state["composition_responses"][key]["weighted_Hessian_min_eigenvalue"]
            for key in ["rho", "T"]
        )
        <= 0
    ):
        reasons.append("composition_stability")
    return dict(
        Gamma_eff_all_charged=gamma,
        Gamma_eff_positive_definition=gamma_positive,
        Gamma_positive_definition="positive heavy ions in both screening numerator and count denominator; electrons use theta",
        neutral_packing=neutral_volume,
        molecular_negative_ion_proxy_packing=proxy_volume,
        electron_D=D,
        FD_errors=fd_errors,
        reasons=reasons,
    )
