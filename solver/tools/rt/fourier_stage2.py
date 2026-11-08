"""Independent translation-invariant SC Fourier response and compact asymptotics.

This module imports no candidate C++ kernel. It uses the independently summed
source-integration weights from the NumPy dense-system oracle. High-resolution
entries are response coefficients and uniform-phase norms, not simulation runs.
"""

import cmath
import math
from dense_stage2 import weights as source_weights
from reference import np, PI, BSTAR, L, angles


def response(ndim, shape, directions, tau=1.0):
    """Return H for B/Bstar = 1 + amplitude*cos(2pi*sum(x_d/L))."""
    step = [1.0 / shape[d] for d in range(ndim)]
    output = []
    continuous = []
    symbols = []
    optical_steps = []
    for ray in directions:
        distance, plane = min(
            (step[d] / abs(ray[d]), d) for d in range(ndim) if ray[d] != 0
        )
        fraction = [
            abs(ray[d]) * distance / step[d] if ray[d] != 0 else 0.0
            for d in range(ndim)
        ]
        # Sum the actual convex upstream corner weights and their phases.
        # This is the Fourier transform of the SC interpolation stencil.
        symbol = 0j
        for mask in range(1 << ndim):
            weight = 1.0
            phase = 0.0
            for d in range(ndim):
                sign = 1.0 if ray[d] >= 0 else -1.0
                if d == plane:
                    if mask & (1 << d):
                        weight = 0.0
                    phase -= 2 * PI * sign * step[d]
                elif ray[d] == 0:
                    if mask & (1 << d):
                        weight = 0.0
                elif mask & (1 << d):
                    weight *= fraction[d]
                    phase -= 2 * PI * sign * step[d]
                else:
                    weight *= 1 - fraction[d]
            symbol += weight * cmath.exp(1j * phase)
        dtau = tau * distance
        attenuation, upstream, downstream = source_weights(dtau)
        loss = -math.expm1(-dtau)
        denominator = loss + attenuation * (1 - symbol)
        if abs(denominator) == 0:
            raise ValueError("nonunique Fourier response")
        output.append((upstream * symbol + downstream) / denominator)
        continuous.append(tau / (tau + 2j * PI * sum(ray[:ndim])))
        symbols.append(symbol)
        optical_steps.append(dtau)
    return (
        np.asarray(output),
        np.asarray(continuous),
        np.asarray(symbols),
        np.asarray(optical_steps),
    )


def complex_pairs(values):
    return [[float(value.real), float(value.imag)] for value in values]


def check_actual(case, config, fields):
    """Compare actual solved fields against the exact discrete response."""
    D = case["D"]
    if not all(config["periodic_axes"]):
        raise ValueError("Fourier response requires periodic active axes")
    directions = fields["angles"]
    weights = fields["weights"]
    discrete, continuous, symbols, dtau = response(
        D, config["shape"], directions, case["tau"]
    )
    phase = np.exp(2j * PI * fields["coordinates_cm"][:, :D].sum(axis=1) / L)
    amplitude = 0.1
    maximum = 0.0
    if "I" in fields:
        for q, coefficient in enumerate(discrete):
            expected = BSTAR * (1 + amplitude * np.real(coefficient * phase))
            maximum = max(maximum, float(np.max(abs(fields["I"][q] - expected))))
    j_response = np.sum(weights * discrete) / (4 * PI)
    expected_J = BSTAR * (1 + amplitude * np.real(j_response * phase))
    f_response = np.einsum("a,ad,a->d", weights, directions, discrete)
    constant_F = np.einsum("a,ad->d", weights, directions)
    expected_F = BSTAR * (
        constant_F[None, :] + amplitude * np.real(phase[:, None] * f_response[None, :])
    )
    source = BSTAR * (1 + amplitude * np.real(phase))
    expected_Q = 4 * PI * case["tau"] / L * (expected_J - source)
    errors = {
        "I": maximum / BSTAR,
        "J": float(np.max(abs(fields["J"] - expected_J))) / BSTAR,
        "F": float(np.max(abs(fields["F"] - expected_F))) / (4 * PI * BSTAR),
        "Qabs": float(np.max(abs(fields["Qabs"] - expected_Q))) / (4 * PI * BSTAR / L),
    }
    return {
        "method": "independent convex-stencil discrete Fourier response",
        "actual_solver_shape": config["shape"],
        "actual_solver_run": True,
        "amplitude_Bstar": amplitude,
        "mode_numbers": [1] * D,
        "tau": case["tau"],
        "dtau": dtau.tolist(),
        "upstream_symbol": complex_pairs(symbols),
        "discrete_response": complex_pairs(discrete),
        "continuum_response": complex_pairs(continuous),
        "normalized_max_errors": errors,
        "required_max": 1e-8,
        "pass": max(errors.values()) <= 1e-8,
    }


def asymptotic(ndim):
    """Uniform-phase L1 norms from response coefficients, without grid solves."""
    directions, weights = angles("LSE_S4")
    rows = []
    for N in [512, 1024, 2048]:
        discrete, continuous, symbols, dtau = response(
            ndim, [N] * ndim, directions, tau=1.0
        )
        difference = discrete - continuous
        phase_mean = 2 / PI
        scale = 0.1 * phase_mean
        J = np.sum(weights * difference) / (4 * PI)
        F = np.einsum("a,ad,a->d", weights, directions, difference) / (4 * PI)
        errors = {
            "I": scale * float(np.mean(abs(difference))),
            "J": scale * float(abs(J)),
            "F": scale * float(np.sum(abs(F))),
            "Qabs": scale * float(abs(J)),
        }
        rows.append(
            {
                "N": N,
                "actual_solver_run": False,
                "uniform_phase_L1": errors,
                "discrete_response": complex_pairs(discrete),
                "continuum_response": complex_pairs(continuous),
            }
        )
    minimum_order = 1.8 if ndim == 1 else 0.9
    orders = {}
    for field in ["I", "J", "F", "Qabs"]:
        values = [row["uniform_phase_L1"][field] for row in rows]
        orders[field] = [math.log(a / b, 2) for a, b in zip(values, values[1:])]
    return {
        "method": "response coefficients with exact uniform-phase |cos| mean 2/pi",
        "actual_solver_run": False,
        "ndim": ndim,
        "N": [512, 1024, 2048],
        "rows": rows,
        "orders": orders,
        "required_min_order": minimum_order,
        "pass": all(
            value >= minimum_order for pair in orders.values() for value in pair
        ),
    }


if __name__ == "__main__":
    import json

    result = {f"D{D}": asymptotic(D) for D in [1, 2, 3]}
    print(json.dumps(result, indent=2))
    if not all(row["pass"] for row in result.values()):
        raise SystemExit(2)
