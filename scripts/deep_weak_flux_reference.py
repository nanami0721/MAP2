#!/usr/bin/env python3
"""Compare the device HLLD fixture against independent 70-digit RH jumps."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
import json
import subprocess

ZERO = Decimal(0)
HALF = Decimal("0.5")


def conserved_flux(q, d, gamma):
    rho, vel, p, mag = q[0], q[1:4], q[4], q[5:]
    pt = p + HALF * dot(mag, mag)
    energy = p / (gamma - 1) + HALF * (rho * dot(vel, vel) + dot(mag, mag))
    u = [rho, *(rho * v for v in vel), energy, *mag]
    vn, bn = vel[d], mag[d]
    f = [rho * vn]
    f.extend(rho * vn * v + (pt if a == d else 0) - bn * b
             for a, (v, b) in enumerate(zip(vel, mag)))
    f.append(vn * (energy + pt) - bn * dot(vel, mag))
    f.extend(vn * b - bn * v for v, b in zip(vel, mag))
    return u, f, pt


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def fast_speed(q, d, gamma):
    a, b = gamma * q[4] / q[0], dot(q[5:], q[5:]) / q[0]
    discriminant = (a - b)**2 + 4 * a * sum(q[5 + i]**2 for i in range(3) if i != d) / q[0]
    return (HALF * (a + b + discriminant.sqrt())).sqrt()


def jump(f, s, downstream, upstream):
    return [flux + s * (q - p) for flux, q, p in zip(f, downstream, upstream)]


def oracle(left, right, d, force, gamma):
    vn = [q[1 + d] for q in (left, right)]
    cf = [fast_speed(q, d, gamma) for q in (left, right)]
    sl, sr = min(u - c for u, c in zip(vn, cf)), max(u + c for u, c in zip(vn, cf))
    states = [conserved_flux(q, d, gamma) for q in (left, right)]
    ul, fl, pl = states[0]
    ur, fr, pr = states[1]
    if sl >= 0:
        return fl, "upstream_left", {}
    if sr <= 0:
        return fr, "upstream_right", {}

    hlle = [(sr * f - sl * g + sl * sr * (u_r - u_l)) / (sr - sl)
            for f, g, u_l, u_r in zip(fl, fr, ul, ur)]
    if force:
        return hlle, "forced_hlle", {}
    bn = left[5 + d]
    mass = [q[0] * (s - v) for q, s, v in zip((left, right), (sl, sr), vn)]
    sm = (mass[1] * vn[1] - mass[0] * vn[0] + pl - pr) / (mass[1] - mass[0])
    pt_star = pl + mass[0] * (sm - vn[0])
    us, roots, sa = [], [], []
    details = {"sm": float(sm)}
    for i, (q, s) in enumerate(zip((left, right), (sl, sr))):
        rho = mass[i] / (s - sm)
        den = mass[i] * (s - sm) - bn * bn
        den_measure = abs(den) / (q[0] * (s - vn[i])**2 + bn**2)
        details["min_denom_ratio"] = min(details.get("min_denom_ratio", float("inf")), float(den_measure))
        if den_measure <= Decimal("1e-14"):
            return hlle, "parallel_star_denominator", details
        b = [bn if a == d else q[5 + a] * (mass[i] * (s - vn[i]) - bn**2) / den
             for a in range(3)]
        v = [sm if a == d else q[1 + a] - bn * q[5 + a] * (sm - vn[i]) / den
             for a in range(3)]
        u, _, p = states[i]
        e = ((s - vn[i]) * u[4] - p * vn[i] + pt_star * sm +
             bn * (dot(q[1:4], q[5:]) - dot(v, b))) / (s - sm)
        p_star = pt_star - HALF * dot(b, b)
        details["min_implied_pressure"] = min(details.get("min_implied_pressure", float("inf")), float(p_star))
        if e <= HALF * (rho * dot(v, v) + dot(b, b)):
            return hlle, "star_energy", details
        us.append([rho, *(rho * v_i for v_i in v), e, *b])
        roots.append(rho.sqrt())
        sa.append(sm + (-1 if i == 0 else 1) * abs(bn) / roots[-1])
    if details["min_implied_pressure"] <= 0:
        return hlle, "star_pressure", details
    if sa[0] >= 0:
        return jump(fl, sl, us[0], ul), "single_left", details
    if sa[1] <= 0:
        return jump(fr, sr, us[1], ur), "single_right", details

    sign_bn = -1 if bn < 0 else 1
    a_l, a_r = roots
    rho_sum = a_l + a_r
    v_l, v_r = ([u[i] / u[0] for i in range(1, 4)] for u in us)
    b_l, b_r = (u[5:] for u in us)
    v_new = [(a_l * vl + a_r * vr + sign_bn * (br - bl)) / rho_sum
             for vl, vr, bl, br in zip(v_l, v_r, b_l, b_r)]
    b_new = [(a_l * br + a_r * bl + sign_bn * a_l * a_r * (vr - vl)) / rho_sum
             for vl, vr, bl, br in zip(v_l, v_r, b_l, b_r)]
    side = int(sm < 0)
    u, f, _ = states[side]
    v_old, b_old = (v_r, b_r) if side else (v_l, b_l)
    rho = us[side][0]
    energy = us[side][4] + sign_bn * roots[side] * (-1 if side == 0 else 1) * (
        dot(v_old, b_old) - dot(v_new, b_new))
    double_star = [rho, *(rho * v for v in v_new), energy, *b_new]
    f_star = jump(f, (sl, sr)[side], us[side], u)
    return jump(f_star, sa[side], double_star, us[side]), "double_star", details


def decimal(token):
    # Parse the original IEEE double exactly before applying Decimal algebra.
    return Decimal.from_float(float(token))


def compare(data):
    gamma = decimal(data[0])
    branches = Counter()
    reasons_by_case = defaultdict(Counter)
    failures = []
    flux_error = [0.] * 8
    fluid_scaled_error = 0.
    field_scaled_error = 0.
    across_zero = {}
    weak_examples = {}
    for line in data[1:]:
        name, raw_axis, force, *values = line.split()
        d = int(raw_axis)
        left, right, flux = ([decimal(t) for t in values[i:i + 8]] for i in (0, 8, 16))
        fallback, bad, pvrs, rejected, hllc, forced, pressure = map(int, values[24:])
        reference, branch, detail = oracle(left, right, d, bool(int(force)), gamma)
        branches[branch] += 1
        reasons_by_case[name][branch] += 1
        expect_rejected = branch in ("parallel_star_denominator", "star_energy", "star_pressure")
        expect_forced = branch == "forced_hlle"
        errors = [abs(a - b) for a, b in zip(flux, reference)]
        left_flux = conserved_flux(left, d, gamma)[1]
        right_flux = conserved_flux(right, d, gamma)[1]
        fluid_error = max(errors[i] / max(1, abs(left_flux[i]), abs(right_flux[i]))
                          for i in range(5))
        fluid_scaled_error = max(fluid_scaled_error, float(fluid_error))
        bscale = max(map(abs, left[5:] + right[5:]))
        for i, err in enumerate(errors):
            flux_error[i] = max(flux_error[i], float(err))
        if bscale:
            err_scaled = float(max(errors[5:]) / bscale)
            field_scaled_error = max(field_scaled_error, err_scaled)
        else:
            err_scaled = float(max(errors[5:]))
        if fluid_error > Decimal("5e-13") or err_scaled > 5e-12:
            failures.append({"case": name, "axis": d, "bn": float(left[5+d]),
                             "branch": branch, "errors": list(map(float, errors)),
                             "induction_error_scaled": err_scaled})
        if (bad or pvrs or hllc or fallback != expect_rejected + expect_forced or
                rejected != expect_rejected or forced != expect_forced or pressure != (branch == "star_pressure")):
            failures.append({"case": name, "axis": d, "bn": float(left[5+d]),
                             "branch": branch, "counters": [fallback, bad, pvrs, rejected, hllc, forced, pressure]})
        if name in ("left_fan", "right_fan", "centered_fan", "weak_tangent") and abs(left[5+d]) < Decimal("2e-14"):
            across_zero.setdefault((name, d), {})[float(left[5+d])] = flux
        if name in ("subsonic_expansion_bn0", "subsonic_expansion_bn05"):
            expected = Decimal("5900") - HALF * left[5+d]**2
            if abs(flux[1+d] - expected) > Decimal("5e-12"):
                failures.append({"case": name, "axis": d, "momentum_flux": float(flux[1+d]),
                                 "expected": float(expected)})
        if d == 0 and name in ("parallel_degeneracy", "pressure_guard", "sonic_expansion", "weak_tangent"):
            key = name if name != "weak_tangent" else f"{name} (Bn={float(left[5+d]):g})"
            weak_examples[key] = {"branch": branch, **detail}
    zero_jump = 0.
    for (name, d), sweep in across_zero.items():
        jump_size = max(abs(a-b) for n in (-1e-14, 1e-14) for a, b in zip(sweep[n], sweep[0.]))
        zero_jump = max(zero_jump, float(jump_size))
        if jump_size > Decimal("1e-12"):
            failures.append({"case": name, "axis": d, "cross_zero_flux_change": float(jump_size)})
    return {"cases": len(data) - 1, "failures": failures, "oracle_branches": branches,
            "oracle_branches_by_case": reasons_by_case, "absolute_component_error": flux_error,
            "fluid_error_divided_by_max_upstream_flux_or_one": fluid_scaled_error,
            "induction_error_divided_by_upstream_max_field": field_scaled_error,
            "maximum_cross_zero_flux_change": zero_jump, "selected_oracle_details": weak_examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", help="path to nd_deep_weak_flux_test")
    args = parser.parse_args()
    with localcontext() as context:
        context.prec = 70
        report = compare(subprocess.check_output([args.fixture], text=True).splitlines())
    print(json.dumps(report, indent=2, allow_nan=False))
    return bool(report["failures"])


if __name__ == "__main__":
    raise SystemExit(main())
