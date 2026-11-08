"""Independent periodic SC Fourier symbol and its asymptotic spatial errors.

For one Fourier mode the stencil contributes W. The simultaneous discrete
equation has response (psi_up W + psi_down)/(1-exp(-dtau) W).
Equal cubic-grid phase sums visit each of N phases equally often, allowing
exact grid L1 averages without constructing N**D cells.
"""
import argparse
import json
import math
from pathlib import Path

from recheck_output import load_output
from reference import BSTAR, L, angles, coefficients, np


def response(dimension, count, rays, tau=1.):
    discrete = []
    continuous = []
    for ray in rays:
        plane = int(np.argmax(np.abs(ray[:dimension])))
        mu = abs(ray[plane])
        optical_step = tau/(count*mu)
        # W-1 is accumulated directly to preserve small phase differences.
        change = np.expm1(-1j*np.sign(ray[plane])*2*np.pi/count)
        for d in range(dimension):
            if d == plane:
                continue
            transverse = abs(ray[d])/mu*np.expm1(-1j*np.sign(ray[d])*2*np.pi/count)
            change += transverse+change*transverse
        stencil = 1+change
        loss = -math.expm1(-optical_step)
        _, upstream, downstream = coefficients(optical_step)
        discrete.append((upstream*stencil+downstream)/(-change+loss*stencil))
        continuous.append(tau/(tau+2j*np.pi*sum(ray[:dimension])))
    return np.array(discrete), np.array(continuous)


def errors(dimension, count):
    rays, weights = angles()
    weights = weights/(4*np.pi)
    discrete, continuous = response(dimension, count, rays)
    phase = 2*np.pi*(np.arange(count)+dimension*.5)/count
    wave = np.exp(1j*phase)
    difference = .1*(discrete-continuous)
    intensity = np.real(difference[:, None]*wave)
    mean = np.real(np.sum(weights*difference)*wave)
    flux = np.real(np.einsum("q,qd,q->d", weights, rays, difference)[:, None]*wave)
    return dict(D=dimension, N=count, I=float(np.mean(np.abs(intensity))),
                J=float(np.mean(np.abs(mean))),
                F=float(np.mean(np.sum(np.abs(flux), axis=0))),
                Qabs=float(np.mean(np.abs(mean))))


def compare_run(path):
    summary, grid, rays, weights, fields = load_output(path)
    assert all(grid.periodic) and len(set(grid.shape)) == 1
    assert np.allclose(fields["chi"], 1/L, rtol=0, atol=0)
    discrete, _ = response(grid.dim, grid.shape[0], rays)
    phase = 2*np.pi*np.sum(grid.xyz[..., :grid.dim]/L, axis=-1).reshape(-1)
    wave = np.exp(1j*phase)
    mean = np.zeros(grid.nodes)
    flux = np.zeros((grid.nodes, 3))
    maximum = 0.
    for q in range(len(rays)):
        expected = BSTAR*(1+.1*np.real(discrete[q]*wave))
        maximum = max(maximum, float(np.max(np.abs(fields["I"][q]-expected))/BSTAR))
        mean += weights[q]*expected/(4*np.pi)
        flux += weights[q]*expected[:, None]*rays[q]
    source = BSTAR*(1+.1*np.cos(phase))
    heat = 4*np.pi/L*(mean-source)
    return dict(D=grid.dim, N=grid.shape[0], I=maximum,
                J=float(np.max(np.abs(fields["J"]-mean))/BSTAR),
                F=float(np.max(np.abs(fields["F"]-flux))/(4*np.pi*BSTAR)),
                Qabs=float(np.max(np.abs(fields["Qabs"]-heat))/(4*np.pi*BSTAR/L)),
                source_sha256=summary["source_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [errors(d, n) for d in (1, 2, 3) for n in (16, 32, 64, 128, 256, 512, 1024, 2048)]
    orders = {}
    for d in (1, 2, 3):
        orders[str(d)] = {}
        for field in ("I", "J", "F", "Qabs"):
            values = [row[field] for row in rows if row["D"] == d and row["N"] in (512, 1024, 2048)]
            slopes = [math.log(a/b, 2) for a, b in zip(values, values[1:])]
            assert min(slopes) >= (1.8 if d == 1 else .9)
            orders[str(d)][field] = slopes
    actual = []
    if args.evidence:
        for d in (1, 2, 3):
            for n in (16, 32, 64, 128):
                row = compare_run(args.evidence / f"Fourier-D{d}-N{n}" / "output")
                assert max(row[field] for field in ("I", "J", "F", "Qabs")) <= 1e-8
                actual.append(row)
    result = dict(status="passed", analytic_grid_L1=rows, analytic_asymptotic_orders=orders,
                  actual_output_discrete_errors=actual,
                  note="N512/1024/2048 evaluate the analytic discrete response, not additional solver executions")
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"status": result["status"], "orders": orders,
                      "actual_cases": len(actual),
                      "actual_max_error": max((r[f] for r in actual for f in ("I", "J", "F", "Qabs")), default=0)}, indent=2))
