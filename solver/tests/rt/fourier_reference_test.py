#!/usr/bin/env python3
"""Permanent independent-oracle cross-check; no candidate solver is imported."""

import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
DEPS = pathlib.Path(os.environ.get("MAP_DEPENDENCY_ROOT", ROOT / "build/step2"))
sys.path[:0] = [str(DEPS / "validation-python"), str(ROOT / "solver/tools/rt")]
from reference import np, h5py, angles, PI, SIGMA, BSTAR, L
from dense_stage2 import solve
from fourier_stage2 import response, asymptotic


def main():
    directions, weights = angles("LSE_S4")
    maximum = 0.0
    with tempfile.TemporaryDirectory(prefix="map-rt-Fourier-reference-") as temp:
        for D in [1, 2, 3]:
            N = 4
            axis = [(np.arange(N) + 0.5) / N if d < D else [0.0] for d in range(3)]
            z, y, x = np.meshgrid(axis[2], axis[1], axis[0], indexing="ij")
            phase = 2 * PI * (x + y + z)
            B = BSTAR * (1 + 0.1 * np.cos(phase))
            for tau in [1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4]:
                path = pathlib.Path(temp) / f"D{D}-tau{tau}.h5"
                with h5py.File(path, "w") as f:
                    f["T"] = ((PI / SIGMA * B) ** 0.25)[None, ...]
                    f["chi"] = np.full((1,) + B.shape, tau / L)
                    f["boundary"] = np.full((len(weights), 1) + B.shape, BSTAR)
                config = {
                    "ndim": D,
                    "shape": [N] * D,
                    "periodic_axes": [True] * D,
                    "lower_cm": [0.0] * D,
                    "upper_cm": [L] * D,
                }
                dense = solve(config, path, directions)
                discrete, _, _, _ = response(D, [N] * D, directions, tau)
                expected = BSTAR * (
                    1 + 0.1 * np.real(discrete[:, None] * np.exp(1j * phase.ravel()))
                )
                error = float(np.max(abs(dense - expected))) / BSTAR
                maximum = max(maximum, error)
                if error > 1e-8:
                    raise AssertionError((D, tau, error))
            if not asymptotic(D)["pass"]:
                raise AssertionError("analytic-response order gate failed")
    print(
        f"PASS: dense/Fourier response agreement max={maximum:.16g}; analytic asymptotic orders"
    )


if __name__ == "__main__":
    main()
