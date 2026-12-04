"""Independent NumPy reconstruction of the potential EOS from raw checkpoints.

This implementation forms polynomial coefficient tensors by solving Hermite
constraints. It neither calls the production EOS nor consumes cached T/p.
All returned fields use physical cgs units.
"""

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np

CACHE = {}


def stream_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hermite_transform(order):
    # Exact rational inversion preserves polynomial constraints. A floating
    # inverse leaks a large free-energy offset into small derivative terms.
    count = 2 * order
    rows = []
    for endpoint in (0, 1):
        for derivative in range(order):
            row = [
                Fraction(math.prod(range(power - derivative + 1, power + 1))
                         * endpoint ** (power - derivative))
                if power >= derivative else Fraction(0)
                for power in range(count)
            ]
            rows.append(row + [Fraction(int(k == len(rows))) for k in range(count)])
    for column in range(count):
        pivot = next(k for k in range(column, count) if rows[k][column])
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        rows[column] = [v / divisor for v in rows[column]]
        for k in range(count):
            if k == column:
                continue
            factor = rows[k][column]
            rows[k] = [v - factor * w for v, w in zip(rows[k], rows[column])]
    return np.array([[float(v) for v in row[count:]] for row in rows])


def tensor_coefficients(jets, x, y, order):
    coefficients = np.empty((len(x) - 1, len(y) - 1, 2 * order, 2 * order))
    transform = hermite_transform(order)
    for i in range(len(x) - 1):
        for j in range(len(y) - 1):
            data = np.empty((2 * order, 2 * order))
            hx, hy = x[i + 1] - x[i], y[j + 1] - y[j]
            offset = jets[i, j, 0]
            for endpoint_x in (0, 1):
                for endpoint_y in (0, 1):
                    for a in range(order):
                        for b in range(order):
                            data[endpoint_x * order + a, endpoint_y * order + b] = (
                                (jets[i + endpoint_x, j + endpoint_y, a * order + b]
                                 - (offset if a == b == 0 else 0))
                                * hx**a
                                * hy**b
                            )
            coefficients[i, j] = transform @ data @ transform.T
            # Local centering is only a representation change: restore the
            # original f (and its physical energy zero) in the constant term.
            coefficients[i, j, 0, 0] += offset
    return coefficients


def polynomial_value(coefficients, u, v, dx=0, dy=0):
    result = np.zeros(len(u))
    count = coefficients.shape[1]
    for power_x in range(count - 1, dx - 1, -1):
        along_y = np.zeros(len(u))
        xfactor = np.prod(np.arange(power_x - dx + 1, power_x + 1)) if dx else 1
        for power_y in range(count - 1, dy - 1, -1):
            yfactor = np.prod(np.arange(power_y - dy + 1, power_y + 1)) if dy else 1
            along_y = (
                along_y * v + coefficients[:, power_x, power_y] * xfactor * yfactor
            )
        result = result * u + along_y
    return result


class FreeEnergyReference:
    def __init__(self, path, expected):
        if stream_sha(path) != expected:
            raise ValueError("independent potential table SHA256 mismatch")
        with h5py.File(path) as source:
            self.meta = json.loads(source["metadata"][:].tobytes())
            self.x, self.y = source["logrho"][:], source["logT"][:]
            jets, electrons = source["potential_jets"][:], source["electron_jets"][:]
            self.mask = source["valid"][:].astype(bool)
        if self.meta["format"] != "map_solar_helmholtz_biquintic_hdf5_v1":
            raise ValueError("independent potential format mismatch")
        if (
            jets.shape != (len(self.x), len(self.y), 9)
            or electrons.shape != (len(self.x), len(self.y), 4)
            or self.mask.shape != (len(self.x), len(self.y))
            or not np.isfinite(jets).all()
            or not np.isfinite(electrons).all()
            or not np.isfinite(self.x).all()
            or not np.isfinite(self.y).all()
            or np.any(np.diff(self.x) <= 0)
            or np.any(np.diff(self.y) <= 0)
        ):
            raise ValueError("independent potential shape/axis/finite failure")
        self.coefficients = tensor_coefficients(jets, self.x, self.y, 3)
        self.electrons = tensor_coefficients(electrons, self.x, self.y, 2)
        self.cells = (
            self.mask[:-1, :-1]
            & self.mask[1:, :-1]
            & self.mask[:-1, 1:]
            & self.mask[1:, 1:]
        )
        self.segments = []
        for row in self.cells:
            intervals, start = [], None
            for j, valid in enumerate(row):
                if valid and start is None:
                    start = j
                if start is not None and (not valid or j == len(row) - 1):
                    intervals.append((start, j + 1 if valid else j))
                    start = None
            self.segments.append(intervals)

    def _evaluate(self, rho, logT, bands=None, temperature_cells=None):
        lr = np.log(rho)
        eps = 8 * np.finfo(float).eps
        if (
            np.any(lr < self.x[0] - eps * max(1, abs(self.x[0])))
            or np.any(lr > self.x[-1] + eps * max(1, abs(self.x[-1])))
            or np.any(logT < self.y[0] - eps * max(1, abs(self.y[0])))
            or np.any(logT > self.y[-1] + eps * max(1, abs(self.y[-1])))
        ):
            raise ValueError("independent potential coordinate outside table")
        lr = np.clip(lr, self.x[0], self.x[-1])
        logT = np.clip(logT, self.y[0], self.y[-1])
        i = np.clip(np.searchsorted(self.x, lr, side="right") - 1, 0, len(self.x) - 2)
        j = np.clip(np.searchsorted(self.y, logT, side="right") - 1, 0, len(self.y) - 2)
        if bands is not None:
            i = np.broadcast_to(bands, lr.shape).copy()
        if temperature_cells is not None:
            j = np.broadcast_to(temperature_cells, lr.shape).copy()
        # A closed valid cell can own a masked neighbour's shared boundary.
        missing = ~self.cells[i, j]
        for di, dj in [(1, 0), (0, 1), (1, 1)]:
            selected = missing & (i >= di) & (j >= dj)
            if di:
                selected &= np.abs(lr - self.x[i]) <= eps * np.maximum(
                    1, abs(self.x[i])
                )
            if dj:
                selected &= np.abs(logT - self.y[j]) <= eps * np.maximum(
                    1, abs(self.y[j])
                )
            candidates = np.flatnonzero(selected)
            accepted = candidates[self.cells[i[candidates] - di, j[candidates] - dj]]
            i[accepted] -= di
            j[accepted] -= dj
            missing[accepted] = False
        if missing.any():
            raise ValueError("independent potential state in invalid cell")
        hx, hy = self.x[i + 1] - self.x[i], self.y[j + 1] - self.y[j]
        u, v = (lr - self.x[i]) / hx, (logT - self.y[j]) / hy
        coefficients = self.coefficients[i, j]
        f = polynomial_value(coefficients, u, v)
        fx = polynomial_value(coefficients, u, v, 1, 0) / hx
        fy = polynomial_value(coefficients, u, v, 0, 1) / hy
        fxx = polynomial_value(coefficients, u, v, 2, 0) / hx**2
        fxy = polynomial_value(coefficients, u, v, 1, 1) / (hx * hy)
        fyy = polynomial_value(coefficients, u, v, 0, 2) / hy**2
        T = np.exp(logT)
        cv, pr = (fy - fyy) / T, fx + fxx
        result = dict(
            p=rho * fx,
            e=f - fy,
            entropy=-fy/T,
            T=T,
            ne=np.exp(polynomial_value(self.electrons[i, j], u, v)),
            cv=cv,
            cs2=pr + fxy**2 / (fy - fyy),
            p_rho=pr,
            p_T=rho * fxy / T,
            e_rho=(fx - fxy) / rho,
        )
        if not all(np.isfinite(value).all() for value in result.values()) or any(
            np.any(result[key] <= 0)
            for key in ["p", "e", "ne", "cv", "cs2", "p_rho", "p_T"]
        ):
            raise ValueError("independent potential nonfinite/unstable result")
        return result

    def rho_e(self, rho, energy):
        rho, energy = np.broadcast_arrays(np.asarray(rho), np.asarray(energy))
        shape = rho.shape
        rho, energy = rho.ravel(), energy.ravel()
        if (
            np.any(rho <= 0)
            or np.any(energy <= 0)
            or not np.isfinite(rho).all()
            or not np.isfinite(energy).all()
        ):
            raise ValueError("independent potential invalid rho/e")
        lr = np.log(rho)
        i = np.clip(np.searchsorted(self.x, lr, side="right") - 1, 0, len(self.x) - 2)
        selected_i = i.copy()
        lo, hi = np.full(len(rho), np.nan), np.full(len(rho), np.nan)
        for fallback in (False, True):
            for band in np.unique(i):
                ids = np.flatnonzero(np.isnan(lo) & (i == band))
                if fallback:
                    if band == 0:
                        continue
                    ids = ids[
                        np.abs(lr[ids] - self.x[band])
                        <= 8 * np.finfo(float).eps * max(1, abs(self.x[band]))
                    ]
                    active_band = int(band) - 1
                else:
                    active_band = int(band)
                for first, last in self.segments[active_band]:
                    if not len(ids):
                        continue
                    low = self._evaluate(
                        rho[ids], np.full(len(ids), self.y[first]), active_band, first
                    )["e"]
                    high = self._evaluate(
                        rho[ids], np.full(len(ids), self.y[last]), active_band, last - 1
                    )["e"]
                    hit = (energy[ids] >= low * (1 - 2e-13)) & (
                        energy[ids] <= high * (1 + 2e-13)
                    )
                    chosen = ids[hit]
                    if np.any(np.isfinite(lo[chosen])):
                        raise ValueError("independent potential inverse ambiguous")
                    lo[chosen], hi[chosen] = self.y[first], self.y[last]
                    selected_i[chosen] = active_band
        if not np.isfinite(lo).all():
            raise ValueError("independent potential energy outside valid segments")
        temperature = (lo + hi) / 2
        for iteration in range(96):
            value = self._evaluate(rho, temperature, selected_i)
            residual = value["e"] / energy - 1
            if np.max(abs(residual)) <= 2e-13:
                return {key: array.reshape(shape) for key, array in value.items()}
            lo = np.where(residual < 0, temperature, lo)
            hi = np.where(residual >= 0, temperature, hi)
            next_value = temperature - np.log(value["e"] / energy) * value["e"] / (
                value["T"] * value["cv"]
            )
            invalid = (next_value <= lo) | (next_value >= hi) | ~np.isfinite(next_value)
            if iteration % 8 == 7:
                invalid[:] = True
            temperature = np.where(invalid, (lo + hi) / 2, next_value)
        raise ValueError("independent potential inverse failed")


def get_reference(path, expected):
    if expected not in CACHE:
        CACHE[expected] = FreeEnergyReference(Path(path), expected)
    return CACHE[expected]
