"""Independent global-node SC matrix oracle, with no production-module imports."""
import decimal
import itertools
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build/step2/validation-python"))
import h5py
import numpy as np

SIGMA = 5.670374419e-5
L = 1e8
BSTAR = SIGMA * 6000.0**4 / np.pi


def coefficients(tau):
    if tau == 0:
        return 1.0, 0.0, 0.0
    with decimal.localcontext() as context:
        context.prec = 70
        t = decimal.Decimal.from_float(float(tau))
        attenuation = (-t).exp()
        integral = (1 - attenuation) / t
        return float(attenuation), float(integral - attenuation), float(1 - integral)


def angles(rule="LSE_S4", polar=4, custom=None):
    if custom is not None:
        rays = np.array(custom, dtype=float)
        return rays, np.full(len(rays), 4*np.pi/len(rays))
    if rule == "GL":
        mu, w = np.polynomial.legendre.leggauss(polar)
        azimuth = (np.arange(2*polar)+0.5)*np.pi/polar
        rays = [[x, np.sqrt(1-x*x)*np.cos(phi), np.sqrt(1-x*x)*np.sin(phi)]
                for x in mu[::-1] for phi in azimuth]
        return np.array(rays), np.repeat(w[::-1], 2*polar)*np.pi/polar
    a, b = ((1/3, np.sqrt(7)/3) if rule == "Carlson_A4" else
            (np.sqrt((5-np.sqrt(10))/15), np.sqrt((5+2*np.sqrt(10))/15)))
    rays = [[(b if axis == d else a)*(1 if mask & (1 << d) else -1)
             for d in range(3)] for axis in range(3) for mask in range(8)]
    return np.array(rays), np.full(24, np.pi/6)


class Grid:
    def __init__(self, shape, periodic, lower=None, upper=None):
        self.dim = len(shape)
        self.shape = tuple(shape)
        self.periodic = tuple(periodic)
        self.lower = np.array(lower if lower is not None else [0.]*self.dim)
        self.upper = np.array(upper if upper is not None else [L]*self.dim)
        self.spacing = (self.upper-self.lower)/np.array(shape)
        self.coordinates = []
        for n, periodic_axis, lo, hi, step in zip(shape, periodic, self.lower, self.upper, self.spacing):
            centers = lo + (np.arange(n)+0.5)*step
            self.coordinates.append(centers if periodic_axis else np.r_[lo, centers, hi])
        self.coordinates += [np.array([0.])] * (3-self.dim)
        self.storage_shape = tuple(len(x) for x in self.coordinates[::-1])
        z, y, x = np.meshgrid(*self.coordinates[::-1], indexing="ij")
        self.xyz = np.stack([x, y, z], axis=-1)
        self.nodes = x.size

    def index(self, xyz_index):
        return np.ravel_multi_index(tuple(xyz_index[::-1]), self.storage_shape)

    def is_incoming(self, index, ray):
        return any(not self.periodic[d] and (
            ray[d] > 0 and index[d] == 0 or
            ray[d] < 0 and index[d] == len(self.coordinates[d])-1)
            for d in range(self.dim))

    def stencil(self, index, ray):
        steps = {}
        previous = {}
        for d in range(self.dim):
            if ray[d] == 0:
                continue
            sign = 1 if ray[d] > 0 else -1
            previous[d] = (index[d]-sign) % len(self.coordinates[d])
            distance = (self.spacing[d] if self.periodic[d] else
                        abs(self.coordinates[d][index[d]]-self.coordinates[d][previous[d]]))
            steps[d] = distance/abs(ray[d])
        plane = min(steps, key=lambda d: (steps[d], d))
        length = steps[plane]
        transverse = [d for d in steps if d != plane]
        points = {}
        for choice in itertools.product((0, 1), repeat=len(transverse)):
            point = list(index)
            point[plane] = previous[plane]
            weight = 1.0
            for d, use_previous in zip(transverse, choice):
                fraction = length/steps[d]
                assert -1e-12 <= fraction <= 1+1e-12
                fraction = min(1.0, max(0.0, fraction))
                if use_previous:
                    point[d] = previous[d]
                    weight *= fraction
                else:
                    weight *= 1-fraction
            if weight:
                node = self.index(point)
                points[node] = points.get(node, 0.0)+weight
        return length, points


def assemble(grid, chi, source, boundary, ray):
    """Return the full discrete system, plus unanchored nodes from graph reachability."""
    chi = np.asarray(chi).reshape(-1)
    source = np.asarray(source).reshape(-1)
    boundary = np.asarray(boundary).reshape(-1)
    matrix = np.eye(grid.nodes)
    rhs = np.zeros(grid.nodes)
    reachable = np.zeros(grid.nodes, dtype=bool)
    reverse = [[] for _ in range(grid.nodes)]
    for zyx in np.ndindex(grid.storage_shape):
        xyz = tuple(reversed(zyx))
        row = grid.index(xyz)
        if grid.is_incoming(xyz, ray):
            rhs[row] = boundary[row]
            reachable[row] = True
            continue
        distance, upstream = grid.stencil(xyz, ray)
        upstream_chi = sum(w*chi[p] for p, w in upstream.items())
        upstream_source = sum(w*source[p] for p, w in upstream.items())
        tau = 0.5*(chi[row]+upstream_chi)*distance
        attenuation, source_up, source_down = coefficients(tau)
        rhs[row] = source_up*upstream_source + source_down*source[row]
        reachable[row] = tau > 0
        for node, weight in upstream.items():
            matrix[row, node] -= attenuation*weight
            reverse[node].append(row)
    queue = list(np.flatnonzero(reachable))
    for node in queue:
        for dependent in reverse[node]:
            if not reachable[dependent]:
                reachable[dependent] = True
                queue.append(dependent)
    return matrix, rhs, np.flatnonzero(~reachable)


def solve(grid, chi, source, boundary, ray):
    matrix, rhs, unanchored = assemble(grid, chi, source, boundary, ray)
    if len(unanchored):
        return {"status": "periodic_nonunique", "unanchored": unanchored.tolist()}
    intensity = np.linalg.solve(matrix, rhs)
    residual = np.max(np.abs(matrix @ intensity-rhs))
    return {"status": "success", "I": intensity.reshape(grid.storage_shape),
            "matrix_residual": float(residual)}


def fourier(grid, ray, tau=1., amplitude=0.01, modes=None):
    modes = np.ones(grid.dim) if modes is None else np.array(modes)
    wavevector = 2*np.pi*modes/(grid.upper-grid.lower)
    phase = np.sum((grid.xyz[..., :grid.dim]-grid.lower)*wavevector, axis=-1)
    chi = tau/L
    frequency = np.dot(ray[:grid.dim], wavevector)
    source = BSTAR*(1+amplitude*np.cos(phase))
    exact = BSTAR*(1 + amplitude*chi*(chi*np.cos(phase)+frequency*np.sin(phase)) /
                  (chi*chi+frequency*frequency))
    return source, exact


if __name__ == "__main__":
    import json
    checks = []
    # Independent verification against a previously accepted nonperiodic result.
    path = ROOT / "rt-quadrature-review/runs/d1-LSE_S4/rt.h5"
    with h5py.File(path) as f:
        g = Grid([8], [False])
        for q, ray in enumerate(f["angles"][:]):
            answer = solve(g, f["chi"][:], f["B"][:], f["boundary"][q], ray)
            error = np.max(np.abs(answer["I"]-f["I"][q, 0]))/BSTAR
            assert error < 1e-12, error
            checks.append(float(error))
    for dim in (1, 2, 3):
        g = Grid([4]*dim, [True]*dim)
        source = np.full(g.storage_shape, BSTAR)
        for tau in (1e-6, 1e-4, 1e-2, 1., 1e2, 1e4):
            answer = solve(g, np.full(g.storage_shape, tau/L), source,
                           np.zeros(g.storage_shape), angles()[0][0])
            error = np.max(np.abs(answer["I"]-BSTAR))/BSTAR
            assert error < 1e-8, (dim, tau, error)
        answer = solve(g, np.zeros(g.storage_shape), source,
                       np.zeros(g.storage_shape), angles()[0][0])
        assert answer["status"] == "periodic_nonunique"
    print(json.dumps({"status": "passed", "stage1_max_scaled_error": max(checks),
                      "periodic_uniform_tau_range": [1e-6, 1e4]}))
