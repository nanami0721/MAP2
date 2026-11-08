"""Independent NumPy global-node SC linear-system oracle for small test grids.

Assembles the full simultaneous equation at every unique center/physical
endpoint. It does not use block topology, MPI scheduling or candidate kernels.
"""

import math
from reference import np, h5py, PI, SIGMA, BSTAR


def weights(tau):
    if tau == 0:
        return 1.0, 0.0, 0.0
    transmission = math.exp(-tau)
    if tau < 0.001:
        # Integral source weights from their independently summed power series.
        upstream = sum(
            (-1.0) ** (k + 1) * k * tau**k / math.factorial(k + 1) for k in range(1, 11)
        )
        downstream = sum(
            (-1.0) ** (k + 1) * tau**k / math.factorial(k + 1) for k in range(1, 11)
        )
    else:
        mean = -math.expm1(-tau) / tau
        upstream = mean - transmission
        downstream = 1 - mean
    return transmission, upstream, downstream


def solve(config, path, directions):
    D = config["ndim"]
    shape = config["shape"]
    periodic = config.get("periodic_axes", [False] * D)
    n = [shape[d] + (0 if periodic[d] else 2) if d < D else 1 for d in range(3)]
    xyz = []
    dx = []
    for d in range(3):
        if d >= D:
            xyz.append(np.array([0.0]))
            dx.append(1.0)
            continue
        low = config["lower_cm"][d]
        high = config["upper_cm"][d]
        h = (high - low) / shape[d]
        dx.append(h)
        xyz.append(
            low + (np.arange(n[d]) + 0.5) * h
            if periodic[d]
            else np.r_[low, low + (np.arange(shape[d]) + 0.5) * h, high]
        )
    with h5py.File(path, "r") as f:
        B = (SIGMA * f["T"][:].ravel() ** 4 / PI) / BSTAR
        chi = f["chi"][:].ravel()
        incoming = f["boundary"][:].reshape(len(directions), -1) / BSTAR
    nodes = int(np.prod(n))
    output = []
    for q, direction in enumerate(directions):
        A = np.eye(nodes)
        rhs = np.zeros(nodes)
        for p in range(nodes):
            v = [p % n[0], p // n[0] % n[1], p // (n[0] * n[1])]
            sign = [-1 if direction[d] < 0 else 1 for d in range(3)]
            if any(
                not periodic[d]
                and direction[d] != 0
                and v[d] == (0 if sign[d] > 0 else n[d] - 1)
                for d in range(D)
            ):
                rhs[p] = incoming[q, p]
                continue
            steps = [
                (
                    (
                        sign[d] * dx[d]
                        if periodic[d]
                        else xyz[d][v[d]] - xyz[d][v[d] - sign[d]]
                    )
                    / direction[d],
                    d,
                )
                for d in range(D)
                if direction[d] != 0
            ]
            ds, plane = min(steps)
            frac = [0.0] * 3
            base = v.copy()
            base[plane] -= sign[plane]
            for d in range(D):
                if d != plane and direction[d] != 0:
                    h = (
                        sign[d] * dx[d]
                        if periodic[d]
                        else xyz[d][v[d]] - xyz[d][v[d] - sign[d]]
                    )
                    frac[d] = min(1.0, max(0.0, direction[d] * ds / h))
            links = []
            for mask in range(1 << D):
                u = base.copy()
                weight = 1.0
                for d in range(D):
                    if d == plane or direction[d] == 0:
                        if mask & (1 << d):
                            weight = 0.0
                    elif mask & (1 << d):
                        u[d] -= sign[d]
                        weight *= frac[d]
                    else:
                        weight *= 1 - frac[d]
                if weight == 0:
                    continue
                u = [u[d] % n[d] for d in range(3)]
                up = (u[2] * n[1] + u[1]) * n[0] + u[0]
                links.append((up, weight))
            upstream_chi = sum(chi[u] * w for u, w in links)
            upstream_B = sum(B[u] * w for u, w in links)
            tau = 0.5 * (chi[p] + upstream_chi) * ds
            t, u, d = weights(tau)
            for donor, weight in links:
                A[p, donor] -= t * weight
            rhs[p] = u * upstream_B + d * B[p]
        solution = np.linalg.solve(A, rhs)
        if np.max(abs(A @ solution - rhs)) > 1e-10:
            raise ValueError("independent dense system residual")
        output.append(solution * BSTAR)
    return np.asarray(output)
