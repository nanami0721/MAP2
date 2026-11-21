"""Independent NumPy long-characteristic oracles and endpoint-grid fixture writer.

No transport stencil or source-coefficient implementation is shared with C++.
The layered oracle integrates the *whole* characteristic in optical depth,
using a high-order Gauss-Legendre rule after analytic inversion of integral chi dx.
"""
import json
import pathlib
import numpy as np
import h5py
PI = np.pi
SIGMA = 5.670374419e-05
BSTAR = SIGMA * 6000.0 ** 4 / PI
L = 100000000.0

def validate_formal_scheme(config, summary):
    requested = config.get("formal_scheme", "linear")
    # Records produced before Stage 4A.1 did not contain either key.
    implicit = "linear" if "formal_scheme" not in config else None
    if requested not in ("linear", "bezier2") or summary.get("formal_scheme", implicit) != requested:
        raise ValueError("formal_scheme metadata/input mismatch")


def validate_upstream_scheme(config, summary):
    requested = config.get("upstream_scheme", "linear")
    implicit = "linear" if "upstream_scheme" not in config else None
    if requested not in ("linear", "limited_quadratic") or summary.get("upstream_scheme", implicit) != requested:
        raise ValueError("upstream_scheme metadata/input mismatch")


def validate_interpolation_counts(metadata, count, fields):
    expected = ["applied", "missing", "extrema", "bounds"]
    if metadata.get("upstream_interpolation_columns") != expected:
        raise ValueError("unknown upstream interpolation columns")
    for field in fields:
        rows = np.asarray(metadata[field])
        if rows.shape != (count, len(expected)) or rows.dtype.kind not in "iu" or np.any(rows < 0):
            raise ValueError("invalid upstream interpolation counts: " + field)


def canonical_rule(rule):
    if rule == 'A4':
        return 'LSE_S4'
    if rule not in ('LSE_S4', 'Carlson_A4', 'GL', 'custom'):
        raise ValueError(f'unknown quadrature: {rule}')
    return rule

def angles(rule='LSE_S4', polar=4, custom=None):
    if custom is not None:
        n = np.asarray(custom, dtype=float)
        return (n, np.full(len(n), 4 * PI / len(n)))
    rule = canonical_rule(rule)
    if rule in ('LSE_S4', 'Carlson_A4'):
        a = 1 / 3 if rule == 'Carlson_A4' else np.sqrt((5 - np.sqrt(10)) / 15)
        b = np.sqrt(7) / 3 if rule == 'Carlson_A4' else np.sqrt((5 + 2 * np.sqrt(10)) / 15)
        n = []
        for axis in range(3):
            for mask in range(8):
                n.append([(b if d == axis else a) * (1 if mask & 1 << d else -1) for d in range(3)])
        return (np.array(n), np.full(24, 4 * PI / 24))
    if rule != 'GL' or polar < 4 or polar > 32 or polar % 2:
        raise ValueError('GL polar must be even in [4,32]; custom requires directions')
    mu, w = np.polynomial.legendre.leggauss(polar)
    mu, w = (mu[::-1], w[::-1])
    phi = 2 * PI * (np.arange(2 * polar) + 0.5) / (2 * polar)
    n = np.array([[x, np.sqrt(1 - x * x) * np.cos(p), np.sqrt(1 - x * x) * np.sin(p)] for x in mu for p in phi])
    return (n, np.repeat(w, 2 * polar) * 2 * PI / (2 * polar))

def coordinate_vectors(shape, lower=None, upper=None):
    lower = lower or [0.0] * len(shape)
    upper = upper or [L] * len(shape)
    return [np.r_[lo, lo + (np.arange(count) + 0.5) * (hi - lo) / count, hi] for count, lo, hi in zip(shape, lower, upper)]

def grid(shape, lower=None, upper=None):
    x = coordinate_vectors(shape, lower, upper)
    while len(x) < 3:
        x.append(np.array([0.0]))
    zz, yy, xx = np.meshgrid(x[2], x[1], x[0], indexing='ij')
    return (np.stack([xx, yy, zz], axis=-1), x)

def layered_intensity(s, mu, tau, order=128):
    """B/Bstar=1+.2s+.1sin(2pi s), chi L=tau(1+.5s).

    Left incoming B(0)=Bstar; right incoming zero. Handles arbitrary sampling s.
    Integral truncated after 60 attenuation lengths, below double precision.
    """
    s = np.asarray(s)
    sign = mu > 0
    upstream = 0.0 if sign else 1.0
    integral = lambda x: tau * (x + 0.25 * x * x)
    depth = np.abs(integral(s) - integral(upstream)) / abs(mu)
    z, w = np.polynomial.legendre.leggauss(order)
    limit = np.minimum(depth, 60.0)
    t = 0.5 * (z + 1) * limit[..., None]
    optical = integral(s)[..., None] - mu * t
    y = optical / tau
    position = 2 * y / (np.sqrt(1 + y) + 1)
    source = 1 + 0.2 * position + 0.1 * np.sin(2 * PI * position)
    return (np.exp(-depth) * (1.0 if sign else 0.0) + 0.5 * limit * np.sum(w * source * np.exp(-t), axis=-1)) * BSTAR

def exact_intensity(case, xyz, n):
    dim = case['ndim']
    kind = case['fixture']
    s = xyz / L
    if kind == 'manufactured':
        B = BSTAR * (1 + 0.1 * np.sum(s[..., :dim], axis=-1) + 0.1 * np.sum(s[..., :dim] ** 2, axis=-1))
        gradient = 0.1 + 0.2 * s[..., :dim]
        first = BSTAR * np.sum(gradient * n[:dim], axis=-1) / 10
        second = BSTAR * 0.2 * np.sum(n[:dim] ** 2) / 100
        return B - first + second
    if kind == 'layered':
        return layered_intensity(s[..., 0], n[0], case['tau'])
    if kind in ('equilibrium', 'vacuum_constant'):
        return np.full(xyz.shape[:-1], BSTAR)
    if kind == 'vacuum_linear':
        v = np.zeros(3)
        if dim >= 2:
            v[0], v[1] = (-n[1], n[0])
        return BSTAR * (1 + 0.1 * np.sum(s * v, axis=-1))
    if kind == 'beam':
        return BSTAR * np.exp(-((s[..., 1] - 0.5 - n[1] / n[0] * s[..., 0]) / 0.04) ** 2)
    if kind in ('slab', 'angular', 'oblique_slab'):
        dist = np.full(xyz.shape[:-1], np.inf)
        for d in range(dim):
            if n[d]:
                lo = case.get('lower_cm', [0.0] * dim)[d]
                hi = case.get('upper_cm', [L] * dim)[d]
                dist = np.minimum(dist, (xyz[..., d] - lo) / n[d] if n[d] > 0 else (xyz[..., d] - hi) / n[d])
        return BSTAR * -np.expm1(-case['tau'] * dist / L)
    raise ValueError(kind)

def medium_fields(case, xyz):
    kind = case['fixture']
    dim = case['ndim']
    s = xyz / L
    if kind == 'manufactured':
        B = BSTAR * (1 + 0.1 * np.sum(s[..., :dim], axis=-1) + 0.1 * np.sum(s[..., :dim] ** 2, axis=-1))
        chi = np.full(B.shape, 10 / L)
    elif kind == 'layered':
        B = BSTAR * (1 + 0.2 * s[..., 0] + 0.1 * np.sin(2 * PI * s[..., 0]))
        chi = case['tau'] / L * (1 + 0.5 * s[..., 0])
    else:
        B = np.full(xyz.shape[:-1], BSTAR)
        chi = np.full(B.shape, 0.0 if kind.startswith('vacuum') or kind == 'beam' else case.get('tau', 1.0) / L)
    return ((B * PI / SIGMA) ** 0.25, chi)

def write_fixture(case, directory):
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    xyz, _ = grid(case['shape'], case.get('lower_cm'), case.get('upper_cm'))
    n, w = angles(case.get('rule', 'LSE_S4'), case.get('polar', 4), case.get('directions'))
    T, chi = medium_fields(case, xyz)
    boundary = np.stack([exact_intensity(case, xyz, v) for v in n])
    if case['fixture'] in ('slab', 'angular', 'oblique_slab'):
        boundary[:] = 0
    with h5py.File(directory / 'medium.h5', 'w') as f:
        f['T'] = T[None, ...]
        f['chi'] = chi[None, ...]
        f['boundary'] = boundary[:, None, ...]
        if 'directions' in case:
            f['angles'] = n
            f['weights'] = w
    q = {'rule': case.get('rule', 'LSE_S4'), 'polar': case.get('polar', 4)}
    if 'directions' in case:
        q = {'rule': 'custom', 'count': len(n)}
    config = {
        'format': 'map.rt.input.v1',
        'ndim': case['ndim'],
        'shape': case['shape'],
        'lower_cm': case.get('lower_cm', [0.0] * case['ndim']),
        'upper_cm': case.get('upper_cm', [L] * case['ndim']),
        'quadrature': q,
        'medium_h5': 'medium.h5',
        'periodic': False,
        'blocks': 1,
        'validation_fixture': case,
    }
    (directory / 'input.json').write_text(json.dumps(config, indent=2) + '\n')
    return directory / 'input.json'

def norms(case, path):
    with h5py.File(path, 'r') as f:
        n = f['angles'][:]
        w = f['weights'][:]
        xyz, _ = grid(case['shape'], case.get('lower_cm'), case.get('upper_cm'))
        exact = np.stack([exact_intensity(case, xyz, v) for v in n])
        spatial = tuple((slice(1, -1) if axis < case['ndim'] else slice(None) for axis in [2, 1, 0]))
        I = f['I'][:, 0]
        J = f['J'][0]
        F = f['F'][0]
        Q = f['Qabs'][0]
        B = f['B'][0]
        chi = f['chi'][0]
        Jexact = np.einsum('a,a...->...', w, exact) / (4 * PI)
        Fexact = np.einsum('a,ad,a...->...d', w, n, exact)
        Qexact = 4 * PI * chi * (Jexact - B)
        errors = {
            'I': float(np.mean(np.abs((I - exact)[(slice(None),) + spatial])) / BSTAR),
            'J': float(np.mean(np.abs((J - Jexact)[spatial])) / BSTAR),
            'F': float(np.mean(np.sum(np.abs((F - Fexact)[spatial]), axis=-1)) / (4 * PI * BSTAR)),
            'Qabs': float(np.mean(np.abs((Q - Qexact)[spatial])) / (4 * PI * BSTAR / L)),
        }
        errors['I_max'] = float(np.max(np.abs((I - exact)[(slice(None),) + spatial])) / BSTAR)
        errors['per_direction_I'] = (np.mean(np.abs((I - exact)[(slice(None),) + spatial]).reshape(len(n), -1), axis=1) / BSTAR).tolist()
        return errors
