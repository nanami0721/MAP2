"""Exercise the Stage 4A.1 static CPU short-characteristics paths."""
import argparse
from decimal import Decimal, localcontext
import json
import math
import os
import shutil
from pathlib import Path
import subprocess

import h5py
import numpy as np


ANGLES = np.array([[.8, .6, 0.], [-.6, .8, 0.]])
WEIGHTS = np.full(2, 2 * np.pi)
PLANCK = 5.670374419e-5 / np.pi
SCALE = 1e10
NAMES = ("I", "J", "F", "Qabs", "Iface", "Fface", "Qface", "Qrad")


def run(command, **options):
    return subprocess.run(command, check=True, text=True, timeout=90, **options)


def coefficient_checks(binary):
    depths = np.unique(np.r_[0., np.geomspace(1e-14, 1e6, 241),
                             .99, 1., np.nextafter(1., 2.), 1.01])
    command = ["mpiexec", "-n", "1", binary, "--bezier-coefficients"]
    rows = np.loadtxt(run(command, input="".join(f"{v:.17g}\n" for v in depths),
                          capture_output=True).stdout.splitlines())
    normalized = abs(rows[:, 1:].sum(axis=1) - 1).max()
    assert normalized <= 5e-15
    np.testing.assert_array_equal(rows[0], [0., 1., 0., 0., 0.])
    limit = rows[-1, 1:]
    assert limit[0] == 0 and 0 < 1 - limit[-1] < 2.1e-6
    error = 0.
    with localcontext() as context:
        context.prec = 80
        for depth, attenuation, upstream, control, downstream in rows[1:]:
            # Exact antiderivatives of exp(-t*x) times the three polynomials,
            # evaluated at both ends at 80 decimal digits.
            t = Decimal(float(depth))
            e = (-t).exp()
            u = (2 - (t*t + 2*t + 2)*e) / t**2
            c = 2 * (t - 2 + (t + 2)*e) / t**2
            d = (t*t - 2*t + 2 - 2*e) / t**2
            assert min(attenuation, upstream, control, downstream) >= 0
            expected = np.array([float(e), float(u), float(c), float(d)])
            actual = np.array([attenuation, upstream, control, downstream])
            valid = expected > np.finfo(float).tiny
            error = max(error, np.max(abs(actual[valid] / expected[valid] - 1)))
    assert error <= 5e-13
    return dict(points=len(rows), max_relative=error, normalization=normalized)


def tau(x, holdout=False):
    return .7*x + .45*x*x + .2*x*x*x + (.03*x**4 if holdout else 0)


def chi(x, holdout=False):
    return .7 + .9*x + .6*x*x + (.12*x**3 if holdout else 0)


def source(x, holdout=False):
    t = tau(x, holdout)
    return SCALE * (1.1 + .7*t + .45*t*t + (.3*t**3 + .08*t**4 if holdout else 0))


def rays(x, holdout=False, projections=None):
    """Integrate chi*B against exp(-Delta tau) directly in geometric space."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    bands = []
    if projections is None:
        projections = ANGLES[:, 0]
    for direction, boundary, incoming in zip(projections, (0, 1), (.4, 2.4)):
        delta = abs(x - boundary)
        points = boundary + (x[:, None] - boundary) * (.5 * (nodes + 1))
        optical = abs(tau(x, holdout)[:, None] - tau(points, holdout)) / abs(direction)
        local = np.exp(-optical) * chi(points, holdout) * source(points, holdout)
        integral = (.5 * delta / abs(direction)) * (local @ weights)
        bands.append(SCALE * incoming * np.exp(-abs(tau(x, holdout) - tau(boundary, holdout)) /
                                               abs(direction)) + integral)
    return np.array(bands)


def fixture(folder, n, kind):
    periodic = kind in ("equilibrium", "periodic")
    centers = (np.arange(n) + .5) / n
    x = centers if periodic else np.r_[0., centers, 1.]
    b = source(x, kind == "holdout")
    c = chi(x, kind == "holdout")
    boundary = SCALE * np.array([.4, 2.4])
    if kind == "vacuum":
        c.fill(0.)
    if kind == "thick":
        b.fill(SCALE)
        c.fill(1e10)
    if kind == "jump":
        b = SCALE * np.where(x < .32, .2, 3.)
        c = np.where(x < .55, 0., 50.)
    if kind == "equilibrium":
        b.fill(SCALE)
        c = .7 + .4 * np.cos(2*np.pi*x)
        boundary[:] = SCALE
    if kind == "periodic":
        b = SCALE * (1.5 + .4 * np.sin(2*np.pi*x))
        c = .8 + .45 * np.cos(2*np.pi*x + .13)
    path = folder / f"{kind}-{n}.h5"
    with h5py.File(path, "w") as output:
        output["T"] = ((b / PLANCK)**.25).reshape(1, 1, 1, -1)
        output["chi"] = c.reshape(1, 1, 1, -1)
        output["boundary"] = np.broadcast_to(boundary[:, None, None, None, None],
                                             (2, 1, 1, 1, len(x)))
        output["angles"] = ANGLES
        output["weights"] = WEIGHTS
    return path, periodic


def read_shards(folder):
    report = json.loads((folder / "summary.json").read_text())
    node_keys, face_keys = [], []
    values = {name: [] for name in NAMES}
    for entry in report["shards"]:
        with h5py.File(folder / entry["file"]) as shard:
            node_keys.append(shard["global_node_ids"][:])
            face_keys.append(shard["face_id"][:])
            for name in values:
                values[name].append(shard[name][:])
    nodes = np.concatenate(node_keys)
    faces = np.concatenate(face_keys)
    assert len(nodes) == len(np.unique(nodes)) and len(faces) == len(np.unique(faces))
    node_order = np.argsort(nodes)
    face_order = np.argsort(faces)
    for name, pieces in values.items():
        axis = int(name in ("I", "Iface"))
        order = face_order if name in ("Iface", "Fface") else node_order
        values[name] = np.take(np.concatenate(pieces, axis=axis), order, axis=axis)
    assert max(abs(report["energy"]["Qdiv_flux_residual"]) / SCALE, 0.) < 1e-12
    return values


def run_static(folder, binary, n, medium, periodic, scheme,
               ranks=1, version=2, tag="", block_size=8):
    name = f"{medium.stem}-{scheme or 'default'}-r{ranks}-v{version}{tag}"
    output = folder / name
    config = dict(format=f"map.rt.input.v{version}", ndim=1, shape=[n],
                  lower_cm=[0.], upper_cm=[1.], medium_h5=str(medium),
                  quadrature=dict(rule="custom", count=len(ANGLES)))
    if version == 2:
        config.update(block_shape=[min(n, block_size)], periodic_axes=[periodic],
                      shared_face_heating=True)
    if scheme:
        config["formal_scheme"] = scheme
    input_path = output.with_suffix(".json")
    input_path.write_text(json.dumps(config))
    with output.with_suffix(".log").open("w") as log:
        run(["mpiexec", "-n", str(ranks), binary, "--input", input_path,
             "--run-dir", output], stdout=log, stderr=subprocess.STDOUT)
    if version == 1:
        with h5py.File(output / "rt.h5") as data:
            return {key: np.squeeze(data[key][:]) for key in ("I", "J", "F", "Qabs")}
    return read_shards(output)


def stratification(folder, binary, holdout=False):
    errors = {"linear": [], "bezier2": []}
    for n in (16, 32, 64, 128):
        medium, periodic = fixture(folder, n, "holdout" if holdout else "stratified")
        x = (np.arange(n) + .5) / n
        exact_i = rays(x, holdout)
        exact_iface = rays(np.linspace(0., 1., n+1), holdout)
        exact_flux = (WEIGHTS * ANGLES[:, 0]) @ exact_iface
        exact_abs = chi(x, holdout) * (WEIGHTS @ exact_i - 4*np.pi * source(x, holdout))
        exact_face = -n * np.diff(exact_flux)
        blend = np.exp(-(chi(x, holdout) / (.1*n))**2)
        exact_rad = blend * exact_abs + (1-blend) * exact_face
        truth = dict(I=exact_i, Fface=exact_flux, Qabs=exact_abs, Qrad=exact_rad)
        for q in range(len(ANGLES)):
            truth[f"I_ray{q}"] = exact_i[q]
            truth[f"Iface_ray{q}"] = exact_iface[q]
        for scheme in errors:
            got = run_static(folder, binary, n, medium, periodic, scheme)
            numerical = dict(I=got["I"][:, 1:-1], Fface=got["Fface"],
                             Qabs=got["Qabs"][1:-1], Qrad=got["Qrad"][1:-1])
            for q in range(len(ANGLES)):
                numerical[f"I_ray{q}"] = numerical["I"][q]
                numerical[f"Iface_ray{q}"] = got["Iface"][q]
            errors[scheme].append({
                key: np.mean(abs(numerical[key]-reference)) / abs(reference).max()
                for key, reference in truth.items()})
    ratios = {key: errors["bezier2"][-1][key] / errors["linear"][-1][key] for key in truth}
    order = {key: math.log2(errors["bezier2"][-2][key] / errors["bezier2"][-1][key])
             for key in truth}
    return dict(errors=errors, fine_bezier_to_linear_ratio=ratios, last_order=order)


def compatibility(folder, binary, baseline):
    n = 16
    medium, periodic = fixture(folder, n, "stratified")
    default = run_static(folder, binary, n, medium, periodic, None, tag="-parity")
    explicit = run_static(folder, binary, n, medium, periodic, "linear", tag="-parity")
    for name in NAMES:
        np.testing.assert_array_equal(default[name], explicit[name])
    if baseline:
        previous = run_static(folder, baseline, n, medium, periodic, None, tag="-baseline")
        for name in NAMES:
            np.testing.assert_array_equal(default[name], previous[name])
    v1 = run_static(folder, binary, n, medium, periodic, "bezier2", version=1)
    if baseline:
        run_static(folder, baseline, n, medium, periodic, None, version=1, tag="-baseline")
    v2 = run_static(folder, binary, n, medium, periodic, "bezier2", tag="-parity")
    np.testing.assert_allclose(v1["I"], v2["I"], rtol=2e-15)
    distributed = {}
    for mode in ("stratified", "equilibrium", "periodic", "vacuum", "thick", "jump"):
        medium, periodic = fixture(folder, n, mode)
        one = run_static(folder, binary, n, medium, periodic, "bezier2", tag="-coverage")
        two = run_static(folder, binary, n, medium, periodic, "bezier2", ranks=2,
                         block_size=4, tag="-coverage")
        eps = {key: abs(one[key] - two[key]).max() /
               max(abs(one[key]).max(), SCALE) for key in NAMES}
        assert max(eps.values()) <= 1e-12, (mode, eps)
        distributed[mode] = eps
        for key in ("I", "Iface"):
            assert np.all(np.isfinite(one[key])) and one[key].min() >= 0, (mode, key)
            if mode == "vacuum":
                expected = np.broadcast_to(SCALE * np.array([.4, 2.4])[:, None],
                                           one[key].shape)
                np.testing.assert_array_equal(one[key], expected)
            if mode == "equilibrium":
                np.testing.assert_allclose(one[key], SCALE, rtol=2e-10)
            if mode == "thick":
                valid = one[key][:, 1:-1]
                np.testing.assert_allclose(valid, SCALE, rtol=2e-14)
            if mode == "jump":
                assert one[key].max() <= 3 * SCALE * (1 + 2e-14)
    return dict(linear_exact=True, baseline_compared=bool(baseline),
                v1_v2_center_parity=True, partition=distributed)


def validator_metadata(folder, baseline):
    root = Path(__file__).resolve().parents[3]
    validator = root / "scripts/validate-rt"
    for version, suffix in ((1, ""), (2, "-parity")):
        original = folder / f"stratified-16-bezier2-r1-v{version}{suffix}"
        result = json.loads(run([validator, original], capture_output=True).stdout)
        assert result["checks"]["formal_scheme_metadata"]
        if baseline:
            legacy = folder / f"stratified-16-default-r1-v{version}-baseline"
            result = json.loads(run([validator, legacy], capture_output=True).stdout)
            assert result["checks"]["formal_scheme_metadata"]
        corrupt = folder / f"tampered-v{version}"
        corrupt.mkdir()
        shutil.copy(original / "input.json", corrupt)
        if version == 1:
            os.link(original / "rt.h5", corrupt / "rt.h5")
        summary = json.loads((original / "summary.json").read_text())
        for claimed in (None, "linear", "unrecognized"):
            if claimed is None:
                summary.pop("formal_scheme")
            else:
                summary["formal_scheme"] = claimed
            (corrupt / "summary.json").write_text(json.dumps(summary))
            bad = subprocess.run([validator, corrupt], capture_output=True, text=True, timeout=15)
            assert bad.returncode != 0 and "formal_scheme metadata/input mismatch" in bad.stdout
    return {"both_formats": True, "legacy_checked": bool(baseline), "tampering_rejected": True}


def multidimensional(folder, binaries):
    results = {}
    root = Path(__file__).resolve().parents[3]
    for binary, dimensions in binaries:
        for normal in range(dimensions):
            for periodic_transverse in (False, True):
                name = f"d{dimensions}-axis{normal}-periodic{int(periodic_transverse)}"
                shape = [1] * dimensions
                shape[normal] = 16
                periodic = [periodic_transverse and d != normal for d in range(dimensions)]
                n = [shape[d] if periodic[d] else shape[d] + 2 for d in range(dimensions)]
                h5_shape = [1] * (4 - dimensions) + n[::-1]
                x = np.r_[0., (np.arange(16) + .5) / 16, 1.]
                index = [1] * len(h5_shape)
                index[-normal-1] = len(x)
                b = np.broadcast_to(source(x).reshape(index), h5_shape)
                c = np.broadcast_to(chi(x).reshape(index), h5_shape)
                angles = np.zeros((2, 3))
                angles[:, normal] = (1., -1.)
                if periodic_transverse:
                    angles[:, :dimensions] = .3
                    angles[:, normal] = (.8, -.8)
                    angles /= np.linalg.norm(angles, axis=1)[:, None]
                medium = folder / (name + ".h5")
                with h5py.File(medium, "w") as out:
                    out["T"] = (b / PLANCK)**.25
                    out["chi"] = c
                    incoming = SCALE * np.array([.4, 2.4]).reshape(2, *([1] * len(h5_shape)))
                    out["boundary"] = np.broadcast_to(incoming, [2] + h5_shape)
                    out["angles"] = angles
                    out["weights"] = WEIGHTS
                config = dict(format="map.rt.input.v2", ndim=dimensions, shape=shape,
                              lower_cm=[0.]*dimensions, upper_cm=[1.]*dimensions,
                              medium_h5=str(medium), periodic_axes=periodic,
                              quadrature=dict(rule="custom", count=2), shared_face_heating=True)
                cases = {}
                for mode, ranks, width in (("linear", 1, 16), ("bezier2", 1, 16),
                                           ("bezier2", 2, 1)):
                    blocks = [1] * dimensions
                    blocks[normal] = width
                    config.update(block_shape=blocks, formal_scheme=mode)
                    output = folder / f"{name}-{mode}-r{ranks}"
                    ini = output.with_suffix(".json")
                    ini.write_text(json.dumps(config))
                    with output.with_suffix(".log").open("w") as log:
                        run(["mpiexec", "-n", str(ranks), binary, "--input", ini,
                             "--run-dir", output], stdout=log, stderr=subprocess.STDOUT)
                    report = json.loads(run([root / "scripts/validate-rt", output],
                                            capture_output=True).stdout)
                    assert report["status"] == "pass"
                    cases[mode, ranks] = read_shards(output)
                one, two = cases["bezier2", 1], cases["bezier2", 2]
                rel = max(abs(one[k] - two[k]).max() / max(SCALE, abs(one[k]).max())
                          for k in NAMES)
                assert rel <= 1e-12, (name, rel)

                # In this slab each transverse axis has one physical center.
                # Sorted face IDs group by normal, with 17 faces along the
                # stratified axis and 32 on each nonperiodic transverse axis.
                before = sum(16 if periodic[d] else 32 for d in range(normal))
                segment = slice(before, before + 17)
                expected = rays(np.linspace(0., 1., 17), projections=angles[:, normal])
                error = {}
                for mode in ("linear", "bezier2"):
                    measured = cases[mode, 1]["Iface"][:, segment]
                    error[mode] = np.mean(abs(measured-expected), axis=1) / abs(expected).max(axis=1)
                assert np.all(error["bezier2"] < .5 * error["linear"]), (name, error)
                results[name] = dict(partition_max=rel, ray_error_ratios=(
                    error["bezier2"] / error["linear"]).tolist())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_rt", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--d2", type=Path)
    parser.add_argument("--d3", type=Path)
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True)
    binary = args.map_rt.resolve()
    os.environ.setdefault("MAP_DEPENDENCY_ROOT",
                          str(Path(__file__).resolve().parents[4] / "build/step2"))
    report = dict(coefficients=coefficient_checks(binary),
                  stratification=stratification(folder, binary),
                  nonquadratic_holdout=stratification(folder, binary, holdout=True),
                  compatibility=compatibility(folder, binary, args.baseline),
                  validator_metadata=validator_metadata(folder, args.baseline))
    binaries = [(p.resolve(), dim) for p, dim in ((args.d2, 2), (args.d3, 3)) if p]
    if binaries:
        report["multidimensional"] = multidimensional(folder, binaries)
    summary = json.dumps(report, indent=2) + "\n"
    (folder / "metrics.json").write_text(summary)
    print(summary, end="")
    exact = report["stratification"]
    for field in ("I", "Qabs"):
        assert max(error[field] for error in exact["errors"]["bezier2"]) <= 1e-13
    ratios = exact["fine_bezier_to_linear_ratio"]
    order = exact["last_order"]
    assert ratios["Fface"] < .5 and order["Fface"] >= 2.3
    assert ratios["Qrad"] < 1 and order["Qrad"] >= 2.0
    holdout = report["nonquadratic_holdout"]
    ratios, order = holdout["fine_bezier_to_linear_ratio"], holdout["last_order"]
    for field in ("I", "I_ray0", "I_ray1", "Iface_ray0", "Iface_ray1", "Fface", "Qabs"):
        assert ratios[field] < .5 and order[field] >= 2.3, (field, ratios[field], order[field])
    assert ratios["Qrad"] < 1 and order["Qrad"] >= 2.0


if __name__ == "__main__":
    main()
