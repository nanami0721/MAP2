"""CPU qualification for monotone upstream interpolation and nonlinear seams."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "solver/tools/rt"))
from validate_v2 import load, validate

SCALE = 1e10
PLANCK = 5.670374419e-5 / np.pi
LINEAR = "linear"
HIGH = "limited_quadratic"
PAIR = np.array([[.8, .6, 0.], [-.8, -.6, 0.]])
WEIGHTS = np.full(2, 2*np.pi)
FIELDS = ("I", "F", "Qabs", "Qface", "Qrad")


def static_input(folder, name, shape, axes, chi, source, incident, periodic, bounds):
    dim = len(shape)
    n = tuple(n if p else n+2 for n, p in zip(shape, periodic))
    hdf_shape = (1,)*(4-dim) + n[::-1]
    path = folder / f"{name}.h5"
    with h5py.File(path, "w") as dataset:
        dataset["T"] = np.broadcast_to((np.asarray(source)/PLANCK)**.25, hdf_shape)
        dataset["chi"] = np.broadcast_to(chi, hdf_shape)
        dataset["boundary"] = np.broadcast_to(incident, (len(axes),) + hdf_shape)
        dataset["angles"] = axes
        dataset["weights"] = np.full(len(axes), 4*np.pi/len(axes))
    return dict(format="map.rt.input.v2", ndim=dim, shape=shape, medium_h5=str(path),
                lower_cm=[0.]*dim, upper_cm=bounds, periodic_axes=periodic,
                block_shape=[max(1, n//2) for n in shape], shared_face_heating=True,
                output_intensity=True, quadrature=dict(rule="custom", count=len(axes)))


def execute(folder, name, config, binary, ranks=1, failure=None):
    output = folder / name
    ini = output.with_suffix(".json")
    ini.write_text(json.dumps(config))
    command = ["mpiexec", "-n", str(ranks), binary, "--input", ini, "--run-dir", output]
    with output.with_suffix(".log").open("w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    if failure:
        assert status.returncode != 0 and not (output / "summary.json").exists()
        assert failure in output.with_suffix(".log").read_text()
        return
    status.check_returncode()
    if config["format"] == "map.rt.input.v1":
        with h5py.File(output / "rt.h5") as data:
            return np.squeeze(data["I"][:])
    assert validate(output)["status"] == "pass"
    _, report, fields = load(output)
    return report, fields


def coords(shape, upper, periodic):
    vectors = []
    for n, hi, wrap in zip(shape, upper, periodic):
        x = (np.arange(n)+.5)*hi/n
        vectors.append(x if wrap else np.r_[0., x, hi])
    return np.stack(np.meshgrid(*vectors[::-1], indexing="ij")[::-1], axis=-1)


def compare_fields(a, b, relative=1e-9):
    pairs = [(a[k], b[k]) for k in FIELDS]
    ordered = []
    for mode in (a, b):
        f = mode["faces"]
        index = np.argsort(f["face_id"])
        ordered.append((f["Iface"][:,index], f["Fface"][index]))
    pairs += list(zip(*ordered))
    ratios = []
    for x, y in pairs:
        scale = max(np.max(abs(x)), np.max(abs(y)))
        error = np.max(abs(x-y))
        ratios.append(error/scale if scale else error)
    assert max(ratios) <= relative, ratios
    return max(ratios)


def slab_values(points, opacity, source, directions, extent=1.):
    x, y = points[..., 0], points[..., 1]
    rows = []
    for dx, dy, _ in directions:
        entrance = 0. if dx > 0 else extent
        y_at_entrance = y - dy/dx*x
        pulse = np.exp(-.5*((y_at_entrance-.56)/.045)**2)
        rows.append(source + SCALE*pulse*np.exp(-opacity*abs((x-entrance)/dx)))
    return np.array(rows)


def beam(folder, binary, baseline=None):
    report = {}
    for n in (32, 64, 128):
        shape, domain, periodic = [n, 2*n], [1., 2.], [False, False]
        grid = coords(shape, domain, periodic)
        conf = static_input(folder, f"beam-{n}", shape, PAIR, 0., .2*SCALE,
                            slab_values(grid, 0, 0, PAIR)[:,None,None],
                            periodic, domain)
        report[n] = {}
        for formal, upstream, lane in [(LINEAR, LINEAR, "linear"),
                                        ("bezier2", LINEAR, "formal"),
                                        ("bezier2", HIGH, "both")]:
            options = dict(conf, block_shape=[8,8], formal_scheme=formal, upstream_scheme=upstream)
            manifest, data = execute(folder, f"beam-{n}-{lane}", options, binary, ranks=2)
            xy = data["coordinates_cm"]
            rays = []
            for q, (dx, dy, _) in enumerate(PAIR):
                valid = (xy[:,0] == (1. if dx > 0 else 0.)) & (xy[:,1] > 0) & (xy[:,1] < 2)
                y = xy[valid,1] - dy/dx*xy[valid,0]
                out = data["I"][q,valid]/SCALE
                true = np.exp(-.5*((y-.56)/.045)**2)
                mean = np.average(y, weights=out)
                width = np.sqrt(np.average((y-mean)**2, weights=out))
                rays.append(dict(centroid=mean-.56, broadening=width/.045-1,
                                 l1=np.sum(abs(out-true))/np.sum(true), peak=out.max()))
            assert 0 <= data["I"].min() and data["I"].max() <= SCALE*(1+1e-12)
            assert 0 <= data["faces"]["Iface"].min() and data["faces"]["Iface"].max() <= SCALE*(1+1e-12)
            assert not np.any(data["Qrad"])
            report[n][lane] = rays
            if upstream == HIGH:
                counts = np.array([s["center_upstream_interpolation"] for s in manifest["shards"]]).sum(axis=0)
                assert np.all(counts[:, :3] > 0)
                report[n]["center_fallbacks"] = counts.tolist()
        if n >= 64:
            for low, high in zip(report[n]["formal"], report[n]["both"]):
                assert high["broadening"] <= .8*low["broadening"]
                assert high["l1"] <= .95*low["l1"]
                assert abs(high["centroid"]) <= 2/n
        if n == 32:
            linear = execute(folder, "beam-default", conf, binary)[1]
            explicit = execute(folder, "beam-explicit", dict(conf, formal_scheme=LINEAR,
                                                               upstream_scheme=LINEAR), binary)[1]
            compare_fields(linear, explicit, relative=0)
            if baseline:
                previous = execute(folder, "beam-original", conf, baseline)[1]
                compare_fields(linear, previous, relative=0)
            both = execute(folder, "beam-both-rank1", dict(conf, formal_scheme="bezier2",
                                                         upstream_scheme=HIGH), binary)[1]
            v1 = dict(conf, format="map.rt.input.v1", formal_scheme="bezier2", upstream_scheme=HIGH)
            centers = execute(folder, "beam-both-v1", v1, binary)
            np.testing.assert_allclose(centers.reshape(2,-1), both["I"], atol=SCALE*1e-13, rtol=1e-13)
            v2_summary = folder / "beam-both-rank1" / "summary.json"
            corrupted = folder / "beam-both-corrupted"
            corrupted.mkdir()
            shutil.copy(v2_summary.parent / "input.json", corrupted)
            metadata = json.loads(v2_summary.read_text())
            metadata["upstream_scheme"] = LINEAR
            (corrupted/"summary.json").write_text(json.dumps(metadata))
            try:
                validate(corrupted)
            except ValueError as error:
                assert str(error) == "upstream_scheme metadata/input mismatch"
            else:
                raise AssertionError("modified upstream scheme was accepted")
    return report


def special_beams(folder, binary, d3=None):
    report = {}
    for dim, executable in [(2, binary), (3, d3)]:
        if executable is None:
            continue
        for dominant in range(dim):
            shape = [16]*dim
            extent = [1.]*dim
            periodic = [False]*dim
            xyz = coords(shape, extent, periodic)
            for mode in ("axis", "grazing", "step"):
                axis = np.zeros(3)
                axis[dominant] = 1.
                if mode != "axis":
                    for j in range(dim):
                        if j != dominant:
                            axis[j] = .07 if mode == "grazing" else .42
                axis /= np.linalg.norm(axis)
                rays = np.array([axis, -axis])
                coord = xyz[...,(dominant+1)%dim] - axis[(dominant+1)%dim]/axis[dominant]*xyz[...,dominant]
                signal = np.exp(-.5*((coord-.48)/.035)**2)
                if mode == "step":
                    signal = np.where(coord < .4, 0., .90 + .08*coord.clip(0,1))
                incident = np.broadcast_to(signal*SCALE, (2,)+(1,)*(4-dim)+signal.shape)
                key = f"{dim}d-axis{dominant}-{mode}"
                conf = static_input(folder, key, shape, rays, 0., SCALE*.2, incident,
                                    periodic, extent)
                high_cfg = dict(conf, upstream_scheme=HIGH)
                high = execute(folder, key+"-high", high_cfg, executable)[1]
                assert high["I"].min() >= 0 and high["I"].max() <= SCALE*(1+1e-12)
                assert high["faces"]["Iface"].min() >= 0 and high["faces"]["Iface"].max() <= SCALE*(1+1e-12)
                subblocks = [4]*dim
                subblocks[dominant] = 2
                distributed = execute(folder, key+"-mpi", dict(high_cfg, block_shape=subblocks),
                                      executable, ranks=2)[1]
                parity = compare_fields(high, distributed)
                if mode == "axis":
                    low = execute(folder, key+"-linear", conf, executable)[1]
                    np.testing.assert_allclose(high["I"], low["I"], rtol=0, atol=SCALE*1e-13)
                report[key] = dict(minimum=high["I"].min()/SCALE, peak=high["I"].max()/SCALE,
                                   partition=parity)
    return report


def radiation_slab(folder, binary, extend=False):
    opacity, source = .65, .2*SCALE
    report = {}
    resolutions = (16,32,64,128,256) if extend else (16,32,64)
    for n in resolutions:
        shape, domain, periodic = [n, 2*n], [1., 2.], [False, False]
        grid = coords(shape, domain, periodic)
        conf = static_input(folder, f"heated-{n}", shape, PAIR, opacity, source,
                            slab_values(grid, opacity, source, PAIR)[:,None,None],
                            periodic, domain)
        report[n] = {}
        for mode in (LINEAR, HIGH):
            meta, fields = execute(folder, f"heated-{n}-{mode}",
                                   dict(conf, formal_scheme="bezier2", upstream_scheme=mode), binary, ranks=2)
            centers = fields["coordinates_cm"]
            shared = fields["faces"]["face_position_cm"]
            real_center = fields["material_center_valid"].astype(bool)
            iref = slab_values(centers, opacity, source, PAIR)
            face_ref = slab_values(shared, opacity, source, PAIR)
            flux = np.sum(WEIGHTS[:,None] * PAIR[:,fields["faces"]["face_normal"]] * face_ref, axis=0)
            total = len(centers)
            f = dict(zip(fields["faces"]["face_id"], flux))
            qface = np.array([-n*(f[i]-f[i-1]+f[total+i]-f[total+i-(n+2)])
                              for i in np.flatnonzero(real_center)])
            qabs = opacity*(WEIGHTS @ iref - 4*np.pi*source)
            blend = np.exp(-(opacity/(.1*n))**2)
            qrad = blend*qabs[real_center] + (1-blend)*qface
            normalized = lambda a, b: np.mean(abs(a-b))/abs(b).max()
            cell_area = 1/n**2
            outward = meta["energy"]["outward_boundary_flux"]
            mixed = fields["Qrad"][real_center]
            incidence_scale = meta["energy"]["absolute_boundary_flux"]
            report[n][mode] = dict(
                I=normalized(fields["I"][:,real_center], iref[:,real_center]),
                Iface=normalized(fields["faces"]["Iface"], face_ref),
                Qabs=normalized(fields["Qabs"][real_center], qabs[real_center]),
                Qrad=normalized(fields["Qrad"][real_center], qrad),
                energy=meta["energy"]["relative_residual"],
                mixed_energy=abs(cell_area*mixed.sum()+outward) /
                             (cell_area*abs(mixed).sum()+incidence_scale),
                Qabs_volume_error=(fields["Qabs"][real_center].sum() /
                                  qabs[real_center].sum() - 1),
                boundary_flux_error=outward/(-cell_area*qface.sum())-1,
            )
    (folder/"slab-field-errors.json").write_text(json.dumps(report,indent=2)+"\n")
    for name in ("I", "Iface", "Qrad"):
        assert report[64][HIGH][name] < report[64][LINEAR][name], report
    for lane in (LINEAR, HIGH):
        energies = [report[n][lane]["energy"] for n in (16,32,64)]
        assert energies[0] > energies[1] > energies[2] and energies[-1] < .01, energies
    return report


def dense_ring(source, opacity, step):
    """Whole periodic field, no block or seam geometry. Freeze and solve dense."""
    n = source.shape[0]
    where = np.arange(n*n).reshape(n,n)
    left = np.roll(where, step, axis=1)
    up = np.roll(left, step, axis=0).ravel()
    far = np.roll(left, 2*step, axis=0).ravel()
    right = left.ravel()
    f = .25
    ds = 1/(.8*n)
    depth = .5*(opacity.ravel() + f*opacity.ravel()[right] +
                (1-f)*opacity.ravel()[up])*ds
    att = np.exp(-depth)
    weights, pos = np.polynomial.legendre.leggauss(12)[::-1]
    coord = .5*(pos+1)
    measure = .5*depth[:,None]*weights*np.exp(-depth[:,None]*coord)
    u, d = measure @ coord, measure @ (1-coord)
    b = source.ravel()
    rhs = u*((1-f)*b[up]+f*b[right])+d*b
    current = b.copy()
    identity = np.eye(n*n)
    rows = np.arange(n*n)
    start = np.full(n*n, f)

    def limiter(value):
        a, b, c = value[far], value[up], value[right]
        q = .5*f*(f-1)*a+(1-f*f)*b+.5*f*(1+f)*c
        good = (((b-a > 0)&(c-b > 0)) | ((b-a < 0)&(c-b < 0)))
        good &= (q > np.minimum(b,c))&(q < np.maximum(b,c))
        result = start.copy()
        trial = (q[good]-b[good])/(c[good]-b[good])
        ratio = (b[good]-a[good])/(c[good]-b[good])
        distance = np.minimum(trial/f, (1-trial)/(1-f))
        taper = np.minimum(1., np.minimum(4*np.minimum(ratio, 1/ratio), 2*distance))
        result[good] = f + taper*(trial-f)
        return result

    for iteration in range(160):
        fraction = limiter(current)
        matrix = identity.copy()
        matrix[rows, up] -= att*(1-fraction)
        matrix[rows, right] -= att*fraction
        value = np.linalg.solve(matrix, rhs)
        if np.max(abs(value-current)) <= 1e-13*np.max(abs(value)):
            current = value
            break
        current = value
    fraction = limiter(current)
    max_residual = np.max(abs(current-att*((1-fraction)*current[up]+fraction*current[right])-rhs))
    assert max_residual <= 1e-12*np.max(abs(current)), (iteration, max_residual)
    return current


def periodic_rings(folder, binary):
    n = 8
    x,y = coords([n,n], [1.,1.], [True,True]).transpose(2,0,1)
    source = 1+.13*np.sin(2*np.pi*(x-.43*y))+.11*np.cos(2*np.pi*y)
    opacity_shape = (.75+.3*np.cos(2*np.pi*(x-y)))
    opacity_shape[3,3] = 0
    report = {}
    for scale in (1., 1e-4, 0.):
        opacity = scale*opacity_shape
        config = static_input(folder, f"ring-{scale}", [n,n], PAIR, opacity, source*SCALE,
                              np.zeros((2,1,1,n,n)), [True,True], [1.,1.])
        config.update(block_shape=[4,8], upstream_scheme=HIGH)
        if scale == 0:
            execute(folder, "all-vacuum-periodic", config, binary, ranks=4, failure="periodic_nonunique")
            continue
        exact = np.array([dense_ring(source, opacity, sign) for sign in (1,-1)])
        first = execute(folder, f"ring-{scale}-r1", config, binary)
        mpi = execute(folder, f"ring-{scale}-r4", config, binary, ranks=4)
        parity = compare_fields(first[1], mpi[1])
        error = abs(mpi[1]["I"]/SCALE-exact).max()/abs(exact).max()
        assert error <= 2e-8, (scale,error)
        history = mpi[0]["shards"][0]["periodic_limiter_history"]
        assert all(1 <= len(rows) <= 32 and max(rows[-1][1:]) <= 1e-10 for rows in history)
        report[scale] = dict(intensity_error=error, partition=parity, updates=[len(rows) for rows in history],
                             final_residuals=[rows[-1][1:] for rows in history])
        execute(folder, f"ring-exhausted-{scale}", dict(config, periodic_max_limiter_updates=1),
                binary, ranks=2, failure="periodic_limiter_max_updates")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_rt", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--d3", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--extend-slab", action="store_true")
    parser.add_argument("--suite", choices=("beams", "special_beams", "radiation_slab", "periodic_rings"))
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True)
    binary = args.map_rt.resolve()
    os.environ.setdefault("MAP_DEPENDENCY_ROOT", str(ROOT.parent/"build/step2"))
    operations = [
        ("beams", lambda: beam(folder,binary,args.baseline)),
        ("special_beams", lambda: special_beams(folder,binary,args.d3.resolve() if args.d3 else None)),
        ("radiation_slab", lambda: radiation_slab(folder,binary,args.extend_slab)),
        ("periodic_rings", lambda: periodic_rings(folder,binary)),
    ]
    report = {}
    for name, operation in operations:
        if args.suite and name != args.suite:
            continue
        report[name] = operation()
        (folder/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
