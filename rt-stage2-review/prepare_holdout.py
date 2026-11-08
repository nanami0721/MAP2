"""Freeze parent-owned fixtures before candidate qualification."""
import hashlib
import json
from pathlib import Path

from reference import BSTAR, L, SIGMA, Grid, angles, fourier, h5py, np

HERE = Path(__file__).resolve().parent
cases = []


def add(name, shape, block, periodic, rule="LSE_S4", tau=1., medium="random",
        custom=None, expected="success"):
    cases.append(dict(name=name, shape=shape, block_shape=block, periodic_axes=periodic,
                      rule=rule, tau=tau, medium=medium, directions=custom, expected=expected))


for dimension, shape, block in ((1, [12], [3]), (2, [8, 6], [2, 3]), (3, [6, 4, 4], [3, 2, 2])):
    for rule in ("LSE_S4", "Carlson_A4"):
        add(f"open-D{dimension}-{rule}", shape, block, [False]*dimension, rule)
    add(f"periodic-D{dimension}", shape, block, [True]*dimension, tau=1e-4)
add("mixed-D2-GL", [8, 6], [2, 3], [True, False], "GL", tau=.01)
add("mixed-D3", [6, 4, 4], [3, 2, 2], [True, False, True])
add("periodic-partial-vacuum", [8, 6], [2, 3], [True, True], medium="vacuum_stripe")
add("periodic-vacuum-loop", [8, 6], [2, 3], [True, True], medium="vacuum_stripe",
    custom=[[1., 0., 0.]], expected="periodic_nonunique")
add("mixed-parallel-vacuum-loop", [8, 6], [2, 3], [True, False], medium="vacuum",
    custom=[[1., 0., 0.]], expected="periodic_nonunique")
add("mixed-vacuum-anchored", [8, 6], [2, 3], [True, False], medium="vacuum",
    custom=[[1/np.sqrt(2), 1/np.sqrt(2), 0.]])
add("periodic-vacuum-D3", [4, 4, 4], [2, 2, 2], [True]*3, medium="vacuum",
    expected="periodic_nonunique")
add("periodic-empty-ranks", [1], [1], [True], tau=1e-6, medium="uniform")
add("open-grazing", [8, 6], [2, 3], [False, False],
    custom=[[1e-12, np.sqrt(1-1e-24), 0.]])
add("open-tie-D3", [4]*3, [2]*3, [False]*3,
    custom=[[1/np.sqrt(3)]*3, [-1/np.sqrt(3)]*3])
for tau in (1e-6, 1e-4, 1e-2, 1., 1e2, 1e4):
    add(f"thin-thick-{tau:g}", [8], [2], [True], tau=tau, medium="fourier")

if __name__ == "__main__":
    rng = np.random.default_rng(2026110803)
    folder = HERE / "holdout-inputs"
    folder.mkdir(exist_ok=False)
    for case in cases:
        path = folder / case["name"]
        path.mkdir()
        grid = Grid(case["shape"], case["periodic_axes"])
        rays, weights = angles(case["rule"], custom=case["directions"])
        source = BSTAR*(.9+.2*rng.random(grid.storage_shape))
        chi = case["tau"]/L*(.2+1.6*rng.random(grid.storage_shape))
        if case["medium"] == "uniform":
            source[:] = BSTAR
            chi[:] = case["tau"]/L
        if case["medium"] == "fourier":
            source, _ = fourier(grid, rays[0], case["tau"])
            chi[:] = case["tau"]/L
        if case["medium"] == "vacuum":
            chi[:] = 0
        if case["medium"] == "vacuum_stripe":
            chi[:, 0, :] = 0
        boundary = np.array([BSTAR*(1+.1*np.sum(grid.xyz/L*n, axis=-1)) for n in rays])
        temperature = (source*np.pi/SIGMA)**.25
        with h5py.File(path / "medium.h5", "w") as f:
            f["T"], f["chi"], f["boundary"] = temperature[None], chi[None], boundary[:, None]
            if case["directions"] is not None:
                f["angles"], f["weights"] = rays, weights
        quadrature = ({"rule": "custom", "count": len(rays)} if case["directions"] is not None
                      else {"rule": case["rule"], "polar": 4})
        config = dict(format="map.rt.input.v2", ndim=grid.dim, shape=case["shape"],
                      block_shape=case["block_shape"], periodic_axes=case["periodic_axes"],
                      lower_cm=[0.]*grid.dim, upper_cm=[L]*grid.dim, medium_h5="medium.h5",
                      quadrature=quadrature, packs_per_rank=4, angle_batch_size=4,
                      output_intensity=True, periodic_relative_tolerance=1e-10, periodic_max_matvec=1000)
        (path / "input.json").write_text(json.dumps(config, indent=2)+"\n")
        case["input_sha256"] = hashlib.sha256((path / "input.json").read_bytes()).hexdigest()
        case["medium_sha256"] = hashlib.sha256((path / "medium.h5").read_bytes()).hexdigest()
    plan = dict(seed=2026110803, cases=cases,
                normalizations=dict(I=BSTAR, J=BSTAR, F=4*np.pi*BSTAR, Qabs=4*np.pi*BSTAR/L),
                thresholds=dict(nonperiodic_partition=1e-12, periodic_partition=1e-9,
                                dense_I=1e-8, full_moments=1e-12),
                partition_variants=[dict(ranks=1, packs=1, batch=1),
                                    dict(ranks=2, packs=2, batch=3),
                                    dict(ranks=4, packs=4, batch=8),
                                    dict(ranks=4, packs=1, batch=24)],
                process_timeout_seconds=180)
    (HERE / "HOLDOUT_PLAN.json").write_text(json.dumps(plan, indent=2)+"\n")
    print("Frozen", len(cases), "independent holdout fixtures")
