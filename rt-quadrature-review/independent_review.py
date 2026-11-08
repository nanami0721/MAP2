"""Parent review of quadrature selection through normal run and validation entry points."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REVIEW = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "build/step2/validation-python"))
import h5py
import numpy as np


def run(command, log):
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                            env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    log.write_text(result.stdout + result.stderr)
    assert result.returncode == 0, (command, result.returncode, result.stderr)
    return result


def nodes(rule):
    if rule == "GL":
        mu, weight = np.polynomial.legendre.leggauss(4)
        angles = [(2*j+1)*np.pi/8 for j in range(8)]
        rays = [[x, np.sqrt(1-x*x)*np.cos(phi), np.sqrt(1-x*x)*np.sin(phi)]
                for x in mu[::-1] for phi in angles]
        return np.array(rays), np.repeat(weight[::-1], 8)*np.pi/4
    a, b = ((1/3, np.sqrt(7)/3) if rule == "Carlson_A4" else
            (np.sqrt((5-np.sqrt(10))/15), np.sqrt((5+2*np.sqrt(10))/15)))
    rays = [[(b if d == axis else a)*(1 if mask & (1 << d) else -1)
             for d in range(3)] for axis in range(3) for mask in range(8)]
    return np.array(rays), np.full(24, np.pi/6)


rows = []
for dim in (1, 3):
    build = REVIEW / f"build-d{dim}"
    run([str(build / "rt_test")], REVIEW / f"unit-d{dim}.log")
    for selected in ("LSE_S4", "A4", "default", "Carlson_A4", "GL", "custom"):
        label = f"d{dim}-{selected}"
        case = REVIEW / "inputs" / label
        case.mkdir(parents=True, exist_ok=False)
        rays, weights = nodes(selected)
        n = 8
        coordinate = np.r_[0., (np.arange(n)+0.5)/n, 1.]
        vectors = [coordinate if d < dim else [0.] for d in range(3)]
        z, y, x = np.meshgrid(*vectors[::-1], indexing="ij")
        shape = x.shape
        bstar = 5.670374419e-5*6000.**4/np.pi
        # D1 checks exact nonconstant slab transport; D3 checks Planck equilibrium.
        boundary = np.full((len(rays), 1, *shape), bstar if dim == 3 else 0.)
        with h5py.File(case / "medium.h5", "w") as f:
            f["T"] = np.full((1, *shape), 6000.)
            f["chi"] = np.full((1, *shape), 1e-8)
            f["boundary"] = boundary
            if selected == "custom":
                f["angles"], f["weights"] = rays, weights
        quadrature = {} if selected == "default" else {"rule": selected}
        if selected == "GL":
            quadrature["polar"] = 4
        if selected == "custom":
            quadrature["count"] = len(rays)
        config = dict(format="map.rt.input.v1", ndim=dim, shape=[n]*dim,
                      lower_cm=[0.]*dim, upper_cm=[1e8]*dim,
                      medium_h5="medium.h5", quadrature=quadrature)
        (case / "input.json").write_text(json.dumps(config, indent=2)+"\n")
        output = REVIEW / "runs" / label
        process = run([str(ROOT / "scripts/run-rt"), "--ndim", str(dim),
                       "--ncomp", "3", "--binary", str(build / "map_rt"),
                       "--input", str(case / "input.json"), "--run-dir", str(output)],
                      REVIEW / f"run-{label}.log")
        run([str(ROOT / "scripts/validate-rt"), str(output)], REVIEW / f"validate-{label}.log")
        assert ("deprecated" in process.stderr.lower()) == (selected == "A4")
        summary = json.loads((output / "summary.json").read_text())
        canonical = "LSE_S4" if selected in ("A4", "default") else selected
        assert summary["quadrature"]["rule"] == canonical
        assert summary["quadrature"]["requested_rule"] == ("LSE_S4" if selected == "default" else selected)
        with h5py.File(output / "rt.h5") as f:
            assert np.max(np.abs(f["angles"][:]-rays)) < 1e-14
            assert np.max(np.abs(f["weights"][:]-weights)) < 1e-14
            intensity = f["I"][:, 0]
            if dim == 1:
                mu = rays[:, 0, None, None, None]
                distance = np.where(mu > 0, x, 1-x)
                exact = bstar*(-np.expm1(-distance/np.abs(mu)))
                error = np.max(np.abs(intensity[..., 1:-1]-exact[..., 1:-1]))/bstar
            else:
                error = np.max(np.abs(intensity-bstar))/bstar
            assert error < 1e-12, (label, error)
        rows.append(dict(case=label, max_scaled_intensity_error=float(error),
                         quadrature=summary["quadrature"],
                         binary_sha256=summary["binary_sha256"],
                         source_sha256=summary["source_sha256"]))
    for alias in ("A4", "default", "custom"):
        with h5py.File(REVIEW / "runs" / f"d{dim}-LSE_S4" / "rt.h5") as baseline:
            with h5py.File(REVIEW / "runs" / f"d{dim}-{alias}" / "rt.h5") as other:
                for name in baseline:
                    assert np.array_equal(baseline[name][:], other[name][:]), (dim, alias, name)

identity = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(REVIEW / "independent_results.json").write_text(json.dumps(
    dict(status="passed", review_script_sha256=identity, rows=rows,
         alias_default_custom_fields_bitwise_equal=True), indent=2)+"\n")
print("Independent review passed", len(rows), "normal-entry cases")
