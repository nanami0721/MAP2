#!/usr/bin/env python3
"""Generate the fixed15 nonideal Helmholtz table using CPU worker processes.

Every direct state is retained before interpolation construction. Mathematical
source values outside the physical mask may support derivatives at a boundary;
they are never exposed as valid online states. Publication never overwrites.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import h5py
import numpy as np

from nonideal_chemistry import Model
from nonideal_thermodynamics import direct_thermo, domain_controls
from potential_format import finish_jets, publish_table

SOLVER = Path(__file__).resolve().parents[2]
MODEL = None
BITS = {
    name: 1 << i
    for i, name in enumerate(
        [
            "equilibrium_failure",
            "electron_virial",
            "Coulomb_DH_branch",
            "neutral_volume",
            "molecular_negative_ion_proxy_volume",
            "equilibrium_residual",
            "thermal_stability",
            "composition_stability",
            "nonfinite",
            "reference_budget",
            "interpolation_budget",
            "derivative_support",
        ]
    )
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_model(bundle_path):
    model = Model()
    bundle = json.loads(Path(bundle_path).read_text())
    arrays = dict(
        element=model.el.astype("<i8"),
        stage=model.stage.astype("<i8"),
        charge=model.z.astype("<f8"),
        energy_erg=model.E.astype("<f8"),
        statistical_weight=model.g.astype("<f8"),
        mass_g=model.mass.astype("<f8"),
        neutral_radius_a0=model.r.astype("<f8"),
        bound_radius3_a03=model.c.astype("<f8"),
    )
    for name, array in arrays.items():
        if (
            hashlib.sha256(array.tobytes()).hexdigest()
            != bundle["microstate_arrays_sha256"][name]
        ):
            raise ValueError("frozen microstate definition mismatch: " + name)
    for name, expected in bundle["source_files"].items():
        if digest(SOLVER / name) != expected:
            raise ValueError("frozen raw atomic source mismatch: " + name)
    for name in ["Hminus", "H2", "H2plus"]:
        if bundle["molecules"][name] != model.data[name]:
            raise ValueError("frozen molecular source mismatch: " + name)
    return model, bundle


def initialize_worker(bundle_path):
    global MODEL
    MODEL, _ = frozen_model(bundle_path)


def evaluate_node(task):
    index, i, j, x, y = task
    rho, temperature = math.exp(x), math.exp(y)
    try:
        state = direct_thermo(MODEL, rho, temperature)
        control = domain_controls(MODEL, state)
        result = MODEL.public(state)
        flags = sum(BITS[name] for name in control["reasons"])
        return dict(
            index=index,
            i=i,
            j=j,
            rho=rho,
            T=temperature,
            status="solved",
            result=result,
            controls=control,
            flags=flags,
        )
    except Exception as error:
        return dict(
            index=index,
            i=i,
            j=j,
            rho=rho,
            T=temperature,
            status="failed",
            error=repr(error),
            flags=BITS["equilibrium_failure"],
        )


def temperature_axis(count, bundle):
    axis = list(np.linspace(math.log(1500), math.log(1e7), count))
    spacing = (axis[-1] - axis[0]) / (count - 1)
    protected = set()
    knots = sorted(
        set(
            value
            for name in ["H2", "H2plus"]
            for value in bundle["molecules"][name]["partition"].get(
                "log_temperature", []
            )
        )
    )
    for knot in knots:
        nearest = min(range(len(axis)), key=lambda i: abs(axis[i] - knot))
        if abs(axis[nearest] - knot) < 1e-12:
            protected.add(nearest)
        elif nearest not in protected and abs(axis[nearest] - knot) < 0.2 * spacing:
            axis[nearest] = knot
            protected.add(nearest)
        else:
            axis.append(knot)
            protected.add(len(axis) - 1)
    return np.array(sorted(axis))


def finite_extension(values, finite):
    """Fill failed mathematical nodes only for finite storage/jet support.

    The original node remains invalid. Cells whose derivative stencil depends
    on a failed node are separately invalidated below, so this fill cannot be
    presented as accepted physical data.
    """
    result = values.copy()
    for i in range(result.shape[0]):
        good = np.flatnonzero(finite[i])
        if len(good):
            result[i] = np.interp(np.arange(result.shape[1]), good, result[i, good])
    for j in range(result.shape[1]):
        good = np.flatnonzero(np.isfinite(result[:, j]))
        if len(good):
            result[:, j] = np.interp(np.arange(result.shape[0]), good, result[good, j])
    return np.nan_to_num(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=SOLVER / "data/eos/solar-nonideal-microphysics-v3.json",
    )
    parser.add_argument(
        "--composition",
        type=Path,
        default=SOLVER / "data/eos/solar-nonideal-composition-v1.json",
    )
    parser.add_argument("--rho-nodes", type=int, default=65)
    parser.add_argument("--T-nodes", type=int, default=257)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".nodes.jsonl.gz").exists():
        raise ValueError("output or raw states exist; select a new version")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model, bundle = frozen_model(args.bundle)
    sources = {
        name: digest(Path(__file__).with_name(name))
        for name in [
            "nonideal_chemistry.py",
            "nonideal_thermodynamics.py",
            "potential_format.py",
            "generate_free_energy.py",
            "chemistry.py",
        ]
    }
    identity = dict(
        atomic_sha256=digest(args.bundle),
        abundance_sha256=digest(args.composition),
        energy_zero=bundle["energy_zero"],
    )
    if identity["abundance_sha256"] != bundle["abundance_sha256"]:
        raise ValueError("frozen abundance identity mismatch")
    cache_identity = hashlib.sha256(
        json.dumps(dict(sources=sources, identity=identity), sort_keys=True).encode()
    ).hexdigest()
    x = np.linspace(math.log(1e-18), math.log(1e-4), args.rho_nodes)
    y = temperature_axis(args.T_nodes, bundle)
    plan = dict(
        rho_nodes=len(x),
        temperature_nodes=len(y),
        state_count=len(x) * len(y),
        workers=args.workers,
        axes=dict(logrho=x.tolist(), logT=y.tolist()),
        identity=identity,
        sources=sources,
        cache_identity=cache_identity,
        strategy="tensor log axes; molecular source knots inserted/replaced; refine only after cell validation",
        stencil="boundary/source-node legal second-order one-sided, otherwise centered",
        output=str(args.output),
        mask_reason_bits=BITS,
    )
    plan_path = args.output.with_suffix(".generation-plan.json")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in plan.items()
                if key not in ["axes", "sources"]
            },
            indent=2,
        ),
        flush=True,
    )
    cached = {}
    if args.cache:
        cache_manifest = json.loads(
            args.cache.with_suffix(".manifest.json").read_text()
        )
        if cache_manifest["cache_identity"] != cache_identity:
            raise ValueError("cache source/physics identity mismatch")
        with gzip.open(args.cache.with_suffix(".nodes.jsonl.gz"), "rt") as stream:
            for line in stream:
                row = json.loads(line)
                cached[(float(row["rho"]).hex(), float(row["T"]).hex())] = row
    tasks, records = [], [None] * (len(x) * len(y))
    for i, xx in enumerate(x):
        for j, yy in enumerate(y):
            index = i * len(y) + j
            key = (math.exp(xx).hex(), math.exp(yy).hex())
            if key in cached:
                records[index] = dict(cached[key], index=index, i=i, j=j)
            else:
                tasks.append((index, i, j, float(xx), float(yy)))
    start = time.time()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize_worker,
        initargs=(str(args.bundle),),
    ) as pool:
        for completed, row in enumerate(pool.map(evaluate_node, tasks, chunksize=4), 1):
            records[row["index"]] = row
            if completed % 256 == 0:
                print(
                    f"solved {completed}/{len(tasks)} elapsed={time.time()-start:.3f}s",
                    flush=True,
                )
    raw_path = args.output.with_suffix(".nodes.jsonl.gz")
    with gzip.open(raw_path, "xt") as raw:
        for row in records:
            raw.write(json.dumps(row, allow_nan=False) + "\n")
    potential = np.full((len(x), len(y), 3, 3), np.nan)
    electrons = np.full((len(x), len(y), 4), np.nan)
    reasons = np.zeros((len(x), len(y)), dtype=np.uint16)
    finite = np.zeros((len(x), len(y)), dtype=bool)
    for row in records:
        i, j = row["i"], row["j"]
        reasons[i, j] = row["flags"]
        if row["status"] != "solved":
            continue
        q = row["result"]
        rho, T = row["rho"], row["T"]
        fx, fy = q["p"] / rho, q["f"] - q["e"]
        potential[i, j, 0, 0] = q["f"]
        potential[i, j, 1, 0] = fx
        potential[i, j, 0, 1] = fy
        potential[i, j, 2, 0] = q["derivatives"]["p_rho"] - fx
        potential[i, j, 1, 1] = q["derivatives"]["p_T"] * T / rho
        potential[i, j, 0, 2] = fy - T * q["cv"]
        electrons[i, j, 0] = math.log(q["ne"])
        electrons[i, j, 1] = q["ne_T"] * T / q["ne"]
        electrons[i, j, 2] = q["ne_rho"] * rho / q["ne"]
        finite[i, j] = True
    # Preserve the real values wherever solved, even when physical controls mask
    # the node. Failed numerical nodes cannot support a nearby valid cell.
    for a, b in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]:
        potential[:, :, a, b] = finite_extension(potential[:, :, a, b], finite)
    for field in range(3):
        electrons[:, :, field] = finite_extension(electrons[:, :, field], finite)
    for i in range(len(x)):
        for j in range(len(y)):
            if (
                not finite[max(0, i - 3) : min(len(x), i + 4), j].all()
                or not finite[i, max(0, j - 3) : min(len(y), j + 4)].all()
            ):
                reasons[i, j] |= BITS["derivative_support"]
    finish_jets(x, y, potential, electrons)
    valid = reasons == 0
    metadata = dict(
        format="map_solar_helmholtz_biquintic_hdf5_v1",
        model=bundle["model"],
        coordinates="natural_log_rho_T",
        units=dict(
            density="g cm^-3",
            temperature="K",
            specific_free_energy="erg g^-1",
            electron_density="cm^-3",
        ),
        identity=identity,
        shape=[len(x), len(y)],
        source_files=sources,
        microphysics_bundle=args.bundle.name,
        composition_bundle=args.composition.name,
        cache_identity=cache_identity,
        mask_reason_bits=BITS,
        domain=dict(
            status="candidate_domain_controls; interpolation/reference qualification pending",
            controls=bundle["domain"],
            proxy=bundle["parameters"]["Hminus_size_proxy"],
            reference="FreeEOS3 EOS1 native no-radiation ifmodified=11",
        ),
        generator=dict(
            python=sys.version,
            numpy=np.__version__,
            h5py=h5py.__version__,
            platform=platform.platform(),
            workers=args.workers,
        ),
        potential_representation="C2 biquintic shared node jets",
        electron_representation="C1 bicubic log-ne with implicit-equilibrium first derivatives",
    )
    sha = publish_table(
        args.output, metadata, x, y, potential, electrons, valid, reasons
    )
    summary = dict(
        status="generated_candidate_not_yet_qualified",
        output_sha256=sha,
        bytes=args.output.stat().st_size,
        shape=[len(x), len(y)],
        nodes=len(records),
        solved=sum(r["status"] == "solved" for r in records),
        physically_valid_nodes=int(valid.sum()),
        physical_reason_counts={
            name: int(np.count_nonzero(reasons & bit)) for name, bit in BITS.items()
        },
        seconds=time.time() - start,
        cache_identity=cache_identity,
        identity=identity,
        sources=sources,
        raw_nodes_sha256=digest(raw_path),
        reused_states=len(records) - len(tasks),
    )
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
