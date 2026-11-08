#!/usr/bin/env python3
"""Direct off-axis five-point cell qualification; immutable raw results and summary."""

import argparse, gzip, hashlib, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(ROOT.parent / "scripts"),
]
from generate_free_energy import frozen_model
from nonideal_thermodynamics import direct_thermo, domain_controls
from free_energy_reference import FreeEnergyReference, stream_sha

MODEL = None
FIELDS = ("p", "e", "ne", "cv", "cs2")


def initialize(bundle):
    global MODEL
    MODEL, _ = frozen_model(bundle)


def evaluate(task):
    index, i, j, kind, rho, T, interpolated = task
    row = dict(
        index=index, i=i, j=j, point=kind, rho=rho, T=T, interpolated=interpolated
    )
    try:
        q = direct_thermo(MODEL, rho, T)
        row.update(
            status="solved",
            direct={k: float(q[k]) for k in FIELDS},
            relative_error={k: abs(interpolated[k] / q[k] - 1) for k in FIELDS},
            controls=domain_controls(MODEL, q),
            residuals={
                k: q[k]
                for k in [
                    "element_residual",
                    "charge_residual",
                    "chemical_macro_reaction_residual",
                    "moment_residual",
                ]
            },
            initialization=q["initialization"],
        )
    except Exception as e:
        row.update(status="failed", error=repr(e))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-cells", type=int, default=0)
    parser.add_argument("--random-interiors", action="store_true")
    parser.add_argument("--seed", type=int, default=2026110807)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    raw = args.output.with_suffix(".raw.jsonl.gz")
    summary = args.output.with_suffix(".json")
    if raw.exists() or summary.exists():
        raise ValueError("output exists")
    table = FreeEnergyReference(args.table, stream_sha(args.table))
    cells = np.argwhere(table.cells)
    total_cells = len(cells)
    if args.sample_cells and args.sample_cells < len(cells):
        cells = cells[
            np.random.default_rng(args.seed).choice(
                len(cells), args.sample_cells, replace=False
            )
        ]
    gauss = [(1 - 1 / math.sqrt(3)) / 2, (1 + 1 / math.sqrt(3)) / 2]
    points = [(a, b) for a in gauss for b in gauss] + [(0.5, 0.5)]
    tasks = []
    interior_rng = np.random.default_rng(args.seed + 1)
    for i, j in cells:
        if args.random_interiors:
            points = interior_rng.uniform(0, 1, size=(5, 2))
        xs = np.array(
            [table.x[i] + a * (table.x[i + 1] - table.x[i]) for a, b in points]
        )
        ys = np.array(
            [table.y[j] + b * (table.y[j + 1] - table.y[j]) for a, b in points]
        )
        rho = np.exp(xs)
        temperature = np.exp(ys)
        try:
            values = table._evaluate(rho, ys)
        except Exception as error:
            # Preserve a polynomial stability failure rather than hiding a bad cell.
            tasks.extend(
                [
                    (
                        len(tasks) + k,
                        int(i),
                        int(j),
                        k,
                        float(rho[k]),
                        float(temperature[k]),
                        {"interpolation_error": repr(error)},
                    )
                    for k in range(5)
                ]
            )
            continue
        for k in range(5):
            tasks.append(
                (
                    len(tasks),
                    int(i),
                    int(j),
                    k,
                    float(rho[k]),
                    float(temperature[k]),
                    {f: float(values[f][k]) for f in FIELDS},
                )
            )
    start = time.time()
    maximum = {f: dict(error=0.0) for f in FIELDS}
    failures = 0
    domain = 0
    bad = 0
    limits = dict(p=0.001, e=0.001, ne=0.001, cv=0.003, cs2=0.003)
    bundle = ROOT / "data/eos/solar-nonideal-microphysics-v3.json"
    with gzip.open(raw, "xt") as output, ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize, initargs=(str(bundle),)
    ) as pool:
        for n, row in enumerate(pool.map(evaluate, tasks, chunksize=4), 1):
            output.write(json.dumps(row, allow_nan=False) + "\n")
            if row["status"] != "solved":
                failures += 1
            else:
                domain += bool(row["controls"]["reasons"])
                bad += any(row["relative_error"][f] > limits[f] for f in FIELDS)
                for f in FIELDS:
                    if row["relative_error"][f] > maximum[f]["error"]:
                        maximum[f] = dict(
                            error=row["relative_error"][f],
                            index=row["index"],
                            rho=row["rho"],
                            T=row["T"],
                            i=row["i"],
                            j=row["j"],
                        )
            if n % 1024 == 0:
                print(f"{n}/{len(tasks)} elapsed={time.time()-start:.2f}s", flush=True)
    result = dict(
        status="passed" if not (failures or domain or bad) else "failed",
        formal_all_cells=not args.sample_cells and not args.random_interiors,
        total_valid_cells=total_cells,
        tested_cells=len(cells),
        points=len(tasks),
        point_rule=(
            "five independent uniform random interior points per sampled cell"
            if args.random_interiors
            else "four tensor 2x2 Gauss off-axis points and center"
        ),
        sample_seed=args.seed,
        limits=limits,
        numerical_failures=failures,
        direct_domain_failures=domain,
        budget_failures=bad,
        maximum=maximum,
        elapsed_s=time.time() - start,
        table_sha256=stream_sha(args.table),
        raw_sha256=stream_sha(raw),
        validator_sha256=stream_sha(__file__),
    )
    with summary.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result, indent=2))
