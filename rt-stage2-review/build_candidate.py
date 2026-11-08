"""Build an immutable executor commit in a parent-owned source snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
REVIEW = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-hash", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    snapshot = REVIEW / args.label
    snapshot.mkdir(exist_ok=False)
    archive = REVIEW / (args.label+".tar")
    subprocess.run(["git", "-C", str(ROOT / "rt-stage2-work"), "archive", "--format=tar",
                    "--output="+str(archive), args.commit], check=True)
    with tarfile.open(archive) as stream:
        stream.extractall(snapshot, filter="data")
    actual = subprocess.check_output(["python3", str(snapshot / "scripts/source_hash.py"),
                                      str(snapshot / "solver")], text=True).strip()
    assert actual == args.source_hash, (actual, args.source_hash)
    env = dict(os.environ, MAP_DEPENDENCY_ROOT=str(ROOT / "build/step2"),
               CMAKE=str(ROOT / "build/step2/local-python/cmake/data/bin/cmake"),
               BUILD_JOBS="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    matrix = [(1, 3, "release"), (2, 3, "release"), (3, 3, "release"),
              (1, 1, "release"), (1, 2, "release"), (2, 2, "release"), (3, 3, "debug")]
    results = dict(commit=args.commit, source_sha256=actual, status="running", builds=[])
    manifest = REVIEW / (args.label+"-builds.json")
    for dimension, components, mode in matrix:
        preset = "cpu-serial-"+mode
        suffix = "" if (dimension, components) == (2, 3) else f"-{dimension}d{components}v"
        build = snapshot / "build/step2" / (preset+suffix)
        label = f"{dimension}d{components}v-{mode}"
        command = [str(snapshot / "scripts/build"), "--preset", preset,
                   "--ndim", str(dimension), "--ncomp", str(components)]
        start = time.monotonic()
        with (REVIEW / f"{args.label}-{label}-build.log").open("w") as log:
            completed = subprocess.run(command, env=env, cwd=snapshot, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=1200)
        row = dict(dimension=dimension, components=components, mode=mode,
                   build_returncode=completed.returncode, build_seconds=time.monotonic()-start,
                   command=command, tests=[])
        results["builds"].append(row)
        manifest.write_text(json.dumps(results, indent=2)+"\n")
        assert completed.returncode == 0, label
        identity = json.loads((build / "build_parameters.json").read_text())
        assert identity["source_sha256"] == actual
        row["identity"] = identity
        for test in ("sha256_test", "general_eos_test", "table_interpolation_test",
                     "nd_numerics_test", "nd_eos_flux_test", "nd_physical_edges_test", "rt_test"):
            with (REVIEW / f"{args.label}-{label}-{test}.log").open("w") as log:
                checked = subprocess.run([str(build / test)], env=env, cwd=snapshot,
                                         stdout=log, stderr=subprocess.STDOUT, timeout=120)
            row["tests"].append(dict(test=test, returncode=checked.returncode,
                                     binary_sha256=hashlib.sha256((build / test).read_bytes()).hexdigest()))
            manifest.write_text(json.dumps(results, indent=2)+"\n")
            assert checked.returncode == 0, (label, test)
        print(args.label, label, "build and seven permanent tests passed", flush=True)
    results["status"] = "passed"
    manifest.write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
