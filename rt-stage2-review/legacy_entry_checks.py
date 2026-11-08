"""Compare normal EOS/MHD runs from baseline and accepted-candidate builds."""
import argparse
import json
import os
from pathlib import Path

from reference import h5py, np
from run_holdout import execute

ROOT = Path(__file__).resolve().parents[1]


def numeric_datasets(path):
    result = {}
    with h5py.File(path) as file:
        def collect(name, item):
            # Encoded provenance contains the intentionally different binary/source identity.
            if isinstance(item, h5py.Dataset) and item.dtype.kind in "biufc" and name != "metadata":
                result[name] = item[()]
        file.visititems(collect)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    candidate, evidence = args.candidate.resolve(), args.evidence.resolve()
    evidence.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, MAP_DEPENDENCY_ROOT=str(ROOT / "build/step2"),
               PYTHONPATH=str(ROOT / "build/step2/validation-python"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cases = [("solar-eos", 1, 1, "solver/inputs/eos/solar_free_energy/solar-dissociation-n128.ini"),
             ("mhd-khi", 3, 3, "solver/inputs/nd/khi-3d3v.ini")]
    rows = []
    for name, dimension, components, config in cases:
        runs = []
        for label, project in (("baseline", ROOT), ("candidate", candidate)):
            output = evidence / (name+"-"+label)
            command = [str(project / "scripts/run"), "--preset", "cpu-serial-release",
                       "--ndim", str(dimension), "--ncomp", str(components), "--ranks", "2",
                       "--input", str(ROOT / config), "--run-dir", str(output), "--no-vtk"]
            receipt = execute(command, evidence / (name+"-"+label+"-run.json"), env, timeout=300)
            assert receipt["returncode"] == 0 and not receipt["timed_out"]
            checked = execute([str(project / "scripts/validate"), "--suite", "diagnostics", "--run-dir", str(output)],
                              evidence / (name+"-"+label+"-validation.json"), env)
            assert checked["returncode"] == 0
            runs.append(output)
        first = sorted(p.relative_to(runs[0]) for p in runs[0].rglob("*.h5"))
        second = sorted(p.relative_to(runs[1]) for p in runs[1].rglob("*.h5"))
        assert first == second and first
        datasets = 0
        for relative in first:
            before, after = numeric_datasets(runs[0] / relative), numeric_datasets(runs[1] / relative)
            assert set(before) == set(after)
            for key in before:
                assert np.array_equal(before[key], after[key], equal_nan=True), (name, relative, key)
                datasets += 1
        rows.append(dict(case=name, status="passed", matched_hdf5_files=len(first),
                         numeric_datasets_bitwise_identical=datasets))
        print(name, rows[-1], flush=True)
    (evidence / "results.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
