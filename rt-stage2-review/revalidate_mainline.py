"""Rebuild all normal CPU entries and exercise the merged RT interface."""
import json
import os
from pathlib import Path
import subprocess

from recheck_output import audit
from recompute_seams import check as check_seams
from run_holdout import execute

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "rt-stage2-review/mainline-entry"
SOURCE = "e5f618f722f0d90232974a524c5248bdfa4e7e2ca17ec0bcfcc9eb3a6c55fa30"


def main():
    EVIDENCE.mkdir(exist_ok=False)
    env = dict(os.environ, BUILD_JOBS="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONPATH=str(ROOT / "build/step2/validation-python"))
    results = dict(status="running", source_sha256=SOURCE, builds=[], runs=[])

    def save():
        (EVIDENCE / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    def run(command, name, timeout=300):
        receipt = execute(command, EVIDENCE / (name + ".json"), env, timeout=timeout)
        assert receipt["returncode"] == 0 and not receipt["timed_out"], name
        return receipt

    for mode in ("debug", "release"):
        preset = "cpu-serial-" + mode
        for dimension, components in ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)):
            label = f"{mode}-{dimension}d{components}v"
            run([str(ROOT / "scripts/build"), "--preset", preset, "--ndim", str(dimension),
                 "--ncomp", str(components)], "build-" + label, timeout=1200)
            suffix = "" if (dimension, components) == (2, 3) else f"-{dimension}d{components}v"
            build = ROOT / "build/step2" / (preset + suffix)
            identity = json.loads((build / "build_parameters.json").read_text())
            assert identity["source_sha256"] == SOURCE
            tests = []
            for test in ("sha256_test", "general_eos_test", "table_interpolation_test",
                         "nd_numerics_test", "nd_eos_flux_test", "nd_physical_edges_test", "rt_test"):
                run([str(build / test)], label + "-" + test)
                tests.append(test)
            results["builds"].append(dict(label=label, identity=identity, tests=tests))
            save()
            print("Mainline build/tests passed", label, flush=True)

    for dimension in (1, 2, 3):
        case_name = "periodic-nonuniform-D1-tau1e-06" if dimension == 1 else f"mixed-D{dimension}"
        fixture = EVIDENCE / (case_name + "-input")
        run(["python3", str(ROOT / "solver/tools/rt/qualify_stage2.py"), "--fixture",
             case_name, "--directory", str(fixture)], f"fixture-D{dimension}")
        for moments_only in (False, True):
            label = case_name + "-" + ("moments" if moments_only else "full")
            config = json.loads((fixture / "input.json").read_text())
            config["medium_h5"] = str(fixture / "medium.h5")
            config["output_intensity"] = not moments_only
            input_path = EVIDENCE / (label + ".json")
            input_path.write_text(json.dumps(config, indent=2) + "\n")
            output = EVIDENCE / (label + "-output")
            run([str(ROOT / "scripts/run-rt"), "--preset", "cpu-serial-release", "--ndim",
                 str(dimension), "--ncomp", "3", "--ranks", "2", "--input", str(input_path),
                 "--run-dir", str(output)], label + "-run")
            run([str(ROOT / "scripts/validate-rt"), str(output)], label + "-validate")
            raw = audit(output)
            seams = check_seams(output)
            assert seams["maximum_I_residual"] <= 1e-10
            assert seams["maximum_rhs_residual"] <= 1e-10
            results["runs"].append(dict(case=label, status="passed", raw=raw, seams=seams))
            save()

    output = EVIDENCE / "v1-default-debug-output"
    run([str(ROOT / "scripts/run-rt"), "--input", str(ROOT / "solver/inputs/rt/manufactured-2d.json"),
         "--run-dir", str(output)], "v1-default-debug-run")
    run([str(ROOT / "scripts/validate-rt"), str(output)], "v1-default-debug-validate")
    results["runs"].append(dict(case="v1-default-debug", status="passed"))
    assert subprocess.check_output(["python3", str(ROOT / "scripts/source_hash.py"),
                                    str(ROOT / "solver")], text=True).strip() == SOURCE
    results["status"] = "passed"
    save()
    print("Mainline normal-entry revalidation passed", flush=True)


if __name__ == "__main__":
    main()
