"""Execute parent holdout cases through the candidate's normal MPI entry point."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from recheck_output import audit, load_output
from recompute_seams import check as check_seams
from reference import BSTAR, L, np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def execute(command, log, env, timeout=180):
    start = time.monotonic()
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
    receipt = dict(command=command, returncode=process.returncode, seconds=time.monotonic()-start,
                   timed_out=timed_out, stdout=stdout, stderr=stderr)
    log.write_text(json.dumps(receipt, indent=2)+"\n")
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--case", default="")
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--skip-candidate-validator", action="store_true",
                        help="Development numerical checks only; not final entry-point acceptance")
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    evidence = args.evidence.resolve()
    evidence.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, MAP_DEPENDENCY_ROOT=str(ROOT / "build/step2"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    plan = json.loads((HERE / "HOLDOUT_PLAN.json").read_text())
    rows = []
    for case in plan["cases"]:
        if args.case and args.case not in case["name"]:
            continue
        original = HERE / "holdout-inputs" / case["name"]
        assert hashlib.sha256((original / "input.json").read_bytes()).hexdigest() == case["input_sha256"]
        assert hashlib.sha256((original / "medium.h5").read_bytes()).hexdigest() == case["medium_sha256"]
        baseline = None
        for variant_number, variant in enumerate(plan["partition_variants"][:args.variants]):
            config = json.loads((original / "input.json").read_text())
            config["medium_h5"] = str(original / "medium.h5")
            config["packs_per_rank"] = variant["packs"]
            config["angle_batch_size"] = variant["batch"]
            if variant_number == 0:
                config["block_shape"] = config["shape"]
            label = f"{case['name']}-v{variant_number}"
            input_path = evidence / (label+".json")
            input_path.write_text(json.dumps(config, indent=2)+"\n")
            run = evidence / label
            command = [str(candidate / "scripts/run-rt"), "--preset", "cpu-serial-release",
                       "--ndim", str(config["ndim"]), "--ncomp", "3", "--ranks", str(variant["ranks"]),
                       "--input", str(input_path), "--run-dir", str(run)]
            receipt = execute(command, evidence / (label+"-command.json"), env, plan["process_timeout_seconds"])
            row = dict(case=case["name"], variant=variant, expected=case["expected"],
                       returncode=receipt["returncode"], timed_out=receipt["timed_out"],
                       development_only=args.skip_candidate_validator)
            rows.append(row)
            (evidence / "results.json").write_text(json.dumps(rows, indent=2)+"\n")
            assert not receipt["timed_out"], label
            if case["expected"] != "success":
                assert receipt["returncode"] != 0 and not (run / "summary.json").exists(), label
                assert case["expected"] in receipt["stderr"]+receipt["stdout"], label
                row["status"] = "passed"
                continue
            assert receipt["returncode"] == 0, label
            row["raw_audit"] = audit(run)
            if not args.skip_candidate_validator:
                row["independent_periodic_residuals"] = check_seams(run)
                assert row["independent_periodic_residuals"]["maximum_I_residual"] <= 1e-10, label
                assert row["independent_periodic_residuals"]["maximum_rhs_residual"] <= 1e-10, label
            _, _, _, _, fields = load_output(run)
            reference = np.load(original / "dense-reference.npz")
            row["dense_I_scaled_max"] = float(np.max(np.abs(fields["I"]-reference["I"].reshape(fields["I"].shape)))/BSTAR)
            assert row["dense_I_scaled_max"] <= plan["thresholds"]["dense_I"], label
            if baseline is None:
                baseline = fields
            else:
                scales = dict(I=BSTAR, J=BSTAR, F=4*np.pi*BSTAR, Qabs=4*np.pi*BSTAR/L,
                              Qdiv=4*np.pi*BSTAR/L)
                errors = {name: float(np.max(np.abs(fields[name]-baseline[name]))/scale)
                          for name, scale in scales.items()}
                key = "periodic_partition" if any(case["periodic_axes"]) else "nonperiodic_partition"
                assert max(errors.values()) <= plan["thresholds"][key], (label, errors)
                row["partition_errors"] = errors
            if not args.skip_candidate_validator:
                validator = execute([str(candidate / "scripts/validate-rt"), str(run)],
                                    evidence / (label+"-validation.json"), env)
                assert validator["returncode"] == 0, label
            row["status"] = "passed"
            (evidence / "results.json").write_text(json.dumps(rows, indent=2)+"\n")
            print(label, "passed", flush=True)
    (evidence / "results.json").write_text(json.dumps(rows, indent=2)+"\n")
    print("Completed", len(rows), "holdout runs", flush=True)


if __name__ == "__main__":
    main()
