"""Independent split-communicator, low-memory and corrupt-output acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from recheck_output import audit, load_output
from recompute_seams import check as check_seams
from reference import BSTAR, L, h5py, np
from run_holdout import execute

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path)
    args = parser.parse_args()
    candidate, evidence, holdout = (p.resolve() for p in (args.candidate, args.evidence, args.holdout))
    evidence.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, MAP_DEPENDENCY_ROOT=str(ROOT / "build/step2"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    rows = []

    def record(row):
        rows.append(row)
        (evidence / "results.json").write_text(json.dumps(rows, indent=2)+"\n")

    for d, v, mode in ((1, 1, "release"), (1, 2, "release"), (1, 3, "release"),
                       (2, 2, "release"), (2, 3, "release"), (3, 3, "release"), (3, 3, "debug")):
        name = "cpu-serial-"+mode+("" if (d, v) == (2, 3) else f"-{d}d{v}v")
        command = ["/usr/local/openmpi/bin/mpirun", "-n", "4",
                   str(candidate / "build/step2" / name / "rt_distributed_test")]
        receipt = execute(command, evidence / (name+"-split.json"), env)
        assert receipt["returncode"] == 0 and not receipt["timed_out"], name
        record(dict(case=name+"-split-communicator", status="passed"))

    for case in ("periodic-D1", "mixed-D2-GL", "periodic-D3", "periodic-partial-vacuum"):
        baseline = holdout / (case+"-v3")
        config = json.loads((baseline / "input.json").read_text())
        config["output_intensity"] = False
        path = evidence / (case+"-moments.json")
        path.write_text(json.dumps(config, indent=2)+"\n")
        run = evidence / (case+"-moments")
        command = [str(candidate / "scripts/run-rt"), "--preset", "cpu-serial-release",
                   "--ndim", str(config["ndim"]), "--ncomp", "3", "--ranks", "4",
                   "--input", str(path), "--run-dir", str(run)]
        receipt = execute(command, evidence / (case+"-moments-command.json"), env)
        assert receipt["returncode"] == 0 and not receipt["timed_out"], case
        raw = audit(run)
        seams = check_seams(run)
        assert seams["maximum_rhs_residual"] <= 1e-10
        _, _, _, _, actual = load_output(run)
        _, _, _, _, expected = load_output(baseline)
        scales = dict(J=BSTAR, F=4*np.pi*BSTAR, Qabs=4*np.pi*BSTAR/L, Qdiv=4*np.pi*BSTAR/L)
        errors = {name: float(np.max(np.abs(actual[name]-expected[name]))/scale)
                  for name, scale in scales.items()}
        assert max(errors.values()) <= 1e-12, errors
        validation = execute([str(candidate / "scripts/validate-rt"), str(run)],
                             evidence / (case+"-moments-validation.json"), env)
        assert validation["returncode"] == 0
        record(dict(case=case+"-moments", status="passed", errors=errors, raw=raw, seams=seams))

    baseline = holdout / "periodic-D2-v2"
    for defect in ("missing_shard", "checksum", "duplicate_ids", "wrong_owner", "wrong_block",
                   "coordinates", "output_mode", "shape", "residual", "seam_offset", "outside_shard"):
        run = evidence / ("corrupt-"+defect)
        shutil.copytree(baseline, run)
        summary = json.loads((run / "summary.json").read_text())
        shard = run / summary["shards"][0]["file"]
        if defect == "missing_shard":
            shard.unlink()
        elif defect == "checksum":
            with shard.open("r+b") as stream:
                stream.seek(0)
                stream.write(b"BADHDF5!")
        elif defect in ("duplicate_ids", "wrong_owner", "wrong_block", "coordinates", "seam_offset"):
            with h5py.File(shard, "r+") as f:
                if defect == "duplicate_ids":
                    f["global_node_ids"][1] = f["global_node_ids"][0]
                elif defect == "wrong_owner":
                    f["owners"][0] = 3
                elif defect == "wrong_block":
                    f["global_block_ids"][0] = 999
                elif defect == "coordinates":
                    f["coordinates_cm"][0, 0] += 100
                else:
                    f["periodic_seam_offsets"][0] = 1
            summary["shards"][0]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
        elif defect == "output_mode":
            summary["output_intensity"] = False
        elif defect == "shape":
            summary["shape"][0] += 1
        elif defect == "residual":
            summary["shards"][0]["periodic_residual_rhs"][0] = 1.
        else:
            summary["shards"][0]["file"] = "../"+baseline.name+"/rank-0.h5"
        (run / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        receipt = execute([str(candidate / "scripts/validate-rt"), str(run)],
                          evidence / ("corrupt-"+defect+".json"), env)
        assert receipt["returncode"] != 0 and not receipt["timed_out"], defect
        record(dict(case="corrupt-"+defect, status="rejected_as_expected", returncode=receipt["returncode"]))
    print("Independent extra acceptance passed", len(rows), "cases", flush=True)


if __name__ == "__main__":
    main()
