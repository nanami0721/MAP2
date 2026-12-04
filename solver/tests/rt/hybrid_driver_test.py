"""Normal-entry hybrid smoke, restart identity, and a discarded stage-2 attempt."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


INPUT = """ndim=1
ncomp=1
nx=32
block_nx=8
unit_density=1e-7
unit_length=1e8
unit_velocity=1e6
physics=euler
problem=radiation_thermal
boundary_x=outflow
xmin=0
xmax=1
perturb_amplitude=0
radiation=gray_lte
radiation_mode=thermal_only
radiation_boundary=vacuum
radiation_mu=1.3
radiation_temperature=6000
radiation_density=1
opacity_model=constant
opacity_kappa=40
radiation_diffusion_kappa=40
radiation_hybrid_cut_cells=8
radiation_hybrid_overlap_cells=8
radiation_hybrid_sc_timestep=fixed_cap
radiation_fixed_dt=0.00002
radiation_audit=moments
t_end=0.0001
output_times=0,0.00005,0.0001
checkpoint_times=0.00005
"""


def json_file(path):
    return json.loads(path.read_text())


def verify_budget(run):
    budget = json_file(run / "radiation_budget.json")
    normalization = budget["absolute_source_cgs"] + budget["absolute_boundary_cgs"]
    assert normalization > 0
    assert abs(budget["merged_flux_closure_cgs"]) < 1e-12 * normalization
    steps = [json.loads(line) for line in (run / "radiation_steps.jsonl").read_text().splitlines()]
    for step in steps:
        q = step["source_integral_cgs"]
        gas_delta = step["gas_delta_cgs"]
        assert abs(q-gas_delta) < 2e-10 * max(abs(q), abs(gas_delta))
    return budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--launcher", default="")
    parser.add_argument("--restart-launcher")
    parser.add_argument("--failure-rank", default="0")
    args = parser.parse_args()
    solver = args.solver.resolve()
    launcher = shlex.split(args.launcher)
    restart_launcher = shlex.split(args.restart_launcher) if args.restart_launcher else launcher
    with tempfile.TemporaryDirectory(prefix="map-hybrid-driver-") as workspace:
        base = Path(workspace)
        input_path = base / "case.ini"
        input_path.write_text(INPUT)

        def launch(label, command, *, extra=(), environment=None):
            folder = base / label
            process = subprocess.run(
                [*command, str(solver), "--input", str(input_path),
                 "--run-dir", str(folder), "--no-vtk", *extra],
                capture_output=True, text=True, env=environment, timeout=60)
            if process.returncode != 0:
                raise RuntimeError(process.stdout + process.stderr)
            return folder

        normal = launch("normal", launcher)
        reference = verify_budget(normal)
        restarted = launch("restarted", restart_launcher,
                           extra=("--restart", str(normal / "event_0001/manifest.json")))
        restart_budget = verify_budget(restarted)
        for key in ("source_cgs", "boundary_cgs", "sc_defect_cgs", "absolute_sc_defect_cgs"):
            error = abs(reference[key] - restart_budget[key])
            assert error <= 1e-12 * max(1, abs(reference[key]))
        # Identical physical cut, first inside an eight-cell block and then
        # on a two-cell block boundary. Both slabs have two-cell RT blocks.
        offset = INPUT.replace("cut_cells=8", "cut_cells=6")
        input_path.write_text(offset)
        interior = verify_budget(launch("interior-cut", launcher))
        input_path.write_text(offset.replace("block_nx=8", "block_nx=2"))
        aligned = verify_budget(launch("same-cut-aligned", launcher))
        for key in ("source_cgs", "boundary_cgs"):
            assert abs(interior[key] - aligned[key]) <= 1e-12 * max(1, abs(aligned[key]))
        for label, text, extra, error in (
            ("zero-cap", INPUT.replace("0.00002", "0"), (),
             "invalid experimental hybrid radiation configuration"),
            ("changed-cap-on-restart", INPUT.replace("0.00002", "0.00001"),
             ("--restart", str(normal / "event_0001/manifest.json")),
             "checkpoint radiation physical identity mismatch"),
        ):
            input_path.write_text(text)
            try:
                launch(label, launcher, extra=extra)
            except RuntimeError as failure:
                assert error in str(failure)
            else:
                raise AssertionError(f"{label} was accepted")
        input_path.write_text(INPUT)
        injection = dict(os.environ, MAP_RADIATION_FAIL_RANK=args.failure_rank,
                         MAP_RADIATION_FAIL_KIND="RT", MAP_RADIATION_FAIL_STAGE="1",
                         MAP_RADIATION_FAIL_STEP="0", MAP_RADIATION_FAIL_ATTEMPT="0",
                         MAP_RT_AUDIT_ROLLBACK="1")
        rollback = launch("rollback", launcher, environment=injection)
        failed = json_file(rollback / "radiation_failure_step_0_attempt_0.json")
        assert failed["stage"] == 1
        assert failed["error"] in ("ranklocal_invalid_medium_or_boundary",
                                   "failure on another MPI rank")
        report = verify_budget(rollback)
        assert report["rejected_attempts"] == 1
        records = [json.loads(line) for line in
                   (rollback / "radiation_steps.jsonl").read_text().splitlines()]
        assert records[0]["attempt"] == 1
        assert all(stage["attempt"] == step["attempt"]
                   for step in records for stage in step["stages"])
        print(json.dumps({"normal": reference, "restarted": restart_budget, "rollback": report},
                         indent=2))


if __name__ == "__main__":
    main()
