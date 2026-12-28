"""Qualify the 200 G top-edge recovery using the original parent and raw fields."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from nd_metrics import assemble, restart_initial_check, set_table_override, sha
from radiation_metrics import stage_fields
from solar_metrics import solar_endpoint_budget, verify_vertical_magnetic_flux


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metadata(path):
    return json.loads(path.read_text())


def relative_inf(reference, target):
    return float(np.max(np.abs(reference - target)) / max(np.max(np.abs(reference)), 1e-300))


def rejection_history(run):
    return sorted(
        (metadata(path) for path in run.glob("failure_step_1602_attempt_*.json")),
        key=lambda event: event["attempt"],
    )


def fixed_run(run, parent, initial, input_sha, ranks, source, backend):
    summary = metadata(run / "run_summary.json")
    endpoint = run / "snapshot_final" / "manifest.json"
    manifest = metadata(endpoint)
    clock = manifest["clock"]
    config = initial["metadata"]["config"]
    require(summary["config"] == manifest["config"] == config, f"{run}: frozen configuration")
    require(summary["input_sha256"] == manifest["input_sha256"] == input_sha, f"{run}: input identity")
    require(summary["source_sha256"] == manifest["source_sha256"] == source, f"{run}: source identity")
    require(summary["binary_sha256"] == manifest["binary_sha256"], f"{run}: binary identity")
    require(summary["dependency_sha256"] == initial["metadata"]["dependency_sha256"], f"{run}: dependencies")
    require(summary["backend"] == backend == manifest["build"]["backend"], f"{run}: backend")
    require(len(manifest["shards"]) == ranks and len(summary["memory"]) == ranks, f"{run}: MPI size")
    require(all(rank["packs"] == 2 for rank in summary["memory"]), f"{run}: Pack count")
    require(summary["build"]["scalar_bytes"] == 8, f"{run}: precision")
    require(summary["new_accepted_steps"] == 1 and clock["nstep"] == summary["nstep"] == 1603,
          f"{run}: one accepted step")
    require(summary["time"] == clock["time"] == 1.1703667547284777, f"{run}: accepted time")
    require(summary["rejected_attempts"] - initial["metadata"]["clock"]["rejected"] == 1,
          f"{run}: one retry")
    require(summary["accepted_fluid_safety_steps"] == 1 and summary["energy_correction_count"] == 0,
          f"{run}: safety reconstruction without energy correction")
    require(summary["pure_radiation_timestep_rejections"] == 0 and summary["other_step_rejections"] == 1,
          f"{run}: fluid rejection")
    restart = restart_initial_check(run, parent)

    rejected = rejection_history(run)
    require(len(rejected) == 1, f"{run}: failure dump count")
    event = rejected[0]
    require((event["attempt"], event["stage"], event["failure_kind"],
           event["invalid_count"], event["flux_failure_count"]) ==
          (0, 1, "illegal_state_flux_or_divB", 2, 0), f"{run}: first attempt classification")
    lines = (run / "radiation_steps.jsonl").read_text().splitlines()
    require(len(lines) == 1, f"{run}: radiation history")
    step = json.loads(lines[0])
    require(step["attempt"] == 1 and step["fluid_reconstruction_mode"] == "first_order_safety_retry",
          f"{run}: first order retry")
    require(step["dt_solver"] == 0.00040827298814949837 == clock["dt"] == event["dt"] / 2,
          f"{run}: half-step")
    require(step["time_start"] == initial["metadata"]["clock"]["time"] and step["time_end"] == clock["time"],
          f"{run}: accepted radiation clock")
    radiation = {k: step[k] for k in ("source_integral_cgs", "boundary_integral_cgs")}
    radiation["stages"] = [
        {key: stage[key] for key in ("stage", "volume_source_cgs", "boundary_flux_cgs")}
        for stage in step["stages"]
    ]
    require([stage["stage"] for stage in radiation["stages"]] == [0, 1], f"{run}: RK2 stages")
    for scalar, rate in (("source_integral_cgs", "volume_source_cgs"),
                         ("boundary_integral_cgs", "boundary_flux_cgs")):
        expected = .5 * step["dt_seconds"] * sum(row[rate] for row in radiation["stages"])
        require(np.isclose(expected, radiation[scalar], rtol=1e-12, atol=0), f"{run}: radiation RK2 budget")
    audit_root = run / "radiation_accepted"
    require({path.name for path in audit_root.iterdir()} == {"state_1603"}, f"{run}: radiation audit coverage")
    audit = audit_root / "state_1603"
    require(metadata(audit / "manifest.json")["output_mode"] == "moments_faces", f"{run}: radiation audit mode")
    raw_radiation = stage_fields(audit, accepted_context=endpoint)

    field = assemble(endpoint)
    magnetic = verify_vertical_magnetic_flux(initial, [field], config)
    budget = solar_endpoint_budget(run, initial, field, summary)
    scale = np.prod(initial["dx"]) * initial["U"].sum(axis=(1, 2, 3))
    conservation = {name: abs(budget[name] / scale[0 if name == "mass" else 4])
                    for name in ("mass", "gas", "potential", "gas_plus_potential")}
    require(max(conservation.values()) < 1e-10, f"{run}: mass/energy conservation")
    ct = {"raw_normalized": field["divB_normalized"], "online_normalized": summary["divB_normalized"],
          "raw_Linf": float(np.max(np.abs(field["div"]))), "online_Linf": summary["final_divB_Linf"],
          "online_boundary_Linf": summary["boundary_divB_Linf"]}
    require(ct["online_normalized"] < 1e-12, f"{run}: online CT divergence")
    return field, dict(
        run=str(run), endpoint_sha256=sha(endpoint), backend=backend, ranks=ranks,
        source_sha256=source, binary_sha256=summary["binary_sha256"], restart=restart,
        rejection=event, accepted_step=clock["nstep"], accepted_dt_s=step["dt_seconds"],
        endpoint_s=clock["time"] * (config["unit_length"] / config["unit_velocity"]),
        magnetic_flux=magnetic, divergence=ct, relative_conservation_residuals=conservation,
        radiation_accepted_step=radiation, raw_radiation_endpoint=raw_radiation,
    )


def compare(reference, target):
    rel = relative_inf
    diag = reference["metadata"]["radiation_diagnostic_fields"]
    rows = {
        "U": dict(zip(("rho", "mx", "my", "mz", "E"),
                      (rel(a, b) for a, b in zip(reference["U"], target["U"], strict=True)))),
        "B_faces": dict(zip(("Bx", "By", "Bz"),
                            (rel(a, b) for a, b in zip(reference["B_faces"], target["B_faces"], strict=True)))),
        "radiation_diagnostics": dict(zip(diag, (
            rel(a, b) for a, b in zip(reference["radiation_diagnostics"], target["radiation_diagnostics"], strict=True)))),
        "thermodynamics": {name: rel(reference[name], target[name])
                           for name in ("p", "temperature_K")},
    }
    maximum = max(max(group.values()) for group in rows.values())
    return dict(relative_linf=rows, maximum=maximum, passed=maximum <= 1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-case", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--original-run", default="original-cuda")
    parser.add_argument("--fixed-source", default="419572524713ce71b0e405b5f736dbc0a1419adeef5e651804db64719c4ef0ea",
                        help="solver source SHA256 used by both rebuilt backends")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent = args.cpu_case / "replay" / "event_0006" / "manifest.json"
    set_table_override(args.cpu_case / "solar-potential-v3.h5")
    input_sha = sha(args.input)
    require(input_sha == "e449d9f10dbd072644165bc96d9ebc7f67d336552e9346a6573f8793cb9f4dc6",
            "frozen replay input SHA256 mismatch")
    require(sha(parent) == "6fc0bdd4862a07b7ad5b1ad9040c92c5a9a45709b3c6562de51c0fd4ea9abc84",
            "frozen parent SHA256 mismatch")
    initial = assemble(parent)
    cpu_record = metadata(args.cpu_case / "acceptance" / "source-identity.json")
    cases = {
        "historical_cpu16": (args.cpu_case / "patched-first16", 16, cpu_record["fixed"]["source"], "Serial"),
        "historical_cpu32": (args.cpu_case / "patched-first32", 32, cpu_record["fixed"]["source"], "Serial"),
        "fixed_cpu16": (args.runs / "fixed-cpu", 16, args.fixed_source, "Serial"),
        "fixed_cuda1": (args.runs / "fixed-cuda", 1, args.fixed_source, "Cuda"),
    }
    fields = {}
    runs = {}
    for name, (run, ranks, solver, backend) in cases.items():
        fields[name], runs[name] = fixed_run(run, parent, initial, input_sha, ranks, solver, backend)
    accepted_cpu = metadata(args.cpu_case / "acceptance" / "patched-layouts.json")
    require([runs[f"historical_cpu{r}"]["endpoint_sha256"] for r in accepted_cpu["ranks"]] ==
            accepted_cpu["endpoint_sha"], "historical CPU acceptance endpoint SHA256 mismatch")
    require(runs["fixed_cpu16"]["binary_sha256"] != runs["fixed_cuda1"]["binary_sha256"],
            "expected distinct CPU and CUDA executables")

    original = args.runs / args.original_run
    negative = rejection_history(original)
    require([event["attempt"] for event in negative] == list(range(9)), "original CUDA retry sequence")
    require([event["flux_failure_count"] for event in negative] == [3] + [4] * 8,
                   "original CUDA flux failure classification")
    require([event["invalid_count"] for event in negative] == [2] + [0] * 8,
                   "original CUDA invalid-state classification")
    require(all(event["failure_kind"] == "illegal_state_flux_or_divB" and event["stage"] == 1
                for event in negative), "original CUDA attempt stage/failure class")
    with (original / "diagnostics_online.csv").open() as stream:
        require([int(row["nstep"]) for row in csv.DictReader(stream)] == [1602],
                "original CUDA accepted history")
    require(not (original / "snapshot_final").exists(), "original CUDA unexpectedly accepted")

    comparisons = {}
    for reference, target in (
        ("historical_cpu32", "historical_cpu16"), ("historical_cpu16", "fixed_cpu16"),
        ("historical_cpu16", "fixed_cuda1"), ("historical_cpu32", "fixed_cuda1"), ("fixed_cpu16", "fixed_cuda1"),
    ):
        row = compare(fields[reference], fields[target])
        for kind in ("radiation_accepted_step", "raw_radiation_endpoint"):
            left, right = (runs[name][kind] for name in (reference, target))
            row[kind] = {name: relative_inf(left[name], right[name])
                         for name in left if name != "stages"}
        row["passed"] &= all(max(row[key].values()) <= 1e-9
                             for key in ("radiation_accepted_step", "raw_radiation_endpoint"))
        comparisons[f"{reference}__{target}"] = row
    passed = all(row["passed"] for row in comparisons.values())
    args.output.write_text(json.dumps(dict(
        passed=passed, gate=1e-9, metric="max absolute difference / peak absolute reference by component",
        input_sha256=input_sha, parent_sha256=sha(parent), runs=runs,
        original_cuda_rejections=negative, comparisons=comparisons,
    ), indent=2, allow_nan=False) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
