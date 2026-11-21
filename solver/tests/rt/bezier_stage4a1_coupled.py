"""Exercise opt-in coupled radiation, MPI restart, and gray checkpoint compatibility."""
import argparse
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[3]


def execute(command, check=True):
    return subprocess.run(command, cwd=ROOT, check=check, timeout=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    template = (ROOT / "solver/inputs/rt_stage3/periodic_mode1-dt0.ini").read_text()
    template = template.replace("problem=radiation_thermal", "problem=radiation_wave")
    template = template.replace("radiation_mode=thermal_only", "radiation_mode=coupled")
    template = template.replace("1e-05", "1e-06").replace("output_times=0,1e-06",
                                                          "output_times=0,5e-07,1e-06")
    template += "checkpoint_times=5e-07,1e-06\n"
    if "MAP_DEPENDENCY_ROOT" not in os.environ:
        os.environ["MAP_DEPENDENCY_ROOT"] = str(ROOT.parent / "build/step2")

    def lane(name, scheme="", limit=None, checkpoint=None, baseline=False, expect_failure=False):
        ini = out / (name + ".ini")
        text = template
        if scheme:
            text += f"radiation_formal_scheme={scheme}\n"
        if limit is not None:
            text += f"max_steps={limit}\n"
        ini.write_text(text)
        folder = out / name
        command = [ROOT / "scripts/run", "--preset", "cpu-serial-release",
                   "--ndim", "1", "--ncomp", "1", "--input", ini, "--run-dir", folder,
                   "--ranks", "1" if checkpoint else "2", "--no-vtk",
                   "--diagnostics", "every-step"]
        if baseline:
            command += ["--binary", args.baseline.resolve()]
        if checkpoint:
            command += ["--restart", checkpoint]
        result = execute(command, check=not expect_failure)
        if expect_failure:
            assert result.returncode != 0
            assert "checkpoint radiation physical identity mismatch" in (folder / "run.log").read_text()
        else:
            validate("diagnostics", folder, out / f"{name}-diagnostics.json")
        return folder

    def validate(suite, folder, report, reference=None):
        command = [ROOT / "scripts/validate", "--suite", suite, "--run-dir", folder,
                   "--output", report]
        if reference:
            command += ["--reference", reference]
        execute(command)
        result = json.loads(report.read_text())
        assert result["status"] == "pass", result
        return result

    auto_input = out / "unsupported-autodt.ini"
    auto_input.write_text(template.replace("radiation_fixed_dt=1e-07", "radiation_fixed_dt=0")
                          + "radiation_formal_scheme=bezier2\n")
    rejected = out / "unsupported-autodt"
    for mode in ("coupled", "thermal_only"):
        case = rejected.with_name(f"{rejected.name}-{mode}")
        ini = auto_input.with_name(f"{auto_input.stem}-{mode}.ini")
        ini.write_text(auto_input.read_text().replace("radiation_mode=coupled", f"radiation_mode={mode}"))
        result = execute([ROOT / "scripts/run", "--preset", "cpu-serial-release",
                          "--ndim", "1", "--ncomp", "1", "--input", ini,
                          "--run-dir", case, "--no-vtk"], check=False)
        assert result.returncode != 0
        assert "bezier2 radiation feedback requires positive radiation_fixed_dt" in (case / "run.log").read_text()

    full = lane("bezier-full", "bezier2")
    prefix = lane("bezier-prefix", "bezier2", limit=5)
    bezier = prefix / "snapshot_final/manifest.json"
    resumed = lane("bezier-resumed", "bezier2", checkpoint=bezier)
    validate("restart", resumed, out / "restart-bezier.json", full)
    old_prefix = lane("legacy-prefix", limit=5, baseline=True)
    old = old_prefix / "snapshot_final/manifest.json"
    linear = lane("linear-full", "linear")
    legacy = lane("legacy-resumed", "linear", checkpoint=old)
    validate("restart", legacy, out / "restart-legacy-linear.json", linear)
    lane("changed-scheme", "bezier2", checkpoint=old, expect_failure=True)


if __name__ == "__main__":
    main()
