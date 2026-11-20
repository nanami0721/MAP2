"""Reproduce the max_steps/event collision via normal build products and MPI."""
import argparse
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLES = HERE.parent / "final-table" / "adaptive54-qualification-v1"


def run(script, *args):
    subprocess.run([ROOT / "scripts" / script, *map(str, args)], cwd=ROOT, check=True)


def fields(event):
    result = {}
    for path in event.glob("rank_*.h5"):
        with h5py.File(path) as shard:
            for index, block in enumerate(shard["block_ids"][:]):
                for name in shard.keys() - {"metadata", "block_ids"}:
                    key = (int(block), name)
                    assert key not in result
                    result[key] = shard[name][index]
    assert result
    return result


def check(out):
    prefix = out / "test-prefix"
    assert {p.name for p in (prefix / "radiation_accepted").iterdir()} == {"state_0", "state_10"}
    rows = (prefix / "radiation_steps.jsonl").read_text().splitlines()
    assert [json.loads(r)["step"] for r in rows] == list(range(1, 11))
    for first, second in [(prefix / "event_0001", prefix / "snapshot_final"),
                          (out / "test-full/event_0002", out / "test-resumed/event_0002")]:
        a, b = fields(first), fields(second)
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=str(key))
    budgets = [json.loads((out / folder / "radiation_budget.json").read_text())
               for folder in ("test-full", "test-resumed")]
    assert budgets[0] == budgets[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.check_only:
        out.mkdir(parents=True, exist_ok=False)
        template = (HERE / "lifecycle-template.ini").read_text()
        for key, name in (("eos_table", "solar-potential-v3.h5"),
                          ("opacity_table", "opacity-qualification.h5")):
            template = template.replace(key + "=\n", f"{key}={TABLES / name}\n")
        common = ["--preset", "cpu-serial-release", "--ndim", "1", "--ncomp", "1",
                  "--no-vtk", "--diagnostics", "every-step"]
        for lane, limit in (("full", None), ("prefix", 10), ("off-event", 9), ("resumed", None)):
            ini = out / (lane + ".ini")
            ini.write_text(template + (f"max_steps={limit}\n" if limit is not None else ""))
            folder = out / ("test-" + lane)
            restart = ["--restart", out / "test-prefix/snapshot_final/manifest.json"] if lane == "resumed" else []
            run("run", *common, "--input", ini, "--run-dir", folder,
                "--ranks", 1 if restart else 2, *restart)
            run("validate", "--suite", "diagnostics", "--run-dir", folder, "--output", out / f"check-{lane}.json")
        run("validate", "--suite", "restart", "--run-dir", out / "test-resumed",
            "--reference", out / "test-full", "--output", out / "restart.json")
    check(out)
    print("PASS: single audit, unique step ledger, equal fields and restart budget")


if __name__ == "__main__":
    main()
