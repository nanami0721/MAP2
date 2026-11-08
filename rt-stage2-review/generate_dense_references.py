"""Reproduce the parent-owned dense reference arrays from frozen input files."""
import argparse
import json
from pathlib import Path

from reference import Grid, SIGMA, angles, h5py, np, solve

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "holdout-inputs")
    args = parser.parse_args()
    plan = json.loads((HERE / "HOLDOUT_PLAN.json").read_text())
    for case in plan["cases"]:
        original = HERE / "holdout-inputs" / case["name"]
        grid = Grid(case["shape"], case["periodic_axes"])
        rays, _ = angles(case["rule"], custom=case["directions"])
        with h5py.File(original / "medium.h5") as file:
            chi = file["chi"][0]
            source = SIGMA * file["T"][0]**4 / np.pi
            boundary = file["boundary"][:, 0]
        answers = [solve(grid, chi, source, boundary[q], ray) for q, ray in enumerate(rays)]
        nonunique = any(answer["status"] == "periodic_nonunique" for answer in answers)
        assert nonunique == (case["expected"] == "periodic_nonunique"), case["name"]
        if nonunique:
            print(case["name"], "nonunique confirmed", flush=True)
            continue
        output = args.output / case["name"]
        output.mkdir(parents=True, exist_ok=True)
        intensity = np.array([answer["I"] for answer in answers])
        with (output / "dense-reference.npz").open("xb") as stream:
            np.savez(stream, I=intensity)
        print(case["name"], "dense reference written", flush=True)


if __name__ == "__main__":
    main()
