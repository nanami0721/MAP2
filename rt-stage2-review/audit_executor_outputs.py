"""Parent recomputation of every published executor RT output."""
import argparse
import json
from pathlib import Path
import time

from recheck_output import audit
from recompute_seams import check as check_seams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-hash", required=True)
    args = parser.parse_args()
    paths = sorted(args.evidence.glob("**/output/summary.json"))
    results = []
    start = time.monotonic()
    for path in paths:
        metadata = json.loads(path.read_text())
        if metadata.get("format") != "map.rt.output.v2":
            continue
        assert metadata["source_sha256"] == args.source_hash, path
        row = dict(directory=str(path.parent), raw=audit(path.parent))
        if any(metadata["periodic_axes"]):
            row["seams"] = check_seams(path.parent)
            assert row["seams"]["maximum_I_residual"] <= 1e-10, path
            assert row["seams"]["maximum_rhs_residual"] <= 1e-10, path
        results.append(row)
        args.output.write_text(json.dumps(dict(status="running", completed=len(results),
                                               seconds=time.monotonic()-start, rows=results), indent=2)+"\n")
        if len(results) % 25 == 0 or "N128" in str(path):
            print("Audited", len(results), path.parent.parent.name, flush=True)
    args.output.write_text(json.dumps(dict(status="passed", completed=len(results),
                                           seconds=time.monotonic()-start, rows=results), indent=2)+"\n")
    print("All published executor outputs independently recomputed", len(results), flush=True)


if __name__ == "__main__":
    main()
