"""Materialize a captured radiation–MHD failure as a static RT input."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("failure", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packs", type=int)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    manifest = json.loads((args.failure/"manifest.json").read_text())
    assert manifest["status"] == "failure_evidence_only"
    seen = None
    samples, shared = {}, None
    for shard in manifest["shards"]:
        path = args.failure/shard["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == shard["sha256"]
        with h5py.File(path) as saved:
            meta = json.loads(saved["metadata"][:].tobytes())
            meta.pop("rank")
            if shared is None:
                shared = meta
                total = int(np.prod(meta["augmented_shape"]))
                seen = np.zeros(total, dtype=bool)
                samples = {key: np.empty(total) for key in ("T", "chi")}
            assert meta == shared
            ids = saved["global_node_ids"][:]
            assert len(ids) == len(np.unique(ids)) and not np.any(seen[ids])
            seen[ids] = True
            for key in samples:
                samples[key][ids] = saved[key][:]
    assert seen is not None and np.all(seen)
    n = shared["augmented_shape"]
    ndim = shared["config"]["ndim"]
    radiation = shared["config"]["radiation"]
    options = shared.get("static_replay_transport", {})
    quadrature = radiation["quadrature"]
    polar = radiation["polar"]
    count = 2*polar*polar if quadrature == "GL" else 24
    boundary = radiation["boundary"]
    if boundary == "material":
        incoming = (5.670374419e-5/np.pi)*samples["T"]**4
    elif boundary == "fixed_blackbody":
        incoming = (5.670374419e-5/np.pi)*radiation["boundary_temperature"]**4
    else:
        assert boundary == "vacuum"
        incoming = 0.
    with h5py.File(args.output/"medium.h5", "w") as data:
        for key, value in samples.items():
            data[key] = value.reshape(1,*n[::-1])
        data["boundary"] = np.broadcast_to(incoming, (count, len(seen))).reshape(count,1,*n[::-1])
    config = dict(format="map.rt.input.v2", ndim=ndim, ncomp=shared["config"]["ncomp"],
                  shape=shared["shape"][:ndim], block_shape=shared["block_shape"][:ndim],
                  lower_cm=shared["lower_cm"][:ndim], upper_cm=shared["upper_cm"][:ndim],
                  periodic_axes=shared["periodic_axes"][:ndim], medium_h5="medium.h5",
                  quadrature=dict(rule=quadrature, polar=polar),
                  formal_scheme=radiation.get("formal_scheme", "linear"),
                  upstream_scheme=radiation.get("upstream_scheme", "linear"),
                  shared_face_heating=True, output_intensity=True)
    config.update(options)
    config["output_intensity"] = True  # Inspect centers and shared faces after replay.
    if args.packs:
        config["packs_per_rank"] = args.packs
    if args.batch:
        config["angle_batch_size"] = args.batch
    (args.output/"input.json").write_text(json.dumps(config, indent=2)+"\n")
    (args.output/"original_metadata.json").write_text(json.dumps(shared, indent=2)+"\n")
    (args.output/"failed_medium_manifest.json").write_bytes((args.failure/"manifest.json").read_bytes())


if __name__ == "__main__":
    main()
