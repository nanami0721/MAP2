#!/usr/bin/env python3
"""Exercise the schema-6 magnetic derivation and ordinary continuation."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np

from nd_metrics import assemble, sha


def input_text(block, endpoint, ratio=None):
    pilot = Path(__file__).resolve().parents[1] / "solver/inputs/deep/pilot-driven.ini"
    settings = dict(line.split("=", 1) for line in pilot.read_text().splitlines() if line)
    settings.update(nx="20", ny="16", nz="8", block_nx=str(block[0]),
                    block_ny=str(block[1]), block_nz=str(block[2]),
                    deep_amplitude="0.35", t_end=str(endpoint),
                    output_times="0,0.01" if endpoint == .01 else "0,0.01,0.025",
                    checkpoint_times="0.01" if endpoint == .01 else "0.01,0.025")
    if ratio is not None:
        settings["deep_seed_ratio"] = str(ratio)
    return "".join(f"{key}={value}\n" for key, value in settings.items())


def run(solver, output, name, settings, *, ranks=1, restart=None, expected_error=None):
    directory = output / name
    config = output / f"{name}.ini"
    config.write_text(settings)
    command = ["mpirun", "-np", str(ranks)] if ranks > 1 else []
    command += [str(solver), "--input", str(config), "--run-dir", str(directory),
                "--no-vtk", "--diagnostics", "every-step"]
    if restart is not None:
        command += ["--restart", str(restart)]
    with (output / f"{name}.log").open("w") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=75)
    if expected_error is None:
        process.check_returncode()
    else:
        assert process.returncode != 0
        assert expected_error in (output / f"{name}.log").read_text()
        assert not list(directory.glob("event_*/manifest.json"))
    return directory


def seed_reference(parent):
    state = parent["U"]
    rho, momentum = state[0], state[1:4]
    velocity = momentum / rho
    favre = momentum.sum(axis=(2, 3), keepdims=True) / rho.sum(axis=(1, 2), keepdims=True)
    kinetic = .5 * np.mean(rho * (velocity ** 2).sum(axis=0))
    fluctuation = .5 * np.mean(rho * ((velocity - favre) ** 2).sum(axis=0))
    nz, ny, nx = rho.shape
    x = np.arange(nx) * 2 * np.pi / nx
    y = np.arange(ny) * 2 * np.pi / ny
    rng = np.random.default_rng(42)
    az = np.zeros((ny, nx))
    for kx in range(1, 7):
        for ky in range(-6, 7):
            if 9 <= kx * kx + ky * ky <= 49:
                az += rng.normal() * np.cos(kx * x[None, :] + ky * y[:, None] +
                                             rng.uniform(0, 2 * np.pi))
    dx, dy, _ = parent["dx"]
    bx = (np.roll(az, -1, axis=0) - az) / dy
    by = -(np.roll(az, -1, axis=1) - az) / dx
    bxc = .5 * (bx + np.roll(bx, -1, axis=1))
    byc = .5 * (by + np.roll(by, -1, axis=0))
    envelope = np.sin(np.pi * (np.arange(nz) + .5) / nz) ** 2
    unscaled = .5 * np.mean(bxc ** 2 + byc ** 2) * np.mean(envelope ** 2)
    bx = envelope[:, None, None] * np.concatenate((bx, bx[:, :1]), axis=1)
    by = envelope[:, None, None] * np.concatenate((by, by[:1]), axis=0)
    return kinetic, fluctuation, unscaled, bx, by


def verify_seed(parent_path, parent, child, ratio):
    clock = child["metadata"]["clock"]
    parent_clock = parent["metadata"]["clock"]
    seed = clock["deep_seed"]
    assert seed["applied"] and seed["target_ratio"] == ratio
    assert seed["parent_manifest_sha256"] == sha(parent_path)
    assert seed["parent_event"] == 1
    for key in ("nstep", "time", "dt", "rejected", "retries", "next_event", "deep_budget"):
        assert clock[key] == parent_clock[key]
    assert child["metadata"]["kind"] == "checkpoint"
    np.testing.assert_array_equal(child["U"][:4], parent["U"][:4])
    pressure_error = float(np.max(np.abs(child["p"] / parent["p"] - 1)))
    assert pressure_error <= 4 * np.finfo(float).eps

    kinetic, fluctuation, unscaled, bx, by = seed_reference(parent)
    scale = np.sqrt(ratio * fluctuation / unscaled)
    b_rms = np.sqrt(2 * ratio * fluctuation)
    np.testing.assert_allclose(child["B_faces"][0], scale * bx, rtol=0, atol=3e-14 * b_rms)
    np.testing.assert_allclose(child["B_faces"][1], scale * by, rtol=0, atol=3e-14 * b_rms)
    np.testing.assert_array_equal(child["B_faces"][2], 0.)
    np.testing.assert_allclose(child["B"][:2].mean(axis=(2, 3)), 0., rtol=0, atol=2e-15 * b_rms)
    div = float(np.max(np.abs(child["div"])) * min(child["dx"]) / b_rms)
    assert div < 1e-13
    magnetic = .5 * np.sum(child["B"] ** 2, axis=0)
    actual_ratio = float(magnetic.mean() / fluctuation)
    np.testing.assert_allclose(actual_ratio, ratio, rtol=3e-14, atol=0.)
    np.testing.assert_allclose([seed["kinetic_total_mean"], seed["kinetic_fluctuation_mean"],
                                seed["unscaled_magnetic_energy_mean"], seed["scale"]],
                               [kinetic, fluctuation, unscaled, scale], rtol=3e-14, atol=0.)
    np.testing.assert_allclose(child["U"][4], parent["U"][4] + magnetic, rtol=2e-16, atol=0.)
    added = (child["U"][4] - parent["U"][4]).sum(axis=(1, 2)) * np.prod(child["dx"])
    np.testing.assert_allclose(seed["energy_added_by_z"], added, rtol=3e-14, atol=0.)
    np.testing.assert_allclose(seed["energy_added"], added.sum(), rtol=3e-14, atol=0.)
    return {"ratio": actual_ratio, "pressure_error_Linf": pressure_error,
            "divB_dx_over_Brms": div, "added_energy": float(added.sum())}


def without_seed_marker(checkpoint, directory):
    """Build a legacy-layout checkpoint from seed fields to test the face guard."""
    shutil.copytree(checkpoint.parent, directory)
    manifest = directory / "manifest.json"
    metadata = json.loads(manifest.read_text())
    metadata["clock"].pop("deep_seed")
    metadata["clock"].pop("deep_magnetic_budget", None)
    shards = metadata.pop("shards")
    encoded = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
    for shard in shards:
        path = directory / shard["file"]
        with h5py.File(path, "a") as h5:
            del h5["metadata"]
            h5.create_dataset("metadata", data=encoded)
        shard["sha256"] = sha(path)
    metadata["shards"] = shards
    manifest.write_text(json.dumps(metadata))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent-solver", type=Path, help="P0 binary for legacy checkpoint coverage")
    args = parser.parse_args()
    solver = args.solver.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True)
    base = 10, 8, 4
    split = 5, 4, 2

    parent_solver = args.parent_solver.resolve() if args.parent_solver else solver
    parent_dir = run(parent_solver, output, "parent", input_text(base, .01))
    parent_path = parent_dir / "event_0001/manifest.json"
    parent = assemble(parent_path)
    parent_hash = sha(parent_path)
    assert "deep_seed" not in parent["metadata"]["clock"]
    assert not np.any(parent["B"])
    result = {}
    for ratio in (1e-8, 1e-10):
        directory = run(solver, output, str(ratio), input_text(base, .025, ratio),
                        restart=parent_path)
        initial_path = directory / "event_0001/manifest.json"
        initial = assemble(initial_path)
        result[str(ratio)] = verify_seed(parent_path, parent, initial, ratio)
        if ratio == 1e-8:
            split_dir = run(solver, output, "split", input_text(split, .01, ratio),
                            ranks=2, restart=parent_path)
            split_data = assemble(split_dir / "event_0001/manifest.json")
            result["two_ranks_reblocked"] = verify_seed(parent_path, parent, split_data, ratio)
            for a, b in zip(initial["B_faces"], split_data["B_faces"]):
                np.testing.assert_allclose(a, b, rtol=3e-14, atol=0.)
            resumed = run(solver, output, "resume", input_text(base, .025),
                          restart=initial_path)
            assert not (resumed / "event_0001").exists()
            uninterrupted = assemble(directory / "event_0002/manifest.json")
            recovered = assemble(resumed / "event_0002/manifest.json")
            assert recovered["metadata"]["clock"]["deep_seed"] == initial["metadata"]["clock"]["deep_seed"]
            for a, b in zip([uninterrupted["U"], *uninterrupted["B_faces"]],
                            [recovered["U"], *recovered["B_faces"]]):
                np.testing.assert_array_equal(a, b)
            run(solver, output, "replay", input_text(base, .025, ratio), ranks=2,
                restart=initial_path, expected_error="deep magnetic seed has already been applied")
            unmarked = without_seed_marker(initial_path, output / "unmarked")
            run(solver, output, "nonzero", input_text(base, .025, ratio), ranks=2,
                restart=unmarked, expected_error="requires exactly zero parent face fields")
    zero = run(solver, output, "zero", input_text(split, .025, 0.), ranks=2, restart=parent_path)
    zero_final = assemble(zero / "event_0002/manifest.json")
    assert "deep_seed" not in zero_final["metadata"]["clock"]
    assert not np.any(zero_final["B"])
    run(solver, output, "cold-seed", input_text(base, .025, 1e-8), ranks=2,
        expected_error="deep_seed_ratio requires --restart")
    static = (input_text(base, .01).replace("deep_amplitude=0.35", "deep_amplitude=0")
              .replace("deep_perturbation=velocity", "deep_perturbation=none")
              .replace("checkpoint_times=0.01", "checkpoint_times=0,0.01"))
    still = run(solver, output, "static", static + "max_steps=0\n")
    run(solver, output, "zero-kinetic", static + "deep_seed_ratio=1e-8\n", ranks=2,
        restart=still / "event_0000/manifest.json",
        expected_error="requires positive finite parent fluctuation kinetic energy")
    assert sha(parent_path) == parent_hash
    assert assemble(parent_path)["metadata"]["clock"] == parent["metadata"]["clock"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
