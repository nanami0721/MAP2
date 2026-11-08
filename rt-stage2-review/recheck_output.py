"""Read rank shards and independently reconstruct radiation and energy diagnostics."""
import hashlib
import json
from pathlib import Path

from reference import BSTAR, L, SIGMA, Grid, h5py, np


def load_output(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["format"] == "map.rt.output.v2" and summary["status"] == "success"
    config = json.loads((directory / "input.json").read_text())
    assert hashlib.sha256((directory / "input.json").read_bytes()).hexdigest() == summary["config_sha256"]
    dimension = summary["ndim"]
    grid = Grid(summary["shape"], summary["periodic_axes"][:dimension],
                summary["lower_cm"][:dimension], summary["upper_cm"][:dimension])
    assert tuple(summary["augmented_shape"][::-1]) == grid.storage_shape
    assert len(summary["shards"]) == summary["ranks"]
    saved_intensity = config.get("output_intensity", True)
    assert saved_intensity == summary["output_intensity"]
    count = summary["quadrature"]["count"]
    fields = {name: np.empty(grid.nodes) for name in ("T", "chi", "B", "J", "Qabs", "Qdiv")}
    fields["F"] = np.empty((grid.nodes, 3))
    fields["boundary"] = np.empty((count, grid.nodes))
    if saved_intensity:
        fields["I"] = np.empty((count, grid.nodes))
    seen = np.zeros(grid.nodes, dtype=int)
    ranks = set()
    rays = weights = None
    for shard in summary["shards"]:
        path = directory / shard["file"]
        assert path.resolve().parent == directory.resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == shard["sha256"]
        assert shard["rank"] not in ranks
        ranks.add(shard["rank"])
        with h5py.File(path) as f:
            ids = f["global_node_ids"][:]
            assert ids.dtype.kind in "iu"
            assert len(ids) == shard["owned_nodes"]
            assert np.all((ids >= 0) & (ids < grid.nodes)) and len(np.unique(ids)) == len(ids)
            assert np.all(f["owners"][:] == shard["rank"])
            seen[ids] += 1
            expected_indices = np.array(np.unravel_index(ids, grid.storage_shape))[::-1].T
            assert np.array_equal(f["global_indices"][:], expected_indices)
            assert np.allclose(f["coordinates_cm"][:], grid.xyz.reshape(-1, 3)[ids], rtol=0, atol=1e-8)
            current_rays, current_weights = f["angles"][:], f["weights"][:]
            if rays is None:
                rays, weights = current_rays, current_weights
            else:
                assert np.array_equal(rays, current_rays) and np.array_equal(weights, current_weights)
            for name, array in fields.items():
                values = f[name][:]
                assert np.isfinite(values).all(), name
                if name in ("I", "boundary"):
                    assert values.shape == (count, len(ids))
                    array[:, ids] = values
                else:
                    assert values.shape == ((len(ids), 3) if name == "F" else (len(ids),))
                    array[ids] = values
            if not saved_intensity:
                assert "I" not in f
    assert ranks == set(range(summary["ranks"])) and np.all(seen == 1)
    assert np.all(fields["T"] > 0) and np.all(fields["chi"] >= 0)
    assert np.all(fields["boundary"] >= 0)
    assert np.allclose(fields["B"], SIGMA/np.pi*fields["T"]**4, rtol=5e-15, atol=0)
    assert np.all(weights > 0) and abs(weights.sum()-4*np.pi) < 5e-12
    assert np.max(np.abs(np.sum(rays*rays, axis=1)-1)) < 5e-14
    return summary, grid, rays, weights, fields


def audit(directory):
    summary, grid, rays, weights, fields = load_output(directory)
    intensity_scale = max(np.max(fields["B"]), np.max(fields["boundary"]))
    moment_errors = {}
    if "I" in fields:
        assert np.all(fields["I"] >= 0)
        mean = weights @ fields["I"] / (4*np.pi)
        flux = np.einsum("q,qd,qp->pd", weights, rays, fields["I"])
        assert np.allclose(fields["J"], mean, rtol=5e-13, atol=5e-13*intensity_scale)
        assert np.allclose(fields["F"], flux, rtol=5e-13, atol=5e-13*4*np.pi*intensity_scale)
        moment_errors = dict(J=float(np.max(np.abs(mean-fields["J"]))/BSTAR),
                             F=float(np.max(np.abs(flux-fields["F"]))/(4*np.pi*BSTAR)))
    heating = 4*np.pi*fields["chi"]*(fields["J"]-fields["B"])
    assert np.allclose(fields["Qabs"], heating, rtol=5e-13,
                       atol=5e-13*4*np.pi*np.max(fields["chi"])*intensity_scale)
    interior = np.ones(grid.nodes, dtype=bool)
    indices = np.array(np.unravel_index(np.arange(grid.nodes), grid.storage_shape))[::-1].T
    for d in range(grid.dim):
        if not grid.periodic[d]:
            interior &= (indices[:, d] > 0) & (indices[:, d] < len(grid.coordinates[d])-1)
    divergence_grid = np.zeros(grid.storage_shape)
    flux_grid = fields["F"].reshape(grid.storage_shape+(3,))
    for d in range(grid.dim):
        component = flux_grid[..., d]
        axis = 2-d
        upstream = np.roll(component, 1, axis=axis)
        downstream = np.roll(component, -1, axis=axis)
        left = .5*(component+upstream)
        right = .5*(component+downstream)
        if not grid.periodic[d]:
            first = [slice(None)]*3
            last = [slice(None)]*3
            first[axis] = 1
            last[axis] = -2
            left[tuple(first)] = upstream[tuple(first)]
            right[tuple(last)] = downstream[tuple(last)]
        divergence_grid -= (right-left)/grid.spacing[d]
    divergence = divergence_grid.reshape(-1)
    assert np.allclose(fields["Qdiv"][interior], divergence[interior], rtol=5e-12,
                       atol=5e-12*intensity_scale/min(grid.spacing))
    volume = np.prod(grid.spacing)
    boundary_flux = absolute_boundary_flux = 0.
    for d in range(grid.dim):
        if grid.periodic[d]:
            continue
        for boundary_index, sign in ((0, -1), (len(grid.coordinates[d])-1, 1)):
            face = indices[:, d] == boundary_index
            for e in range(grid.dim):
                if e != d and not grid.periodic[e]:
                    face &= (indices[:, e] > 0) & (indices[:, e] < len(grid.coordinates[e])-1)
            values = sign*fields["F"][face, d]*volume/grid.spacing[d]
            boundary_flux += np.sum(values)
            absolute_boundary_flux += np.sum(np.abs(values))
    volume_heat = float(np.sum(fields["Qabs"][interior])*volume)
    volume_abs_heat = float(np.sum(np.abs(fields["Qabs"][interior]))*volume)
    div_integral = float(np.sum(divergence[interior])*volume)
    div_scale = max(absolute_boundary_flux, np.sum(np.abs(divergence[interior]))*volume,
                    intensity_scale*np.prod(grid.upper-grid.lower)/min(grid.spacing))
    assert abs(div_integral+boundary_flux) <= 1e-12*div_scale
    denominator = volume_abs_heat+absolute_boundary_flux
    result = dict(status="passed", nodes=grid.nodes, ranks=summary["ranks"],
                  intensity_saved="I" in fields, moment_errors=moment_errors,
                  volume_Qabs=volume_heat, volume_abs_Qabs=volume_abs_heat,
                  outward_boundary_flux=float(boundary_flux), absolute_boundary_flux=float(absolute_boundary_flux),
                  Qdiv_flux_difference=float(div_integral+boundary_flux),
                  energy_residual=float(abs(volume_heat+boundary_flux)/denominator) if denominator else 0.)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2))
