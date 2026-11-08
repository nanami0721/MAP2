"""Independent vectorized formal sweep in a constant-plus-fluctuation frame."""
import json
import math
from pathlib import Path

from recheck_output import load_output
from reference import h5py, np


class Sweep:
    def __init__(self, grid, ray, chi, source, boundary):
        self.grid = grid
        self.boundary = np.asarray(boundary, dtype=np.longdouble)
        self.source = np.asarray(source, dtype=np.longdouble)
        self.indices = np.array(np.unravel_index(np.arange(grid.nodes), grid.storage_shape))[::-1]
        incoming = np.zeros(grid.nodes, dtype=bool)
        steps = np.full((grid.dim, grid.nodes), np.inf)
        previous = self.indices.copy()
        wraps = np.zeros((grid.dim, grid.nodes), dtype=bool)
        signed_level = np.zeros(grid.nodes, dtype=int)
        for d in range(grid.dim):
            sign = 1 if ray[d] >= 0 else -1
            signed_level += self.indices[d] if sign > 0 else len(grid.coordinates[d])-1-self.indices[d]
            if ray[d] == 0:
                continue
            candidate = self.indices[d]-sign
            if grid.periodic[d]:
                wraps[d] = (candidate < 0) | (candidate >= len(grid.coordinates[d]))
                previous[d] = candidate % len(grid.coordinates[d])
                spacing = grid.spacing[d]
            else:
                incoming |= self.indices[d] == (0 if sign > 0 else len(grid.coordinates[d])-1)
                previous[d] = np.clip(candidate, 0, len(grid.coordinates[d])-1)
                spacing = np.abs(grid.coordinates[d][self.indices[d]]-grid.coordinates[d][previous[d]])
            steps[d] = spacing/abs(ray[d])
        self.incoming = incoming
        plane = np.argmin(steps, axis=0)
        distance = np.min(steps, axis=0)
        fraction = np.zeros_like(steps)
        np.divide(distance, steps, out=fraction, where=steps > 0)
        fraction = np.clip(fraction, 0, 1)
        self.donors, self.weights, self.wrapped = [], [], []
        strides = [1, grid.storage_shape[2], grid.storage_shape[2]*grid.storage_shape[1]]
        for mask in range(1 << grid.dim):
            weight = np.ones(grid.nodes)
            donor = np.zeros(grid.nodes, dtype=np.int64)
            wrapped = np.zeros(grid.nodes, dtype=bool)
            for d in range(grid.dim):
                primary = plane == d
                use_previous = primary | (bool(mask & (1 << d)) and ray[d] != 0)
                if mask & (1 << d):
                    weight *= np.where(primary | (ray[d] == 0), 0, fraction[d])
                else:
                    weight *= np.where(primary | (ray[d] == 0), 1, 1-fraction[d])
                donor += np.where(use_previous, previous[d], self.indices[d])*strides[d]
                wrapped |= use_previous & wraps[d]
            weight[incoming] = 0
            if np.any(weight):
                self.donors.append(donor)
                self.weights.append(weight)
                self.wrapped.append(wrapped & (weight > 0))
        self.seam_ids = np.unique(np.concatenate([
            donor[wrap] for donor, wrap in zip(self.donors, self.wrapped)]))
        upstream_chi = np.zeros(grid.nodes)
        self.upstream_source = np.zeros(grid.nodes, dtype=np.longdouble)
        for donor, weight in zip(self.donors, self.weights):
            upstream_chi += weight*chi[donor]
            self.upstream_source += weight.astype(np.longdouble)*self.source[donor]
        tau = (.5*(chi+upstream_chi)*distance).astype(np.longdouble)
        tau[incoming] = 0
        self.attenuation = np.exp(-tau)
        self.loss = -np.expm1(-tau)
        self.up = np.zeros(grid.nodes, dtype=np.longdouble)
        self.down = np.zeros(grid.nodes, dtype=np.longdouble)
        small = (tau > 0) & (tau < .01)
        for k in range(1, 12):
            coefficient = (-1)**(k+1)*tau[small]**k/math.factorial(k+1)
            self.up[small] += k*coefficient
            self.down[small] += coefficient
        regular = tau >= .01
        integral = self.loss[regular]/tau[regular]
        self.up[regular] = integral-self.attenuation[regular]
        self.down[regular] = 1-integral
        self.emission = self.up*self.upstream_source+self.down*self.source
        order = np.argsort(signed_level, kind="stable")
        levels, starts = np.unique(signed_level[order], return_index=True)
        self.waves = [order[begin:end] for begin, end in zip(starts, np.r_[starts[1:], len(order)])]

    def apply(self, seam_values, constant):
        """Return I-constant directly, avoiding subtraction of rounded full intensities."""
        value = np.zeros(self.grid.nodes, dtype=np.longdouble)
        value[self.incoming] = self.boundary[self.incoming]-np.longdouble(constant)
        local_source = self.emission-self.loss*np.longdouble(constant)
        for wave in self.waves:
            targets = wave[~self.incoming[wave]]
            upstream = np.zeros(len(targets), dtype=np.longdouble)
            for donor, weight, wrapped in zip(self.donors, self.weights, self.wrapped):
                source_ids = donor[targets]
                field = np.where(wrapped[targets], seam_values[source_ids], value[source_ids])
                upstream += weight[targets].astype(np.longdouble)*field
            value[targets] = self.attenuation[targets]*upstream+local_source[targets]
        return value


def check(directory):
    directory = Path(directory)
    summary, grid, rays, weights, fields = load_output(directory)
    count = len(rays)
    ids_by_angle = [[] for _ in range(count)]
    fluctuation_by_angle = [[] for _ in range(count)]
    constants = None
    for shard in summary["shards"]:
        with h5py.File(directory / shard["file"]) as f:
            offsets = f["periodic_seam_offsets"][:]
            ids = f["periodic_seam_global_ids"][:]
            fluctuation = f["periodic_seam_fluctuation"][:]
            current = f["periodic_seam_constant"][:]
            assert offsets.shape == (count+1,) and offsets[0] == 0 and offsets[-1] == len(ids)
            assert np.all(np.diff(offsets) >= 0) and ids.shape == fluctuation.shape
            assert np.isfinite(fluctuation).all() and np.isfinite(current).all()
            assert np.isin(ids, f["global_node_ids"][:]).all()
            if constants is None:
                constants = current
            else:
                assert np.array_equal(constants, current)
            for q in range(count):
                interval = slice(offsets[q], offsets[q+1])
                ids_by_angle[q].extend(ids[interval].tolist())
                fluctuation_by_angle[q].extend(fluctuation[interval].tolist())
    rows = []
    for q, ray in enumerate(rays):
        if not ids_by_angle[q]:
            assert all(not grid.periodic[d] or ray[d] == 0 for d in range(grid.dim)), "missing seam diagnostics"
            rows.append(dict(direction=q, seam_nodes=0, residual_I=0., residual_rhs=0.))
            continue
        operator = Sweep(grid, ray, fields["chi"], fields["B"], fields["boundary"][q])
        ids = np.asarray(ids_by_angle[q], dtype=int)
        assert len(np.unique(ids)) == len(ids)
        assert np.array_equal(np.sort(ids), operator.seam_ids)
        fluctuation = np.zeros(grid.nodes, dtype=np.longdouble)
        fluctuation[ids] = fluctuation_by_angle[q]
        result = operator.apply(fluctuation, constants[q])
        rhs = operator.apply(np.zeros(grid.nodes, dtype=np.longdouble), 0)
        residual = np.max(np.abs(fluctuation[ids]-result[ids]))
        scale = max(np.max(fields["B"]), np.max(fields["boundary"][q]),
                    np.max(np.abs(result+np.longdouble(constants[q]))))
        rhs_scale = np.max(np.abs(rhs[ids]))
        if rhs_scale == 0:
            rhs_scale = scale
        row = dict(direction=q, seam_nodes=len(ids), residual_I=float(residual/scale),
                   residual_rhs=float(residual/rhs_scale))
        rows.append(row)
    return dict(status="recomputed", directions=rows,
                maximum_I_residual=max(r["residual_I"] for r in rows),
                maximum_rhs_residual=max(r["residual_rhs"] for r in rows))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    args = parser.parse_args()
    print(json.dumps(check(args.directory), indent=2))
