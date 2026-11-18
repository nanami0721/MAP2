"""Raw energy/flux reconstruction for coupled radiation budget validation."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np


def checked_shards(folder, manifest):
    for shard in manifest['shards']:
        path = folder/shard['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != shard['sha256']:
            raise ValueError('fluid energy shard SHA mismatch')
        yield path


def block_slice(bid, shape, block, size=None):
    nb = shape//block
    start = np.array([bid % nb[0], bid//nb[0] % nb[1], bid//(nb[0]*nb[1])])*block
    size = block if size is None else size
    return tuple(slice(start[d], start[d]+size[d]) for d in (2, 1, 0))


def read_stage_energy(folder, rt_fields, meta):
    folder = Path(folder)
    manifest = json.loads((folder/'fluid_manifest.json').read_text())
    if manifest['status'] != 'success':
        raise ValueError('uncommitted fluid energy audit')
    for key in ('state_version', 'stage', 'attempt'):
        if manifest[key] != meta[key]:
            raise ValueError('fluid/radiation stage identity mismatch')
    c = meta['config']; D = c['ndim']; EN = 1+c['ncomp']
    shape = np.array(c['global_shape'], dtype=int)
    block = np.array(c['block_shape'], dtype=int)
    energy = np.full(tuple(shape[::-1]), np.nan)
    coverage = np.zeros_like(energy, dtype=int)
    flux = {}
    for path in checked_shards(folder, manifest):
        with h5py.File(path) as f:
            fm = json.loads(bytes(f['metadata'][:]))
            if fm['config'] != c:
                raise ValueError('fluid energy config identity mismatch')
            if fm.get('fluid_reconstruction_mode') != manifest.get('fluid_reconstruction_mode'):
                raise ValueError('fluid reconstruction mode differs across manifest/shard')
            for i, bid in enumerate(f['block_ids'][:]):
                sl = block_slice(bid, shape, block)
                energy[sl] = f['U'][i, EN]; coverage[sl] += 1
                if fm['hydro_rhs_zero']:
                    continue
                for d in range(D):
                    size = block.copy(); size[d] += 1
                    full = shape.copy(); full[d] += 1
                    if d not in flux:
                        flux[d] = np.full(tuple(full[::-1]), np.nan)
                    target = flux[d]
                    fs = block_slice(bid, shape, block, size)
                    value = f['fluid_flux_'+'xyz'[d]][i, EN]
                    old = target[fs]; common = np.isfinite(old)
                    if np.any(common) and not np.allclose(old[common], value[common], rtol=1e-12, atol=1e-14):
                        raise ValueError('shared fluid energy flux mismatch')
                    target[fs] = value
    if np.any(coverage != 1) or not np.isfinite(energy).all():
        raise ValueError('fluid energy ownership missing/duplicate/nonfinite')
    dx = [(c['bounds'][2*d+1]-c['bounds'][2*d])/shape[d] for d in range(D)]
    volume = float(np.prod(dx)); rhs = np.zeros_like(energy)
    boundary = absolute_boundary = 0.
    for d, value in flux.items():
        if not np.isfinite(value).all():
            raise ValueError('missing fluid energy face flux')
        rhs -= np.diff(value, axis=2-d)/dx[d]
        low, high = np.take(value, 0, axis=2-d), np.take(value, -1, axis=2-d)
        if c['boundary'][d] == 'periodic':
            if not np.allclose(low, high, rtol=1e-12, atol=1e-14):
                raise ValueError('periodic fluid energy seam mismatch')
        else:
            boundary += float(np.sum(high)-np.sum(low))*volume/dx[d]
            absolute_boundary += float(np.sum(abs(high))+np.sum(abs(low)))*volume/dx[d]
    # Radiation arrays use augmented node numbering; discard physical endpoints.
    aug = np.array(meta['augmented_shape'])
    q = rt_fields['Qrad'].reshape(tuple(aug[::-1]))
    cut = tuple(slice(1, -1) if d < D and not meta['periodic_axes'][d] else slice(None)
                for d in (2, 1, 0))
    pressure = c['unit_density']*c['unit_velocity']**2
    heatunit = pressure*c['unit_velocity']/c['unit_length']
    return dict(E=energy, R=rhs, Q=q[cut]/heatunit, volume=volume,
                boundary=boundary, absolute_boundary=absolute_boundary,
                energy_unit=pressure*c['unit_length']**D, config=c,
                reconstruction_mode=manifest.get('fluid_reconstruction_mode'))


def read_endpoint_energy(run, reference, time):
    candidates = []
    for path in Path(run).glob('event_*/manifest.json'):
        m = json.loads(path.read_text())
        if abs(m['clock']['time']-time) <= 1e-12*max(abs(time), 1.):
            candidates.append((m, path.parent))
    if not candidates:
        raise ValueError('actual accepted endpoint needed for raw energy audit')
    m, folder = candidates[-1]; c = reference['config']
    if m['config'] != c:
        raise ValueError('endpoint/raw fluid identity mismatch')
    shape = np.array(c['global_shape']); block = np.array(c['block_shape'])
    out = np.full(tuple(shape[::-1]), np.nan); seen = np.zeros_like(out, dtype=int)
    for path in checked_shards(folder, m):
        with h5py.File(path) as f:
            for i, bid in enumerate(f['block_ids'][:]):
                sl = block_slice(bid, shape, block)
                out[sl] = f['U'][i, 1+c['ncomp']]; seen[sl] += 1
    if np.any(seen != 1) or not np.isfinite(out).all():
        raise ValueError('actual endpoint energy coverage invalid')
    return out


def weak_wave_allowance(a, b, end, dt):
    """Frozen weak-wave branch; verify its applicability rather than assume it."""
    eps = np.finfo(float).eps; u = eps/2
    E0, E1, E2 = a['E'], b['E'], end
    R0, R1, Q0, Q1 = dt*a['R'], dt*b['R'], dt*a['Q'], dt*b['Q']
    if min(float(np.min(x)) for x in (E0, E1, E2)) <= 0:
        raise ValueError('weak wave arithmetic branch requires positive E')
    weak = max(float(np.max((abs(R0)+abs(Q0))/E0)),
               float(np.max((abs(R1)+abs(Q1))/E1)))
    if weak > .01:
        raise ValueError('weak wave arithmetic branch exceeds .01 increment condition')
    gamma = lambda n: n*u/(1-n*u)
    scale = a['volume']*a['energy_unit']
    background = float(np.sum(abs(E0)+abs(E1)+abs(E2)))*scale
    update = gamma(12)*float(np.sum(abs(E0)+abs(E1)+abs(E2)+abs(R0)+abs(R1)+abs(Q0)+abs(Q1)))*scale
    reduction = gamma(E0.size+16)*float(np.sum(abs(E2-E0)+.5*(abs(Q0)+abs(Q1))+abs(R0)+abs(R1)))*scale
    allowance = 8*eps*background
    if update+reduction > allowance:
        raise ValueError('explicit arithmetic bounds exceed weak wave envelope')
    # These checks use raw energies and fluxes, independently of the step log.
    first = E0+R0+Q0
    second = .5*E0+.5*(E1+R1)+.5*Q1
    if max(float(np.max(abs(E1-first))), float(np.max(abs(E2-second)))) > 1e-12*max(float(np.max(abs(E0))), 1.):
        raise ValueError('raw coupled energy SSPRK2 update mismatch')
    return dict(allowance_cgs=allowance, explicit_update_bound_cgs=update,
                explicit_reduction_bound_cgs=reduction,
                maximum_weak_increment_fraction=weak,
                stage_background_energy_sum_cgs=background)
