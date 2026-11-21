"""Raw energy/flux reconstruction for coupled radiation budget validation."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np


def checked_shards(folder, manifest):
    ranks = set(); files = set()
    if not manifest['shards']: raise ValueError('empty fluid shard manifest')
    for shard in manifest['shards']:
        name = shard['file']
        if not isinstance(name,str) or Path(name).name != name or type(shard['rank']) is not int or shard['rank']<0 or shard['rank'] in ranks or name in files:
            raise ValueError('unsafe/duplicate fluid shard identity')
        ranks.add(shard['rank']); files.add(name)
        path = folder/name
        if path.resolve().parent!=folder.resolve(): raise ValueError('unsafe fluid shard path')
        if hashlib.sha256(path.read_bytes()).hexdigest() != shard['sha256']:
            raise ValueError('fluid energy shard SHA mismatch')
        yield path


def checked_output_shards(folder,manifest):
    """Authenticate schema3/4/5 output shards; their schema has no rank key."""
    from nd_metrics import assemble
    folder=Path(folder);path=folder/'manifest.json'
    if json.loads(path.read_text())!=manifest:raise ValueError('detached output manifest')
    if manifest.get('schema_version') not in (3,4,5):raise ValueError('unsupported output schema')
    names=set();paths=[]
    for shard in manifest['shards']:
        name=shard['file']
        if not isinstance(name,str) or Path(name).name!=name or name in names:raise ValueError('unsafe/duplicate output shard')
        names.add(name);p=folder/name
        if p.resolve().parent!=folder.resolve() or hashlib.sha256(p.read_bytes()).hexdigest()!=shard['sha256']:raise ValueError('output shard SHA/path mismatch')
        if not isinstance(shard['block_ids'],list) or any(type(x) is not int or x<0 for x in shard['block_ids']):raise ValueError('invalid output manifest block IDs')
        with h5py.File(p) as f:
            ids=f['block_ids'][:]
            if ids.dtype.kind not in 'iu' or ids.ndim!=1:raise ValueError('invalid integral output block IDs')
        paths.append(p)
    assemble(path) # actual embedded metadata, SHA, fields and complete ownership
    yield from paths


def block_slice(bid, shape, block, size=None):
    nb = shape//block
    start = np.array([bid % nb[0], bid//nb[0] % nb[1], bid//(nb[0]*nb[1])])*block
    size = block if size is None else size
    return tuple(slice(start[d], start[d]+size[d]) for d in (2, 1, 0))


def read_stage_energy(folder, rt_fields, meta, retain_raw=False):
    folder = Path(folder)
    manifest = json.loads((folder/'fluid_manifest.json').read_text())
    if manifest.get('format') != 'map.radiation.fluid.rhs.audit.v1': raise ValueError('unsupported fluid audit format')
    if manifest['status'] != 'success':
        raise ValueError('uncommitted fluid energy audit')
    for key in ('state_version', 'stage', 'attempt'):
        if type(manifest[key]) is not int or type(meta[key]) is not int or manifest[key]<0 or manifest[key] != meta[key]:
            raise ValueError('fluid/radiation stage identity mismatch')
    c = meta['config']; D = c['ndim']; EN = 1+c['ncomp']
    shape = np.array(c['global_shape'], dtype=int)
    block = np.array(c['block_shape'], dtype=int)
    energy = np.full(tuple(shape[::-1]), np.nan)
    coverage = np.zeros_like(energy, dtype=int)
    flux = {}; hydro_zero = None
    solar = c.get('solar_column')
    vertical = None if solar is None else solar['vertical_axis']
    mass_faces = None
    if solar is not None:
        face_shape = shape.copy()
        face_shape[vertical] += 1
        mass_faces = np.full(tuple(face_shape[::-1]), np.nan)
    for path in checked_shards(folder, manifest):
        with h5py.File(path) as f:
            fm = json.loads(bytes(f['metadata'][:]))
            if fm.get('format') != manifest['format']: raise ValueError('fluid shard format mismatch')
            if f['U'].dtype.kind!='f' or f['U'].dtype.itemsize!=8: raise ValueError('fluid energy is not binary64')
            shard = next(x for x in manifest['shards'] if x['file'] == path.name)
            if type(fm['rank']) is not int or fm['rank'] != shard['rank']: raise ValueError('fluid shard rank mismatch')
            if f['U'].shape != (len(f['block_ids']), 2+c['ncomp']+(max(0,c['ncomp']-D) if c['physics']=='ideal_mhd' else 0), *block[::-1]):
                raise ValueError('fluid U shape mismatch')
            for key in ('state_version', 'stage', 'attempt'):
                if type(fm[key]) is not int or fm[key] != manifest[key]: raise ValueError('fluid shard stage identity mismatch')
            if fm['build'] != meta['build']: raise ValueError('fluid/radiation build mismatch')
            if type(fm['hydro_rhs_zero']) is not bool: raise ValueError('invalid hydro RHS identity')
            if fm['hydro_rhs_zero'] != (c['radiation']['mode']=='thermal_only'): raise ValueError('hydro RHS mode/config mismatch')
            if hydro_zero is None: hydro_zero = fm['hydro_rhs_zero']
            if hydro_zero != fm['hydro_rhs_zero']: raise ValueError('cross-rank hydro RHS mismatch')
            if fm['config'] != c:
                raise ValueError('fluid energy config identity mismatch')
            if fm.get('fluid_reconstruction_mode') != manifest.get('fluid_reconstruction_mode'):
                raise ValueError('fluid reconstruction mode differs across manifest/shard')
            ids=f['block_ids'][:]
            if ids.dtype.kind not in 'iu' or ids.ndim!=1: raise ValueError('invalid integral fluid block IDs')
            for i, bid in enumerate(ids):
                if bid < 0 or bid >= np.prod(shape//block): raise ValueError('invalid fluid block ID')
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
                    dataset=f['fluid_flux_'+'xyz'[d]]
                    if dataset.dtype.kind!='f' or dataset.dtype.itemsize!=8: raise ValueError('fluid flux is not binary64')
                    value = dataset[i, EN]
                    if value.shape != tuple(size[::-1]) or not np.isfinite(value).all(): raise ValueError('invalid fluid flux shape/nonfinite')
                    old = target[fs]; common = np.isfinite(old)
                    if np.any(common) and not np.array_equal(old[common], value[common]):
                        raise ValueError('shared fluid energy flux mismatch')
                    target[fs] = value
                    if d == vertical:
                        mass = dataset[i, 0]
                        if mass.shape != tuple(size[::-1]) or not np.isfinite(mass).all():
                            raise ValueError('invalid vertical mass face flux')
                        old = mass_faces[fs]
                        common = np.isfinite(old)
                        if np.any(common) and not np.array_equal(old[common], mass[common]):
                            raise ValueError('shared fluid mass flux mismatch')
                        mass_faces[fs] = mass
    if np.any(coverage != 1) or not np.isfinite(energy).all():
        raise ValueError('fluid energy ownership missing/duplicate/nonfinite')
    if not hydro_zero and set(flux) != set(range(D)): raise ValueError('missing active flux axis')
    dx = [(c['bounds'][2*d+1]-c['bounds'][2*d])/shape[d] for d in range(D)]
    volume = float(np.prod(dx)); rhs = np.zeros_like(energy)
    boundary = absolute_boundary = 0.
    for d, value in flux.items():
        if not np.isfinite(value).all():
            raise ValueError('missing fluid energy face flux')
        rhs -= np.diff(value, axis=2-d)/dx[d]
        low, high = np.take(value, 0, axis=2-d), np.take(value, -1, axis=2-d)
        if c['boundary'][d] == 'periodic':
            if not np.array_equal(low, high):
                raise ValueError('periodic fluid energy seam mismatch')
        else:
            boundary += float(np.sum(high)-np.sum(low))*volume/dx[d]
            absolute_boundary += float(np.sum(abs(high))+np.sum(abs(low)))*volume/dx[d]
    gravity_work = absolute_gravity_work = 0.
    solar_mass = solar_potential = None
    if mass_faces is not None:
        from solar_metrics import gravity_solver
        if not np.isfinite(mass_faces).all():
            raise ValueError('missing vertical mass face flux')
        axis = 2 - vertical
        lower = np.take(mass_faces, range(shape[vertical]), axis=axis)
        upper = np.take(mass_faces, range(1, shape[vertical] + 1), axis=axis)
        g = gravity_solver(c)
        work = .5 * g * (lower + upper)
        rhs += work
        gravity_work = float(np.sum(work)) * volume
        absolute_gravity_work = float(np.sum(np.abs(work))) * volume
        area = volume / dx[vertical]
        solar_mass = [-float(np.sum(np.take(mass_faces, 0, axis=axis))) * area,
                      float(np.sum(np.take(mass_faces, -1, axis=axis))) * area]
        solar_potential = [0., -g * dx[vertical] * shape[vertical] * solar_mass[1]]
    # Radiation arrays use augmented node numbering; discard physical endpoints.
    aug = np.array(meta['augmented_shape'])
    if retain_raw and (rt_fields['Qrad'].dtype.kind!='f' or rt_fields['Qrad'].dtype.itemsize!=8): raise ValueError('raw Qrad proof requires binary64')
    q = rt_fields['Qrad'].reshape(tuple(aug[::-1]))
    cut = tuple(slice(1, -1) if d < D and not meta['periodic_axes'][d] else slice(None)
                for d in (2, 1, 0))
    pressure = c['unit_density']*c['unit_velocity']**2
    heatunit = pressure*c['unit_velocity']/c['unit_length']
    if q[cut].shape != energy.shape or not np.isfinite(q[cut]).all(): raise ValueError('raw Q coverage invalid')
    return dict(raw_rt_volume=float(np.prod([(meta['upper_cm'][d]-meta['lower_cm'][d])/shape[d] for d in range(D)])),
                raw_flux=flux if retain_raw else None, raw_Q=q[cut].copy() if retain_raw else None, dx=dx, hydro_rhs_zero=hydro_zero,
                attempt=meta['attempt'], stage=meta['stage'],
                E=energy, R=rhs, Q=q[cut]/heatunit, volume=volume,
                boundary=boundary, absolute_boundary=absolute_boundary,
                gravity_work=gravity_work, absolute_gravity_work=absolute_gravity_work,
                solar_mass=solar_mass, solar_potential=solar_potential,
                raw_mass_flux=mass_faces if retain_raw else None,
                energy_unit=pressure*c['unit_length']**D, config=c, build=meta['build'],
                state_version=meta['state_version'],
                reconstruction_mode=manifest.get('fluid_reconstruction_mode'))


def read_endpoint_energy(run, reference, time):
    # Prefixes stopped by max_steps have a committed snapshot_final rather than
    # a scheduled event. Both must carry the same accepted execution identity.
    from nd_metrics import assemble
    run = Path(run); summary = json.loads((run/'run_summary.json').read_text())
    if not np.isfinite(time) or float(summary['time']) != time:
        raise ValueError('endpoint is not the actual accepted terminal clock')
    paths = sorted(run.glob('event_*/manifest.json'))
    final = run/'snapshot_final/manifest.json'
    if final.exists(): paths.append(final)
    candidates = []
    for path in paths:
        if path.parent.name.endswith('.tmp'): continue
        m = json.loads(path.read_text()); clock = m['clock']
        if path == final and (isinstance(clock['time'], bool) or
                              not isinstance(clock['time'], (int, float)) or
                              not np.isfinite(clock['time']) or clock['time'] != time):
            raise ValueError('snapshot_final accepted terminal clock mismatch')
        if float(clock['time']) != time: continue
        if (any(type(clock[key]) is not int for key in ('nstep','retries','rejected')) or
            isinstance(clock['time'], bool) or isinstance(clock['dt'], bool) or
            clock['nstep'] != reference['state_version']+1 or
            clock['nstep'] != summary['nstep'] or
            clock['retries'] != summary['retry_count'] or
            clock['rejected'] != summary['rejected_attempts'] or
            not np.isfinite(clock['dt']) or clock['dt'] <= 0):
            raise ValueError('endpoint accepted clock mismatch')
        if m['config'] != reference['config'] or m['build'] != reference['build']:
            raise ValueError('endpoint/raw fluid identity mismatch')
        for key in ('source_sha256','dependency_sha256','binary_sha256','input_sha256'):
            if m[key] != summary[key]:
                raise ValueError('endpoint/run execution identity mismatch '+key)
        # The normal raw reader checks schema/layout, embedded metadata,
        # safe shard paths, SHA, exact block IDs and complete finite coverage.
        fields = assemble(path)
        candidates.append((clock, fields['U'][1+m['config']['ncomp']]))
    if not candidates:
        raise ValueError('actual accepted endpoint needed for raw energy audit')
    clock, energy = candidates[0]
    for other_clock, other_energy in candidates[1:]:
        if other_clock != clock or not np.array_equal(other_energy, energy):
            raise ValueError('duplicate accepted endpoint candidates disagree')
    return energy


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
