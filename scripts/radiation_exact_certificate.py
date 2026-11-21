"""Option A: fail-closed, per-cell exact-rational SSPRK2 storage certificate.

Inputs are authenticated raw *faces*, raw cgs Q and actual stored energies.
Never reconstruct this proof from the rounded divergence or converted Q arrays.
The final target is E0+dt*(rhs0+rhs1)/2, not a rounded predictor substitute.
Only the final half-ULP storage bound is allowed; no operation-count envelope.
"""
import math
from fractions import Fraction as F
import numpy as np


def exact_storage_certificate(a, b, end, dt, original_limit_cgs=None, dt_seconds=None, normalization_cgs=None):
    if a['config'] != b['config'] or a['build'] != b['build']:
        raise ValueError('exact certificate stage config/build mismatch')
    if (a['stage'], b['stage']) != (0, 1) or a['state_version'] != b['state_version'] or a['attempt'] != b['attempt']:
        raise ValueError('exact certificate RK stage identity mismatch')
    c = a['config']; D = c['ndim']
    if c['physics'] not in ('euler', 'ideal_mhd') or D not in (1, 2, 3):
        raise ValueError('exact certificate unsupported physics/geometry')
    if not math.isfinite(dt) or dt <= 0 or a['dx'] != b['dx']:
        raise ValueError('exact certificate invalid dt/geometry')
    # Freeze binary64 unit conversion exactly as used by the solver and parent
    # rational reference, then represent its result as a rational number.
    pressure = c['unit_density']*(c['unit_velocity']*c['unit_velocity'])
    heat = pressure/(c['unit_length']/c['unit_velocity'])
    if not math.isfinite(heat) or heat <= 0:
        raise ValueError('exact certificate invalid heat unit')
    shape = tuple(c['global_shape'][::-1])
    solar = c.get('solar_column')
    vertical = None if solar is None else solar['vertical_axis']
    if solar is not None:
        from solar_metrics import gravity_solver
        gravity = F(gravity_solver(c))
        mass_shape = list(shape)
        mass_shape[2-vertical] += 1
    for s in (a, b):
        if s['E'].shape != shape or s['raw_Q'].shape != shape:
            raise ValueError('exact certificate cell coverage mismatch')
        expected = set() if s['hydro_rhs_zero'] else set(range(D))
        if set(s['raw_flux']) != expected:
            raise ValueError('exact certificate omitted flux axis')
        for d, flux in s['raw_flux'].items():
            fs = list(shape); fs[2-d] += 1
            if flux.shape != tuple(fs) or not np.isfinite(flux).all():
                raise ValueError('exact certificate face coverage mismatch')
        if not np.isfinite(s['E']).all() or not np.isfinite(s['raw_Q']).all():
            raise ValueError('exact certificate nonfinite cells')
        if solar is not None:
            mass = s['raw_mass_flux']
            if mass is None or mass.shape != tuple(mass_shape) or not np.isfinite(mass).all():
                raise ValueError('exact certificate vertical mass flux coverage mismatch')
    if end.dtype.kind!='f' or end.dtype.itemsize!=8: raise ValueError('exact certificate endpoint requires binary64')
    if end.shape != shape or not np.isfinite(end).all():
        raise ValueError('exact certificate final coverage mismatch')
    def rhs(s, idx):
        result = F(float(s['raw_Q'][idx]))/F(heat)
        for d, flux in s['raw_flux'].items():
            hi = list(idx); hi[2-d] += 1
            result -= (F(float(flux[tuple(hi)]))-F(float(flux[idx])))/F(float(s['dx'][d]))
        if solar is not None:
            mass = s['raw_mass_flux']
            hi = list(idx)
            hi[2-vertical] += 1
            result += gravity * (F(float(mass[idx])) + F(float(mass[tuple(hi)]))) / 2
        return result
    # Restrict the candidate proof to finite normal stored arithmetic.
    # IEEE subnormal/overflow cases need a separately qualified contract.
    tiny=np.finfo(float).tiny
    for s in (a,b):
        arrays = [s['E'],s['raw_Q'],*s['raw_flux'].values()]
        if solar is not None:
            arrays.append(s['raw_mass_flux'])
        for values in arrays:
            if values.dtype.kind!='f' or values.dtype.itemsize!=8: raise ValueError('exact certificate raw arrays require binary64')
            if np.any((abs(values)>0)&(abs(values)<tiny)): raise ValueError('exact certificate subnormal raw value unsupported')
    for v in [float(dt),heat,*a['dx'],a['volume'],a['energy_unit']]:
        if not math.isfinite(v) or v<tiny: raise ValueError('exact certificate scale out of range')
    bound = F(0); budget_residual=F(0); dt = F(float(dt))
    for idx in np.ndindex(shape):
        e = F(float(a['E'][idx])); r0 = rhs(a, idx); r1 = rhs(b, idx)
        predictor = e+dt*r0; final = e+dt*(r0+r1)/2
        if any(x and (abs(x)<F(tiny) or abs(x)>F(float(np.finfo(float).max))) for x in (predictor,final)):
            raise ValueError('exact certificate target outside normal range')
        if abs(float(end[idx]))<tiny: raise ValueError('exact certificate zero/subnormal final unsupported')
        budget_residual += F(float(end[idx]))-e-dt*(r0+r1)/2
        # CPython Fraction->float performs nearest-even binary64 rounding.
        if float(predictor) != b['E'][idx]:
            raise ValueError('exact certificate predictor not nearest-even at '+str(idx))
        if float(final) != end[idx]:
            raise ValueError('exact certificate final not nearest-even at '+str(idx))
        v = float(end[idx]); lo = math.nextafter(v, -math.inf); hi = math.nextafter(v, math.inf)
        if not math.isfinite(lo) or not math.isfinite(hi):
            raise ValueError('exact certificate storage neighbor nonfinite')
        bound += max(F(hi)-F(v), F(v)-F(lo))/2
    conversion=F(float(a['volume']))*F(float(a['energy_unit']))
    bound *= conversion; budget_residual *= conversion
    raw_cgs_residual=None
    if dt_seconds is not None:
        if not math.isfinite(dt_seconds) or dt_seconds<=0: raise ValueError('exact cgs dt invalid')
        source=F(0); boundary=F(0); norm=F(0); gravity_work=F(0)
        for s in (a,b):
            qsum=sum((F(float(v)) for v in s['raw_Q'].flat),F(0))
            qabs=sum((abs(F(float(v))) for v in s['raw_Q'].flat),F(0))
            source+=F(float(dt_seconds))*qsum*F(s['raw_rt_volume'])/2
            norm+=F(float(dt_seconds))*qabs*F(s['raw_rt_volume'])/2
            if solar is not None:
                mass = s['raw_mass_flux']
                lower = np.take(mass, range(shape[2-vertical]), axis=2-vertical)
                upper = np.take(mass, range(1, shape[2-vertical]+1), axis=2-vertical)
                rates = sum((F(float(lo))+F(float(hi)) for lo, hi in
                             zip(lower.flat, upper.flat)), F(0))
                gravity_work += dt * rates * gravity * conversion / 4
            for d,flux in s['raw_flux'].items():
                if c['boundary'][d]=='periodic': continue
                low=np.take(flux,0,axis=2-d);high=np.take(flux,-1,axis=2-d)
                signed=sum((F(float(v)) for v in high.flat),F(0))-sum((F(float(v)) for v in low.flat),F(0))
                absolute=sum((abs(F(float(v))) for v in high.flat),F(0))+sum((abs(F(float(v))) for v in low.flat),F(0))
                area=F(float(s['volume']))/F(float(s['dx'][d]))
                boundary+=dt*signed*area*F(float(s['energy_unit']))/2
                norm+=dt*absolute*area*F(float(s['energy_unit']))/2
        delta=sum((F(float(end[idx]))-F(float(a['E'][idx])) for idx in np.ndindex(shape)),F(0))*conversion
        raw_cgs_residual=delta+boundary-source-gravity_work
        if normalization_cgs is None or abs(float(norm)-normalization_cgs)>1e-12*max(float(norm),1e-300):
            raise ValueError('exact cgs raw normalization mismatch')
        if original_limit_cgs is None or abs(raw_cgs_residual)>F(float(original_limit_cgs))+bound:
            raise ValueError('exact raw cgs budget exceeds original plus storage bound')
    # This budget independently telescopes the saved face divergence and Q,
    # with exact rational solver units; it does not trust the logged delta.
    if original_limit_cgs is not None and abs(budget_residual)>F(float(original_limit_cgs))+bound:
        raise ValueError('exact rational budget exceeds original plus storage bound')
    # Round bound upward, never underestimate its rational value.
    upper = float(bound)
    if F(upper) < bound: upper = math.nextafter(upper, math.inf)
    return dict(status='pass',method='exact_rational_per_cell_nearest_even_v1',
                exact_raw_cgs_residual=None if raw_cgs_residual is None else float(raw_cgs_residual),
                exact_signed_budget_residual_cgs=float(budget_residual),
                exact_budget_residual_numerator=str(budget_residual.numerator),
                exact_budget_residual_denominator=str(budget_residual.denominator),
                cells=math.prod(shape), predictor_nearest_even_cells=math.prod(shape),
                final_nearest_even_cells=math.prod(shape),storage_bound_cgs=upper,
                storage_bound_exact_numerator=str(bound.numerator),
                storage_bound_exact_denominator=str(bound.denominator))
