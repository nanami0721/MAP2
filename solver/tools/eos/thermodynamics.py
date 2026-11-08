"""Independent direct-equilibrium finite-difference thermodynamic diagnostics."""
import math
from chemistry import AMU,KB


def source_knots(model):
    if hasattr(model,"source_knots_cache"):return model.source_knots_cache
    values=set()
    partitions=[s['partition'] for e in model.elements for s in e['stages']]
    partitions += [model.data[name]['partition'] for name in ['Hminus','H2','H2plus']]
    for p in partitions:
        values.update(math.exp(x) for x in p.get('log_temperature',[]))
    model.source_knots_cache=sorted(values)
    return model.source_knots_cache


def direct_thermo(model,rho,T):
    q=model.solve(rho,T)
    eps=2e-5
    left=model.solve(rho*(1-eps),T);right=model.solve(rho*(1+eps),T)
    distances=[abs(math.log(T/x)) for x in source_knots(model)]
    knot=any(x<1e-10 for x in distances)
    step=min([eps]+[.2*x for x in distances if x>=1e-10])
    if knot or T<=1500:
        up=model.solve(rho,T*(1+step));up2=model.solve(rho,T*(1+2*step))
        cv=(-3*q['e']+4*up['e']-up2['e'])/(2*step*T)
        pt=(-3*q['p']+4*up['p']-up2['p'])/(2*step*T)
    else:
        down=model.solve(rho,T*(1-step));up=model.solve(rho,T*(1+step))
        cv=(up['e']-down['e'])/(2*step*T);pt=(up['p']-down['p'])/(2*step*T)
    pr=(right['p']-left['p'])/(2*eps*rho)
    er=(right['e']-left['e'])/(2*eps*rho)
    cs2=pr+pt*(q['p']/rho**2-er)/cv
    scale=(q['e']+q['p']/rho)/rho
    q.update(cv=cv,p_rho=pr,p_T=pt,e_rho=er,cs2=cs2,
             Maxwell=(er-(q['p']-T*pt)/rho**2)/scale,
             derivative_convention='right one-sided at source knots' if knot else 'centered')
    return q


def nuclei_number(model,rho):
    return sum(rho*x['mass_fraction']/(x['atomic_weight_u']*AMU) for x in model.elements)


def relative_sensitivity(base,other,nuclei):
    return {k:abs(other[k]-base[k])/max(abs(base[k]),nuclei*1e-10 if k=='ne' else 1e-300)
            for k in ['p','e','ne','cs2','cv']}


def validity_reasons(q,T,manifest):
    reasons=[]
    if min(q['p'],q['e'],q['ne'],q['cv'],q['p_rho'],q['cs2'])<=0:reasons.append('nonpositive_thermodynamic_derivative')
    if abs(q['Maxwell'])>manifest['max_Maxwell_residual']:reasons.append('Maxwell_residual')
    if q['electron_degeneracy']>manifest['max_electron_degeneracy']:reasons.append('electron_degeneracy')
    if q['electron_coulomb_gamma']>manifest['max_electron_coulomb_gamma']:reasons.append('electron_Coulomb')
    if q['debye_lowering_eV']*1.602176634e-12/(KB*T)>manifest['max_debye_lowering_over_kT']:reasons.append('Debye_lowering')
    if q['neutral_ground_packing']>manifest['max_neutral_ground_packing']:reasons.append('neutral_ground_packing')
    return reasons
