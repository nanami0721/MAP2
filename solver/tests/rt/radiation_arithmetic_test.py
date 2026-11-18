#!/usr/bin/env python3
"""Ensure the weak-wave arithmetic allowance cannot waive its scope guards."""
import pathlib
import sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts'))
from radiation_fluid_metrics import np, weak_wave_allowance
from radiation_arithmetic import qabs_identity_consistent


def states(count=8, q=1e-4, initial=1.):
    E0 = np.full(count, initial)
    E1 = E0+q
    E2 = .5*E0+.5*E1+.5*q
    common = dict(R=np.zeros(count), Q=np.full(count, q), volume=1., energy_unit=1.)
    return dict(E=E0, **common), dict(E=E1, **common), E2


def rejected(args, reason):
    try:
        weak_wave_allowance(*args, 1.)
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError('out-of-scope arithmetic allowance was accepted')


a,b,end = states()
r = weak_wave_allowance(a,b,end,1.)
assert r['maximum_weak_increment_fraction'] <= .01
assert r['explicit_update_bound_cgs']+r['explicit_reduction_bound_cgs'] <= r['allowance_cgs']
rejected(states(q=.02), '.01 increment')
rejected(states(initial=-1.), 'positive E')
rejected(states(count=65536,q=.001), 'explicit arithmetic bounds')
bad = end.copy();bad[0] += 1e-5
rejected((a,b,bad), 'SSPRK2 update')
print('weak-wave arithmetic applicability and raw-update guards passed')

# Net heating is much smaller than emission: reconstructing B can perturb the
# subtraction by a few emission ulps. Damage exceeding that explicit envelope
# must still fail, including exact equilibrium.
B=np.array([2.3e10,2.3e10]);chi=np.array([1e-10,1e-10]);J=B+np.array([1e5,0.])
expected=4*np.pi*chi*(J-B);qscale=max(abs(expected))
arithmetic=8*np.finfo(float).eps*4*np.pi*chi*B
assert qabs_identity_consistent(expected+.5*arithmetic,chi,J,B,qscale)
assert not qabs_identity_consistent(expected+4*arithmetic,chi,J,B,qscale)
print('weak-net-heating Qabs arithmetic and corruption checks passed')
