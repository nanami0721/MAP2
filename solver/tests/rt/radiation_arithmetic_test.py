#!/usr/bin/env python3
"""Ensure the weak-wave arithmetic allowance cannot waive its scope guards."""
import pathlib
import sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts'))
from radiation_fluid_metrics import np, weak_wave_allowance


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
