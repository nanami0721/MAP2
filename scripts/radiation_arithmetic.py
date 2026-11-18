"""Explicit arithmetic allowances for stored radiation identities."""
import numpy as np


def qabs_identity_consistent(Qabs, chi, J, Bsource, qscale):
    expected = 4*np.pi*chi*(J-Bsource)
    # T*T*T*T versus T**4 can differ by a few ulps of B even when
    # J-B is tiny. Preserve the existing relative and net-heating terms.
    arithmetic = 8*np.finfo(float).eps*(4*np.pi*chi*Bsource)
    limit = 1e-11*abs(expected)+qscale*1e-12+arithmetic
    return bool(np.all(abs(Qabs-expected) <= limit))
