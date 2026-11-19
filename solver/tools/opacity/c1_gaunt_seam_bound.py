#!/usr/bin/env python3
"""Source-only extrema of Gaunt one-sided derivative jumps. No EOS solves."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial as P
from sources import Gaunt,sha256

def lagrange(nodes,a):
    p=P([1.])
    for b in range(len(nodes)):
        if a!=b:p*=P([-nodes[b],1.])/(nodes[a]-nodes[b])
    return p

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    g=Gaunt(a.source);pf=json.loads(a.preflight.read_text());rows=[]
    for seam in pf['seams']:
        if not seam['kind'].startswith('gaunt'):continue
        z=int(seam['kind'][-1]);x=math.log10(z*z*13.605693122994*1.602176634e-12/(1.380649e-16*seam['T']));k=int(np.argmin(abs(g.g-x)));x=float(g.g[k])
        il=max(0,min(k-2,len(g.g)-4));ir=max(0,min(k-1,len(g.g)-4))
        # Confirm actual source selector on the two representable sides.
        selected=[int(np.clip(np.searchsorted(g.g,np.nextafter(x,side),side="right")-2,0,len(g.g)-4)) for side in (-np.inf,np.inf)]
        if selected!=[il,ir]:raise ValueError("source side selection mismatch")
        jump=np.zeros(len(g.u))
        for i,sign in ((ir,1),(il,-1)):
            for b in range(4):jump+=sign*lagrange(g.g[i:i+4]-x,b).deriv()(0.)*g.values[:,i+b]/math.log(10)
        maximum=0.;at=None;minimum=math.inf
        # Each u branch is a cubic in local t. Extrema of p/q are roots
        # of p'q-pq'; extrema of q prove positivity over the interval.
        for uidx in range(len(g.u)-1):
            lo=max(-8.,g.u[uidx]);hi=min(2.,g.u[uidx+1])
            if hi<=lo:continue
            j=max(0,min(uidx-1,len(g.u)-4));nodes=(g.u[j:j+4]-lo)/(hi-lo)
            p=P([0.]);q=P([0.])
            for b in range(4):
                basis=lagrange(nodes,b);p+=jump[j+b]*basis;q+=g.values[j+b,k]*basis
            real=lambda rr:[float(r.real) for r in rr if abs(r.imag)<1e-9 and 0<r.real<1]
            qmin=min(q(t) for t in [0.,1.]+real(q.deriv().roots()));minimum=min(minimum,qmin)
            if qmin<=0:raise ValueError('nonpositive Gaunt branch')
            for t in [0.,1.]+real((p.deriv()*q-p*q.deriv()).roots()):
                v=float(abs(p(t)/q(t)))
                if v>maximum:maximum=v;at=lo+t*(hi-lo)
        rows.append(dict(kind=seam['kind'],T=seam['T'],gamma_grid_index=k,one_sided_branch_indices=[il,ir],maximum_absolute_logT_derivative_jump=maximum,at_log10_u=at,minimum_gaunt=minimum))
    result=dict(status='source_polynomial_extrema_only_no_opacity_or_equilibrium_solves',source_sha256=sha256(a.source),preflight_sha256=sha256(a.preflight),script_sha256=sha256(__file__),u_range=[1e-8,100],rows=rows,maximum=max(r['maximum_absolute_logT_derivative_jump'] for r in rows),interpretation='Gaunt gamma-branch contribution only: total opacity logT derivative mean jump <= this bound if other populations/terms have continuous first limits; not a full direct-reference seam measurement; root finding is floating point, not interval arithmetic')
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
