"""Finite-band continuum tail envelopes, independent of density quadrature.

These bound the declared finite extensions only. Using a weight integral to
infinity as an upper bound does not extend the opacity model past its support.
Polynomial extrema use float64 with explicit outward padding; they are not
an interval-arithmetic proof or an atomic-source uncertainty bound.
"""
import math
import numpy as np
from numpy.polynomial import Polynomial
from continuum import KB,EV,H,C,RY_EV,FF_CONSTANT,JOHN_LONG,john_coefficient

CP=math.pi**4/15
CR=4*CP
LOW=(1e-10,1e-8)
HIGH=(100.,150.)

def lagrange(nodes,index):
    p=Polynomial([1.])
    for j in range(len(nodes)):
        if j!=index:p*=Polynomial([-nodes[j],1.])/(nodes[index]-nodes[j])
    return p

def gaunt_extrema(gaunt,gamma,a,b):
    x=math.log10(gamma);lo=math.log10(a);hi=math.log10(b)
    if not gaunt.g[0]<=x<=gaunt.g[-1] or not gaunt.u[0]<=lo<hi<=gaunt.u[-1]:raise ValueError('Gaunt finite-band envelope outside source')
    i=int(np.clip(np.searchsorted(gaunt.g,x,side='right')-2,0,len(gaunt.g)-4))
    values=np.zeros(len(gaunt.u))
    for q in range(4):values+=lagrange(gaunt.g[i:i+4]-x,q)(0.)*gaunt.values[:,i+q]
    edges=np.unique(np.r_[lo,gaunt.u[(gaunt.u>lo)&(gaunt.u<hi)],hi]);vmin=math.inf;vmax=-math.inf
    for left,right in zip(edges[:-1],edges[1:]):
        mid=(left+right)/2;j=int(np.clip(np.searchsorted(gaunt.u,mid,side='right')-2,0,len(gaunt.u)-4));nodes=(gaunt.u[j:j+4]-left)/(right-left);p=Polynomial([0.])
        for q in range(4):p+=values[j+q]*lagrange(nodes,q)
        points=[0.,1.]+[float(z.real) for z in p.deriv().roots() if abs(z.imag)<1e-10 and 0<z.real<1]
        vmin=min(vmin,min(float(p(t)) for t in points));vmax=max(vmax,max(float(p(t)) for t in points))
    pad=1e-10*max(1.,abs(vmin),abs(vmax));vmin-=pad;vmax+=pad
    if vmin<=0:raise ValueError('nonpositive Gaunt lower envelope')
    return dict(minimum=vmin,maximum=vmax,outward_padding=pad)

def high_weight_bounds(a=100.):
    e=math.exp(-a)
    p=e*(a**3+3*a*a+6*a+6)/(CP*(1-e))
    r=e*(a**4+4*a**3+12*a*a+24*a+24)/(CR*(1-e)**2)
    # Outward float padding also covers the independent quadrature check's
    # roundoff; it has no material effect on the frozen1e-4 source budget.
    return p*(1+1e-12),r*(1+1e-12)

def source_envelope(model,T):
    lo,hi=LOW;lamT=C*H/(KB*T)*1e4
    if lamT/hi<.3645:raise ValueError('low band not entirely in John long branch')
    # John long-branch k(x)=sum c_j*x^(-power_j); Q=x^2*k is degree6.
    powers=np.array([2,0,-1,-2,-3,-4]);theta=(np.longdouble(5040)/T)**((np.arange(1,7)+1)/2)
    co=np.asarray(1e-29*np.einsum('i,ij->j',theta,JOHN_LONG)*np.longdouble(lamT)**powers,dtype=float);degrees=2-powers
    remainder=float(sum(abs(c)*hi**int(d) for c,d in zip(co[1:],degrees[1:])))
    pad=64*np.finfo(float).eps*(abs(co[0])+remainder);Qmin=float(co[0])-remainder-pad
    if Qmin<=0:raise ValueError('John long-wave polynomial lower envelope unresolved')
    john_P=float(sum(abs(c)*(hi**(int(d)+1)-lo**(int(d)+1))/(int(d)+1) for c,d in zip(co,degrees))/CP)
    if lamT/HIGH[0]>=.1823:raise ValueError('high band not entirely in declared John UV branch')
    jhi=john_coefficient(np.array([lamT/HIGH[0],lamT/HIGH[1]]),T,2)
    ff=float(FF_CONSTANT*T**(-.5)*(KB*T/H)**(-3))
    gaunt={name:[gaunt_extrema(model.gaunt,z*z*RY_EV*EV/(KB*T),*band) for z in (1,2)] for name,band in [('low',LOW),('high',HIGH)]}
    sigma=np.array([float(np.max(curve.sigma))/scale for _,_,curve,_,scale in model.transitions])
    return dict(T=T,freefree_prefactor=ff,gaunt=gaunt,john_low_P_unit_upper=john_P,john_low_k_unit_lower=Qmin/hi**2,john_low_Q_lower=Qmin,john_Q_coefficients=co.tolist(),john_Q_degrees=degrees.tolist(),john_high_k_unit_upper=float(jhi[0]),john_high_k_unit_lower=float(jhi[1]),bf_global_sigma_upper=sigma.tolist(),Hminus_bf_global_sigma_upper=float(np.max(model.hm.sigma)))

def bound_state(coefficients,envelope,P0,R0):
    c=np.asarray(coefficients)
    if np.any(c<0) or not np.all(np.isfinite(c)) or P0<=0 or R0<=0:raise ValueError('invalid saved population coefficients/means')
    ff=envelope['freefree_prefactor'];g=envelope['gaunt'];a,b=LOW
    low_P=ff*sum(c[-4+z]*g['low'][z]['maximum'] for z in (0,1))*(b-a)/CP+c[-1]*envelope['john_low_P_unit_upper']
    low_kmin=ff*b**(-3)*(-math.expm1(-a))*sum(c[-4+z]*g['low'][z]['minimum'] for z in (0,1))+c[-1]*envelope['john_low_k_unit_lower']
    a,b=HIGH
    bf_upper=float(np.dot(c[:-4],envelope['bf_global_sigma_upper']))+c[-2]*envelope['Hminus_bf_global_sigma_upper']
    high_kmax=bf_upper+ff*a**(-3)*sum(c[-4+z]*g['high'][z]['maximum'] for z in (0,1))+c[-1]*envelope['john_high_k_unit_upper']
    high_kmin=ff*b**(-3)*(-math.expm1(-a))*sum(c[-4+z]*g['high'][z]['minimum'] for z in (0,1))+c[-1]*envelope['john_high_k_unit_lower']
    if min(low_kmin,high_kmin)<=0:raise ValueError('positive freefree opacity lower envelope unresolved')
    wp,wr=high_weight_bounds();low_I=(LOW[1]**3-LOW[0]**3)/(3*CR*low_kmin);high_P=high_kmax*wp;high_I=wr/high_kmin
    Pbound=low_P+high_P;qbound=R0*(low_I+high_I)
    return dict(deltaP_upper=float(Pbound),deltaI_upper=float(low_I+high_I),planck_relative_upper=float(Pbound/P0),rosseland_relative_upper=float(qbound/(1+qbound)),low=dict(deltaP_upper=float(low_P),deltaI_upper=float(low_I),opacity_lower=float(low_kmin)),high=dict(deltaP_upper=float(high_P),deltaI_upper=float(high_I),opacity_lower=float(high_kmin),opacity_upper=float(high_kmax)),scope='Finite extension only; analytic function envelopes with float-root outward padding, not interval arithmetic or atomic uncertainty.')
