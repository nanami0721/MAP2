#!/usr/bin/env python3
"""Frequency-resolved isothermal slab vs gray means, with analytic angles.

E2/E3 are evaluated from convergent exponential-integral series/continued
fraction and checked against independent adaptive angular quadrature. A dense
log-tau cache accelerates profiles; its interpolation error is separately
measured. No opacity-table interpolation or SC transport enters this result.
"""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
from continuum import Continuum,KB,H,C
from sources import sha256

GAMMA=.577215664901532860606512090082402431
SIGMA=2*np.pi**5*KB**4/(15*H**3*C**2)


def expn23(tau):
    tau=np.asarray(tau,float);e2=np.empty_like(tau);e3=np.empty_like(tau);loss=np.empty_like(tau)
    zero=tau==0;e2[zero]=1.;e3[zero]=.5;loss[zero]=0.
    small=(tau>0)&(tau<=1)
    x=tau[small];term=-x;series=term.copy()
    for k in range(2,40):
        term*=-x/k;addition=term/k;series+=addition
        if np.all(abs(addition)<=2e-17*np.maximum(abs(series),1e-300)):break
    e1=-GAMMA-np.log(x)-series;ex=np.exp(-x)
    e2[small]=ex-x*e1;e3[small]=(ex*(1-x)+x*x*e1)/2
    loss[small]=(-np.expm1(-x)+x*ex-x*x*e1)/2
    high=(tau>1)&(tau<746);x=tau[high]
    b=x+3.;c=np.full_like(x,1e300);d=1/b;answer=d.copy()
    for i in range(1,250):
        a=-i*(2+i);b+=2;d=1/(a*d+b);c=b+a/c;delta=c*d;answer*=delta
        if np.all(abs(delta-1)<4e-15):break
    else:raise ValueError('E3 continued fraction did not converge')
    ex=np.exp(-x);e3[high]=answer*ex;e2[high]=(ex-2*e3[high])/x;loss[high]=.5-e3[high]
    huge=tau>=746;e2[huge]=0.;e3[huge]=0.;loss[huge]=.5
    if np.any(tau<0) or np.any(~np.isfinite(tau)):raise ValueError('invalid optical depth')
    return e2,e3,loss


def angular_reference(tau,n,loss=False):
    """Independent adaptive Gauss integration directly over mu in [0,1]."""
    nodes16,w16=np.polynomial.legendre.leggauss(16);nodes32,w32=np.polynomial.legendre.leggauss(32)
    scale=tau if loss else (np.exp(-tau)/(tau+n))
    tolerance=1e-12*max(scale,1e-290)
    def value(a,b,nodes,weights):
        mu=(a+b)/2+(b-a)*nodes/2
        f=mu*(-np.expm1(-tau/mu)) if loss else mu**(n-2)*np.exp(-tau/mu)
        return (b-a)/2*np.dot(weights,f)
    def adapt(a,b,tol,depth):
        v16=value(a,b,nodes16,w16);v32=value(a,b,nodes32,w32)
        if abs(v16-v32)<=tol or depth>=50:return v32
        middle=(a+b)/2
        return adapt(a,middle,tol/2,depth+1)+adapt(middle,b,tol/2,depth+1)
    return float(adapt(0.,1.,tolerance,0))


class AngularCache:
    def __init__(self):
        self.axis=np.arange(-45.,np.log(746),3e-5)
        tau=np.exp(self.axis);e2,e3,loss=expn23(tau)
        self.loge2=np.log(np.maximum(e2,1e-320));self.loge3=np.log(np.maximum(e3,1e-320));self.logloss=np.log(loss)
    def values(self,tau):
        tau=np.asarray(tau);logtau=np.log(np.maximum(tau,1e-300))
        e2=np.exp(np.interp(logtau,self.axis,self.loge2));e3=np.exp(np.interp(logtau,self.axis,self.loge3))
        loss=np.exp(np.interp(logtau,self.axis,self.logloss))
        small=tau<np.exp(self.axis[0]);e2=np.where(small,1.,e2);e3=np.where(small,.5,e3);loss=np.where(small,tau,loss)
        e2=np.where(tau>=746,0.,e2);e3=np.where(tau>=746,0.,e3);loss=np.where(tau>=746,.5,loss)
        return e2,e3,loss


def self_check(cache):
    rows=[]
    for tau in (0.,1e-12,1e-8,1e-4,.01,.1,1.,10.,100.,1000.):
        a,b,loss=expn23(np.array([tau]));r2=angular_reference(tau,2) if tau<746 else 0.
        r3=angular_reference(tau,3) if tau<746 else 0.
        rl=angular_reference(tau,3,loss=True) if tau>0 else 0.
        rows.append(dict(tau=tau,E2=float(a[0]),E3=float(b[0]),loss=float(loss[0]),
            E2_relative_error=abs(float(a[0])-r2)/max(abs(r2),1e-290),
            E3_relative_error=abs(float(b[0])-r3)/max(abs(r3),1e-290),
            loss_relative_error=abs(float(loss[0])-rl)/max(abs(rl),1e-290)))
    rng=np.random.default_rng(2026111801);tau=np.exp(rng.uniform(-40,np.log(100),10000))
    exact=expn23(tau);fitted=cache.values(tau)
    interp=[float(np.max(abs(a/b-1))) for a,b in zip(fitted,exact)]
    if max(max(r['E2_relative_error'],r['E3_relative_error'],r['loss_relative_error']) for r in rows)>1e-9:
        raise ValueError('independent angular reference self-check failed')
    if max(interp)>2e-8:raise ValueError('angular cache interpolation failed')
    return dict(independent_angular_checks=rows,cache_max_relative_error_E2_E3_loss=interp)


def depth_integral_lookup(cache,order):
    """Independent column integration: integral E2(t) dt, transformed t=z/(1-z).

    It directly integrates the Q profile, without the E3 boundary antiderivative.
    Truncation t80 has exp(-80) tail. Dense log-tau interpolation is checked
    against a separately refined GL rule and the surface result below.
    """
    axis=np.linspace(-45,np.log(1e25),18000);tau=np.exp(axis)
    nodes,weights=np.polynomial.legendre.leggauss(order);upper=np.minimum(tau,80);zmax=upper/(1+upper)
    result=np.zeros_like(tau)
    for node,weight in zip(nodes,weights):
        z=zmax*(node+1)/2;t=z/(1-z);e2,_,_=cache.values(t)
        result+=weight*zmax/2*e2/(1-z)**2
    return axis,np.log(result)


def profile_spectrum(model,q,rho,T,Tbath,M,fractions,cache,order,xmin=1e-8,xmax=100):
    edges=model.knots(T,xmin,xmax);nodes,weights=np.polynomial.legendre.leggauss(order)
    middle=(edges[:-1]+edges[1:])/2;half=np.diff(edges)/2
    x=(middle[:,None]+half[:,None]*nodes).ravel();w=(half[:,None]*weights).ravel()
    k=sum(model.components(rho,T,x*KB*T/1.602176634e-12,q).values())
    prefactor=2*(KB*T)**4/(H**3*C**2)
    B=prefactor*x**3*np.exp(-x)/(-np.expm1(-x))
    xb=x*T/Tbath;Bb=prefactor*x**3*np.exp(-xb)/(-np.expm1(-xb));delta=Bb-B
    records=[]
    for fraction in fractions:
        tau1=k*M*fraction;tau2=k*M*(1-fraction)
        e21,e31,l1=cache.values(tau1);e22,e32,l2=cache.values(tau2)
        difference=np.where(np.maximum(tau1,tau2)<=1,l2-l1,e31-e32)
        J=float(np.dot(w,B+.5*delta*(e21+e22)))
        F=float(2*np.pi*np.dot(w,delta*difference))
        Q=float(2*np.pi*rho*np.dot(w,k*delta*(e21+e22)))
        records.append(dict(fraction=fraction,J=J,F=F,Q=Q))
    _,_,loss=cache.values(k*M)
    heat=float(4*np.pi*np.dot(w,delta*loss))
    # Use actual outgoing face flux difference, not a sampled profile integral.
    outward=records[-1]['F']-records[0]['F']
    return dict(profile=records,integrated_heating_per_area=heat,outward_surface_flux=outward,
                analytic_energy_absolute_defect=abs(heat+outward),spectral_points=len(x)),(x,w,k,delta)


def gray_profile(kappa,rho,T,Tbath,M,fractions,cache):
    B=SIGMA*T**4/np.pi;delta=SIGMA*(Tbath**4-T**4)/np.pi;records=[]
    for f in fractions:
        e21,e31,l1=[float(z) for z in cache.values(np.array(kappa*M*f))]
        e22,e32,l2=[float(z) for z in cache.values(np.array(kappa*M*(1-f)))]
        d=l2-l1 if kappa*M<=1 else e31-e32
        records.append(dict(fraction=f,J=B+.5*delta*(e21+e22),F=2*np.pi*delta*d,Q=2*np.pi*rho*kappa*delta*(e21+e22)))
    loss=float(cache.values(np.array(kappa*M))[2]);heat=4*np.pi*delta*loss
    return dict(kappa=kappa,profile=records,integrated_heating_per_area=heat)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--cases',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--self-check-only',action='store_true');args=ap.parse_args()
    if args.output.exists():raise ValueError('fresh reference output required')
    cases=json.loads(args.cases.read_text())
    if cases['status']!='parent_frozen':raise ValueError('parent-frozen gray cases required')
    start=time.perf_counter();cache=AngularCache();checks=self_check(cache);print('angular self-check passed',flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.self_check_only:
        args.output.write_text(json.dumps(checks,indent=2)+'\n');return
    axis,u128=depth_integral_lookup(cache,128);_,u256=depth_integral_lookup(cache,256)
    depth_refinement=float(np.max(abs(np.expm1(u128-u256))))
    if depth_refinement>1e-5:raise ValueError('independent depth quadrature needs refinement')
    model=Continuum(args.sources);rows=[];rho=cases['density_g_cm3'];fractions=cases['fractional_mass_depth']
    for T in cases['material_temperature_K']:
        q=model.equilibrium(rho,T);means=model.means(rho,T,4,q)
        for Tbath in cases['bath_temperature_K']:
            for M in cases['column_mass_g_cm2']:
                low,_=profile_spectrum(model,q,rho,T,Tbath,M,fractions,cache,2)
                ref,arrays=profile_spectrum(model,q,rho,T,Tbath,M,fractions,cache,4)
                x,w,k,delta=arrays
                Fscale=SIGMA*abs(Tbath**4-T**4);Qscale=4*rho*means['planck']*Fscale;Hscale=2*Fscale
                convergence={name:max(abs(a[name]-b[name]) for a,b in zip(low['profile'],ref['profile']))/scale
                    for name,scale in [('J',SIGMA*max(T,Tbath)**4/np.pi),('F',Fscale),('Q',Qscale)]}
                convergence['integrated_heating_per_area']=abs(low['integrated_heating_per_area']-ref['integrated_heating_per_area'])/Hscale
                if max(convergence.values())>1e-4:
                    high,arrays=profile_spectrum(model,q,rho,T,Tbath,M,fractions,cache,8)
                    convergence={name:max(abs(a[name]-b[name]) for a,b in zip(high['profile'],ref['profile']))/scale
                        for name,scale in [('J',SIGMA*max(T,Tbath)**4/np.pi),('F',Fscale),('Q',Qscale)]}
                    convergence['integrated_heating_per_area']=abs(high['integrated_heating_per_area']-ref['integrated_heating_per_area'])/Hscale
                    ref=high;x,w,k,delta=arrays
                    if max(convergence.values())>1e-4:raise ValueError('spectral reference convergence failed')
                extended,_=profile_spectrum(model,q,rho,T,Tbath,M,fractions,cache,4,xmin=1e-10,xmax=150)
                cutoff={name:max(abs(a[name]-b[name]) for a,b in zip(extended['profile'],ref['profile']))/scale
                        for name,scale in [('J',SIGMA*max(T,Tbath)**4/np.pi),('F',Fscale),('Q',Qscale)]}
                if max(cutoff.values())>1e-4:raise ValueError('spectral cutoff convergence failed')
                numeric_u=np.exp(np.interp(np.log(k*M),axis,u256))
                depth_heat=float(4*np.pi*np.dot(w,delta*numeric_u))
                depth_error=abs(depth_heat+ref['outward_surface_flux'])/Hscale
                if depth_error>1e-5:raise ValueError('independent Q depth integration failed')
                gray={}
                for mean in ('planck','rosseland'):
                    g=gray_profile(means[mean],rho,T,Tbath,M,fractions,cache);errors=[]
                    for a,b in zip(g['profile'],ref['profile']):
                        errors.append(dict(fraction=a['fraction'],J_relative_error=(a['J']-b['J'])/b['J'],
                             F_scaled_error=(a['F']-b['F'])/Fscale,Q_scaled_error=(a['Q']-b['Q'])/Qscale,
                             Q_relative_error=(a['Q']-b['Q'])/b['Q'] if abs(b['Q'])>=1e-12*Qscale else None))
                    g.update(profile_errors=errors,heating_scaled_error=(g['integrated_heating_per_area']-ref['integrated_heating_per_area'])/Hscale)
                    gray[mean]=g
                rows.append(dict(rho=rho,Tmaterial=T,Tbath=Tbath,column_mass=M,means=means,spectral=ref,gray=gray,
                    spectral_refinement=convergence,spectral_cutoff_change=cutoff,independent_depth_heating=depth_heat,
                    independent_depth_energy_scaled_defect=depth_error))
                args.output.write_text(json.dumps(dict(status='gray_model_reference_results',case_sha256=sha256(args.cases),
                   model_sha256=cases['continuum_model_sha256'],angular_checks=checks,depth_quadrature_relative_refinement=depth_refinement,
                   spectral_x_temperature='material_temperature',elapsed_seconds=time.perf_counter()-start,rows=rows),indent=2,allow_nan=False)+'\n')
                print(T,Tbath,M,{name:gray[name]['heating_scaled_error'] for name in gray},flush=True)
                del arrays;gc.collect()


if __name__=='__main__':main()
