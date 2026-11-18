"""Exact T-specific spectral basis, amortized over density nodes.

No spectral thinning/level truncation. A single order4 basis at T10080 uses
about1.9GB. Release it before preparing a different T/order; one worker only.
Physics is identical to continuum.py, verified by direct means comparison.
"""
import time
import numpy as np
from continuum import KB,EV,H,C,RY_EV,FF_CONSTANT,john_coefficient


class PreparedSpectrum:
    def __init__(self,model,T,order=4,xmin=1e-8,xmax=100):
        start=time.perf_counter();self.model=model;self.T=T;self.order=order
        edges=model.knots(T,xmin,xmax);nodes,weights=np.polynomial.legendre.leggauss(order)
        middle=(edges[:-1]+edges[1:])/2;half=np.diff(edges)/2
        self.x=(middle[:,None]+half[:,None]*nodes).ravel()
        self.w=(half[:,None]*weights).ravel();x=self.x;energy=x*KB*T/EV
        if np.max(energy)>model.maximum_covered_energy:raise ValueError('outside source photon support')
        nu=energy*EV/H;stim=-np.expm1(-x);self.wavelength=C/nu*1e4
        decay=np.exp(-x);den=-np.expm1(-x)
        self.wp=self.w*x**3*decay/den/(np.pi**4/15)
        self.wr=self.w*x**4*decay/den**2/(4*np.pi**4/15)
        self.labels=[name for _,name,_,_,_ in model.transitions]+['ion_ff','ion_ff','Hminus_bf','Hminus_ff']
        self.basis=np.empty((len(self.labels),len(x)),dtype=float)
        for row,(_,_,curve,bind,scale) in enumerate(model.transitions):
            self.basis[row]=curve.evaluate(energy,bind,scale)*stim
        ff=FF_CONSTANT*T**(-.5)*nu**(-3)*stim
        self.basis[-4]=ff*model.gaunt.cubic(RY_EV*EV/(KB*T),x)
        self.basis[-3]=ff*model.gaunt.cubic(4*RY_EV*EV/(KB*T),x)
        hm_threshold=model.model.data['Hminus']['electron_affinity_eV'];curve=model.hm
        sigma=curve.evaluate(energy,threshold=hm_threshold)
        source_e=energy-hm_threshold+curve.threshold
        near=(source_e>=curve.threshold)&(source_e<curve.energy[0])
        sigma=np.where(near,curve.sigma[0]*np.maximum((source_e-curve.threshold)/
                         (curve.energy[0]-curve.threshold),0)**1.5,sigma)
        self.basis[-2]=sigma*stim
        self.basis[-1]=john_coefficient(self.wavelength,T,2)
        self.pk=self.basis@self.wp
        self.build_seconds=time.perf_counter()-start
        self.spectral_intervals=len(edges)-1
        self.memory_bytes=sum(a.nbytes for a in [self.basis,self.pk,self.wp,self.wr,self.x,self.w,self.wavelength])

    def means(self,rho,q,with_uv_envelope=True):
        start=time.perf_counter();model=self.model;state=model.model;n=q['_n'];ne=q['ne']
        ni1=n[((state.el==model.H)|(state.el==model.He))&(state.stage==1)].sum()
        ni2=n[(state.el==model.He)&(state.stage==2)].sum()
        coefficients=np.r_[[n[i] for i,_,_,_,_ in model.transitions],
                            ne*ni1,ne*4*ni2,n[state.kind=='Hminus'].sum(),n[model.ground[0]]*ne*KB*self.T]/rho
        k=coefficients@self.basis
        if np.any(k<=0) or np.any(~np.isfinite(k)):raise ValueError('nonpositive/nonfinite spectral absorption')
        P=float(coefficients@self.pk);R=float(1/np.dot(self.wr,1/k))
        components={name:float(np.dot(coefficients[np.array(self.labels)==name],self.pk[np.array(self.labels)==name])) for name in sorted(set(self.labels))}
        result=dict(planck=P,rosseland=R,component_planck=components,
                    spectral_intervals=self.spectral_intervals,quadrature_order=self.order,
                    ne=float(ne),Hminus_nuclei_fraction=q['Hminus_nuclei_fraction'],
                    equilibrium_residuals={name:float(q[name]) for name in
                        ('element_residual','charge_residual','moment_residual','chemical_macro_reaction_residual')})
        if with_uv_envelope:
            base=coefficients[-1]*self.basis[-1];variants=[];uv=self.wavelength<.1823
            for power in (None,0,1,2,3,4):
                ratio=np.ones_like(k);ratio[uv]=0. if power is None else (self.wavelength[uv]/.1823)**(power-2)
                kv=k+base*(ratio-1)
                variants.append(dict(power=power,planck=float(np.dot(self.wp,kv)),rosseland=float(1/np.dot(self.wr,1/kv))))
            result['UV_variants']=variants
            result['UV_envelope']={name:(max(v[name] for v in variants)-min(v[name] for v in variants))/result[name] for name in ('planck','rosseland')}
        result['equilibrium_initialization']=q['initialization']
        result['equilibrium_iterations']=q['iterations']
        if 'continuation_failure' in q:result['continuation_failure']=q['continuation_failure']
        result['spectral_evaluation_seconds']=time.perf_counter()-start
        return result
