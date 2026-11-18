"""Population-consistent isolated-atom LTE continuum, cgs.

This is a candidate physical model, not a complete solar opacity. Required
H/He continua only. No scattering, metal continua, lines or molecular opacity.
Uses frozen nonideal microstate populations, with no ideal H-minus rebuilding.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from sources import Curve, Gaunt, hydrogen, helium, helium_labels, hminus, RY_EV

SOLVER=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SOLVER/'tools/eos'))
from generate_free_energy import frozen_model
from nonideal_chemistry import clean

KB=1.380649e-16
EV=1.602176634e-12
H=6.62607015e-27
C=2.99792458e10
# Rybicki & Lightman Eq.5.18b (e in Gaussian esu; thermal Maxwellian ff).
E_ESU=4.803204712570263e-10
ME=9.1093837139e-28
FF_CONSTANT=(4*E_ESU**6/(3*ME*H*C))*np.sqrt(2*np.pi/(3*KB*ME))
JOHN_LONG=np.array([
 [0,0,0,0,0,0],
 [2483.3460,285.8270,-2054.2910,2827.7760,-1341.5370,208.9520],
 [-3449.8890,-1158.3820,8746.5230,-11485.6320,5303.6090,-812.9390],
 [2200.0400,2427.7190,-13651.1050,16755.5240,-7510.4940,1132.7380],
 [-696.2710,-1841.4000,8624.9700,-10051.5300,4400.0670,-655.0200],
 [88.2830,444.5170,-1863.8640,2095.2880,-901.7880,132.9850]],dtype=np.longdouble)
JOHN_SHORT=np.array([
 [518.1021,-734.8666,1021.1775,-479.0721,93.1373,-6.4285],
 [473.2636,1443.4137,-1977.3395,922.3575,-178.9275,12.3600],
 [-482.2089,-737.1616,1096.8827,-521.1341,101.7963,-7.0571],
 [115.5291,169.6374,-245.6490,114.2430,-21.9972,1.5097],
 [0,0,0,0,0,0],[0,0,0,0,0,0]],dtype=np.longdouble)


def john_coefficient(wavelength_um,T,uv_power=2):
    """John1988 Eq6 Tables3a/b; NET alpha/(n_Hground * electron pressure).

    Fit has stimulated emission already included: do not multiply (1-e^-u).
    UV power=None means zero, used only in sensitivity qualification.
    """
    # Canonicalize representational roundoff only, not physical extrapolation.
    if abs(T-10080)<=8*np.finfo(float).eps*10080:T=10080.
    if abs(T-1400)<=8*np.finfo(float).eps*1400:T=1400.
    if not 1400 <= T <= 10080: raise ValueError('John temperature outside fit')
    wavelength=np.asarray(wavelength_um,dtype=np.longdouble)
    lam=np.maximum(wavelength,np.longdouble('.1823'))
    table=np.where((lam>=np.longdouble('.3645'))[...,None,None],JOHN_LONG,JOHN_SHORT)
    powers=np.array([2,0,-1,-2,-3,-4])
    theta=(np.longdouble(5040)/T)**((np.arange(1,7)+1)/2)
    value=1e-29*np.einsum('i,...ij,...j->...',theta,table,lam[...,None]**powers)
    uv=wavelength<.1823
    value=np.where(uv,0. if uv_power is None else value*(wavelength/.1823)**uv_power,value)
    if np.any(value<0): raise ValueError('negative John coefficient')
    return np.asarray(value,float)


class Continuum:
    def __init__(self,source_dir):
        self.model,self.bundle=frozen_model(SOLVER/'data/eos/solar-nonideal-microphysics-v3.json')
        source_dir=Path(source_dir)
        self.hydrogen=hydrogen(source_dir/'h1.px.1-40.extracted.txt')
        self.helium=helium(source_dir/'he1.px.ls.txt')
        labels=helium_labels(source_dir/'he1.en.ls.txt')
        self.gaunt=Gaunt(source_dir/'gauntff.dat')
        self.hm=hminus(source_dir/'McLaughlin2017Hminusbf.dat')
        self.transitions=[];self.mapping=[];self.shell_cache={}
        self.helium_labels=labels
        self.H=self.model.elements.index(next(e for e in self.model.elements if e['symbol']=='H'))
        self.He=self.model.elements.index(next(e for e in self.model.elements if e['symbol']=='He'))
        # NIST labels restored from the exact frozen rows: both en and g must match.
        nist={}
        for rr in csv.DictReader((SOLVER/'data/eos/raw/nist/levels/He_1.csv').read_text().splitlines()):
            r={clean(k):clean(v) for k,v in rr.items() if k}
            try: nist.setdefault((float(r['Level (eV)']),float(r['g'])),[]).append(r)
            except (ValueError,KeyError): pass
        for i,state in enumerate(self.model.states):
            elem,stage,charge,energy,g,mass,r,c,kind,exc=state
            symbol=self.model.elements[elem]['symbol']
            if symbol not in ('H','He') or kind not in ('nist_low','rydberg'):continue
            if symbol=='H':
                chi=self.model.elements[elem]['ionization_eV'][0]
                bind=chi-exc;n=int(round(np.sqrt(chi/bind)))
                curve=self.shell(n);scale=1.;name='HI_bf';label=f'H n={n}'
            elif stage==1:
                chi=self.model.elements[elem]['ionization_eV'][1]
                bind=chi-exc;n=int(round(np.sqrt(chi/bind)))
                curve=self.shell(n);scale=4.;name='HeII_bf';label=f'HeII n={n}'
            elif stage==0:
                chi=self.model.elements[elem]['ionization_eV'][0];bind=chi-exc
                name='HeI_bf'
                if kind=='nist_low':
                    matches=nist.get((exc,g),[])
                    if len(matches)!=1:raise ValueError(f'ambiguous frozen HeI label {i} {matches}')
                    row=matches[0];term=row['Term'];config=row['Configuration']
                    term_match=__import__('re').fullmatch(r'(\d+)([SPDFGHIK])([*]?)',term)
                    if term_match is None:raise ValueError(f'unsupported HeI term {term}')
                    spin=int(term_match[1]);L='SPDFGHIK'.index(term_match[2]);parity=int(bool(term_match[3]))
                    n=1 if config=='1s2' else int(__import__('re').search(r'\.(\d+)',config)[1])
                    key=labels[(n,spin,L,parity)]
                    curve=self.helium[key];scale=1.;label=f'{config} {term} J={row["J"]}'
                else:
                    audit=next(a for a in self.model.audit if a['symbol']=='He' and a['stage']==0)
                    n=int(round(np.sqrt(audit['Rydberg_eV']/bind)))
                    scale=bind*n*n/RY_EV;curve=self.shell(n);label=f'HeI shell n={n} Zeff²={scale:.15g}'
            else:continue
            self.transitions.append((i,name,curve,bind,scale))
            self.mapping.append(dict(index=i,symbol=symbol,stage=stage,kind=kind,
                                     label=label,threshold_eV=bind,scale=scale,
                                     source_label=list(curve.label),g=g,excitation_eV=exc))
        self.maximum_covered_energy=min((curve.energy[-1]-curve.threshold)*scale+bind
             for _,_,curve,bind,scale in self.transitions)
        self.ground=np.flatnonzero((self.model.el==self.H)&(self.model.stage==0)&(self.model.exc==0))
        if len(self.ground)!=1:raise ValueError('HI ground must be unique')

    def shell(self,n):
        if n not in self.shell_cache:
            curves=[self.hydrogen[n,l] for l in range(n)]
            threshold=RY_EV/n**2
            grid=np.unique(np.concatenate([c.knots(threshold) for c in curves]))
            grid=grid[grid>=threshold]
            sigma=sum((2*l+1)*c.evaluate(grid,threshold) for l,c in enumerate(curves))/n**2
            self.shell_cache[n]=Curve(grid,sigma,threshold,('Hshell',n))
        return self.shell_cache[n]

    def equilibrium(self,rho,T,guess=None):
        if not (np.isfinite(rho) and rho>0 and np.isfinite(T) and T>0):raise ValueError('illegal state')
        try:
            q=self.model.solve(rho,T,guess=guess)
        except (ArithmeticError,ValueError,OverflowError) as continuation_error:
            if guess is None:raise
            # Same equations/tolerances, restart with the frozen default seed.
            # A bad continuation seed is not a reason to remove a valid state.
            q=self.model.solve(rho,T)
            q['continuation_failure']=str(continuation_error)
        # Same frozen domain_controls element/charge and macro-reaction budgets;
        # extra moment guard is stricter than the previous preliminary 1e-8.
        if (max(q['element_residual'],q['charge_residual'])>1e-10 or
            q['chemical_macro_reaction_residual']>1e-9 or q['moment_residual']>1e-10):
            raise ValueError('equilibrium residual failure')
        return q

    def knots(self,T,xmin=1e-8,xmax=100):
        kT=KB*T/EV
        values=[np.geomspace(xmin,xmax,700),np.array([.1823,.3645])]
        values=values[:1]+[1.2398419843320026/np.array([.1823,.3645])/kT]
        values += [curve.knots(bind,scale)/kT for _,_,curve,bind,scale in self.transitions]
        values += [self.hm.knots(threshold=self.model.data['Hminus']['electron_affinity_eV'])/kT]
        result=np.unique(np.concatenate(values))
        return np.r_[xmin,result[(result>xmin)&(result<xmax)],xmax]

    def components(self,rho,T,energy,q=None,uv_power=2,tail_power=-3.,he_tail_reference=False,gaunt_method="cubic"):
        q=self.equilibrium(rho,T) if q is None else q
        n=q['_n'];ne=q['ne'];energy=np.asarray(energy)
        if np.max(energy)>self.maximum_covered_energy:
            raise ValueError('photon energy outside complete source coverage; no high-energy extrapolation')
        nu=energy*EV/H;u=energy*EV/(KB*T);stim=-np.expm1(-u)
        out={k:np.zeros_like(energy) for k in ('HI_bf','HeI_bf','HeII_bf')}
        for i,name,curve,bind,scale in self.transitions:
            if he_tail_reference and name=='HeI_bf' and curve.label[0]=='Hshell' and curve.label[1]<=10:
                nn=curve.label[1];sigma=np.zeros_like(energy)
                for L in range(nn):
                    for spin in (1,3):
                        key=self.helium_labels.get((nn,spin,L,L%2))
                        weight=spin*(2*L+1)/(4*nn*nn)
                        ref=self.helium[key] if key is not None else self.hydrogen[nn,L]
                        rs=1. if key is not None else scale
                        sigma+=weight*ref.evaluate(energy,bind,rs,tail_power)
                out[name]+=n[i]*sigma
            else:
                out[name] += n[i]*curve.evaluate(energy,bind,scale,tail_power)
        for name in out:out[name]*=stim
        ff=np.zeros_like(energy)
        ni1=n[((self.model.el==self.H)|(self.model.el==self.He))&(self.model.stage==1)].sum()
        ni2=n[(self.model.el==self.He)&(self.model.stage==2)].sum()
        for z,ni in ((1,ni1),(2,ni2)):
            gaunt_function=self.gaunt.cubic if gaunt_method=='cubic' else self.gaunt.evaluate
            ff+=ni*z*z*gaunt_function(z*z*RY_EV*EV/(KB*T),u)
        out['ion_ff']=FF_CONSTANT*ne*T**(-.5)*nu**(-3)*stim*ff
        # source physical threshold is matched to frozen EOS electron affinity.
        hm_threshold=self.model.data['Hminus']['electron_affinity_eV']
        sigma=self.hm.evaluate(energy,threshold=hm_threshold,tail_power=tail_power)
        source_e=energy-hm_threshold+self.hm.threshold
        near=(source_e>=self.hm.threshold)&(source_e<self.hm.energy[0])
        sigma=np.where(near,self.hm.sigma[0]*np.maximum((source_e-self.hm.threshold)/
                    (self.hm.energy[0]-self.hm.threshold),0)**1.5,sigma)
        out['Hminus_bf']=n[self.model.kind=='Hminus'].sum()*sigma*stim
        wavelength=C/nu*1e4
        out['Hminus_ff']=n[self.ground[0]]*ne*KB*T*john_coefficient(wavelength,T,uv_power)
        return {name:alpha/rho for name,alpha in out.items()}

    def means(self,rho,T,order=2,q=None,uv_power=2,tail_power=-3.,xmin=1e-8,xmax=100,he_tail_reference=False,gaunt_method="cubic",with_uv_envelope=False):
        """Gauss-Legendre on union of every shifted source knot and each edge.

        All discontinuities are interval boundaries; source resonances are never
        skipped by a uniform spectral grid. Exact denominator integrals used.
        """
        q=self.equilibrium(rho,T) if q is None else q
        edges=self.knots(T,xmin,xmax)
        if he_tail_reference:
            extra=[]
            for _,name,curve,bind,scale in self.transitions:
                if name=="HeI_bf" and curve.label[0]=="Hshell" and curve.label[1]<=10:
                    nn=curve.label[1]
                    for L in range(nn):
                        for spin in (1,3):
                            key=self.helium_labels.get((nn,spin,L,L%2))
                            if key is not None:extra.extend(self.helium[key].knots(bind)/(KB*T/EV))
            a=np.asarray(extra);edges=np.unique(np.r_[edges,a[(a>xmin)&(a<xmax)]])
        nodes,weights=np.polynomial.legendre.leggauss(order)
        middle=(edges[:-1]+edges[1:])/2;half=np.diff(edges)/2
        x=(middle[:,None]+half[:,None]*nodes).ravel();w=(half[:,None]*weights).ravel()
        parts=self.components(rho,T,x*KB*T/EV,q,uv_power,tail_power,he_tail_reference,gaunt_method)
        k=sum(parts.values())
        if np.any(~np.isfinite(k)) or np.any(k<=0):raise ValueError('nonpositive continuum')
        decay=np.exp(-x);den=-np.expm1(-x)
        wp=x**3*decay/den;wr=x**4*decay/den**2
        P=np.dot(w,wp*k)/(np.pi**4/15)
        R=(4*np.pi**4/15)/np.dot(w,wr/k)
        component_P={name:float(np.dot(w,wp*v)/(np.pi**4/15)) for name,v in parts.items()}
        result=dict(planck=float(P),rosseland=float(R),component_planck=component_P,
                    spectral_intervals=len(edges)-1,quadrature_order=order,
                    ne=float(q['ne']),Hminus_nuclei_fraction=q['Hminus_nuclei_fraction'],
                    equilibrium_residuals={name:float(q[name]) for name in
                       ('element_residual','charge_residual','moment_residual','chemical_macro_reaction_residual')})
        if with_uv_envelope:
            wavelength=C/(x*KB*T/H)*1e4;edge=.1823
            base=parts['Hminus_ff'];variants=[]
            for power in (None,0,1,2,3,4):
                ratio=np.ones_like(x)
                uv=wavelength<edge
                ratio[uv]=0. if power is None else (wavelength[uv]/edge)**(power-2)
                kv=k+base*(ratio-1)
                variants.append(dict(power=power,planck=float(np.dot(w,wp*kv)/(np.pi**4/15)),
                                     rosseland=float((4*np.pi**4/15)/np.dot(w,wr/kv))))
            result['UV_variants']=variants
            result['UV_envelope']={name:(max(v[name] for v in variants)-min(v[name] for v in variants))/result[name]
                                   for name in ('planck','rosseland')}
        return result
