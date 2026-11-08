"""Independent dilute LTE ideal-mixture equilibrium (cgs).

Scientific equations: Przybylski et al.2022 AppendixA. No reference software
copied. Exact algebra eliminates all elemental unknowns at fixed electron
number; the remaining log-electron scalar uses damped Newton with a bracket.
Atomic/partition data must be fully supplied and validated; no default stages.
"""
import bisect
import json
import math
import pathlib

KB=1.380649e-16
HPLANCK=6.62607015e-27
ME=9.1093837139e-28
AMU=1.66053906892e-24
EV=1.602176634e-12


def logsum(values):
    largest=max(values)
    return largest+math.log(sum(math.exp(x-largest) for x in values))


def partition(model,temperature):
    """Return lnU and dlnU/dlnT from a SINGLE explicit representation."""
    kind=model['kind']
    if kind=='hermite_log':
        xs=model['log_temperature'];ys=model['log_partition'];ds=model['slopes']
        x=math.log(temperature)
        if x<xs[0]:
            if not model.get('low_ground_extension',False):raise ValueError('partition below verified range')
            ground=model['ground_partition'];u0=math.exp(ys[0]);fraction=1-ground/u0
            theta=ds[0]/fraction
            ratio=math.exp(x-xs[0]);bell=16*ratio*ratio*(1-ratio)**2
            dbell=32*ratio*ratio*(1-ratio)*(1-2*ratio)
            perturb=math.log(model.get('low_extension_excited_factor',1))
            excited=(u0-ground)*math.exp(theta*(1-1/ratio)+perturb*bell)
            total=ground+excited
            return math.log(total),excited/total*(theta/ratio+perturb*dbell)
        if x>xs[-1]:
            if not model.get('bounded_high_extension',False):raise ValueError('partition above verified range')
            ratio=math.exp(xs[-1]-x);perturb=math.log(model.get('high_extension_partition_factor',1))
            return ys[-1]+ds[-1]*(1-ratio)+perturb*(1-ratio)**2,ds[-1]*ratio+2*perturb*(1-ratio)*ratio
        i=min(len(xs)-2,max(0,bisect.bisect_right(xs,x)-1))
        step=xs[i+1]-xs[i];u=(x-xs[i])/step
        value=(2*u**3-3*u*u+1)*ys[i]+(u**3-2*u*u+u)*step*ds[i]+(-2*u**3+3*u*u)*ys[i+1]+(u**3-u*u)*step*ds[i+1]
        deriv=((6*u*u-6*u)*ys[i]+(3*u*u-4*u+1)*step*ds[i]+(-6*u*u+6*u)*ys[i+1]+(3*u*u-2*u)*step*ds[i+1])/step
        return value,deriv
    if kind=='cardona_fixed':
        # Modified Cardona2005 eq18/26: fixed remaining-binding cutoff,
        # effective charge j+1. nstar and all excitation energies are independent
        # of density AND temperature, so derivatives follow the same U(T).
        lu,du=partition(dict(kind='levels',levels_eV_g=model['levels_eV_g']),temperature)
        cutoff=model['binding_cutoff_eV'];charge=model['effective_charge']
        nstar=math.sqrt(13.605693122994*charge*charge/cutoff)
        n0=model['tail_n0'];exc=model['ionization_eV']-cutoff
        if nstar<=n0:return lu,du
        if exc<0:raise ValueError('invalid Cardona fixed cutoff')
        weight=model['tail_weight_factor']/3*(nstar**3-n0**3)
        tail=math.log(weight)-exc*EV/(KB*temperature)
        total=logsum([lu,tail])
        return total,math.exp(lu-total)*du+math.exp(tail-total)*exc*EV/(KB*temperature)
    if kind=='levels':
        levels=model['levels_eV_g']
        logs=[math.log(g)-energy*EV/(KB*temperature) for energy,g in levels]
        lu=logsum(logs)
        derivative=sum(math.exp(a-lu)*energy*EV/(KB*temperature)
                       for a,(energy,g) in zip(logs,levels))
        return lu,derivative
    if kind=='polynomial_T':
        low,high=model['valid_temperature_K']
        if not low<=temperature<=high:
            raise ValueError('partition outside verified temperature range')
        coefficients=model['coefficients']
        value=sum(a*temperature**i for i,a in enumerate(coefficients))
        derivative=sum(i*a*temperature**i for i,a in enumerate(coefficients))
        if value<=0:raise ValueError('nonpositive partition')
        return math.log(value),derivative/value
    raise ValueError('unknown partition representation '+kind)


class Mixture:
    def __init__(self,data_path):
        self.path=pathlib.Path(data_path)
        self.data=json.loads(self.path.read_text())
        if self.data['model']!='ideal_dilute_LTE_fixed_partition_v1':
            raise ValueError('wrong physical model')
        required={'H':1,'He':2,'C':6,'N':7,'O':8,'Ne':10,'Na':11,
                  'Mg':12,'Al':13,'Si':14,'S':16,'Ar':18,'Ca':20,'Fe':26,'Ni':28}
        actual={x['symbol']:x['Z'] for x in self.data['elements']}
        if actual!=required:raise ValueError('incomplete element set')
        if abs(sum(x['mass_fraction'] for x in self.data['elements'])-1)>1e-13:
            raise ValueError('abundance mass normalization')
        for element in self.data['elements']:
            z=element['Z']
            if len(element['stages'])!=z+1:raise ValueError('missing ion stage '+element['symbol'])
            if len(element['ionization_eV'])!=z:raise ValueError('missing threshold '+element['symbol'])
            for stage in element['stages']:
                if not stage.get('source'):raise ValueError('unprovenanced stage')
                if stage.get('density_dependent',False):raise ValueError('density-dependent partition not authorized')
        for name in ['Hminus','H2','H2plus']:
            if name not in self.data:raise ValueError('missing molecule '+name)
        self.elements=self.data['elements']
        self.temperature_cache={}

    def solve(self,rho,temperature,with_populations=False):
        if not (rho>0 and temperature>0 and math.isfinite(rho+temperature)):
            raise ValueError('invalid rho,T')
        logsaha=math.log(2)+1.5*math.log(2*math.pi*ME*KB*temperature/HPLANCK**2)
        nuclei={x['symbol']:rho*x['mass_fraction']/(x['atomic_weight_u']*AMU)
                for x in self.elements}
        ntotal=sum(nuclei.values())
        if temperature not in self.temperature_cache:
            if len(self.temperature_cache)>=1024:self.temperature_cache.pop(next(iter(self.temperature_cache)))
            self.temperature_cache[temperature]={x['symbol']:[partition(stage['partition'],temperature)
                                      for stage in x['stages']] for x in self.elements}
        partitions=self.temperature_cache[temperature]
        hydrogen=next(x for x in self.elements if x['symbol']=='H')
        uh,dup=partitions['H'][0],partitions['H'][1]
        hm=partition(self.data['Hminus']['partition'],temperature)
        h2=partition(self.data['H2']['partition'],temperature)
        hp2=partition(self.data['H2plus']['partition'],temperature)
        logSH=logsaha+dup[0]-uh[0]-hydrogen['ionization_eV'][0]*EV/(KB*temperature)
        affinity=self.data['Hminus']['electron_affinity_eV']
        logSm=logsaha+uh[0]-hm[0]-affinity*EV/(KB*temperature)
        reduced_mass=.5*hydrogen['atomic_weight_u']*AMU
        transl=1.5*math.log(2*math.pi*reduced_mass*KB*temperature/HPLANCK**2)
        d0=self.data['H2']['dissociation_eV'];dp=self.data['H2plus']['dissociation_eV']
        logK0=transl+2*uh[0]-h2[0]-d0*EV/(KB*temperature)
        logKp=transl+uh[0]+dup[0]-hp2[0]-dp*EV/(KB*temperature)
        logNH=math.log(nuclei['H'])

        def populations(logne):
            logb=logsum([0,logSH-logne,logne-logSm])
            loga=math.log(2)+logNH+logsum([-logK0,logSH-logne-logKp])
            logy=math.log(2)-logsum([logb,.5*logsum([2*logb,math.log(4)+loga])])
            logh=logNH+logy
            lh=[logh,logh+logSH-logne,logh+logne-logSm,
                2*logh-logK0,2*logh+logSH-logne-logKp]
            nh=[math.exp(x) for x in lh]
            allstages={};positive=[lh[1],lh[4]]
            for element in self.elements:
                symbol=element['symbol']
                if symbol=='H':continue
                u=partitions[symbol];weights=[0.]
                for j,ion in enumerate(element['ionization_eV']):
                    weights.append(weights[-1]+logsaha-logne+u[j+1][0]-u[j][0]-ion*EV/(KB*temperature))
                norm=logsum(weights)
                stages=[nuclei[symbol]*math.exp(x-norm) for x in weights]
                allstages[symbol]=stages
                for j,x in enumerate(weights[1:],1):
                    positive.append(math.log(nuclei[symbol])+x-norm+math.log(j))
            residual=logsum(positive)-logsum([logne,lh[2]])
            return residual,nh,allstages

        # n_e cannot exceed all bare nuclear charges. The lower log bracket is
        # expanded down until charge residual changes sign; no electron floor.
        hi=math.log(sum(x['Z']*nuclei[x['symbol']] for x in self.elements))
        lo=hi-64
        while populations(lo)[0]<0 and lo>hi-20000:lo-=64
        if populations(lo)[0]<0 or populations(hi)[0]>1e-12:
            raise ArithmeticError('charge bracket failure')
        x=.5*(lo+hi)
        for iteration in range(1,129):
            residual,nh,stages=populations(x)
            if abs(residual)<=2e-13:break
            if residual>0:lo=x
            else:hi=x
            step=1e-4
            derivative=(populations(x+step)[0]-populations(x-step)[0])/(2*step)
            trial=x-residual/derivative
            if not lo<trial<hi or iteration%8==0:trial=.5*(lo+hi)
            x=trial
        else:raise ArithmeticError('charge solve nonconverged')
        ne=math.exp(x)
        h,hp,hminus,h2n,h2pn=nh
        hres=abs(h+hp+hminus+2*(h2n+h2pn)-nuclei['H'])/nuclei['H']
        charge=hp+h2pn-hminus-ne
        element_residual=hres
        particles=ne+sum(nh)
        # H2-ground zero: each separated neutral H has D0/2.
        hzero=.5*d0*EV
        energies=[hzero,hzero+hydrogen['ionization_eV'][0]*EV,
                  hzero-affinity*EV,0,(d0+hydrogen['ionization_eV'][0]-dp)*EV]
        du=[uh[1],dup[1],hm[1],h2[1],hp2[1]]
        internal=sum(n*(energy+KB*temperature*dlog)
                     for n,energy,dlog in zip(nh,energies,du))
        for element in self.elements:
            symbol=element['symbol']
            if symbol=='H':continue
            ns=stages[symbol];particles+=sum(ns)
            element_residual=max(element_residual,abs(sum(ns)/nuclei[symbol]-1))
            cumulative=0
            for j,n in enumerate(ns):
                internal+=n*(cumulative+KB*temperature*partitions[symbol][j][1])
                charge+=j*n
                if j<len(element['ionization_eV']):cumulative+=element['ionization_eV'][j]*EV
        charge_residual=abs(charge)/ntotal
        if max(element_residual,charge_residual)>1e-10:
            raise ArithmeticError('equilibrium conservation residual')
        pressure=particles*KB*temperature
        energy=(1.5*pressure+internal)/rho
        electron_degeneracy=ne*(HPLANCK/math.sqrt(2*math.pi*ME*KB*temperature))**3/2
        electron_radius=(3/(4*math.pi*ne))**(1/3)
        electron_charge=4.803204712570263e-10
        gamma_e=electron_charge**2/(electron_radius*KB*temperature)
        charge_second=ne+hp+hminus+h2pn
        for symbol,ns in stages.items():charge_second+=sum(j*j*n for j,n in enumerate(ns))
        debye=math.sqrt(KB*temperature/(4*math.pi*electron_charge**2*charge_second))
        result=dict(p=pressure,e=energy,T=temperature,ne=ne,iterations=iteration,
                    neutral_ground_packing=ntotal*4*math.pi/3*(5.29177210544e-9)**3,
                    electron_coulomb_gamma=gamma_e,debye_lowering_eV=electron_charge**2/(debye*EV),
                    element_residual=element_residual,charge_residual=charge_residual,
                    electron_degeneracy=electron_degeneracy)

        if with_populations:
            result['ionic_fractions']={symbol:[n/nuclei[symbol] for n in ns] for symbol,ns in stages.items()}
            result['hydrogen_nuclei_fractions']={'H':h/nuclei['H'],'Hplus':hp/nuclei['H'],'Hminus':hminus/nuclei['H'],'H2':2*h2n/nuclei['H'],'H2plus':2*h2pn/nuclei['H']}
        return result
