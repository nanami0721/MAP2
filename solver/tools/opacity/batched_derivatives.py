"""Batched exact spectral/derivative contractions, bounded density batches.

The physical formulas are identical to direct_derivatives.py. Grouping the
base and response coefficient rows in one matrix product reuses the large
spectral basis in cache instead of rereading it for separate matrix vectors.
"""
import numpy as np
from direct_derivatives import DerivativeSpectrum


def response_packet(spectrum,rho,q):
    coeff=[spectrum.coefficients(rho,q)];responses={}
    nuclei=spectrum.model.model.prepared(rho,spectrum.T)['N']
    for h in (2e-5,1e-5):
        for variable in ('rho','T'):
            r=spectrum.model.model.constrained_response(q,variable,h=h)
            dn=nuclei*r['dy'][:-1];dne=nuclei*r['dy'][-1]
            if variable=='rho':dn+=q['_n'];dne+=q['ne']
            coeff.append(spectrum.coefficients(rho,q,dn,dne,variable))
            responses[f'{variable}:{h}']={name:float(r[name]) for name in
                ('weighted_Hessian_min_eigenvalue','relative_constraint_residual','KKT_active_residual','composition_response_norm')}
    return dict(coefficients=np.array(coeff),KKT=responses,
       equilibrium_residuals={name:float(q[name]) for name in
          ('element_residual','charge_residual','moment_residual','chemical_macro_reaction_residual')},
       equilibrium_initialization=q['initialization'],equilibrium_iterations=q['iterations'])


class BatchedDerivativeSpectrum(DerivativeSpectrum):
    def evaluate_packets(self,packets,with_uv_envelope=True):
        coefficients=np.concatenate([p['coefficients'] for p in packets])
        spectra=coefficients@self.basis;pk=coefficients@self.pk;result=[]
        for index,packet in enumerate(packets):
            c=packet['coefficients'][0];block=spectra[5*index:5*index+5];k=block[0]
            if np.any(k<=0) or np.any(~np.isfinite(block)):raise ValueError('invalid batched monochromatic absorption/response')
            P=float(pk[5*index]);R=float(1/np.dot(self.wr,1/k))
            bound=k-c[-4]*self.basis[-4]-c[-3]*self.basis[-3]-c[-1]*self.basis[-1]
            intrinsic=bound*self.stim_logT+c[-4]*self.ion_intrinsic[0]+c[-3]*self.ion_intrinsic[1]+c[-1]*self.john_intrinsic
            derivative=[]
            for offset in (1,3):
                dr=block[offset];dt=block[offset+1]+intrinsic
                dP_r=float(pk[5*index+offset])/P
                dR_r=R*np.dot(self.wr,dr/(k*k))
                dP_T=np.dot(self.wp,dt+k*self.beta)/P-4
                dR_T=3+R*np.dot(self.wr,(dt-k*self.weight_logT)/(k*k))
                derivative.append(np.array([[dP_r,dP_T],[dR_r,dR_T]]))
            variants=[];uv=self.wavelength<.1823;base=c[-1]*self.basis[-1]
            for power in ((None,0,1,2,3,4) if with_uv_envelope else (2,)):
                ratio=np.ones_like(k);ratio[uv]=0. if power is None else (self.wavelength[uv]/.1823)**(power-2)
                kv=k+base*(ratio-1)
                variants.append(dict(power=power,planck=float(np.dot(self.wp,kv)),rosseland=float(1/np.dot(self.wr,1/kv))))
            means=dict(planck=P,rosseland=R)
            envelope={name:(max(v[name] for v in variants)-min(v[name] for v in variants))/means[name] for name in means}
            result.append(dict(means=means,log_derivatives=derivative[1].tolist(),
                 response_h_halving_change=np.abs(derivative[0]-derivative[1]).tolist(),KKT=packet['KKT'],UV_envelope=envelope,
                 equilibrium_residuals=packet['equilibrium_residuals'],equilibrium_initialization=packet['equilibrium_initialization'],
                 equilibrium_iterations=packet['equilibrium_iterations']))
        return result
