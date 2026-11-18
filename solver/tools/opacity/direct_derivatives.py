"""Fixed-frequency derivatives of the exact monochromatic mean model.

A qualification reference accelerator, not a change to frozen generation.
Population derivatives reuse the frozen free-energy constrained KKT response.
Every explicit mass factor, thermal factor and interpolation chain is retained.
"""
import numpy as np
from continuum import KB,EV,RY_EV,JOHN_LONG,JOHN_SHORT
from prepared import PreparedSpectrum


def gaunt_gradient(gaunt,gamma2,u):
    """Derivatives dg/dln(gamma²),dg/dln(u) of the actual cubic interpolant."""
    x,y=np.broadcast_arrays(np.log10(gamma2),np.log10(u))
    if np.any((x<gaunt.g[0])|(x>gaunt.g[-1])|(y<gaunt.u[0])|(y>gaunt.u[-1])):raise ValueError('Gaunt derivative outside source')
    i=np.clip(np.searchsorted(gaunt.g,x,side='right')-2,0,len(gaunt.g)-4)
    j=np.clip(np.searchsorted(gaunt.u,y,side='right')-2,0,len(gaunt.u)-4)
    def weights(axis,index,value):
        w=[];d=[]
        for a in range(4):
            ww=np.ones_like(value)
            for b in range(4):
                if b!=a:ww*=(value-axis[index+b])/(axis[index+a]-axis[index+b])
            dd=np.zeros_like(value)
            for excluded in range(4):
                if excluded==a:continue
                part=np.ones_like(value)/(axis[index+a]-axis[index+excluded])
                for b in range(4):
                    if b!=a and b!=excluded:part*=(value-axis[index+b])/(axis[index+a]-axis[index+b])
                dd+=part
            w.append(ww);d.append(dd)
        return w,d
    wx,dx=weights(gaunt.g,i,x);wy,dy=weights(gaunt.u,j,y)
    gx=np.zeros_like(x);gy=np.zeros_like(x)
    for a in range(4):
        for b in range(4):
            value=gaunt.values[j+b,i+a]
            gx+=dx[a]*wy[b]*value;gy+=wx[a]*dy[b]*value
    return gx/np.log(10),gy/np.log(10)


def john_temperature_derivative(wavelength,T):
    """dKnet/dlnT at fixed wavelength, including the fixed UV p2 extension."""
    wavelength=np.asarray(wavelength,dtype=np.longdouble);lam=np.maximum(wavelength,np.longdouble('.1823'))
    table=np.where((lam>=np.longdouble('.3645'))[...,None,None],JOHN_LONG,JOHN_SHORT)
    powers=np.array([2,0,-1,-2,-3,-4]);p=(np.arange(1,7)+1)/2
    theta=(np.longdouble(5040)/T)**p
    derivative=1e-29*np.einsum('i,...ij,...j->...',-p*theta,table,lam[...,None]**powers)
    return np.asarray(derivative*np.where(wavelength<.1823,(wavelength/.1823)**2,1.),float)


class DerivativeSpectrum(PreparedSpectrum):
    def __init__(self,model,T,order=4):
        super().__init__(model,T,order)
        self.stim_logT=-self.x*np.exp(-self.x)/(-np.expm1(-self.x))
        self.beta=self.x/(-np.expm1(-self.x))
        self.weight_logT=self.beta-2-self.stim_logT
        self.ion_intrinsic=[]
        for z,index in ((1,-4),(2,-3)):
            gamma=z*z*RY_EV*EV/(KB*T)
            gx,gu=gaunt_gradient(model.gaunt,gamma,self.x);g=model.gaunt.cubic(gamma,self.x)
            self.ion_intrinsic.append(self.basis[index]*(-.5+self.stim_logT-(gx+gu)/g))
        self.john_intrinsic=john_temperature_derivative(self.wavelength,T)

    def coefficients(self,rho,q,dn=None,dne=None,variable=None):
        m=self.model;state=m.model;n=q['_n'];ne=q['ne']
        ion1=((state.el==m.H)|(state.el==m.He))&(state.stage==1);ion2=(state.el==m.He)&(state.stage==2)
        hm=state.kind=='Hminus';ground=m.ground[0]
        n1=n[ion1].sum();n2=n[ion2].sum()
        if variable is None:
            return np.r_[[n[i] for i,_,_,_,_ in m.transitions],ne*n1,4*ne*n2,n[hm].sum(),n[ground]*ne*KB*self.T]/rho
        mass=1. if variable=='rho' else 0.;explicit_temperature=1. if variable=='T' else 0.
        return np.r_[[dn[i]-mass*n[i] for i,_,_,_,_ in m.transitions],
            dne*n1+ne*dn[ion1].sum()-mass*ne*n1,
            4*(dne*n2+ne*dn[ion2].sum()-mass*ne*n2),
            dn[hm].sum()-mass*n[hm].sum(),
            (dn[ground]*ne+n[ground]*dne+(explicit_temperature-mass)*n[ground]*ne)*KB*self.T]/rho

    def means_and_derivatives(self,rho,q,response_h=2e-5):
        c=self.coefficients(rho,q);k=c@self.basis;P=float(c@self.pk);R=float(1/np.dot(self.wr,1/k))
        nuclei=self.model.model.prepared(rho,self.T)['N'];derivatives=[];response_residuals={}
        for variable in ('rho','T'):
            response=self.model.model.constrained_response(q,variable,h=response_h)
            dn=nuclei*response['dy'][:-1];dne=nuclei*response['dy'][-1]
            if variable=='rho':dn+=q['_n'];dne+=q['ne']
            dc=self.coefficients(rho,q,dn,dne,variable);dk=dc@self.basis
            if variable=='T':
                bound=k-c[-4]*self.basis[-4]-c[-3]*self.basis[-3]-c[-1]*self.basis[-1]
                intrinsic=bound*self.stim_logT+c[-4]*self.ion_intrinsic[0]+c[-3]*self.ion_intrinsic[1]+c[-1]*self.john_intrinsic
                dk+=intrinsic
                dP=(np.dot(self.wp,dk+k*self.beta)/P)-4
                dR=3+R*np.dot(self.wr,(dk-k*self.weight_logT)/(k*k))
            else:
                dP=float(dc@self.pk)/P;dR=R*np.dot(self.wr,dk/(k*k))
            derivatives.append([float(dP),float(dR)])
            response_residuals[variable]={name:float(response[name]) for name in
                ('weighted_Hessian_min_eigenvalue','relative_constraint_residual','KKT_active_residual','composition_response_norm')}
        return dict(planck=P,rosseland=R,log_derivatives=np.array(derivatives).T.tolist(),
                    response_h=response_h,KKT=response_residuals)
