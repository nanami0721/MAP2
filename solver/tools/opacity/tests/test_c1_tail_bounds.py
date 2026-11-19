"""Analytic unit checks; no physical populations or source integrations."""
import math,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from c1_tail_bounds import CP,CR,LOW,HIGH,gaunt_extrema,high_weight_bounds,source_envelope,bound_state
from continuum import KB,EV,H,C,RY_EV,john_coefficient

class PolynomialGaunt:
    g=np.linspace(-6,10,81);u=np.linspace(-16,13,146)
    values=2+.01*g[None,:]+.02*u[:,None]+.005*u[:,None]**2
    @staticmethod
    def actual(gamma,x):return 2+.01*np.log10(gamma)+.02*np.log10(x)+.005*np.log10(x)**2

class BoundsTests(unittest.TestCase):
    def test_weight_envelopes(self):
        t,w=np.polynomial.legendre.leggauss(128);x=125+25*t;ww=25*w;e=np.exp(-x)
        p=np.dot(ww,x**3*e/(1-e))/CP;r=np.dot(ww,x**4*e/(1-e)**2)/CR
        P,R=high_weight_bounds();self.assertLessEqual(p,P);self.assertLessEqual(r,R)
        x=np.geomspace(1e-10,1e-8,100);self.assertTrue(np.all(x**3/np.expm1(x)<=x*x*(1+1e-14)))

    def test_actual_cubic_extrema(self):
        g=PolynomialGaunt();gamma=10**.3
        for a,b in (LOW,HIGH):
            e=gaunt_extrema(g,gamma,a,b);x=np.geomspace(a,b,2001);actual=g.actual(gamma,x)
            self.assertLess(e['minimum'],float(actual.min()));self.assertGreater(e['maximum'],float(actual.max()))
            self.assertLess(float(actual.min())-e['minimum'],1e-7);self.assertLess(e['maximum']-float(actual.max()),1e-7)

    def test_positive_component_envelope(self):
        # A polynomial Gaunt and a toy positive constant bound-free component;
        # these coefficients are mathematical unit inputs, not EOS populations.
        model=type('ToyModel',(),dict(gaunt=PolynomialGaunt(),transitions=[],hm=type('Curve',(),{'sigma':np.array([1.])})()))()
        T=1500.;env=source_envelope(model,T);c=np.array([1.,.1,.01,.05]);bound=bound_state(c,env,1.,1.)
        t,w=np.polynomial.legendre.leggauss(128);p=0.;inv=0.
        for a,b in (LOW,HIGH):
            x=(a+b)/2+(b-a)/2*t;ww=(b-a)/2*w;nu=KB*T/H*x;lam=C/nu*1e4
            g1=model.gaunt.actual(RY_EV*EV/(KB*T),x);g2=model.gaunt.actual(4*RY_EV*EV/(KB*T),x)
            k=env['freefree_prefactor']*x**(-3)*(-np.expm1(-x))*(c[0]*g1+c[1]*g2)+c[3]*john_coefficient(lam,T,2)
            if a==HIGH[0]:k+=c[2] # toy bf is absent in the low band
            decay=np.exp(-x);den=-np.expm1(-x);p+=np.dot(ww,x**3*decay/den*k)/CP;inv+=np.dot(ww,x**4*decay/den**2/k)/CR
        self.assertLessEqual(p,bound['deltaP_upper']);self.assertLessEqual(inv,bound['deltaI_upper'])

if __name__=='__main__':unittest.main()
