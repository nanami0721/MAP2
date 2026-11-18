"""Independent periodic multilinear SC/shared-face Fourier response."""
import math
import numpy as np
from wave_estimate import angles, symbol, L
from thermal_audit import weights


def response(D,N,chi,wavevector):
    rays,angular_weights=angles();h=L/N
    phase=np.asarray(wavevector)*h
    def interpolate(position):
        value=1.+0j
        for d in range(D):
            low=math.floor(position[d]);fraction=position[d]-low
            value*=np.exp(1j*phase[d]*low)*((1-fraction)+fraction*np.exp(1j*phase[d]))
        return value
    qabs=0j;flux=np.zeros(D,dtype=complex)
    for ray,weight in zip(rays,angular_weights):
        distance=min(h/abs(ray[d]) for d in range(D))
        upstream=interpolate(-distance*ray/h)
        a,u,d=weights(chi*distance)
        center=(u*upstream+d)/(1-a*upstream)
        qabs+=chi*weight*(center-1)
        for normal in range(D):
            distance=min((.5 if axis==normal else 1)*h/abs(ray[axis]) for axis in range(D))
            target=np.zeros(3);target[normal]=.5
            upstream=interpolate(target-distance*ray/h)
            a,u,d=weights(chi*distance)
            target_source=.5*(1+np.exp(1j*phase[normal]))
            face=a*center*upstream+u*upstream+d*target_source
            flux[normal]+=weight*ray[normal]*face
    qface=np.sum(np.expm1(-1j*phase[:D])*flux/h)
    x=(chi*h/.1)**2
    result=math.exp(-x)*qabs+(-math.expm1(-x))*qface
    if abs(result.imag)>1e-10*max(abs(result.real),1e-300):
        raise ValueError('paired-ray Fourier source is not real')
    return float(result.real)


if __name__=='__main__':
    for D in [1,2]:
        for N in [32,64,128]:
            for chi in [1e-10,2.688767180732102e-8,2.0121940815978132e-8]:
                a=response(D,N,chi,[2*math.pi/L,0,0]);b=symbol(D,N,chi)
                assert abs(a-b)<=1e-12*max(abs(a),abs(b),1e-300),(a,b)
    print('general Fourier response reproduces validated x-wave symbol')
