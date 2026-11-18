"""Strict source parsers. Raw files remain external; all cross sections are cm².

NORAD source/derived data retain CC BY-NC 4.0. This code contains no imported
NORAD, Korg or van Hoof generator implementation.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
import numpy as np

RY_EV = 13.605693122994


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Curve:
    energy: np.ndarray  # eV, unshifted source photon energy
    sigma: np.ndarray  # cm²
    threshold: float   # eV, source binding energy, may precede first knot
    label: tuple

    def __post_init__(self):
        if not (len(self.energy) == len(self.sigma) >= 2 and
                np.all(np.diff(self.energy) > 0) and
                np.all(np.isfinite(self.energy)) and
                np.all(np.isfinite(self.sigma)) and np.all(self.sigma >= 0)):
            raise ValueError(f"invalid source curve {self.label}")
        if self.energy[0] < self.threshold * (1 - 1e-4):
            raise ValueError(f"photon below binding threshold {self.label}")

    def evaluate(self, energy, threshold=None, scale=1., tail_power=-3.0):
        """Translate isolated threshold; scale hydrogenic energies/cross sections.

        Linear source-grid interpolation resolves tabulated resonances. Tiny gap
        from BE to first photon knot takes first value. Explicit high-E power
        law is a declared model assumption; callers must quantify its effect.
        """
        threshold = self.threshold * scale if threshold is None else threshold
        source_e = (np.asarray(energy) - threshold) / scale + self.threshold
        out = np.interp(source_e, self.energy, self.sigma) / scale
        out = np.where(np.asarray(energy) >= threshold, out, 0.)
        high = source_e > self.energy[-1]
        out = np.where(high, self.sigma[-1]/scale *
                       np.maximum(source_e/self.energy[-1], 1.)**tail_power, out)
        return out

    def knots(self, threshold=None, scale=1.):
        threshold = self.threshold*scale if threshold is None else threshold
        return np.r_[threshold, (self.energy-self.threshold)*scale+threshold]


def _numeric(lines):
    return [s.split(':')[0].split('#')[0].strip() for s in lines
            if s.strip() and s.lstrip()[0] not in 'cC#']


def hydrogen(path):
    lines = Path(path).read_text().splitlines()
    start = next(i for i,s in enumerate(lines) if ':Z,nc,isc,ilc,ipc' in s)+1
    result = {}; i = start
    while i < len(lines):
        if not lines[i].strip(): i += 1; continue
        m = re.match(r'\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*:', lines[i])
        if not m: raise ValueError(f'bad H header at line {i+1}')
        spin,l,parity,index = map(int,m.groups()); i+=1
        binding,count = lines[i].split(); count=int(count); i+=1
        data=np.array([list(map(float,s.split())) for s in lines[i:i+count]])
        if data.shape != (count,3): raise ValueError('incomplete hydrogen block')
        # Actual H file header uses the principal n (verified against BE≈1/n²).
        n=index
        if abs(abs(float(binding))*n*n-1)>1e-4:
            raise ValueError("H n/BE mismatch")
        if spin != 2 or parity != l%2: raise ValueError('unexpected H symmetry')
        key=(n,l)
        if key in result: raise ValueError('duplicate hydrogen block')
        result[key]=Curve(data[:,0]*RY_EV,data[:,2]*1e-18,abs(float(binding))*RY_EV,key)
        i+=count
    if set(result) != {(n,l) for n in range(1,41) for l in range(n)}:
        raise ValueError('hydrogen source must contain exactly complete n1..40')
    return result


def helium(path):
    lines=Path(path).read_text().splitlines()
    start=next(i for i,s in enumerate(lines) if re.fullmatch(r'\s*2\s+1\s+P\s*',s))+1
    result={}; i=start
    while i<len(lines):
        if not lines[i].strip(): i+=1; continue
        header=lines[i].split()
        if len(header)!=4: raise ValueError(f'bad He header line {i+1}')
        key=tuple(map(int,header)); i+=1
        if key==(0,0,0,0): break
        nr,count=map(int,lines[i].split()); i+=1
        binding,_=map(float,lines[i].split()); i+=1
        data=np.array([list(map(float,s.split())) for s in lines[i:i+count]])
        if data.shape!=(count,2) or key in result: raise ValueError('bad He block')
        result[key]=Curve(data[:,0]*RY_EV,data[:,1]*1e-18,abs(binding)*RY_EV,key)
        i+=count
    if len(result)!=99: raise ValueError(f'expected 99 HeI LS states, got {len(result)}')
    return result


def helium_labels(path):
    """Map core-ground negative states by exact symmetry/n/l, not nearest energy."""
    lines=Path(path).read_text().splitlines()
    start=next(i for i,s in enumerate(lines) if re.fullmatch(r'\s*2\s+1\s+E\s*',s))+1
    result={}; i=start
    while i<len(lines):
        if not lines[i].strip(): i+=1;continue
        spin,L,parity,count=map(int,lines[i].split());i+=2
        if count==0: break
        for s in lines[i:i+count]:
            index,kind,core,n,l,energy=s.split()
            if float(energy)<0:
                n=int(n) if kind=='T' else 1
                key=(n,spin,L,parity)
                result[key]=(spin,L,parity,int(index))
        i+=count
    if len(result)!=99: raise ValueError('expected 99 identified HeI levels')
    return result


class Gaunt:
    def __init__(self,path):
        lines=[s.split('#')[0].strip() for s in Path(path).read_text().splitlines()]
        lines=[s for s in lines if s]
        if int(lines[0])!=20140210: raise ValueError('gaunt magic mismatch')
        ng,nu=map(int,lines[1].split());g0=float(lines[2]);u0=float(lines[3]);step=float(lines[4])
        self.g=g0+step*np.arange(ng);self.u=u0+step*np.arange(nu)
        self.values=np.array([list(map(float,s.split())) for s in lines[5:5+nu]])
        if (ng,nu)!=(81,146) or self.values.shape!=(nu,ng) or np.any(self.values<=0):
            raise ValueError('gaunt axes/data mismatch')
    def evaluate(self,gamma2,u):
        x,y=np.broadcast_arrays(np.log10(gamma2),np.log10(u))
        if np.any((x<self.g[0])|(x>self.g[-1])|(y<self.u[0])|(y>self.u[-1])):
            raise ValueError('outside van Hoof Gaunt domain')
        i=np.minimum(np.searchsorted(self.g,x,side='right')-1,len(self.g)-2)
        j=np.minimum(np.searchsorted(self.u,y,side='right')-1,len(self.u)-2)
        a=(x-self.g[i])/(self.g[i+1]-self.g[i]);b=(y-self.u[j])/(self.u[j+1]-self.u[j])
        return ((1-a)*(1-b)*self.values[j,i]+a*(1-b)*self.values[j,i+1]+
                (1-a)*b*self.values[j+1,i]+a*b*self.values[j+1,i+1])


    def cubic(self,gamma2,u):
        """Tensor four-point Lagrange, shifted complete stencil at boundaries.

        Interpolate the tabulated g values in log10 axes, not log(g). No
        out-of-domain clamping or positivity repair. Negative outputs fail.
        """
        x,y=np.broadcast_arrays(np.log10(gamma2),np.log10(u))
        if np.any((x<self.g[0])|(x>self.g[-1])|(y<self.u[0])|(y>self.u[-1])):
            raise ValueError('outside van Hoof Gaunt domain')
        i=np.clip(np.searchsorted(self.g,x,side='right')-2,0,len(self.g)-4)
        j=np.clip(np.searchsorted(self.u,y,side='right')-2,0,len(self.u)-4)
        wx=[];wy=[]
        for a in range(4):
            xx=np.ones_like(x);yy=np.ones_like(y)
            for b in range(4):
                if b!=a:
                    xx*=(x-self.g[i+b])/(self.g[i+a]-self.g[i+b])
                    yy*=(y-self.u[j+b])/(self.u[j+a]-self.u[j+b])
            wx.append(xx);wy.append(yy)
        value=np.zeros_like(x)
        for a in range(4):
            for b in range(4):value+=wx[a]*wy[b]*self.values[j+b,i+a]
        if np.any(value<=0) or np.any(~np.isfinite(value)):
            raise ValueError('nonpositive/nonfinite cubic Gaunt interpolant')
        return value


def hminus(path):
    data=np.loadtxt(path)
    if data.ndim!=2 or data.shape[1]!=2: raise ValueError('Hminus format')
    return Curve(data[:,0],data[:,1]*1e-18,.754204,('Hminus',))
