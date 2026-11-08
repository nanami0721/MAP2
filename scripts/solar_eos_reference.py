"""Independent NumPy table evaluator for raw-field validation (cgs).

It imports no production C++ code. Energy inversion is an exact algebraic
inverse of log-bilinear energy within validated monotone cells, rather than the
production safeguarded Newton iteration. File bytes are pinned independently.
"""
import hashlib,json,pathlib
import h5py
import numpy as np
CACHE={}

def stream_sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb')as f:
  while block:=f.read(1024*1024):h.update(block)
 return h.hexdigest()

class SolarReference:
 def __init__(self,path,expected):
  if stream_sha(path)!=expected:raise ValueError('independent EOS table SHA256 mismatch')
  if h5py.is_hdf5(path):
   with h5py.File(path)as f:
    self.meta=json.loads(bytes(f['metadata'][:]));self.r=f['logrho'][:];self.t=f['logT'][:];self.q=f['logfields'][:];self.mask=f['valid'][:]
  else:
   self.meta=json.loads(pathlib.Path(path).read_text());self.r=np.asarray(self.meta['logrho']);self.t=np.asarray(self.meta['logT']);self.q=np.asarray(self.meta['logfields']).reshape(*self.meta['shape'],3);self.mask=np.asarray(self.meta['valid']).reshape(self.meta['shape'])
  nr,nt=len(self.r),len(self.t)
  if self.q.shape!=(nr,nt,3) or self.mask.shape!=(nr,nt) or not np.isfinite(self.q).all() or not np.isfinite(self.r).all() or not np.isfinite(self.t).all() or np.any(np.diff(self.r)<=0) or np.any(np.diff(self.t)<=0):raise ValueError('independent EOS table shape/axis/finite failure')
  self.segments=[]
  for i in range(nr-1):
   valid=(self.mask[i,:-1]!=0)&(self.mask[i,1:]!=0)&(self.mask[i+1,:-1]!=0)&(self.mask[i+1,1:]!=0)
   valid &= np.all(np.diff(self.q[i,:,:2],axis=0)>0,axis=1)&np.all(np.diff(self.q[i+1,:,:2],axis=0)>0,axis=1)
   padded=np.r_[False,valid,False];starts=np.flatnonzero(np.diff(padded.astype(np.int8))==1);ends=np.flatnonzero(np.diff(padded.astype(np.int8))==-1)
   self.segments.append(list(zip(starts,ends)))

 def rho_e(self,rho,energy):
  shape=rho.shape;rc=np.asarray(rho).reshape(-1);ec=np.asarray(energy).reshape(-1)
  if np.any(rc<=0)|np.any(ec<=0) or not np.isfinite(rc).all() or not np.isfinite(ec).all():raise ValueError('independent EOS nonpositive/nonfinite target')
  lr=np.log(rc);target=np.log(ec);eps=8*np.finfo(float).eps
  if np.any(lr<self.r[0]-eps*max(1,abs(self.r[0]))) or np.any(lr>self.r[-1]+eps*max(1,abs(self.r[-1]))):raise ValueError('independent EOS rho outside table')
  lr=np.clip(lr,self.r[0],self.r[-1]);ii=np.minimum(len(self.r)-2,np.maximum(0,np.searchsorted(self.r,lr,side='right')-1));jj=np.full(len(rc),-1,dtype=np.int64);xx=(lr-self.r[ii])/(self.r[ii+1]-self.r[ii]);yy=np.zeros(len(rc))
  def search_band(indices,band):
   if len(indices)==0:return
   x=xx[indices]
   for first,last in self.segments[band]:
    low=(1-x)*self.q[band,first,1]+x*self.q[band+1,first,1];high=(1-x)*self.q[band,last,1]+x*self.q[band+1,last,1]
    tol=eps*np.maximum(1,np.maximum(abs(low),abs(high)));match=(target[indices]>=low-tol)&(target[indices]<=high+tol)
    selected=indices[match]
    if len(selected)==0:continue
    if np.any(jj[selected]>=0):raise ValueError('independent EOS inverse ambiguous')
    x0=xx[selected];v=np.clip(target[selected],low[match],high[match]);lo=np.full(len(selected),first,dtype=np.int64);hi=np.full(len(selected),last,dtype=np.int64)
    while np.any(hi-lo>1):
     mid=(lo+hi)//2;vm=(1-x0)*self.q[band,mid,1]+x0*self.q[band+1,mid,1];take=vm<=v;lo=np.where(take,mid,lo);hi=np.where(take,hi,mid)
    v0=(1-x0)*self.q[band,lo,1]+x0*self.q[band+1,lo,1];v1=(1-x0)*self.q[band,lo+1,1]+x0*self.q[band+1,lo+1,1]
    jj[selected]=lo;yy[selected]=(v-v0)/(v1-v0)
  for band in np.unique(ii):search_band(np.flatnonzero(ii==band),int(band))
  # The closed boundary of a valid left rho cell remains in the domain even if
  # the canonical right rho interval is masked.
  missing=np.flatnonzero(jj<0)
  for band in np.unique(ii[missing]):
   if band==0:continue
   indices=missing[(ii[missing]==band)&(np.abs(lr[missing]-self.r[band])<=eps*max(1,abs(self.r[band])))];ii[indices]=band-1;xx[indices]=1;search_band(indices,int(band-1))
  if np.any(jj<0):raise ValueError('independent EOS inverse target in gap/outside valid segments')
  x=xx[:,None];y=yy[:,None];a=self.q[ii,jj];b=self.q[ii,jj+1];c=self.q[ii+1,jj];d=self.q[ii+1,jj+1]
  value=np.exp((1-x)*((1-y)*a+y*b)+x*((1-y)*c+y*d));T=np.exp(self.t[jj]+yy*(self.t[jj+1]-self.t[jj]));rd=value*((1-y)*(c-a)+y*(d-b))/(self.r[ii+1]-self.r[ii])[:,None]/rc[:,None];td=value*((1-x)*(b-a)+x*(d-c))/(self.t[jj+1]-self.t[jj])[:,None]/T[:,None]
  cs2=rd[:,0]+td[:,0]*(value[:,0]/rc**2-rd[:,1])/td[:,1]
  if not np.isfinite(value).all()or np.any(td[:,1]<=0)or np.any(rd[:,0]<=0)or np.any(cs2<=0):raise ValueError('independent EOS nonfinite/unstable interpolation')
  if np.max(abs(value[:,1]/ec-1))>1e-10:raise ValueError('independent EOS algebraic inverse residual')
  return {key:val.reshape(shape)for key,val in dict(p=value[:,0],T=T,ne=value[:,2],cs2=cs2,cv=td[:,1]).items()}

def get_reference(path,expected):
 if expected not in CACHE:CACHE[expected]=SolarReference(path,expected)
 return CACHE[expected]
