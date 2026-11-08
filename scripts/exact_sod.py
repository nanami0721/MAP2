"""Independent exact Euler Riemann solution with wave-split Gauss cell averages."""
import numpy as np

def solve(gamma=1.4):
 g=gamma;left=(1.,0.,1.);right=(.125,0.,.1);alpha=(g-1)/(g+1)
 def f(p,state):
  rho,u,pk=state;c=np.sqrt(g*pk/rho)
  if p>pk:return (p-pk)*np.sqrt(2/((g+1)*rho)/(p+alpha*pk))
  return 2*c/(g-1)*((p/pk)**((g-1)/(2*g))-1)
 def residual(p):return f(p,left)+f(p,right)
 lo=1e-16;hi=1.
 while residual(hi)<0:hi*=2
 for _ in range(200):
  mid=.5*(lo+hi)
  if residual(mid)>0:hi=mid
  else:lo=mid
  if (hi-lo)/mid<2e-14:break
 p=.5*(lo+hi);u=.5*(f(p,right)-f(p,left));assert abs(residual(p))<1e-12 and (hi-lo)/p<1e-12
 waves=[u]
 for state,side in [(left,-1),(right,1)]:
  rho,uk,pk=state;c=np.sqrt(g*pk/rho)
  if p>pk:waves.append(uk+side*c*np.sqrt((g+1)/(2*g)*p/pk+(g-1)/(2*g)))
  else:waves.extend([uk+side*c,u+side*c*(p/pk)**((g-1)/(2*g))])
 def sample(xi):
  side=-1 if xi<=u else 1;state=left if side==-1 else right;rho,uk,pk=state;c=np.sqrt(g*pk/rho)
  if p>pk:
   shock=uk+side*c*np.sqrt((g+1)/(2*g)*p/pk+(g-1)/(2*g))
   if (side==-1 and xi<shock)or(side==1 and xi>shock):return np.array([rho,uk,pk])
   return np.array([rho*(p/pk+alpha)/(alpha*p/pk+1),u,p])
  head=uk+side*c;cs=c*(p/pk)**((g-1)/(2*g));tail=u+side*cs
  if (side==-1 and xi<head)or(side==1 and xi>head):return np.array([rho,uk,pk])
  if (side==-1 and xi>tail)or(side==1 and xi<tail):return np.array([rho*(p/pk)**(1/g),u,p])
  vel=2/(g+1)*(-side*c+(g-1)/2*uk+xi);sound=2/(g+1)*(c-side*(g-1)/2*(uk-xi))
  return np.array([rho*(sound/c)**(2/(g-1)),vel,pk*(sound/c)**(2*g/(g-1))])
 return sample,sorted(waves),dict(p_star=p,u_star=u,residual=float(residual(p)),relative_bracket=float((hi-lo)/p))

def cell_average(nx=512,time=.2,order=16):
 sample,waves,qualification=solve();nodes,weights=np.polynomial.legendre.leggauss(order);out=np.zeros((3,nx))
 for i in range(nx):
  lo=i/nx;hi=(i+1)/nx;cuts=[lo]+[.5+time*s for s in waves if lo<.5+time*s<hi]+[hi]
  for a,b in zip(cuts,cuts[1:]):
   for z,w in zip(nodes,weights):out[:,i]+=.5*(b-a)*w*sample((.5*(a+b)+.5*(b-a)*z-.5)/time)*nx
 return out,qualification
