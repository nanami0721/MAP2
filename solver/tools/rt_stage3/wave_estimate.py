#!/usr/bin/env python3
"""Independent linear EOS/radiation wave and explicit-cost preflight."""
import json,math,os,pathlib,sys,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0,str(pathlib.Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(pathlib.Path(__file__).parent))
import numpy as np
from free_energy_reference import get_reference
from thermal_audit import weights
PI=math.pi;SIGMA=5.670374419e-5;T=6000.;L=1e7;AMP=1e-4

def angles():
 a=math.sqrt((5-math.sqrt(10))/15);b=math.sqrt((5+2*math.sqrt(10))/15)
 return np.array([[(-1 if mask>>d&1 else 1)*(b if d==big else a) for d in range(3)] for big in range(3) for mask in range(8)]),np.full(24,4*PI/24)

def symbol(D,N,chi):
 n,w=angles();h=L/N;k=2*PI/L;E=np.exp(1j*k*h)
 def interp(u):
  lo=math.floor(u);f=u-lo;return (1-f)*np.exp(1j*k*h*lo)+f*np.exp(1j*k*h*(lo+1))
 H=[];FF=0j
 for ray,weight in zip(n,w):
  s=min(h/abs(ray[d]) for d in range(D));A=interp(-s*ray[0]/h)
  a,u,d=weights(chi*s);response=(u*A+d)/(1-a*A);H.append(response)
  sf=min((.5 if axis==0 else 1)*h/abs(ray[axis]) for axis in range(D))
  P=interp(.5-sf*ray[0]/h);a,u,d=weights(chi*sf)
  Iface=a*response*P+u*P+d*.5*(1+E);FF+=weight*ray[0]*Iface
 qabs=chi*np.dot(w,np.asarray(H)-1);qface=np.expm1(-1j*k*h)*FF/h
 x=(chi*h/.1)**2
 value=math.exp(-x)*qabs+(-math.expm1(-x))*qface
 if abs(value.imag)>1e-10*max(abs(value.real),1e-300):raise ValueError('nonreal paired-ray symbol')
 return float(value.real)

def main():
 table=ROOT/'solver/data/eos/generated/solar-potential-v3.h5'
 sha=hashlib.sha256(table.read_bytes()).hexdigest();eos=get_reference(table,sha)
 solar={k:float(v[0]) for k,v in eos._evaluate(np.array([1e-7]),np.array([math.log(T)])).items()}
 rho=1e-10;R=1.380649e-16/(.6*1.6735575e-24);p=rho*R*T;cv=R/(2/3)
 ideal=dict(p=p,cv=cv,e_rho=0,p_rho=R*T,p_T=rho*R,cs2=(5/3)*R*T)
 models=[('constant',rho,ideal,1.,0.),('power_law',rho,ideal,1.,-3.),
  ('continuum_planck',1e-7,solar,.2688767180732102,10.8566781438),
  ('continuum_rosseland',1e-7,solar,.20121940815978132,9.44236744148)]
 rows=[]
 for physics in ['euler','ideal_mhd']:
  D=1 if physics=='euler' else 2
  for name,rho,e,kappa,aT in models:
   va2=4e10 if D==2 else 0;speed=math.sqrt(e['cs2']+va2);end=L/(4*speed)
   C=rho*e['cv'];B=SIGMA/PI*T**4;S=4*B/(T*C);G=abs(aT)/(T*C);Z=S+2*B*G
   Atherm=(e['p']-rho*rho*e['e_rho'])/(C*T)
   chi=rho*kappa;rays,angular_weights=angles();k=2*PI/L
   lam_cont=float((chi*np.dot(angular_weights,chi/(chi+1j*k*rays[:,0])-1)).real)
   def matrix(lam):
    M=np.zeros((4 if D==2 else 3,)*2,dtype=complex);ik=2j*PI/L
    M[0,1]=-ik*speed;M[1,0]=-ik*e['p_rho']/speed;M[1,2]=-ik*e['p_T']*T/(rho*speed)
    M[2,1]=-ik*Atherm*speed;M[2,2]=4*B*lam/(T*C)
    if D==2:M[1,3]=-ik*va2/speed;M[3,1]=-ik*speed
    return M
   ec,vc=np.linalg.eig(matrix(lam_cont));choices=np.flatnonzero(ec.imag< -1e-8)
   mode=int(choices[np.argmax(abs(ec[choices].imag))]);physical_eigenvalue=ec[mode]
   physical_vector=vc[:,mode]/vc[0,mode]
   initial=AMP*physical_vector
   for N in [32,64,128]:
    h=L/N;lam=symbol(D,N,chi);rate=4*B*lam/(T*C)
    M=matrix(lam)
    eig,V=np.linalg.eig(M);final=V@(np.exp(eig*end)*np.linalg.solve(V,initial))
    rays,w=angles();wd=sum(float(np.dot(w,abs(rays[:,d]))) for d in range(D))
    Lface=2*Z*wd/h;Labs=4*PI*chi*(Z+S);x=(chi*h/.1)**2
    majorant=math.exp(-x)*Labs+(-math.expm1(-x))*Lface
    dtrad=.1/majorant;dthydro=.3*h/(D*speed);dt=min(dtrad,dthydro)/1.01
    rows.append(dict(physics=physics,opacity=name,N=N,shape=[N]+([4] if D==2 else []),
      domain_cm=[L]+([4*h] if D==2 else []),rho_cgs=rho,T_K=T,kappa_cgs=kappa,
      aT=aT,period_seconds=4*end,endpoint_seconds=end,radiation_Q_over_B_symbol=lam,
      temperature_relaxation_rate=rate,eigenvalues=[[float(v.real),float(v.imag)] for v in eig],
      density_amplitude_ratio=float(abs(final[0])/AMP),density_phase_rad=float(np.angle(final[0])),
      continuum_mode_eigenvalue=[float(physical_eigenvalue.real),float(physical_eigenvalue.imag)],
      continuum_mode_amplitude_ratio=float(math.exp(physical_eigenvalue.real*end)),
      continuum_mode_phase_rad=float(physical_eigenvalue.imag*end),
      initial_velocity_coefficient=[float(physical_vector[1].real),float(physical_vector[1].imag)],
      initial_temperature_coefficient=[float(physical_vector[2].real),float(physical_vector[2].imag)],
      expected_adiabatic_phase=-PI/2,matrix_eigenvector_condition=float(np.linalg.cond(V)),
      dt_response_estimate_seconds=dtrad,dt_hydro_upper_seconds=dthydro,
      estimated_accepted_steps=int(math.ceil(end/dt)),amplitude_floor_clearance=float(abs(final[0])/np.finfo(float).eps)))
 out=dict(status='preflight_estimate_not_formal_run',mean_identity='direct v3pilot means and exact fixedrho derivatives at1e-7/6000; refresh with final acceptedtable',EOS_sha256=sha,background_temperature_K=T,domain_length_cm=L,initial_amplitude=AMP,initialization='real part of frozen continuum radiation-damped rightgoing eigenmode; density coefficient1, By/density coefficient1 for fastmode',strip_contract='D2 planewave hasNy4,hy=hx; Ly=4L/N changesonlyunexcitedperiodictransverseextent, notphysicalkx/rho/T; supplement oblique2D separately',cases=rows)
 target=ROOT/'build/rt-stage3-wave-preflight.json';target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(dict(max_steps=max(r['estimated_accepted_steps'] for r in rows),min_density_ratio=min(r['density_amplitude_ratio'] for r in rows),max_density_ratio=max(r['density_amplitude_ratio'] for r in rows),case_count=len(rows),path=str(target)),indent=2))
if __name__=='__main__':main()
