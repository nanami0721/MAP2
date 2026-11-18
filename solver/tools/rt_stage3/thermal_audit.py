#!/usr/bin/env python3
"""Executor's independent one-dimensional semidiscrete thermal reference.

Builds dense center equations and explicit ray-face evaluations directly from
cell geometry. Does not import solver transport or parent reference code.
"""
import argparse,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
import numpy as np
import h5py
PI=math.pi;SIGMA=5.670374419e-5;KB=1.380649e-16;MH=1.6735575e-24

def quadrature():
 a=math.sqrt((5-math.sqrt(10))/15);b=math.sqrt((5+2*math.sqrt(10))/15)
 return np.array([((-1 if mask&1 else 1)*(b if axis==0 else a))
                  for axis in range(3) for mask in range(8)]),np.full(24,4*PI/24)

def weights(t):
 # Independent high-accuracy scalar weights, with convergent Taylor series.
 a=math.exp(-t)
 if t<.01:
  up=sum((-1)**(k+1)*k*t**k/math.factorial(k+1) for k in range(1,18))
  down=sum((-1)**(k+1)*t**k/math.factorial(k+1) for k in range(1,18))
 else:
  f=-math.expm1(-t)/t;up=f-a;down=1-f
 return a,up,down

def operator(B,bath,chi,h,periodic):
 N=len(B);mu,w=quadrature();I=np.zeros((len(mu),N));face=np.zeros((len(mu),N+1))
 for q,m in enumerate(mu):
  sign=1 if m>0 else -1;order=range(N) if sign>0 else range(N-1,-1,-1)
  A=np.eye(N);rhs=np.zeros(N)
  for i in order:
   j=i-sign
   if periodic or 0<=j<N:
    a,u,d=weights(chi*h/abs(m));A[i,j%N]-=a;rhs[i]=u*B[j%N]+d*B[i]
   else:
    a,u,d=weights(chi*h/(2*abs(m)));rhs[i]=a*bath+(u+d)*B[i]
  I[q]=np.linalg.solve(A,rhs)
  for f in range(N+1):
   if not periodic and ((f==0 and sign>0) or (f==N and sign<0)):
    face[q,f]=bath;continue
   up=(f-1 if sign>0 else f)%N
   bf=.5*(B[(f-1)%N]+B[f%N]) if periodic or 0<f<N else B[0 if f==0 else N-1]
   a,u,d=weights(chi*h/(2*abs(m)))
   face[q,f]=a*I[q,up]+u*B[up]+d*bf
 F=np.einsum('a,a,af->f',w,mu,face)
 qface=-np.diff(F)/h
 qabs=chi*(w@I-4*PI*B)
 x=(chi*h/.1)**2
 return math.exp(-x)*qabs+(-math.expm1(-x))*qface

def reference(case,steps):
 c=case['config'];N=c['nx'];rho=c['unit_density'];L=c['unit_length'];h=L/N
 cv=KB/(c['radiation_mu']*MH*(c['gamma']-1));C=rho*cv;chi=rho*c['opacity_kappa']
 periodic=c['boundary_x']=='periodic';T0=c['radiation_temperature']
 x=(np.arange(N)+.5)/N
 T=T0*(1+c['perturb_amplitude']*np.cos(2*PI*c['radiation_wave_mode']*x+c.get('radiation_phase',0)))
 bath=SIGMA/PI*c['radiation_boundary_temperature']**4
 affine=operator(np.zeros(N),bath,chi,h,periodic)
 M=np.column_stack([operator(np.eye(N)[i],0,chi,h,periodic) for i in range(N)])
 def rhs(T):return (M@(SIGMA/PI*T**4)+affine)/C
 dt=case['physical_endpoint_seconds']/steps
 for unused in range(steps):
  k1=rhs(T);k2=rhs(T+.5*dt*k1);k3=rhs(T+.5*dt*k2);k4=rhs(T+dt*k3)
  T+=dt/6*(k1+2*k2+2*k3+k4)
 return T

def actual_temperature(run):
 events=sorted(run.glob('event_*/manifest.json'));manifest=json.loads(events[-1].read_text())
 config=manifest['config'];N=config['global_shape'][0];T=np.empty(N)
 bx=config['block_shape'][0]
 for shard in manifest['shards']:
  with h5py.File(events[-1].parent/shard['file']) as f:
   for b,gid in enumerate(shard['block_ids']):
    T[gid*bx:(gid+1)*bx]=f['radiation_diagnostics'][b,0,0,0,:]
 return T

def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 plan=json.loads((ROOT/'docs/RT_STAGE3_THERMAL_CASE_PLAN.json').read_text());results=[];refs={};groups={}
 for case in plan['cases']:
  name=case['id'].rsplit('-dt',1)[0]
  if name not in refs:
   fine=reference(case,8192);coarse=reference(case,4096);refs[name]=fine
   convergence=float(np.max(abs(fine-coarse)))
  else:convergence=None
  run=a.runs/case['id'];T=actual_temperature(run);ref=refs[name]
  lines=[json.loads(line) for line in (run/'radiation_steps.jsonl').read_text().splitlines()]
  delta=sum(x['gas_delta_cgs'] for x in lines);source=sum(x['source_integral_cgs'] for x in lines)
  absolute_heating=sum(.5*x['dt_seconds']*sum(stage['absolute_source_cgs'] for stage in x['stages']) for x in lines)
  algebraic=abs(delta-source)/max(absolute_heating,1)
  error=float(np.mean(abs(T-ref)));groups.setdefault(name,[]).append(error)
  results.append(dict(id=case['id'],L1_T_K=error,Linf_T_K=float(np.max(abs(T-ref))),
   reference_refinement_K=convergence,algebraic_energy_scaled=algebraic,
   steps=len(lines),min_actual_dt=min(x['dt_solver'] for x in lines),
   max_actual_dt=max(x['dt_solver'] for x in lines),requested_dt=case['requested_dt_solver'],
   source_cgs=source,absolute_heating_cgs=absolute_heating,gas_delta_cgs=delta))
 orders={name:[math.log(errors[i]/errors[i+1],2) if min(errors[i:i+2])>1e-10 else None for i in range(2)]
         for name,errors in groups.items()}
 passed=all(r['algebraic_energy_scaled']<=1e-10 for r in results) and all(
  order is None or order>=1.8 for name,items in orders.items() if name!='equilibrium' for order in items)
 out=dict(status='pass' if passed else 'failure',reference='independent dense SC/face + RK4',cases=results,orders=orders)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
 if not passed:raise SystemExit(2)
if __name__=='__main__':main()
