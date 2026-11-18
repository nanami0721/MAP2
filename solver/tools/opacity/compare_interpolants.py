#!/usr/bin/env python3
"""Read-only engineering comparison on existing direct-source pilot points.

Does not generate an opacity table or alter the authorized log-bilinear model.
C1 Hermite mixed jets are estimated from a separate complete regular training
subgrid. All other cached points are held out. This is resource/accuracy
pre-estimation, not production acceptance of a changed interpolation scheme.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from sources import sha256


def gradient_grid(data,axis,dimension):
    out=np.zeros_like(data);width=min(5,len(axis))
    for i in range(len(axis)):
        start=max(0,min(i-width//2,len(axis)-width));ids=np.arange(start,start+width)
        scale=max(abs(axis[ids]-axis[i]));nodes=(axis[ids]-axis[i])/scale
        matrix=np.array([nodes**p for p in range(width)]);target=np.zeros(width);target[1]=1/scale
        weights=np.linalg.solve(matrix,target)
        if dimension==0:out[i,:]=weights@data[ids,:]
        else:out[:,i]=data[:,ids]@weights
    return out


def evaluate(x,y,F,D,M,point,kind):
    xx,yy=point;i=min(np.searchsorted(x,xx,side='right')-1,len(x)-2);j=min(np.searchsorted(y,yy,side='right')-1,len(y)-2)
    i=max(0,i);j=max(0,j);hx=x[i+1]-x[i];hy=y[j+1]-y[j];u=(xx-x[i])/hx;v=(yy-y[j])/hy
    if kind=='bilinear':
        q=F[:,i:i+2,j:j+2];value=(1-u)*(1-v)*q[:,0,0]+u*(1-v)*q[:,1,0]+(1-u)*v*q[:,0,1]+u*v*q[:,1,1]
        dr=((1-v)*(q[:,1,0]-q[:,0,0])+v*(q[:,1,1]-q[:,0,1]))/hx
        dt=((1-u)*(q[:,0,1]-q[:,0,0])+u*(q[:,1,1]-q[:,1,0]))/hy
        return value,np.stack((dr,dt),axis=-1)
    def basis(t,h):
        B=np.array([2*t**3-3*t*t+1,-2*t**3+3*t*t,h*(t**3-2*t*t+t),h*(t**3-t*t)])
        d=np.array([(6*t*t-6*t)/h,(-6*t*t+6*t)/h,3*t*t-4*t+1,3*t*t-2*t])
        return B,d
    bx,dx=basis(u,hx);by,dy=basis(v,hy);G=np.empty((2,4,4))
    for a in (0,1):
        for b in (0,1):
            G[:,a,b]=F[:,i+a,j+b];G[:,a+2,b]=D[:,i+a,j+b,0]
            G[:,a,b+2]=D[:,i+a,j+b,1];G[:,a+2,b+2]=M[:,i+a,j+b]
    value=np.einsum('i,mij,j->m',bx,G,by)
    dr=np.einsum('i,mij,j->m',dx,G,by);dt=np.einsum('i,mij,j->m',bx,G,dy)
    return value,np.stack((dr,dt),axis=-1)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cases',type=Path,required=True);ap.add_argument('--points',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise ValueError('new comparison output required')
    case=json.loads(args.cases.read_text());blob=args.points.read_bytes()
    rows=[json.loads(line) for line in blob.splitlines()];cache={tuple(float(z).hex() for z in r['point']):r for r in rows}
    x0,x1=case['logrho'][0],case['logrho'][-1];y0,y1=case['logT'][0],case['logT'][-1]
    def axis(a,b,L):
        out=a+np.ldexp(np.arange(2**L+1,dtype=float),-L)*(b-a);out[0]=a;out[-1]=b;return out
    complete=None
    maximum=min(10,int(np.log2(max(1,np.sqrt(len(cache))-1))))
    for L in range(1,maximum+1):
        x=axis(x0,x1,L);y=axis(y0,y1,L)
        if all((float(xx).hex(),float(yy).hex()) in cache for xx in x for yy in y):complete=L
        else:break
    if complete is None:raise ValueError('need at least complete3x3 direct training vertices')
    xfine=axis(x0,x1,complete);yfine=axis(y0,y1,complete);N=len(xfine)
    F=np.empty((2,N,N));D=np.empty((2,N,N,2));training=set()
    for i,xx in enumerate(xfine):
        for j,yy in enumerate(yfine):
            key=(float(xx).hex(),float(yy).hex());r=cache[key];training.add(key);F[:,i,j]=r['logkappa'];D[:,i,j]=r['log_derivatives']
    mixed=np.empty((2,N,N));mixed_mismatch=[]
    for mean in (0,1):
        fromrho=gradient_grid(D[mean,:,:,0],yfine,1);fromT=gradient_grid(D[mean,:,:,1],xfine,0)
        mixed[mean]=(fromrho+fromT)/2;mixed_mismatch.append(float(np.max(abs(fromrho-fromT))))
    held=[r for key,r in cache.items() if key not in training and x0<=r['point'][0]<=x1 and y0<=r['point'][1]<=y1]
    report=[]
    for L in range(0,complete+1):
        stride=2**(complete-L);ids=np.arange(0,N,stride);x=xfine[ids];y=yfine[ids]
        f=F[:,ids][:,:,ids];d=D[:,ids][:,:,ids,:];m=mixed[:,ids][:,:,ids]
        local_mixed=np.empty_like(m)
        for mean in (0,1):local_mixed[mean]=(gradient_grid(d[mean,:,:,0],y,1)+gradient_grid(d[mean,:,:,1],x,0))/2
        local_training={(float(xx).hex(),float(yy).hex()) for xx in x for yy in y}
        local_held=[r for key,r in cache.items() if key not in local_training and x0<=r['point'][0]<=x1 and y0<=r['point'][1]<=y1]
        for kind,mixed_method,jet,probes,computed_states in [
            ('bilinear','none',m,local_held,len(x)*len(y)),
            ('bicubic_hermite_C1','fine_auxiliary_FD',m,held,N*N),
            ('bicubic_hermite_C1','self_grid_FD',local_mixed,local_held,len(x)*len(y))]:
            maxM=np.zeros(2);maxD=np.zeros((2,2));maxRatio=np.zeros((2,2));failM=failD=0
            for r in probes:
                value,der=evaluate(x,y,f,d,jet,r['point'],kind);me=abs(np.expm1(value-r['logkappa']));de=abs(der-r['log_derivatives'])
                ratio=de/(.01*np.maximum(np.abs(r['log_derivatives']),.1));maxM=np.maximum(maxM,me);maxD=np.maximum(maxD,de);maxRatio=np.maximum(maxRatio,ratio)
                failM+=bool(np.max(me)>1e-3);failD+=bool(np.max(ratio)>1)
            report.append(dict(interpolant=kind,mixed_method=mixed_method,axis_nodes=len(x),vertices=len(x)*len(y),cells=(len(x)-1)*(len(y)-1),
                source_training_state_count=computed_states,distinct_nominal_training_T_count=N if mixed_method=='fine_auxiliary_FD' else len(y),
                stored_shared_log_jets_bytes=int(len(x)*len(y)*2*8*(1 if kind=='bilinear' else 4)),
                heldout_points=len(probes),maximum_mean_relative_error=maxM.tolist(),maximum_derivative_absolute_error=maxD.tolist(),
                maximum_derivative_budget_ratio=maxRatio.tolist(),mean_failed_point_count=failM,derivative_failed_point_count=failD))
    result=dict(status='read_only_interpolant_engineering_comparison_not_production_algorithm_change',
       points_sha256=__import__('hashlib').sha256(blob).hexdigest(),case_sha256=sha256(args.cases),source_training_grid=[N,N],
       mixed_jet_method='symmetrized5point FD of actual Dlnrho vslnT and DlnT vslnrho on separate regular training grid',
       maximum_mixed_jet_chain_disagreement=mixed_mismatch,heldout_points_exclude_all_mixed_jet_training_vertices=True,
       limitations='Mixed jets are empirical FD estimates, not independently certified second responses; single difficult physical basecell, not global acceptance.',
       comparisons=report)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
