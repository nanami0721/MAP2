#!/usr/bin/env python3
"""Pilot coarse-grid interpolation/derivative cost estimate; no table output."""
import argparse,json,time
from pathlib import Path
import numpy as np
from continuum import Continuum
from qualify import interpolant


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--nodes',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--samples',type=int,default=8);args=ap.parse_args()
    if args.output.exists():raise ValueError('fresh output required')
    raw=json.loads(args.nodes.read_text());rows=raw['rows']
    r=sorted({a['rho'] for a in rows});t=sorted({a['T'] for a in rows});x=np.log(r);y=np.log(t)
    k=np.zeros((2,len(r),len(t)));valid=np.zeros((len(r),len(t)),bool)
    for a in rows:
        if 'means' not in a:continue
        i=r.index(a['rho']);j=t.index(a['T']);k[:,i,j]=np.log([a['means']['planck'],a['means']['rosseland']]);valid[i,j]=a['pilot_model_eligible']
    cells=[(i,j) for i in range(len(r)-1) for j in range(len(t)-1) if valid[i:i+2,j:j+2].all()]
    rng=np.random.default_rng(2026111801);rng.shuffle(cells);m=Continuum(args.sources);out=[];start=time.time()
    def direct(xx,yy):
        z=m.means(np.exp(xx),np.exp(yy),4)
        return np.log([z['planck'],z['rosseland']])
    for i,j in cells[:args.samples]:
        a,b=rng.uniform(.2,.8,2);xx=x[i]+a*(x[i+1]-x[i]);yy=y[j]+b*(y[j+1]-y[j])
        pred,der=interpolant(x,y,k,i,j,a,b);actual=direct(xx,yy);h=1e-4
        ref=np.stack(((direct(xx+h,yy)-direct(xx-h,yy))/(2*h),
                      (direct(xx,yy+h)-direct(xx,yy-h))/(2*h)),axis=-1)
        out.append(dict(cell=[i,j],rho=float(np.exp(xx)),T=float(np.exp(yy)),
          mean_relative_error=np.abs(np.expm1(pred-actual)).tolist(),
          log_derivative_error=np.abs(der-ref).tolist(),direct_log_derivative=ref.tolist(),
          frozen_derivative_budget=(.01*np.maximum(abs(ref),.1)).tolist()))
        args.output.write_text(json.dumps(dict(status='pilot_grid_error_resource_estimate_not_qualification',
            node_receipt=str(args.nodes),node_count=len(rows),candidate_cell_count=len(cells),
            elapsed_seconds=time.time()-start,samples=out),indent=2)+'\n')
        print(i,j,out[-1]['mean_relative_error'],flush=True)


if __name__=='__main__':main()
