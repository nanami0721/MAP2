#!/usr/bin/env python3
"""Non-production source/model pilot. Never writes an online opacity table."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from continuum import Continuum, SOLVER, KB, EV, john_coefficient
from sources import sha256


def eos_intersection(rho,T,eos_path):
    import h5py
    with h5py.File(eos_path) as f:
        x=np.array(f['logrho']);y=np.array(f['logT']);valid=np.array(f['valid'])
    xx=np.log(rho);yy=np.log(T)
    if xx<x[0] or xx>x[-1] or yy<y[0] or yy>y[-1]:return False
    i=min(np.searchsorted(x,xx,side='right')-1,len(x)-2)
    j=min(np.searchsorted(y,yy,side='right')-1,len(y)-2)
    # Existing potential valid is cell mask (shape verified at read time).
    if valid.shape!=(len(x),len(y)):raise ValueError('EOS mask shape mismatch')
    return bool(np.all(valid[i:i+2,j:j+2]))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--rho',type=float,nargs='+',default=[1e-14,1e-11,1e-8,1e-5])
    ap.add_argument('--temperature',type=float,nargs='+',default=[1500,2000,4000,6000,8000,10080])
    args=ap.parse_args()
    if args.output.exists():raise ValueError('receipt exists: choose a new pilot output')
    m=Continuum(args.sources);rows=[];start=time.time()
    for T in args.temperature:
        for rho in args.rho:
            row=dict(rho=rho,T=T,EOS_valid=eos_intersection(rho,T,SOLVER/'data/eos/generated/solar-potential-v3.h5'))
            try:
                q=m.equilibrium(rho,T)
                a=m.means(rho,T,order=2,q=q);b=m.means(rho,T,order=4,q=q,with_uv_envelope=True)
                row.update(means=b,spectral_relative_change={k:abs(a[k]/b[k]-1) for k in ('planck','rosseland')})
                row['UV_envelope']=b['UV_envelope']
                row['pilot_model_eligible']=row['EOS_valid'] and max(row['UV_envelope'].values())<=1e-3 and max(row['spectral_relative_change'].values())<=1e-4
            except (ValueError,RuntimeError) as e:row.update(error=str(e),pilot_model_eligible=False)
            rows.append(row)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            receipt=dict(status='PILOT_NOT_FORMAL_NOT_MODEL_FROZEN',elapsed_seconds=time.time()-start,
                         sources={p.name:sha256(p) for p in args.sources.iterdir() if p.name in
                                  ['h1.px.1-40.extracted.txt','he1.px.ls.txt','he1.en.ls.txt','gauntff.dat','McLaughlin2017Hminusbf.dat']},rows=rows)
            args.output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
            print(json.dumps(row,allow_nan=False),flush=True)
    (args.output.parent/'microstate-mapping.json').write_text(json.dumps(m.mapping,indent=2)+'\n')


if __name__=='__main__':main()
