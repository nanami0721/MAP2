#!/usr/bin/env python3
"""Seeded cell checks using shared-temperature exact spectral bases.

Pure numerical failures are retained and force refinement, never hidden by
mask edits. Every candidate cell is checked. Parent holdouts remain separate.
"""
import argparse,json,time,gc
from pathlib import Path
import h5py
import numpy as np
from continuum import Continuum
from prepared import PreparedSpectrum
from sources import sha256


def interpolant(x,y,k,i,j,a,b):
    value=(1-a)*(1-b)*k[:,i,j]+a*(1-b)*k[:,i+1,j]+(1-a)*b*k[:,i,j+1]+a*b*k[:,i+1,j+1]
    dr=((1-b)*(k[:,i+1,j]-k[:,i,j])+b*(k[:,i+1,j+1]-k[:,i,j+1]))/(x[i+1]-x[i])
    dt=((1-a)*(k[:,i,j+1]-k[:,i,j])+a*(k[:,i+1,j+1]-k[:,i+1,j]))/(y[j+1]-y[j])
    return value,np.stack((dr,dt),axis=-1)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--table',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=2026111801);ap.add_argument('--samples-per-cell',type=int,default=4)
    ap.add_argument('--near-zero-threshold',type=float,default=.1)
    ap.add_argument('--near-zero-absolute-budget',type=float,default=.001)
    ap.add_argument('--difference-step',type=float,default=1e-4)
    ap.add_argument('--fail-fast-means',action='store_true',help='retain failed means without spending derivative cost on known failures')
    args=ap.parse_args()
    if args.output.exists() or args.output.with_suffix('.samples.jsonl').exists():raise ValueError('choose new receipt version')
    if args.samples_per_cell<4:raise ValueError('at least four interior samples per cell')
    if args.near_zero_threshold!=.1 or args.near_zero_absolute_budget!=.001:raise ValueError('frozen derivative budgets cannot be changed')
    with h5py.File(args.table) as f:
        x=np.array(f['logrho']);y=np.array(f['logT']);k=np.array(f['logkappa'])
        reasons=np.array(f['mask_reason_flags']);metadata=json.loads(bytes(f['metadata'][...]))
    if not np.any(reasons==0):raise ValueError('no physically eligible cells: cannot qualify an empty domain')
    for name,expected in metadata['source_ledger'].items():
        if sha256(args.sources/name)!=expected:raise ValueError('qualification source identity mismatch '+name)
    m=Continuum(args.sources);rng=np.random.default_rng(args.seed);rows=[]
    started=time.perf_counter();prepare_seconds=0.;spectral_seconds=0.;EOS_seconds=0.;peak_memory=0
    args.output.parent.mkdir(parents=True,exist_ok=True);raw_path=args.output.with_suffix('.samples.jsonl')
    cell_pass=np.ones(reasons.shape,bool);checked=np.zeros(reasons.shape,int)
    with raw_path.open('x') as journal:
        for j in range(len(y)-1):
            cells=np.flatnonzero(reasons[:,j]==0)
            if not len(cells):continue
            for sample in range(args.samples_per_cell):
                # Shared T per column/sample preserves seeded interior sampling
                # while amortizing the spectral reference across all density cells.
                b=.5 if sample==0 else float(rng.uniform(.05,.95))
                yy=(1-b)*y[j]+b*y[j+1];ht=min(args.difference_step,.2*min(b,1-b)*(y[j+1]-y[j]))
                specs=[]
                for i in cells:
                    a=.5 if sample==0 else float(rng.uniform(.05,.95))
                    xx=(1-a)*x[i]+a*x[i+1];hr=min(args.difference_step,.2*min(a,1-a)*(x[i+1]-x[i]))
                    fitted,der=interpolant(x,y,k,i,j,a,b)
                    specs.append(dict(i=int(i),j=j,sample=sample,a=a,b=b,xx=xx,yy=yy,hr=hr,ht=ht,
                                      fitted=fitted,der=der,reference={}))
                for offset in (0.,-1.,1.,-.5,.5):
                    if offset and not any(not z.get('mean_failure',False) for z in specs):continue
                    spectrum=PreparedSpectrum(m,float(np.exp(yy+offset*ht)),4)
                    prepare_seconds+=spectrum.build_seconds;peak_memory=max(peak_memory,spectrum.memory_bytes)
                    for z in specs:
                        if offset and z.get('mean_failure',False):continue
                        density_offsets=(0.,-1.,1.,-.5,.5) if offset==0 else (0.,)
                        for roff in density_offsets:
                            if roff and z.get('mean_failure',False):continue
                            rho=float(np.exp(z['xx']+roff*z['hr']));T=float(np.exp(yy+offset*ht))
                            t0=time.perf_counter();q=m.equilibrium(rho,T);EOS_seconds+=time.perf_counter()-t0
                            t0=time.perf_counter();value=spectrum.means(rho,q,with_uv_envelope=offset==0 and roff==0)
                            spectral_seconds+=time.perf_counter()-t0
                            z['reference'][str((roff,offset))]=np.log([value['planck'],value['rosseland']])
                            if roff==0 and offset==0:
                                z['value_error']=np.abs(np.expm1(z['fitted']-z['reference'][str((0.,0.))]))
                                z['UV_envelope']=value['UV_envelope']
                                if args.fail_fast_means and max(z['value_error'])>1e-3:z['mean_failure']=True
                    del spectrum;gc.collect()
                for z in specs:
                    ref=z['reference'];actual=ref[str((0.,0.))];value_error=z['value_error']
                    record=dict(i=z['i'],j=j,sample=sample,logrho=z['xx'],logT=yy,
                        mean_relative_error=value_error.tolist(),UV_envelope=z['UV_envelope'])
                    passed=bool(max(value_error)<=1e-3 and max(z['UV_envelope'].values())<=1e-3)
                    if not z.get('mean_failure',False):
                        dr=(ref[str((1.,0.))]-ref[str((-1.,0.))])/(2*z['hr'])
                        dr2=(ref[str((.5,0.))]-ref[str((-.5,0.))])/z['hr']
                        dt=(ref[str((0.,1.))]-ref[str((0.,-1.))])/(2*ht)
                        dt2=(ref[str((0.,.5))]-ref[str((0.,-.5))])/ht
                        dref=np.stack((dr2,dt2),axis=-1);dold=np.stack((dr,dt),axis=-1)
                        derr=np.abs(z['der']-dref);budget=.01*np.maximum(np.abs(dref),.1)
                        reference_change=np.abs(dref-dold)
                        reference_pass=bool(np.all(reference_change<=np.maximum(1e-5,.001*np.abs(dref))))
                        passed &= bool(np.all(derr<=budget) and reference_pass)
                        record.update(interpolated_log_derivatives=z['der'].tolist(),reference_log_derivatives=dref.tolist(),
                           derivative_absolute_error=derr.tolist(),derivative_budget=budget.tolist(),
                           derivative_reference_step_change=reference_change.tolist(),difference_steps=[z['hr'],ht])
                    else:record['derivatives_skipped_due_to_mean_failure']=True
                    record['passed']=passed;cell_pass[z['i'],j]&=passed;checked[z['i'],j]+=1
                    journal.write(json.dumps(record,allow_nan=False)+'\n')
                journal.flush()
                receipt=dict(status='executor_qualification_running',seed=args.seed,table_sha256=sha256(args.table),
                   raw_samples=str(raw_path),elapsed_seconds=time.perf_counter()-started,
                   prepare_seconds=prepare_seconds,EOS_seconds=EOS_seconds,spectral_seconds=spectral_seconds,
                   peak_basis_memory_bytes=peak_memory,checked_cell_count=int(np.count_nonzero(checked)),
                   known_failed_cell_count=int(np.count_nonzero((checked>0)&~cell_pass)))
                args.output.write_text(json.dumps(receipt,indent=2)+'\n')
            print(f'qualified T cell {j+1}/{len(y)-1}; knownfailed={np.count_nonzero((checked>0)&~cell_pass)}',flush=True)
    eligible=reasons==0;complete=bool(np.all(checked[eligible]==args.samples_per_cell))
    receipt.update(status='executor_qualification_passed' if complete and np.all(cell_pass[eligible]) else 'executor_qualification_failed_refine_grid',
       raw_samples_sha256=sha256(raw_path),complete=complete,samples_per_cell=args.samples_per_cell,
       passed_cell_count=int(np.count_nonzero(eligible&cell_pass)),physical_eligible_cell_count=int(np.count_nonzero(eligible)),
       failed_cells=np.argwhere(eligible&~cell_pass).tolist(),metadata_identity=metadata['identity'])
    args.output.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
