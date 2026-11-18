#!/usr/bin/env python3
"""Full seeded cell qualification with independently checked direct derivatives.

Requires an accepted derivative-reference validation receipt. No cell is
removed because of interpolation/derivative failure. Spectral order2/4 and
KKT h/2 checks accompany every off-grid state; unresolved reference failures
are explicit. T and bounded density batches reuse exact spectral bases.
"""
import argparse,gc,json,time,resource,sys
from pathlib import Path
import h5py
import numpy as np
from continuum import Continuum
from batched_derivatives import BatchedDerivativeSpectrum,response_packet
from qualify import interpolant
from sources import sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--table',type=Path,required=True);ap.add_argument('--reference-acceptance',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seed',type=int,default=2026111801)
    ap.add_argument('--samples-per-cell',type=int,default=4);ap.add_argument('--density-batch',type=int,default=4)
    args=ap.parse_args()
    if args.output.exists() or args.output.with_suffix('.samples.jsonl').exists():raise ValueError('new qualification receipt required')
    acceptance=json.loads(args.reference_acceptance.read_text())
    if acceptance.get('status')!='parent_accepted_direct_derivative_reference':raise ValueError('parent acceptance of derivative reference required')
    if acceptance['derivative_helper_sha256']!=sha256(Path(__file__).with_name('direct_derivatives.py')):raise ValueError('accepted derivative helper changed')
    if acceptance['batched_helper_sha256']!=sha256(Path(__file__).with_name('batched_derivatives.py')):raise ValueError('accepted batch helper changed')
    if args.samples_per_cell<4 or not 1<=args.density_batch<=8:raise ValueError('minimum4samples and bounded1..8density batch required')
    with h5py.File(args.table) as f:
        x=np.array(f['logrho']);y=np.array(f['logT']);k=np.array(f['logkappa']);reasons=np.array(f['mask_reason_flags'])
        metadata=json.loads(bytes(f['metadata'][...]))
    eligible=reasons==0
    if not eligible.any():raise ValueError('cannot qualify empty physical domain')
    for name,digest in metadata['source_ledger'].items():
        if sha256(args.sources/name)!=digest:raise ValueError('source mismatch '+name)
    model=Continuum(args.sources);rng=np.random.default_rng(args.seed);cell_pass=np.ones(reasons.shape,bool);checked=np.zeros(reasons.shape,int)
    started=time.perf_counter();prepare_seconds=0.;EOS_seconds=0.;response_seconds=0.;spectral_seconds=0.;peak_basis_bytes=0
    raw_path=args.output.with_suffix('.samples.jsonl');args.output.parent.mkdir(parents=True,exist_ok=True)
    table_hash=sha256(args.table);raw_count=0;failures=[]
    with raw_path.open('x') as journal:
        for j in range(len(y)-1):
            density_cells=np.flatnonzero(eligible[:,j])
            if not len(density_cells):continue
            for sample in range(args.samples_per_cell):
                b=.5 if sample==0 else float(rng.uniform(.05,.95));yy=(1-b)*y[j]+b*y[j+1];T=float(np.exp(yy))
                specs=[];packets=[];guess=None
                t0=time.perf_counter();lower=BatchedDerivativeSpectrum(model,T,2);prepare_seconds+=time.perf_counter()-t0;peak_basis_bytes=max(peak_basis_bytes,lower.memory_bytes)
                for i in density_cells:
                    a=.5 if sample==0 else float(rng.uniform(.05,.95));xx=(1-a)*x[i]+a*x[i+1]
                    t0=time.perf_counter();q=model.equilibrium(float(np.exp(xx)),T,guess);guess=q['stationary_u'];EOS_seconds+=time.perf_counter()-t0
                    t0=time.perf_counter();packet=response_packet(lower,float(np.exp(xx)),q);response_seconds+=time.perf_counter()-t0
                    fitted,derivative=interpolant(x,y,k,i,j,a,b)
                    specs.append(dict(i=int(i),j=j,sample=sample,logrho=float(xx),logT=float(yy),a=a,b=b,fitted=fitted,table_derivative=derivative))
                    packets.append(packet)
                coarse=[]
                for start in range(0,len(packets),args.density_batch):
                    t0=time.perf_counter();coarse.extend(lower.evaluate_packets(packets[start:start+args.density_batch],False));spectral_seconds+=time.perf_counter()-t0
                del lower;gc.collect()
                t0=time.perf_counter();upper=BatchedDerivativeSpectrum(model,T,4);prepare_seconds+=time.perf_counter()-t0;peak_basis_bytes=max(peak_basis_bytes,upper.memory_bytes)
                reference=[]
                for start in range(0,len(packets),args.density_batch):
                    t0=time.perf_counter();reference.extend(upper.evaluate_packets(packets[start:start+args.density_batch]));spectral_seconds+=time.perf_counter()-t0
                del upper;gc.collect()
                # Failures of the direct-reference spectrum must be refined before
                # judging the table. They are never changed into physical masks.
                need_eight=False
                for a,c in zip(reference,coarse):
                    d=np.array(a['log_derivatives']);dc=np.array(c['log_derivatives']);budget=np.maximum(1e-5,.001*abs(d))
                    if np.any(abs(d-dc)>budget):need_eight=True
                    if max(abs(a['means'][name]/c['means'][name]-1) for name in ('planck','rosseland'))>1e-4:need_eight=True
                reference_orders=[2,4]
                if need_eight:
                    t0=time.perf_counter();high=BatchedDerivativeSpectrum(model,T,8);prepare_seconds+=time.perf_counter()-t0;peak_basis_bytes=max(peak_basis_bytes,high.memory_bytes)
                    refined=[]
                    for start in range(0,len(packets),args.density_batch):
                        t0=time.perf_counter();refined.extend(high.evaluate_packets(packets[start:start+args.density_batch]));spectral_seconds+=time.perf_counter()-t0
                    del high;gc.collect();coarse=reference;reference=refined;reference_orders=[4,8]
                for spec,ref,low in zip(specs,reference,coarse):
                    actual=np.log([ref['means']['planck'],ref['means']['rosseland']]);der=np.array(ref['log_derivatives'])
                    mean_error=np.abs(np.expm1(spec['fitted']-actual));der_error=abs(spec['table_derivative']-der);table_budget=.01*np.maximum(abs(der),.1)
                    response_change=np.array(ref['response_h_halving_change']);spectral_change=abs(der-np.array(low['log_derivatives']))
                    reference_budget=np.maximum(1e-5,.001*abs(der));spectral_mean=max(abs(ref['means'][name]/low['means'][name]-1) for name in ('planck','rosseland'))
                    KKT_positive=all(r['weighted_Hessian_min_eigenvalue']>0 for r in ref['KKT'].values())
                    reference_pass=bool(np.all(response_change<=reference_budget) and np.all(spectral_change<=reference_budget) and spectral_mean<=1e-4 and KKT_positive)
                    physical_pass=max(ref['UV_envelope'].values())<=1e-3
                    mean_pass=bool(max(mean_error)<=1e-3);derivative_pass=bool(np.all(der_error<=table_budget))
                    passed=bool(reference_pass and physical_pass and mean_pass and derivative_pass)
                    kinds=[]
                    if not reference_pass:kinds.append('direct_reference_needs_refinement')
                    if not physical_pass:kinds.append('UV_model_state_failure')
                    if not mean_pass:kinds.append('mean_interpolation')
                    if not derivative_pass:kinds.append('log_derivative_interpolation')
                    row={key:value for key,value in spec.items() if key not in ('fitted','table_derivative')}
                    row.update(reference_means=ref['means'],mean_relative_error=mean_error.tolist(),
                      interpolated_log_derivatives=spec['table_derivative'].tolist(),reference_log_derivatives=der.tolist(),
                      derivative_absolute_error=der_error.tolist(),derivative_budget=table_budget.tolist(),
                      response_h_halving_change=response_change.tolist(),spectral_derivative_change=spectral_change.tolist(),
                      spectral_mean_relative_change=spectral_mean,reference_orders=reference_orders,
                      KKT=ref['KKT'],equilibrium_residuals=ref['equilibrium_residuals'],
                      equilibrium_initialization=ref['equilibrium_initialization'],equilibrium_iterations=ref['equilibrium_iterations'],
                      UV_envelope=ref['UV_envelope'],reference_pass=reference_pass,passed=passed,failure_kinds=kinds)
                    journal.write(json.dumps(row,allow_nan=False)+'\n');raw_count+=1
                    checked[spec['i'],j]+=1;cell_pass[spec['i'],j]&=passed
                journal.flush()
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
                receipt=dict(status='executor_batched_qualification_running',seed=args.seed,table_sha256=table_hash,
                  source_model_identity=metadata['identity'],derivative_reference_acceptance_sha256=sha256(args.reference_acceptance),
                  script_sha256=sha256(__file__),raw_samples=str(raw_path),sample_count=raw_count,
                  elapsed_seconds=time.perf_counter()-started,prepare_seconds=prepare_seconds,EOS_seconds=EOS_seconds,
                  response_seconds=response_seconds,spectral_seconds=spectral_seconds,peak_basis_bytes=peak_basis_bytes,
                  process_peak_RSS_bytes=int(rss),known_failed_cell_count=int(np.count_nonzero(eligible&~cell_pass)))
                args.output.write_text(json.dumps(receipt,indent=2)+'\n')
            print(f'Tcell {j+1}/{len(y)-1} failed={np.count_nonzero(eligible&~cell_pass)} elapsed={time.perf_counter()-started:.1f}s',flush=True)
    complete=bool(np.all(checked[eligible]==args.samples_per_cell));passed=bool(complete and np.all(cell_pass[eligible]))
    receipt.update(status='executor_qualification_passed' if passed else 'executor_qualification_failed_refine_grid',complete=complete,
       raw_samples_sha256=sha256(raw_path),samples_per_cell=args.samples_per_cell,
       physical_eligible_cell_count=int(np.count_nonzero(eligible)),passed_cell_count=int(np.count_nonzero(eligible&cell_pass)),
       failed_cells=np.argwhere(eligible&~cell_pass).tolist())
    args.output.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
