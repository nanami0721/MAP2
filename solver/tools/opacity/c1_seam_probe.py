#!/usr/bin/env python3
"""Bounded source-seam direct-reference probe, no C1 table generation.

All planned physical states are pinned in the input. The two signed mixed
chains retain every h/order/forcing level. Failure preserves raw evidence and
never changes physical masks or publishes an executable opacity table.
"""
import argparse,gc,hashlib,json,math,os,resource,sys,time
from pathlib import Path
import h5py
import numpy as np
from continuum import Continuum,SOLVER
from batched_derivatives import BatchedDerivativeSpectrum,response_packet
from compare_interpolants import evaluate
from sources import sha256


class PilotFailure(RuntimeError):pass


def rss():return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))


def old_forcing_packet(packet):
    result=dict(packet);c=packet['coefficients'].copy();c[3:5]=c[1:3];result['coefficients']=c
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--input-sha256',required=True)
    ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--reference-acceptance',type=Path,required=True)
    ap.add_argument('--output-prefix',type=Path,required=True);args=ap.parse_args()
    if sha256(args.input)!=args.input_sha256:raise ValueError('pilot input SHA mismatch')
    case=json.loads(args.input.read_text());protocol_path=SOLVER/'data/opacity/c1-mixed-protocol-v1.json'
    if sha256(protocol_path)!=case['mixed_jet_protocol_sha256']:raise ValueError('mixed protocol changed')
    protocol=json.loads(protocol_path.read_text())
    schema_path=SOLVER/'data/opacity/logbicubic-schema-v1.json'
    if sha256(schema_path)!=case['numerical_schema_sha256']:raise ValueError('numerical schema changed')
    accept=json.loads(args.reference_acceptance.read_text())
    if accept['status']!='parent_accepted_direct_derivative_reference':raise ValueError('direct reference not parent accepted')
    for field,name in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:
        if accept[field]!=sha256(Path(__file__).with_name(name)):raise ValueError('accepted direct reference changed')
    if case['status']!='proposed_pending_parent_seam_probe_authorization':raise ValueError('only bounded pilot input is allowed')
    limits=case['limits'];states=case['states'];Tgroups={}
    for s in states:Tgroups.setdefault(s['key'][1],[]).append(s)
    if len(states)>limits['max_new_states'] or len(Tgroups)>limits['max_distinct_T'] or limits['workers']!=1:
        raise ValueError('pilot state/T/worker cap exceeded')
    if limits['max_new_states']>432 or limits['max_distinct_T']>108 or limits['max_wall_seconds']>1200:raise ValueError('parent caps exceeded')
    for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        if os.environ.get(name)!='1':raise ValueError(name+' must explicitly equal1')
    for name,digest in case['source_sha256'].items():
        if sha256(args.sources/name)!=digest:raise ValueError('source changed '+name)
    if sha256(SOLVER/'data/eos/generated/solar-potential-v3.h5')!=case['eos_table_sha256']:raise ValueError('EOS table changed')
    with h5py.File(SOLVER/'data/eos/generated/solar-potential-v3.h5') as eos_file:
        physical_identity=dict(json.loads(bytes(eos_file['metadata'][...]))['identity'],
            eos_table_sha256=case['eos_table_sha256'],continuum_model_sha256=case['continuum_model_sha256'])
    prefix=args.output_prefix;prefix.parent.mkdir(parents=True,exist_ok=True)
    summary_path=prefix.with_suffix('.json');raw_path=prefix.with_suffix('.states.jsonl');pop_path=prefix.with_suffix('.populations.h5');table_path=prefix.with_suffix('.h5')
    if any(p.exists() for p in (summary_path,raw_path,pop_path,table_path)):raise ValueError('choose new immutable pilot paths')
    started=time.perf_counter();model=Continuum(args.sources);results={};counts=dict(new_states=0,distinct_T=0,basis_builds=0)
    timing=dict(prepare_seconds=0.,EOS_seconds=0.,response_seconds=0.,spectral_seconds=0.)
    peak_basis=0;failure=None
    identity=dict(case_model=case['continuum_model_sha256'],physical_base_model=case['physical_base_model_sha256'],
                  input_sha256=args.input_sha256,protocol_sha256=case['mixed_jet_protocol_sha256'],schema_sha256=case['numerical_schema_sha256'])
    def guard():
        if time.perf_counter()-started>limits['max_wall_seconds']:raise PilotFailure('wall-clock cap exceeded; no retry or larger run')
    def checkpoint(status):
        summary_path.write_text(json.dumps(dict(status=status,identity=identity,counts=counts,timing=timing,
            elapsed_seconds=time.perf_counter()-started,peak_basis_bytes=peak_basis,process_peak_RSS_bytes=rss()),indent=2)+'\n')
    try:
        with raw_path.open('x') as journal,h5py.File(pop_path,'x') as pop:
            N=len(states);nm=len(model.model.states)
            pop.create_dataset('metadata',data=np.frombuffer(json.dumps(dict(format='map.opacity.raw_equilibrium_pilot.v1',status='raw_not_opacity_table',identity=identity,microphysics_bundle='solar-nonideal-microphysics-v3.json')).encode(),dtype='u1'))
            density=pop.create_dataset('rho',(N,),dtype='<f8',fillvalue=np.nan);temperature=pop.create_dataset('T',(N,),dtype='<f8',fillvalue=np.nan)
            ne_data=pop.create_dataset('ne',(N,),dtype='<f8',fillvalue=np.nan);n_data=pop.create_dataset('resolved_n',(N,nm),dtype='<f8',chunks=(1,nm),compression='gzip',shuffle=True,fillvalue=np.nan)
            u_data=pop.create_dataset('stationary_u',(N,8),dtype='<f8',fillvalue=np.nan);solved=pop.create_dataset('solved',(N,),dtype='u1')
            for ykey,group in sorted(Tgroups.items(),key=lambda p:float.fromhex(p[0])):
                guard();group.sort(key=lambda s:s['x']);T=group[0]['T'];packets=[];eq=[];guess=None;references={2:[],4:[]}
                for order in (2,4):
                    guard();t0=time.perf_counter();spectrum=BatchedDerivativeSpectrum(model,T,order);timing['prepare_seconds']+=time.perf_counter()-t0
                    counts['basis_builds']+=1;peak_basis=max(peak_basis,spectrum.memory_bytes);guard()
                    if order==2:
                        counts['distinct_T']+=1
                        for state in group:
                            guard();t0=time.perf_counter();q=model.equilibrium(state['rho'],T,guess);guess=q['stationary_u'];timing['EOS_seconds']+=time.perf_counter()-t0
                            counts['new_states']+=1
                            if counts['new_states']>limits['max_new_states']:raise PilotFailure('new-state cap exceeded')
                            t0=time.perf_counter();packets.append(response_packet(spectrum,state['rho'],q));timing['response_seconds']+=time.perf_counter()-t0
                            sid=state['state_id'];density[sid]=state['rho'];temperature[sid]=T;ne_data[sid]=q['ne'];n_data[sid,:]=q['_n'];u_data[sid,:]=q['stationary_u'];solved[sid]=1
                            qraw={k:q[k] for k in ['rho','T','ne','iterations','initialization','stationary_u','element_residual','charge_residual','moment_residual','chemical_macro_reaction_residual']}
                            for key in ('initial_failure','continuation_failure','residual_history'):
                                if key in q:qraw[key]=q[key]
                            eq.append(qraw)
                    for start in range(0,len(group),4):
                        guard();chunk=packets[start:start+4];t0=time.perf_counter()
                        fine=spectrum.evaluate_packets(chunk);coarse=spectrum.evaluate_packets([old_forcing_packet(p) for p in chunk],False)
                        timing['spectral_seconds']+=time.perf_counter()-t0
                        references[order].extend([dict(fine=f,coarse_forcing=dict(means=c['means'],log_derivatives=c['log_derivatives'])) for f,c in zip(fine,coarse)])
                    del spectrum;gc.collect()
                bad=[]
                for state,qraw,low,high in zip(group,eq,references[2],references[4]):
                    d=np.asarray(high['fine']['log_derivatives']);dl=np.asarray(low['fine']['log_derivatives']);dc=np.asarray(high['coarse_forcing']['log_derivatives']);budget=np.maximum(1e-5,.001*abs(d))
                    mean_change=max(abs(high['fine']['means'][m]/low['fine']['means'][m]-1) for m in ('planck','rosseland'))
                    okay=bool(np.all(abs(d-dl)<=budget) and np.all(abs(d-dc)<=budget) and mean_change<=1e-4 and max(high['fine']['UV_envelope'].values())<=1e-3)
                    row=dict(state=state,equilibrium=qraw,reference={'order2':low,'order4':high},
                             controls=dict(reference_budget=budget.tolist(),spectral_mean_relative_change=mean_change,
                               spectral_derivative_change=abs(d-dl).tolist(),forcing_derivative_change=abs(d-dc).tolist(),passed=okay))
                    results[tuple(state['key'])]=row;journal.write(json.dumps(row,allow_nan=False)+'\n')
                    if not okay:bad.append(state['state_id'])
                journal.flush();pop.flush();checkpoint('pilot_states_running')
                print('T',T,'states',counts['new_states'],'basis',counts['basis_builds'],flush=True)
                if bad:raise PilotFailure('state reference/source guard failed at IDs'+str(bad))
            if counts['new_states']!=case['expected_states']:raise PilotFailure('planned state count incomplete')
    except Exception as error:
        failure=repr(error)
    if failure is not None:
        report=json.loads(summary_path.read_text()) if summary_path.exists() else dict(identity=identity)
        report.update(status='pilot_failed_no_table_published',cause=failure,counts=counts,timing=timing,elapsed_seconds=time.perf_counter()-started,
            raw_states_sha256=sha256(raw_path) if raw_path.exists() else None,populations_sha256=sha256(pop_path) if pop_path.exists() else None)
        summary_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(failure,flush=True);return
    try:
        rows=[]
        for seam in case['seams']:
            for pick in seam['picks']:
                refs={}
                for key in pick['states']:
                    r=results[tuple(key)];state=r['state'];refs[(state['branch_side'],state['epsilon'])]=r['reference']['order4']['fine']
                sides={};delta=case['epsilon']
                for side in (-1,1):
                    coarse=refs[(side,delta[0])];fine=refs[(side,delta[1])]
                    dc=np.asarray(coarse['log_derivatives']);df=np.asarray(fine['log_derivatives'])
                    sides[side]=dict(extrapolated_D=(2*df-dc).tolist(),D_fine=df.tolist(),D_coarse=dc.tolist(),
                        finite_step_change=abs(df-dc).tolist(),means_fine=fine['means'],means_coarse=coarse['means'])
                left=np.asarray(sides[-1]['extrapolated_D']);right=np.asarray(sides[1]['extrapolated_D'])
                budgets=.01*np.maximum(abs(left),.1)+.01*np.maximum(abs(right),.1)
                jump=abs(right-left)
                rows.append(dict(kind=seam['kind'],T=seam['T'],rho=pick['rho'],selection=pick,sides=sides,
                    extrapolated_D_jump=jump.tolist(),sum_frozen_side_budgets=budgets.tolist(),
                    jump_to_sum_budget_ratio=(jump/budgets).tolist(),intervals_overlap=(jump<=budgets).tolist()))
        report=dict(status='seam_probe_direct_references_complete_not_global_acceptance',identity=identity,
            input_sha256=args.input_sha256,script_sha256=sha256(__file__),counts=counts,timing=timing,
            elapsed_seconds=time.perf_counter()-started,peak_basis_bytes=peak_basis,process_peak_RSS_bytes=rss(),
            raw_states=str(raw_path),raw_states_sha256=sha256(raw_path),populations=str(pop_path),populations_sha256=sha256(pop_path),
            rows=rows,maximum_jump_to_sum_budget_ratio=float(max(np.max(r['jump_to_sum_budget_ratio']) for r in rows)),
            limitation='Finite epsilon extrapolation diagnoses seam limits, not a rigorous limiting proof. No numerical masks or source changes.')
        summary_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(report['status'],flush=True)
    except Exception as error:
        checkpoint('seam_probe_failed_postprocessing_raw_preserved')
        raise



if __name__=='__main__':main()
