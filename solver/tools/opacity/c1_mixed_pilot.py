#!/usr/bin/env python3
"""Bounded shared-C1 mixed-jet certification pilot, no global generation.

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
    if case['status']!='parent_authorized_small_pilot':raise ValueError('only bounded pilot input is allowed')
    limits=case['limits'];states=case['states'];Tgroups={}
    for s in states:Tgroups.setdefault(s['key'][1],[]).append(s)
    if len(states)>limits['max_new_states'] or len(Tgroups)>limits['max_distinct_T'] or limits['workers']!=1:
        raise ValueError('pilot state/T/worker cap exceeded')
    if limits['max_new_states']>256 or limits['max_distinct_T']>128 or limits['max_wall_seconds']>600:raise ValueError('parent caps exceeded')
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
            if counts['new_states']!=case['expected_new_equilibrium_states']:raise PilotFailure('planned state count incomplete')
    except Exception as error:
        failure=repr(error)
    if failure is not None:
        report=json.loads(summary_path.read_text()) if summary_path.exists() else dict(identity=identity)
        report.update(status='pilot_failed_no_table_published',cause=failure,counts=counts,timing=timing,elapsed_seconds=time.perf_counter()-started,
            raw_states_sha256=sha256(raw_path) if raw_path.exists() else None,populations_sha256=sha256(pop_path) if pop_path.exists() else None)
        summary_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(failure,flush=True);return
    try:
        def chain(node,axis,order,forcing):
            component=0 if axis=='T' else 1;s=node['stencils'][axis];out=[]
            for level in s['levels']:
                total=np.zeros(2)
                for weight,key in zip(s['weights'],level['state_keys']):
                    ref=results[tuple(key)]['reference'][f'order{order}'];values=ref['fine' if forcing=='fine' else 'coarse_forcing']['log_derivatives']
                    total+=weight*np.asarray(values)[:,component]/level['h']
                out.append(total)
            return np.array(out).T
        x=np.asarray(case['logrho']);y=np.asarray(case['logT']);jets=np.empty((2,3,3,4));jet_status=np.ones((3,3),dtype=np.uint8);nodes=[]
        for node in case['nodes']:
            if time.perf_counter()-started>limits['max_wall_seconds']:
                report=dict(status='pilot_failed_no_table_published',cause='wall cap before mixed certification',identity=identity,counts=counts,timing=timing,raw_states_sha256=sha256(raw_path),populations_sha256=sha256(pop_path))
                summary_path.write_text(json.dumps(report,indent=2)+'\n');return
            i,j=node['i'],node['j'];base=results[tuple(node['base_state_key'])]['reference']['order4']['fine'];f=np.log([base['means'][m] for m in ('planck','rosseland')]);d=np.asarray(base['log_derivatives'])
            A=chain(node,'T',4,'fine');B=chain(node,'rho',4,'fine');A2=chain(node,'T',2,'fine');B2=chain(node,'rho',2,'fine');Ak=chain(node,'T',4,'coarse');Bk=chain(node,'rho',4,'coarse')
            cell_budgets=[]
            for ci in (i-1,i):
                for cj in (j-1,j):
                    if 0<=ci<2 and 0<=cj<2:
                        hx=x[ci+1]-x[ci];hy=y[cj+1]-y[cj]
                        cell_budgets.append(min(16*np.log1p(1e-4)/(hx*hy),4e-4/hy,4e-4/hx))
            mixed_budget=min(cell_budgets);estimate=[];uncertainty=[];hierarchy=[]
            for m in (0,1):
                stars=[];converged=True;modes=[]
                for values in (A[m],B[m]):
                    delta0=values[1]-values[0];delta1=values[2]-values[1];ratio=abs(delta0/delta1) if delta1!=0 else None
                    if delta0*delta1>0 and ratio is not None and 2<=ratio<=8:
                        stars.append(float(values[2]+delta1/3));modes.append('second_order_Richardson')
                    elif max(abs(delta0),abs(delta1))<=mixed_budget/8:
                        stars.append(float(values[2]));modes.append('stable_below_allocated_budget')
                    else:stars.append(float(values[2]));modes.append('unresolved_hierarchy');converged=False
                Efd=max(2*abs(A[m,2]-A[m,1]),2*abs(B[m,2]-B[m,1]));Echain=abs(stars[0]-stars[1])/2
                Espec=max(np.max(abs(A[m]-A2[m])),np.max(abs(B[m]-B2[m])));Ekkt=max(np.max(abs(A[m]-Ak[m])),np.max(abs(B[m]-Bk[m])))
                max_aux=0.
                for axis in ('rho','T'):
                    for level in node['stencils'][axis]['levels']:
                        for key in level['state_keys']:
                            max_aux=max(max_aux,float(np.max(np.abs(results[tuple(key)]['reference']['order4']['fine']['log_derivatives'][m]))))
                Eround=64*np.finfo(float).eps*max_aux/min(protocol['mixed_steps']);E=2*(Efd+Echain+Espec+Ekkt+Eround)
                estimate.append(sum(stars)/2);uncertainty.append(float(E));hierarchy.append(dict(chain_selection=modes,converged=converged,
                    E_step=float(Efd),E_chain=float(Echain),E_spectral=float(Espec),E_KKT=float(Ekkt),E_roundoff=float(Eround),empirical_uncertainty=float(E),budget=float(mixed_budget),passed=bool(converged and E<=mixed_budget)))
            jets[:,i,j,0]=f;jets[:,i,j,1:3]=d;jets[:,i,j,3]=estimate
            status=all(h['passed'] for h in hierarchy)
            nodes.append(dict(i=i,j=j,source_base_key=node['base_state_key'],A_order4=A.tolist(),B_order4=B.tolist(),A_order2=A2.tolist(),B_order2=B2.tolist(),A_coarse_KKT=Ak.tolist(),B_coarse_KKT=Bk.tolist(),
                              mixed=estimate,empirical_uncertainty=uncertainty,mixed_budget=float(mixed_budget),hierarchy=hierarchy,certified=status))
        if not all(n['certified'] for n in nodes):
            final_status='pilot_mixed_failed_no_table_published';interpolation=None;seams=None
        else:
            old_path=Path(case['existing_holdout']['path'])
            if sha256(old_path)!=case['existing_holdout']['sha256']:raise PilotFailure('cached independent holdout changed')
            training={tuple(s['key']) for s in states};maxM=np.zeros(2);maxD=np.zeros((2,2));maxRatio=np.zeros((2,2));failed=0;count=0
            for line in old_path.open():
                row=json.loads(line);point=row['point'];key=tuple(float(z).hex() for z in point)
                if key in training:continue
                value,der=evaluate(x,y,jets[:,:,:,0],jets[:,:,:,1:3],jets[:,:,:,3],point,'bicubic_hermite_C1')
                me=abs(np.expm1(value-row['logkappa']));de=abs(der-row['log_derivatives']);ratio=de/(.01*np.maximum(np.abs(row['log_derivatives']),.1))
                maxM=np.maximum(maxM,me);maxD=np.maximum(maxD,de);maxRatio=np.maximum(maxRatio,ratio);failed+=bool(np.max(me)>1e-3 or np.max(ratio)>1);count+=1
            interpolation=dict(holdout_points=count,excluded_training_states=len(training),maximum_mean_relative_error=maxM.tolist(),maximum_derivative_absolute_error=maxD.tolist(),maximum_derivative_budget_ratio=maxRatio.tolist(),failed_points=failed)
            # Shared tensor jets prove C1; explicitly check both cell polynomial traces.
            def polynomial_at_cell(ci,cj,point):
                return evaluate(x[ci:ci+2],y[cj:cj+2],jets[:,ci:ci+2,cj:cj+2,0],jets[:,ci:ci+2,cj:cj+2,1:3],jets[:,ci:ci+2,cj:cj+2,3],point,'bicubic_hermite_C1')
            sF=0.;sD=0.;seam_rows=[]
            for axis in (0,1):
                for segment in (0,1):
                    for fraction in (0.,.25,.5,.75,1.):
                        if axis==0:
                            point=(x[1],(1-fraction)*y[segment]+fraction*y[segment+1]);left=polynomial_at_cell(0,segment,point);right=polynomial_at_cell(1,segment,point)
                        else:
                            point=((1-fraction)*x[segment]+fraction*x[segment+1],y[1]);left=polynomial_at_cell(segment,0,point);right=polynomial_at_cell(segment,1,point)
                        vf=float(np.max(abs(left[0]-right[0])));vd=float(np.max(abs(left[1]-right[1])/np.maximum(1,np.maximum(abs(left[1]),abs(right[1])))))
                        sF=max(sF,vf);sD=max(sD,vd);seam_rows.append(dict(axis=axis,point=list(point),log_value_difference=vf,scaled_derivative_difference=vd))
            seams=dict(maximum_log_value_difference=sF,maximum_scaled_derivative_difference=sD,passed=sF<=5e-14 and sD<=5e-12,rows=seam_rows)
            final_status='pilot_jets_and_cached_holdouts_passed_not_global_accepted' if failed==0 and seams['passed'] else 'pilot_interpolation_failed_no_production_acceptance'
            meta=dict(format='map_continuum_opacity_logbicubic_hermite_v1',qualification_status='prototype_only',coordinates='natural_log_rho_T',shape=[3,3],means=['planck','rosseland'],jet_order=['F','Fx','Fy','Fxy'],
                numerical_schema=case['numerical_schema'],numerical_schema_sha256=case['numerical_schema_sha256'],mixed_jet_protocol_sha256=case['mixed_jet_protocol_sha256'],identity=physical_identity,pilot_identity=identity,
                units=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1'),pilot_input_sha256=args.input_sha256)
            with h5py.File(table_path,'x') as out:
                for name,data in [('logrho',x.astype('<f8')),('logT',y.astype('<f8')),('log_jets',jets.astype('<f8')),('jet_status',jet_status),('valid_cell',np.ones((2,2),dtype='u1')),('mask_reason_flags',np.zeros((2,2),dtype='<u2'))]:out.create_dataset(name,data=data)
                out.create_dataset('metadata',data=np.frombuffer(json.dumps(meta,sort_keys=True).encode(),dtype='u1'))
        report=dict(status=final_status,identity=identity,physical_identity=physical_identity,input_sha256=args.input_sha256,script_sha256=sha256(__file__),counts=counts,timing=timing,elapsed_seconds=time.perf_counter()-started,
           peak_basis_bytes=peak_basis,process_peak_RSS_bytes=rss(),raw_states=str(raw_path),raw_states_sha256=sha256(raw_path),populations=str(pop_path),populations_sha256=sha256(pop_path),
           nodes=nodes,log_jets=jets.tolist(),jet_order=['F','Fx','Fy','Fxy'],interpolation=interpolation,seams=seams,
           table_sha256=sha256(table_path) if table_path.exists() else None,empirical_uncertainty_not_rigorous_atomic_error=True)
        summary_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(final_status,flush=True)
    except Exception as error:
        # Source and postprocessing have separate terminal receipts. Never leave
        # a complete raw journal labelled running after a replay/publish error.
        report=dict(status='pilot_failed_postprocessing_raw_states_preserved',cause=repr(error),
            identity=identity,counts=counts,timing=timing,elapsed_seconds=time.perf_counter()-started,
            process_peak_RSS_bytes=rss(),raw_states=str(raw_path),
            raw_states_sha256=sha256(raw_path) if raw_path.exists() else None,
            populations=str(pop_path),populations_sha256=sha256(pop_path) if pop_path.exists() else None,
            table_if_present_not_accepted=str(table_path) if table_path.exists() else None)
        summary_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(report['status'],repr(error),flush=True)
        raise



if __name__=='__main__':main()
