#!/usr/bin/env python3
"""Read-only completion of immutable C1 pilot raw states after reporting failure.

This module never imports the equilibrium/spectral generator. It verifies the
original input/raw/HDF hashes, then evaluates the exact frozen mixed protocol
and cached interpolation/seam checks with no new physical states or spectra.
"""
import argparse,json,time,resource,sys
from pathlib import Path
import h5py
import numpy as np
from compare_interpolants import evaluate
from sources import sha256

def rss():return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--input-sha256',required=True)
    ap.add_argument('--raw-prefix',type=Path,required=True);ap.add_argument('--output-prefix',type=Path,required=True)
    args=ap.parse_args()
    if sha256(args.input)!=args.input_sha256:raise ValueError('input SHA changed')
    case=json.loads(args.input.read_text());root=Path(__file__).resolve().parents[2]
    protocol_path=root/'data/opacity/c1-mixed-protocol-v1.json'
    if sha256(protocol_path)!=case['mixed_jet_protocol_sha256']:raise ValueError('protocol changed')
    protocol=json.loads(protocol_path.read_text());states=case['states'];limits=case['limits']
    source_receipt=json.loads(args.raw_prefix.with_suffix('.json').read_text())
    if source_receipt['status']!='pilot_failed_postprocessing_raw_states_complete':raise ValueError('raw completion state not established')
    raw_path=args.raw_prefix.with_suffix('.states.jsonl');pop_path=args.raw_prefix.with_suffix('.populations.h5')
    if sha256(raw_path)!=source_receipt['raw_states_sha256'] or sha256(pop_path)!=source_receipt['populations_sha256']:raise ValueError('raw data changed')
    results={tuple(r['state']['key']):r for r in map(json.loads,raw_path.open())}
    if len(results)!=case['expected_new_equilibrium_states'] or not all(r['controls']['passed'] for r in results.values()):raise ValueError('raw source/reference incomplete')
    with h5py.File(pop_path) as f:
        if not np.all(f['solved'][...]==1) or not np.all(np.isfinite(f['resolved_n'][...])):raise ValueError('resolved populations incomplete')
    with h5py.File(root/'data/eos/generated/solar-potential-v3.h5') as f:
        physical_identity=dict(json.loads(bytes(f['metadata'][...]))['identity'],eos_table_sha256=case['eos_table_sha256'],continuum_model_sha256=case['continuum_model_sha256'])
    prefix=args.output_prefix;prefix.parent.mkdir(parents=True,exist_ok=True);summary_path=prefix.with_suffix('.json');table_path=prefix.with_suffix('.h5')
    if summary_path.exists() or table_path.exists():raise ValueError('new immutable replay paths required')
    identity=source_receipt['identity'];counts=source_receipt['counts'];timing=source_receipt['timing'];peak_basis=source_receipt['peak_basis_bytes']
    started=time.perf_counter()-source_receipt['elapsed_seconds']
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
    report=dict(status=final_status,identity=identity,physical_identity=physical_identity,input_sha256=args.input_sha256,script_sha256=sha256(__file__),state_generation_script_sha256=source_receipt['state_generation_script_sha256'],read_only_replay=True,new_equilibrium_states_in_replay=0,new_T_bases_in_replay=0,counts=counts,timing=timing,elapsed_seconds=time.perf_counter()-started,
       peak_basis_bytes=peak_basis,process_peak_RSS_bytes=rss(),raw_states=str(raw_path),raw_states_sha256=sha256(raw_path),populations=str(pop_path),populations_sha256=sha256(pop_path),
       nodes=nodes,log_jets=jets.tolist(),jet_order=['F','Fx','Fy','Fxy'],interpolation=interpolation,seams=seams,
       table_sha256=sha256(table_path) if table_path.exists() else None,empirical_uncertainty_not_rigorous_atomic_error=True)
    summary_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(final_status,flush=True)


if __name__=='__main__':main()
