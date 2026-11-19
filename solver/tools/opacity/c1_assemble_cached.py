#!/usr/bin/env python3
"""Read-only jet assembly and old-direct-reference screen; no physical solves."""
import argparse,hashlib,json,time
from pathlib import Path
import h5py
import numpy as np
from sources import sha256
from compare_interpolants import evaluate

ROOT=Path(__file__).resolve().parents[2]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--input-sha256',required=True)
    ap.add_argument('--raw-directory',type=Path,required=True);ap.add_argument('--index-sha256',required=True)
    ap.add_argument('--cached-samples',type=Path,required=True);ap.add_argument('--cached-samples-sha256',required=True)
    ap.add_argument('--cached-receipt',type=Path,required=True);ap.add_argument('--cached-receipt-sha256',required=True)
    ap.add_argument('--reference-acceptance',type=Path,required=True);ap.add_argument('--reference-acceptance-sha256',required=True)
    ap.add_argument('--output-prefix',type=Path,required=True);args=ap.parse_args();started=time.perf_counter()
    for path,expected in ((args.input,args.input_sha256),(args.raw_directory/'index.json',args.index_sha256),(args.cached_samples,args.cached_samples_sha256),(args.cached_receipt,args.cached_receipt_sha256),(args.reference_acceptance,args.reference_acceptance_sha256)):
        if sha256(path)!=expected:raise ValueError('immutable input changed '+str(path))
    case=json.loads(args.input.read_text());index=json.loads((args.raw_directory/'index.json').read_text())
    cached=json.loads(args.cached_receipt.read_text());accepted=json.loads(args.reference_acceptance.read_text())
    if not cached['complete'] or cached['samples_per_cell']!=4 or cached['raw_samples_sha256']!=args.cached_samples_sha256:raise ValueError('cached reference provenance incomplete')
    if cached['derivative_reference_acceptance_sha256']!=args.reference_acceptance_sha256 or accepted['status']!='parent_accepted_direct_derivative_reference':raise ValueError('cached reference acceptance mismatch')
    for field,name in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:
        if accepted[field]!=sha256(Path(__file__).with_name(name)):raise ValueError('accepted source reference helper changed')
    oldtable=ROOT.parent/'build/rt-stage3-opacity-formal/continuum-v3-coarse.h5'
    if sha256(oldtable)!=case['identity']['old_table_sha256'] or cached['table_sha256']!=case['identity']['old_table_sha256']:raise ValueError('cached source table identity mismatch')
    with h5py.File(oldtable) as f:oldmeta=json.loads(bytes(f['metadata'][...]))
    if cached['source_model_identity']!=oldmeta['identity']:raise ValueError('cached physical source metadata mismatch')
    freeze=ROOT/'data/opacity/continuum-v3-freeze.json'
    if sha256(freeze)!=oldmeta['freeze_sha256']:raise ValueError('original physical freeze changed')
    physical=json.loads(freeze.read_text());model=json.loads((ROOT/'data/opacity/continuum-model-c1-v1.json').read_text())
    oldphysical=dict(physical['model']);newphysical=dict(model)
    for key in ('interpolation','mixed_jet_protocol_sha256','numerical_schema_sha256'):
        oldphysical.pop(key,None);newphysical.pop(key,None)
    if oldphysical!=newphysical:raise ValueError('C1 manifest physical fields differ from cached source model')
    if cached['source_model_identity']['eos_table_sha256']!=case['identity']['EOS_table_sha256']:raise ValueError('cached EOS identity mismatch')
    if index['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table' or index['identity']['input_sha256']!=args.input_sha256:raise ValueError('full raw collection not complete')
    if len(index['completed'])!=case['counts']['distinct_T']:raise ValueError('T-group coverage incomplete')
    counted=0
    for group in index['completed']:
        receiptpath=args.raw_directory/group['receipt']
        if sha256(receiptpath)!=group['receipt_sha256']:raise ValueError('shard receipt changed')
        receipt=json.loads(receiptpath.read_text())
        if receipt['status']!='complete' or receipt['identity']!=index['identity']:raise ValueError('shard incomplete or identity mismatch')
        for kind in ('raw','populations'):
            if sha256(args.raw_directory/receipt[kind])!=receipt[kind+'_sha256']:raise ValueError('shard raw changed')
        counted+=receipt['states']
    if counted!=case['counts']['states']:raise ValueError('state count incomplete')
    x=np.asarray(case['logrho']);y=np.asarray(case['logT']);valid=np.asarray(case['valid_cell'],dtype='u1');reasons=np.asarray(case['mask_reason_flags'],dtype='<u2')
    jets=np.zeros((2,len(x),len(y),4));status=np.zeros((len(x),len(y)),dtype='u1');certs=[]
    for node in case['nodes']:
        i,j=node['i'],node['j'];path=args.raw_directory/f'jet-{i:03d}-{j:03d}.json';cert=json.loads(path.read_text())
        if not cert['certified'] or cert['identity']!=index['identity'] or (cert['i'],cert['j'])!=(i,j):raise ValueError('mixed certificate invalid')
        jets[:,i,j,:]=cert['log_jets'];status[i,j]=1;certs.append(dict(i=i,j=j,sha256=sha256(path)))
    for i,j in zip(*np.where(valid)):
        if not np.all(status[i:i+2,j:j+2]==1):raise ValueError('physical cell consumes unused jet')
    expected=4*int(valid.sum())
    if cached['sample_count']!=expected or cached['physical_eligible_cell_count']!=int(valid.sum()):raise ValueError('cached receipt coverage mismatch')
    if tuple(valid.shape)==(63,95) and expected!=22512:raise ValueError('formal64x96 sample count is not22512')
    checked=np.zeros(valid.shape,dtype=np.int64);seen=set();pointkeys=set()
    training={tuple(s['key']) for s in case['states']};meanmax=np.zeros(2);Dmax=np.zeros((2,2));Rmax=np.zeros((2,2));failed=[];n=0
    out=args.output_prefix;out.parent.mkdir(parents=True,exist_ok=True);reportpath=out.with_suffix('.json');tablepath=out.with_suffix('.h5');samplepath=out.with_suffix('.cached-errors.jsonl')
    if any(p.exists() for p in (reportpath,tablepath,samplepath)):raise ValueError('new immutable output prefix required')
    with samplepath.open('x') as journal:
        for old in map(json.loads,args.cached_samples.open()):
            i,j=old['i'],old['j'];point=(old['logrho'],old['logT'])
            samplekey=(i,j,old['sample']);pointkey=tuple(float(z).hex() for z in point)
            if samplekey in seen or old['sample'] not in (0,1,2,3):raise ValueError('duplicate/out-of-range cached cell sample ID')
            if pointkey in pointkeys:raise ValueError('duplicate cached coordinate')
            seen.add(samplekey);pointkeys.add(pointkey)
            if not (0<=i<len(x)-1 and 0<=j<len(y)-1 and x[i]<point[0]<x[i+1] and y[j]<point[1]<y[j+1]):raise ValueError('cached sample not strictly inside declared cell')
            if tuple(float(z).hex() for z in point) in training:raise ValueError('cached reference overlaps training/auxiliary')
            if not valid[i,j]:raise ValueError('cached reference outside original physical mask')
            checked[i,j]+=1
            f,d=evaluate(x[i:i+2],y[j:j+2],jets[:,i:i+2,j:j+2,0],jets[:,i:i+2,j:j+2,1:3],jets[:,i:i+2,j:j+2,3],point,'bicubic_hermite_C1')
            ref=np.log([old['reference_means'][m] for m in ('planck','rosseland')]);rd=np.asarray(old['reference_log_derivatives']);me=abs(np.expm1(f-ref));de=abs(d-rd);ratio=de/(.01*np.maximum(abs(rd),.1));passed=bool(np.all(me<=1e-3) and np.all(ratio<=1))
            meanmax=np.maximum(meanmax,me);Dmax=np.maximum(Dmax,de);Rmax=np.maximum(Rmax,ratio);n+=1
            if not passed:failed.append([i,j,old['sample']])
            journal.write(json.dumps(dict(i=i,j=j,sample=old['sample'],point=point,reference_kind='cached_old_direct_not_fresh',mean_relative_error=me.tolist(),derivative_absolute_error=de.tolist(),derivative_budget_ratio=ratio.tolist(),passed=passed))+'\n')
    if n!=expected or np.any(checked[valid.astype(bool)]!=4) or np.any(checked[~valid.astype(bool)]!=0):raise ValueError('incomplete cached reference coverage; no table published')
    with h5py.File(ROOT/'data/eos/generated/solar-potential-v3.h5') as f:identity=dict(json.loads(bytes(f['metadata'][...]))['identity'])
    identity.update(eos_table_sha256=case['identity']['EOS_table_sha256'],continuum_model_sha256=hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':')).encode()).hexdigest())
    schema=ROOT/'data/opacity/logbicubic-schema-v1.json';protocol=ROOT/'data/opacity/c1-mixed-protocol-v1.json'
    if sha256(protocol)!=case['identity']['protocol_sha256']:raise ValueError('mixed protocol changed')
    meta=dict(format='map_continuum_opacity_logbicubic_hermite_v1',qualification_status='prototype_only',coordinates='natural_log_rho_T',shape=[len(x),len(y)],means=['planck','rosseland'],jet_order=['F','Fx','Fy','Fxy'],numerical_schema='map.opacity.shared_log_hermite.v1',numerical_schema_sha256=sha256(schema),mixed_jet_protocol_sha256=sha256(protocol),identity=identity,units=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1'),raw_input_sha256=args.input_sha256,raw_index_sha256=args.index_sha256,cached_screen_only=True)
    with h5py.File(tablepath,'x') as out:
        for name,data in [('logrho',x.astype('<f8')),('logT',y.astype('<f8')),('log_jets',jets.astype('<f8')),('jet_status',status),('valid_cell',valid),('mask_reason_flags',reasons)]:out.create_dataset(name,data=data)
        out.create_dataset('metadata',data=np.frombuffer(json.dumps(meta,sort_keys=True).encode(),dtype='u1'))
    report=dict(status='cached_direct_screen_passed_not_production_accepted' if not failed else 'cached_direct_screen_failed_refinement_or_representation_required',read_only_new_equilibrium_states=0,new_spectral_bases=0,input_sha256=args.input_sha256,raw_index_sha256=args.index_sha256,cached_samples_sha256=args.cached_samples_sha256,cached_receipt_sha256=args.cached_receipt_sha256,reference_acceptance_sha256=args.reference_acceptance_sha256,cached_source_identity=cached['source_model_identity'],current_C1_identity=identity,physical_fields_equal=True,old_physical_freeze_sha256=sha256(freeze),current_C1_model_manifest_sha256=sha256(ROOT/'data/opacity/continuum-model-c1-v1.json'),script_sha256=sha256(__file__),sample_count=n,expected_sample_count=expected,physical_cells=int(valid.sum()),samples_per_physical_cell=4,unique_cell_sample_IDs=len(seen),unique_point_keys=len(pointkeys),complete_coverage=True,failed_points=len(failed),failed_sample_indices=failed,maximum_mean_relative_error=meanmax.tolist(),maximum_derivative_absolute_error=Dmax.tolist(),maximum_derivative_budget_ratio=Rmax.tolist(),certificates=certs,table=str(tablepath),table_sha256=sha256(tablepath),cached_errors_sha256=sha256(samplepath),elapsed_seconds=time.perf_counter()-started,qualification_status='prototype_only',fresh_executor_and_parent_holdouts_still_required=True)
    reportpath.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(report['status'],report['failed_points'],flush=True)

if __name__=='__main__':main()
