#!/usr/bin/env python3
"""Read-only C1 table scoring against frozen collector raw point references.

No EOS/source spectra or native kernels are imported or executed. Partial
prefix reports are diagnostics and can never be final random qualification.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
import numpy as np
import h5py
from opacity_reference import OpacityReference
from offline_evidence import closure
FROZEN=dict(input_sha256='870016174f70991e29ea9e7abf25be6c14e57bb42a345779e70178374238b9b2',states=30324,cells=7581,T=504,point_records_sha256='b3c906e88a93ea4f00c9ded6af06063f4d37b2a52b9779023e404c41099f2fab')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def check(path,digest):
    if sha(path)!=digest:raise ValueError('frozen artifact changed: '+str(path))
    return pin(path)
def array(value,shape,label):
    a=np.asarray(value,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all():raise ValueError('reference shape/nonfinite: '+label)
    return a

def reference_controls(row):
    if row['controls'].get('passed') is not True:raise ValueError('saved source/reference controls failed')
    refs=row['reference'];high=refs['order4']['fine'];low=refs['order2']['fine'];coarse=refs['order4']['coarse_forcing']
    D=array(high['log_derivatives'],(2,2),'D4');D2=array(low['log_derivatives'],(2,2),'D2');Dc=array(coarse['log_derivatives'],(2,2),'Dcoarse')
    means=array([high['means'][m] for m in ['planck','rosseland']],(2,),'mean4');lowmeans=array([low['means'][m] for m in ['planck','rosseland']],(2,),'mean2')
    if np.any(means<=0) or np.any(lowmeans<=0):raise ValueError('direct reference nonpositive mean')
    budget=np.maximum(1e-5,.001*abs(D));response_change=array(high['response_h_halving_change'],(2,2),'h-halving');spectral=abs(D-D2);forcing=abs(D-Dc);mean_change=float(np.max(abs(means/lowmeans-1)))
    if mean_change>1e-4 or np.any(spectral>budget) or np.any(forcing>budget) or np.any(response_change>budget):raise ValueError('direct reference unresolved at frozen spectral/forcing budgets')
    uv=high['UV_envelope']
    if set(uv)!={'planck','rosseland'} or any(not math.isfinite(v) or not 0<=v<=1e-3 for v in uv.values()):raise ValueError('physical UV envelope failure')
    kkts=high['KKT'];expected={f'{axis}:{h}' for axis in ['rho','T'] for h in [2e-5,1e-5]}
    if set(kkts)!=expected:raise ValueError('constrained response packet coverage incomplete')
    for response in kkts.values():
        for key in ['weighted_Hessian_min_eigenvalue','relative_constraint_residual','KKT_active_residual','composition_response_norm']:
            if not math.isfinite(response[key]):raise ValueError('nonfinite KKT response diagnostic')
        if response['weighted_Hessian_min_eigenvalue']<=0:raise ValueError('constrained Hessian is not positive')
    for key,maximum in [('element_residual',1e-10),('charge_residual',1e-10),('moment_residual',1e-10),('chemical_macro_reaction_residual',1e-9)]:
        value=high['equilibrium_residuals'][key]
        if not math.isfinite(value) or not 0<=value<=maximum:raise ValueError('frozen equilibrium residual guard failed: '+key)
    return means,D,dict(spectral_mean_relative_change=mean_change,spectral_derivative_change=spectral.tolist(),forcing_derivative_change=forcing.tolist())

def input_contract(case,input_sha,point_family,ref):
    states=case['states'];bykey={tuple(row['key']):row for row in states};groups={};cell_counts=collections.Counter();ids=set()
    if case.get('nodes')!=[] or len(bykey)!=len(states):raise ValueError('qualification input must have unique nontraining point keys and nodes=[]')
    for row in states:
        key=tuple(row['key']);sid=row['state_id'];i,j=row['i'],row['j']
        if type(sid) is not int or sid in ids or key!=(float(row['x']).hex(),float(row['y']).hex()):raise ValueError('point key/local ID corrupt')
        if not all(math.isfinite(row[k]) and row[k]>0 for k in ['rho','T']):raise ValueError('point physical state invalid')
        if type(i) is not int or type(j) is not int or not 0<=i<ref.valid.shape[0] or not 0<=j<ref.valid.shape[1] or not ref.valid[i,j]:raise ValueError('point declared cell outside actual physical table')
        if point_family=='random':
            if not ref.x[i]<row['x']<ref.x[i+1] or not ref.y[j]<row['y']<ref.y[j+1] or row['sample'] not in range(4):raise ValueError('random point not strictly inside frozen cell/sample')
            cell_counts[(i,j,row['sample'])]+=1
        elif not ref.x[i]<=row['x']<=ref.x[i+1] or not ref.y[j]<=row['y']<=ref.y[j+1]:raise ValueError('targeted point outside declared cell closure')
        ids.add(sid);groups.setdefault(key[1],[]).append(row)
    if ids!=set(range(len(states))):raise ValueError('point local IDs incomplete')
    if point_family=='random':
        digest=hashlib.sha256(json.dumps(states,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        required={(int(i),int(j),s) for i,j in zip(*np.where(ref.valid)) for s in range(4)}
        if (input_sha!=FROZEN['input_sha256'] or len(states)!=FROZEN['states'] or int(ref.valid.sum())!=FROZEN['cells'] or len(groups)!=FROZEN['T'] or digest!=FROZEN['point_records_sha256'] or
            set(cell_counts)!=required or set(cell_counts.values())!={1} or case.get('format')!='map.opacity.final_fresh_random_source_input.v1'):
            raise ValueError('full frozen random contract is not30324keys/7581cells/fourpoints/504T')
    elif case.get('format')!='map.opacity.c1_targeted_source_input.v1':raise ValueError('targeted point plan format mismatch')
    if not np.array_equal(np.asarray(case['logrho']).view('u8'),ref.x.view('u8')) or not np.array_equal(np.asarray(case['logT']).view('u8'),ref.y.view('u8')) or not np.array_equal(case['valid_cell'],ref.valid):raise ValueError('point plan geometry differs from scored table')
    return bykey,groups

def score(args):
    if args.out.exists():raise ValueError('preserve old scoring output; choose a fresh root')
    args.out.mkdir(parents=True);pins=[];partial=args.subset_completed_groups is not None
    base=dict(mode='partial-not-final' if partial else 'full',point_family=args.point_family,source_or_native_execution=False)
    try:
        pins+=[check(args.input,args.input_sha256),check(args.table,args.table_sha256),check(args.authorization,args.authorization_sha256),check(args.reference_acceptance,args.reference_acceptance_sha256)]
        case=read(args.input);ref=OpacityReference(args.table,args.table_sha256);bykey,groups=input_contract(case,args.input_sha256,args.point_family,ref)
        auth=read(args.authorization);accepted=read(args.reference_acceptance)
        if accepted.get('status')!='parent_accepted_direct_derivative_reference' or auth.get('status')!='parent_authorized_global_c1_raw_collection' or auth['input_sha256']!=args.input_sha256:raise ValueError('source/reference authorization mismatch')
        dependencies=auth['generator_dependencies'];byname={p['path']:p for p in dependencies}
        if len(byname)!=len(dependencies) or not closure(ROOT,['solver/tools/opacity/c1_collect_states.py'])<=set(byname):raise ValueError('source transitive generator closure incomplete')
        for relative,entry in byname.items():
            if Path(relative).is_absolute() or '..' in Path(relative).parts:raise ValueError('source helper path must be source-relative')
            pins.append(check(ROOT/relative,entry['sha256']))
        for field,relative in [('runner_sha256','c1_collect_states.py'),('mixed_certifier_sha256','c1_mixed_certify.py')]:pins.append(check(ROOT/'solver/tools/opacity'/relative,auth[field]))
        for field,relative in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:pins.append(check(ROOT/'solver/tools/opacity'/relative,accepted[field]))
        if ref.metadata['identity']['eos_table_sha256']!=auth['eos_table_sha256'] or case['identity']['EOS_table_sha256']!=auth['eos_table_sha256'] or ref.metadata['mixed_jet_protocol_sha256']!=case['identity']['protocol_sha256']:raise ValueError('table/source EOS/protocol identity mismatch')
        identity=dict(input_sha256=args.input_sha256,runner_sha256=auth['runner_sha256'],authorization_sha256=args.authorization_sha256,reference_acceptance_sha256=args.reference_acceptance_sha256)
        index_path=getattr(args,'raw_index',None) or args.raw_directory/'index.json'
        snapshot=index_path.read_bytes()
        if hashlib.sha256(snapshot).hexdigest()!=args.raw_index_sha256:raise ValueError('source index snapshot SHA changed before reading')
        (args.out/'RAW_INDEX_SNAPSHOT.json').write_bytes(snapshot);index=json.loads(snapshot)
        if index['identity']!=identity or index['certified_nodes']!=0:raise ValueError('fresh/targeted raw identity or zero-node scope mismatch')
        expected_groups=sorted(groups,key=float.fromhex);completed=index['completed'];observed=[r['key'] for r in completed]
        if observed!=expected_groups[:len(observed)] or len(set(observed))!=len(observed):raise ValueError('completed source groups are not an exact complete prefix')
        if not partial and (index['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table' or len(completed)!=len(expected_groups)):raise ValueError('full scoring requires complete raw index and all frozen groups')
        count=args.subset_completed_groups if partial else len(completed)
        if type(count) is not int or not 1<=count<=len(completed):raise ValueError('explicit completed-group subset not available')
        stopped=bool(getattr(args,'allow_stopped_prefix',False))
        if stopped and not partial:raise ValueError('stopped-prefix diagnostics require explicit subset and cannot be full qualification')
        if index['status'] not in ['running','awaiting_parent_first_batch_review','all_raw_states_and_mixed_jets_complete_not_opacity_table'] and not (partial and stopped and index['status']=='failed_raw_evidence_preserved'):
            raise ValueError('source index failed or unsupported; explicit stopped-prefix diagnostics required')
        journal=args.out/'SCORED_POINTS.jsonl';seen=set();observed_cells=collections.Counter();mean_max=np.zeros(2);D_max=np.zeros((2,2));ratio_max=np.zeros((2,2));failed=[]
        with journal.open('x') as output:
            for entry in completed[:count]:
                receipt_path=args.raw_directory/entry['receipt'];pins.append(check(receipt_path,entry['receipt_sha256']));receipt=read(receipt_path)
                if receipt['identity']!=identity or receipt['status']!='complete' or receipt['states']!=entry['states']:raise ValueError('completed source group identity/count mismatch')
                raw=args.raw_directory/receipt['raw'];pop=args.raw_directory/receipt['populations'];pins.extend([check(raw,receipt['raw_sha256']),check(pop,receipt['populations_sha256'])]);rows=[]
                with raw.open() as stream:
                    for line in stream:
                        row=json.loads(line);key=tuple(row['state']['key'])
                        if key in seen or key not in bykey or row['state']!=bykey[key] or key[1]!=entry['key']:raise ValueError('source raw point keys/IDs changed or duplicated')
                        means,D,controls=reference_controls(row);rows.append((row['state'],means,D,controls));seen.add(key)
                if len(rows)!=receipt['states'] or {tuple(r[0]['key']) for r in rows}!={tuple(r['key']) for r in groups[entry['key']]}:raise ValueError('completed group point-key coverage incomplete')
                with h5py.File(pop) as f:
                    metadata=json.loads(bytes(f['metadata'][...]));ids=[r[0]['state_id'] for r in rows]
                    if metadata['identity']!=identity or f['state_id'].dtype.kind not in 'iu' or not np.array_equal(f['state_id'][...],ids) or not np.array_equal(f['rho'][...],[r[0]['rho'] for r in rows]) or not np.array_equal(f['T'][...],[r[0]['T'] for r in rows]) or f['solved'].shape!=(len(rows),) or not np.all(f['solved'][...]==1) or f['resolved_n'].shape[0]!=len(rows):raise ValueError('raw population ownership/coverage mismatch')
                    for start in range(0,len(rows),8):
                        if (not np.isfinite(f['resolved_n'][start:start+8]).all() or np.any(f['resolved_n'][start:start+8]<0)):raise ValueError('raw population nonfinite')
                rho=np.array([r[0]['rho'] for r in rows]);T=np.array([r[0]['T'] for r in rows]);actual={m:ref.evaluate(rho,T,m) for m in ['planck','rosseland']}
                for k,(point,means,D,controls) in enumerate(rows):
                    values=np.array([actual[m]['kappa'][k] for m in ['planck','rosseland']]);derivatives=np.array([[actual[m]['dlogk_dlogrho'][k],actual[m]['dlogk_dlogT'][k]] for m in ['planck','rosseland']])
                    M=abs(values/means-1);E=abs(derivatives-D);budget=.01*np.maximum(abs(D),.1);ratio=E/budget
                    if not np.isfinite(M).all() or not np.isfinite(ratio).all():raise ValueError('nonfinite table/reference scoring')
                    passed=bool(np.max(M)<=1e-3 and np.max(ratio)<=1)
                    mean_max=np.maximum(mean_max,M);D_max=np.maximum(D_max,E);ratio_max=np.maximum(ratio_max,ratio);observed_cells[(point['i'],point['j'])]+=1
                    if not passed:failed.append(point['state_id'])
                    output.write(json.dumps(dict(point=point,reference_means=means.tolist(),reference_log_derivatives=D.tolist(),table_means=values.tolist(),table_log_derivatives=derivatives.tolist(),mean_relative_error=M.tolist(),derivative_absolute_error=E.tolist(),derivative_budget_ratio=ratio.tolist(),reference_controls=controls,passed=passed),allow_nan=False)+'\n')
        required={tuple(row['key']) for key in expected_groups[:count] for row in groups[key]}
        if seen!=required or (not partial and len(seen)!=len(bykey)):raise ValueError('scoring full/prefix key coverage incomplete')
        for entry in pins:check(entry['path'],entry['sha256'])
        label=('partial_points_pass_not_final' if not failed else 'partial_points_failed_not_final') if partial else ('full_'+args.point_family+'_points_pass_not_production_acceptance' if not failed else 'full_'+args.point_family+'_points_failed')
        report=dict(base,status=label,numerical_gates_pass=not failed,complete_final_random_coverage=not partial and args.point_family=='random',scored_points=len(seen),expected_total_points=len(bykey),completed_T_groups=count,expected_total_T_groups=len(groups),observed_cells=len(observed_cells),observed_points_per_cell_histogram=dict(collections.Counter(observed_cells.values())),maximum_mean_relative_error=mean_max.tolist(),maximum_derivative_absolute_error=D_max.tolist(),maximum_derivative_budget_ratio=ratio_max.tolist(),failed_state_ids=failed,
            source_index_status=index['status'],source_index_cause=index.get('cause'),source_index_scope='Only selected complete groups scored; terminal status/cause retained, any failure or stop outside prefix is not waived',raw_index_snapshot=pin(args.out/'RAW_INDEX_SNAPSHOT.json'),observed_index_path=str(index_path.resolve()),input=pin(args.input),table=pin(args.table),scored_points_file=pin(journal),pins=pins,checker=pin(__file__),cutoff_scope='base-band order/forcing controls only; finite cutoff/tail and targeted/source-seam/parent/coupled gates remain separately mandatory',new_equilibrium_solves=0,new_spectral_basis_builds=0,native_runs=0)
        write(args.out/'REPORT.json',report);print(json.dumps(report));return 0 if not failed else 2
    except BaseException as error:
        write(args.out/'REPORT.json',dict(base,status='blocked_integrity_or_reference_failure',error=repr(error),complete_final_random_coverage=False,new_equilibrium_solves=0,new_spectral_basis_builds=0,native_runs=0));raise

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--input-sha256',required=True);parser.add_argument('--table',type=Path,required=True);parser.add_argument('--table-sha256',required=True)
    parser.add_argument('--authorization',type=Path,required=True);parser.add_argument('--authorization-sha256',required=True);parser.add_argument('--reference-acceptance',type=Path,required=True);parser.add_argument('--reference-acceptance-sha256',required=True)
    parser.add_argument('--raw-directory',type=Path,required=True);parser.add_argument('--raw-index',type=Path);parser.add_argument('--raw-index-sha256',required=True);parser.add_argument('--subset-completed-groups',type=int);parser.add_argument('--allow-stopped-prefix',action='store_true');parser.add_argument('--point-family',choices=['random','targeted'],default='random');parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();raise SystemExit(score(args))
if __name__=='__main__':main()
