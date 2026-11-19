#!/usr/bin/env python3
"""Freeze adopted targeted points, exact old reference rows and replay duties.

Read-only evidence processing; no source, EOS, tail or native execution.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from opacity_reference import OpacityReference

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def array(a,shape,label):
    a=np.asarray(a,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all():raise ValueError('cached nonfinite/shape '+label)
    return a

def cached_controls(row):
    D=array(row['reference_log_derivatives'],(2,2),'derivatives');means=array([row['reference_means'][m] for m in ['planck','rosseland']],(2,),'means');budget=np.maximum(1e-5,.001*abs(D))
    response=array(row['response_h_halving_change'],(2,2),'forcing');spectral=array(row['spectral_derivative_change'],(2,2),'spectral');mean=row['spectral_mean_relative_change']
    if row.get('reference_pass') is not True or np.any(means<=0) or row['reference_orders'] not in [[2,4],[4,8]] or not math.isfinite(mean) or not 0<=mean<=1e-4 or np.any(response<0) or np.any(spectral<0) or np.any(response>budget) or np.any(spectral>budget):raise ValueError('cached direct-reference controls fail')
    for q in row['KKT'].values():
        if q['weighted_Hessian_min_eigenvalue']<=0 or any(not math.isfinite(q[k]) for k in ['weighted_Hessian_min_eigenvalue','relative_constraint_residual','KKT_active_residual','composition_response_norm']):raise ValueError('cached KKT control fails')
    if len(row['KKT'])!=4:raise ValueError('cached forcing packet count')
    for name,cap in [('element_residual',1e-10),('charge_residual',1e-10),('moment_residual',1e-10),('chemical_macro_reaction_residual',1e-9)]:
        q=row['equilibrium_residuals'][name]
        if not math.isfinite(q) or not 0<=q<=cap:raise ValueError('cached equilibrium control fails')
    if set(row['UV_envelope'])!={'planck','rosseland'} or any(not math.isfinite(v) or not 0<=v<=1e-3 for v in row['UV_envelope'].values()):raise ValueError('cached physical UV control fails')
    return means,D,dict(reference_orders=row['reference_orders'],reference_pass=True,maximum_spectral_budget_fraction=float(np.max(spectral/budget)),maximum_forcing_budget_fraction=float(np.max(response/budget)),spectral_mean_relative_change=mean,maximum_UV_envelope=max(row['UV_envelope'].values()),KKT_positive=True,equilibrium_guards_pass=True)

def freeze(args):
    if args.out.exists():raise ValueError('fresh freeze directory required')
    report=read(args.plan/'PLAN_REPORT.json');chosen=report['plans']['fixed_T'];points=read(args.plan/'fixed_T/ALL_TARGET_POINTS.json');source=args.plan/'fixed_T/NEW_SOURCE_INPUT_DRAFT.json';case=read(source)
    if sha(source)!=chosen['new_input']['sha256'] or sha(args.table)!=report['table']['sha256']:raise ValueError('adopted plan/table bytes changed')
    newkeys={tuple(p['key']) for p in case['states']};reuse={tuple(p['key']):p for p in points if p['existing_references']}
    if len(case['states'])!=675 or len(newkeys)!=675 or len({p['key'][1] for p in case['states']})!=404 or len(reuse)!=1743 or len(points)!=2418:raise ValueError('adopted675/404/1743/2418 workload changed')
    if sha(args.selection_code)!=case['identity']['script_sha256'] or sha(args.selection_code)!=report['planner']['sha256']:raise ValueError('actual selection code differs from planned input snapshot')
    if case['nodes']!=[] or {p['state_id'] for p in case['states']}!=set(range(675)):raise ValueError('collector source-only IDs/nodes contract')
    ref=OpacityReference(args.table,sha(args.table));receipt=read(args.cached_receipt)
    if receipt['raw_samples_sha256']!=sha(args.cached_samples) or receipt.get('complete') is not True or receipt['sample_count']!=22512 or receipt['samples_per_cell']!=4:raise ValueError('cached reference inventory changed')
    for key in ['atomic_sha256','abundance_sha256','energy_zero','eos_table_sha256']:
        if receipt['source_model_identity'][key]!=ref.metadata['identity'][key]:raise ValueError('cached/C1 physical identity changed: '+key)
    actual={};line_count=0
    with args.cached_samples.open('rb') as stream:
        for line_count,line in enumerate(stream,1):
            row=json.loads(line);key=(float(row['logrho']).hex(),float(row['logT']).hex())
            if key not in reuse:continue
            if key in actual:raise ValueError('duplicate cached reference key')
            point=reuse[key];rho=float(np.exp(row['logrho']));T=float(np.exp(row['logT']))
            if float(point['rho']).hex()!=rho.hex() or float(point['T']).hex()!=T.hex():raise ValueError('reused physical coordinates differ')
            means,D,controls=cached_controls(row);mval=[];der=[]
            for name in ['planck','rosseland']:
                q=ref.evaluate(rho,T,name);mval.append(float(q['kappa']));der.append([float(q['dlogk_dlogrho']),float(q['dlogk_dlogT'])])
            M=abs(np.asarray(mval)/means-1);E=abs(np.asarray(der)-D);ratio=E/(.01*np.maximum(abs(D),.1))
            if np.max(M)>1e-3 or np.max(ratio)>1:raise ValueError('current table cached reuse error gate failed')
            actual[key]=dict(key=list(key),physical_hex=[rho.hex(),T.hex()],source_line=line_count,source_line_sha256=hashlib.sha256(line).hexdigest(),source_file_sha256=receipt['raw_samples_sha256'],original_cell=[row['i'],row['j']],original_sample=row['sample'],reference_means=means.tolist(),reference_log_derivatives=D.tolist(),controls=controls,current_table_mean_relative_error=M.tolist(),current_table_derivative_budget_ratio=ratio.tolist(),data_role='original cached direct reference; validation-informed, not new independent data')
    if set(actual)!=set(reuse) or line_count!=22512:raise ValueError('reused1743 exact reference coverage incomplete')
    coverage=[];seen=set();new_bykey={tuple(p['key']):p for p in case['states']}
    for probe_id,point in enumerate(points):
        key=tuple(point['key']);role='new_targeted_reference_pending' if key in newkeys else 'existing_cached_reference'
        if key not in newkeys and key not in actual:raise ValueError('target probe missing new/reused owner')
        for target in point['targets']:
            record=(target['mean'],target['axis'],target['i'],target['j'])
            if record in seen:raise ValueError('duplicate record-to-probe owner')
            seen.add(record);coverage.append(dict(record_id=f'{record[0]}:{record[1]}:{record[2]}:{record[3]}',mean=record[0],axis=record[1],cell=[record[2],record[3]],probe_id=probe_id,key=list(key),reference_role=role,source_state_id=new_bykey[key]['state_id'] if key in newkeys else None,probe_kind=target['kind'],table_predicted_derivative=target['table_derivative']))
    if len(coverage)!=3594:raise ValueError('3594 target-record coverage changed')
    conservative=[c for c in coverage if c['probe_kind']=='conservative_unresolved_hull_probe']
    if len(conservative)!=3:raise ValueError('three unresolved conservative probes must remain')
    parent_keys={tuple(p['key']) for p in read(args.parent_holdouts)['points']};local={tuple(p['key']) for p in read(args.local_pilot)['points']}
    if parent_keys & {tuple(p['key']) for p in points}:raise ValueError('targeted plan overlaps independently owned parent holdout')
    args.out.mkdir(parents=True);shutil.copyfile(source,args.out/'COLLECTOR_INPUT.json');shutil.copyfile(args.plan/'fixed_T/ALL_TARGET_POINTS.json',args.out/'ALL_TARGET_POINTS.json');shutil.copyfile(args.selection_code,args.out/'SELECTION_CODE_SNAPSHOT.py')
    with (args.out/'REUSED_REFERENCE_ROWS.jsonl').open('x') as stream:
        for key in sorted(actual):stream.write(json.dumps(actual[key],allow_nan=False)+'\n')
    with (args.out/'RECORD_TO_PROBE_COVERAGE.jsonl').open('x') as stream:
        for row in coverage:stream.write(json.dumps(row,allow_nan=False)+'\n')
    raw_snapshot=read(args.stopped_index);original=read(args.original_fresh_input);completeT={g['key'] for g in raw_snapshot['completed']};original_replay=[p for p in original['states'] if p['key'][1] in completeT]
    if len(raw_snapshot['completed'])!=80 or len(original_replay)!=5040 or not any(p['state_id']==2520 for p in original_replay):raise ValueError('original5040/80T/failure2520 replay duty changed')
    replay=dict(status='mandatory_validation_informed_replay_after_any_refinement',original_fresh_input=pin(args.original_fresh_input),source_index_snapshot=pin(args.stopped_index),original_source_authorization_sha256=raw_snapshot['identity']['authorization_sha256'],original_source_identity=raw_snapshot['identity'],complete_prefix_T=80,complete_prefix_states=5040,complete_prefix_state_keys_sha256=hashlib.sha256(json.dumps([p['key'] for p in original_replay],separators=(',',':')).encode()).hexdigest(),failed_anchor=next(p for p in original_replay if p['state_id']==2520),table_on_failure=pin(args.table),source_index_status=raw_snapshot['status'],source_index_cause=raw_snapshot.get('cause'),retained_partials=[pin(p) for p in sorted(args.raw_directory.glob('*.partial'))],scope='Preserve all raw/partials and all5040 usable direct references. Re-evaluate same coordinates on any new table with new cell mapping and a validation-informed label; never claim old30324 is four points per new child. Parent1024 source remains independent and unexamined.')
    write(args.out/'REFINEMENT_REPLAY_OBLIGATIONS.json',replay)
    env=dict(OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');groups=collections.Counter(p['key'][1] for p in case['states']);first=sorted(groups,key=float.fromhex)[:4]
    recipe=dict(status='FROZEN_PREPARATION_NOT_EXECUTION_RELEASE',input=pin(args.out/'COLLECTOR_INPUT.json'),states=675,distinct_T=404,order2plus4_basis_builds=808,nodes_requested=0,first_batch_T_groups=4,first_batch_states=sum(groups[k] for k in first),proposed_limits=dict(workers=1,max_new_states=675,max_distinct_T=404,max_RSS_bytes=16000000000,max_disk_bytes=8000000000,max_wall_seconds=7200),estimated_cost=chosen['cost'],environment=env,collector=pin(ROOT/'solver/tools/opacity/c1_collect_states.py'),
        argv=[sys.executable,str(ROOT/'solver/tools/opacity/c1_collect_states.py'),'--input',str((args.out/'COLLECTOR_INPUT.json').resolve()),'--input-sha256',sha(args.out/'COLLECTOR_INPUT.json'),'--authorization','__PARENT_EXACT_TARGET_RELEASE__','--authorization-sha256','__PARENT_EXACT_TARGET_RELEASE_SHA256__','--sources','__FROZEN_SOURCE_ROOT__','--reference-acceptance','__ORIGINAL_ACCEPTED_DERIVATIVE_REFERENCE__','--output-directory','__FRESH_TARGET_RAW_DIRECTORY__'],
        release_conditions=['parent independent geometry/coverage/exact old-row controls/new675point data/lineage/cost audit','parent scheduling after sole heavy tail/local diagnostic pilot is explicitly resolved; no concurrent source/tail/native heavy jobs','real exact-input release pins EOS/source/helper/protocol/ref identities and first4T review; no automatic continuation','any source/reference/interpolation failure stops and is retained; no masking/drop/resampling/tolerance changes'],
        scoring='Use c1_qualification_replay.py --point-family targeted on only the675 new rows after collection. Join reused1743 original reference rows by exact key using their original source identity; they never become new raw under the target authorization. All mean/derivative/reference/UV/KKT/equilibrium/cutoff gates remain unchanged.')
    write(args.out/'EXECUTION_RECIPE_DRAFT.json',recipe)
    report=dict(status='fixed_T_targeted_geometry_and_existing_references_frozen_no_source_release',table=pin(args.table),selection_plan=pin(args.plan/'PLAN_REPORT.json'),new_input=pin(args.out/'COLLECTOR_INPUT.json'),new_states=675,new_T=404,new_basis_builds_after_future_release=808,total_probes=2418,reused_reference_points=1743,coverage_records=3594,targeted_cells=len({tuple(r['cell']) for r in coverage}),conservative_probes=conservative,probe_roles=dict(collections.Counter(r['reference_role'] for r in coverage)),parent_holdout_overlap=0,local_pilot_overlap_keys=[list(k) for k in sorted(local & {tuple(p['key']) for p in points})],local_pilot=pin(args.local_pilot),parent_holdouts=pin(args.parent_holdouts),cached_samples=pin(args.cached_samples),cached_receipt=pin(args.cached_receipt),coverage=pin(args.out/'RECORD_TO_PROBE_COVERAGE.jsonl'),reused_rows=pin(args.out/'REUSED_REFERENCE_ROWS.jsonl'),selection_code=pin(args.out/'SELECTION_CODE_SNAPSHOT.py'),replay_obligations=pin(args.out/'REFINEMENT_REPLAY_OBLIGATIONS.json'),execution_recipe=pin(args.out/'EXECUTION_RECIPE_DRAFT.json'),validator=pin(__file__),new_equilibrium_solves=0,new_spectral_basis_builds=0,native_runs=0)
    write(args.out/'FREEZE_REPORT.json',report);print(json.dumps(report))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','table','cached-samples','cached-receipt','parent-holdouts','local-pilot','original-fresh-input','stopped-index','raw-directory','selection-code','out']:p.add_argument('--'+name,type=Path,required=True)
    freeze(p.parse_args())
if __name__=='__main__':main()
