#!/usr/bin/env python3
"""Read-only composed coverage: immutable source points, separate final cells.

No source solves and no random draws. Formal use requires the full original
30324-point source and the separately frozen4032-point supplement.
"""
import argparse,collections,json,math,sys
from pathlib import Path
from c1_qualification_replay import ROOT,FROZEN,reference_controls,sha,read,pin,write
import numpy as np
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
from final_qualification import checked_pin,canonical
from offline_evidence import closure,source_path
from offline_scored_evidence import source_rows
from opacity_reference import OpacityReference
import h5py

FEEDBACK_SHA='8cc42bfc971208f5a1cde10241de21a187d1bc425f79f390f9840a77f4fe5d95'
IDS=('original_frozen_30324','new_supplement_4032')
ADAPTIVE_PROFILE='adaptive54_full30324_v1'
ADAPTIVE_IDS=(IDS[0],'new_supplement_17324')
ADAPTIVE_OWNERS={'old','new','new_refinement','adaptive54_new_refinement'}
ADAPTIVE_INPUT_SHA='03bf9cfb258de68ffec7c6fc5fada8fe944e46cba8bc62eb1ddafa0a94bb48a7'
ADAPTIVE_ORIGINAL_INDEX_SHA='99c72f4cec625041ae76811bc905152b75a80618240bd86bdabd0f88fb6634ae'
ADAPTIVE_FEEDBACK_SHA='93320322bcf64c90775583c2237d5dc175d522a4a87502b420b3723b898eebac'
ADAPTIVE_GEOMETRY_SHA='d4cb8bce6e35a510e57b0378ec0557ee49df8d466d8daee4b3a4afb83430aa2c'
ADAPTIVE_PARENT_SHA='c95b69472dee18bcfab25be47f2b9272cf758a87d53293e7a58c16df9e34392c'
ADAPTIVE_REPLACEMENT_SHA='f82a081853b4f16e9a7a5d48879f86bab855999c8f7e0e6930c4cfbfb99f243d'
ADAPTIVE_EXPOSURE_SHA='d216dc9a0f16243674f79db907b809610a1418670c4d7c310dd963b22c359c64'


def require(ok,message):
    if not ok:raise ValueError('composed coverage: '+message)


def load_source(record,table,pinner=checked_pin,root=ROOT):
    """Reuse strict reference controls; validate actual full raw/pop ownership."""
    paths={name:pinner(record[name]) for name in ['input','index','authorization','reference_acceptance']}
    case=read(paths['input']);index=read(paths['index']);auth=read(paths['authorization']);accept=read(paths['reference_acceptance'])
    require(index.get('status')=='all_raw_states_and_mixed_jets_complete_not_opacity_table' and index.get('cause') is None,'source partial/stopped/failed')
    identity=dict(input_sha256=record['input']['sha256'],runner_sha256=auth['runner_sha256'],authorization_sha256=record['authorization']['sha256'],reference_acceptance_sha256=record['reference_acceptance']['sha256'])
    require(index['identity']==identity and auth.get('status')=='parent_authorized_global_c1_raw_collection' and auth['input_sha256']==identity['input_sha256'],'source original identity mismatch')
    require(accept.get('status')=='parent_accepted_direct_derivative_reference','reference not accepted')
    deps={p['path']:p['sha256'] for p in auth['generator_dependencies']}
    require(len(deps)==len(auth['generator_dependencies']) and closure(root,['solver/tools/opacity/c1_collect_states.py'])<=set(deps),'source generator closure incomplete')
    for path,digest in deps.items():pinner(dict(path=str(source_path(root,path)),sha256=digest))
    require(auth['runner_sha256']==deps['solver/tools/opacity/c1_collect_states.py'] and auth['mixed_certifier_sha256']==deps['solver/tools/opacity/c1_mixed_certify.py'],'source runner/certifier changed')
    for field,name in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:require(accept[field]==deps['solver/tools/opacity/'+name],'reference helper changed')
    require(auth['eos_table_sha256']==case['identity']['EOS_table_sha256']==table.metadata['identity']['eos_table_sha256'] and case['identity']['protocol_sha256']==table.metadata['mixed_jet_protocol_sha256'],'source EOS/protocol mismatch')
    require(case['identity']['bundle_sha256']==sha(root/'solver/data/eos/solar-nonideal-microphysics-v3.json'),'source microphysics changed')
    inventory=read(root/'solver/data/opacity/source-inventory-v1.json')
    require(auth['source_sha256']=={n:r['sha256'] for n,r in inventory['sources'].items()},'source physical inventory changed')
    states=case['states'];byid={p['state_id']:p for p in states}
    require(case.get('nodes')==[] and all(type(p['state_id']) is int for p in states) and len(byid)==len(states) and set(byid)==set(range(len(states))),'source point IDs/nodes invalid')
    require(len({tuple(p['key']) for p in states})==len(states),'source duplicate keys')
    for p in states:
        require(tuple(p['key'])==(float(p['x']).hex(),float(p['y']).hex()) and all(math.isfinite(p[k]) and p[k]>0 for k in ['rho','T']),'source point coordinates invalid')
    first=auth['first_batch_T_groups'];require(type(first) is int and first>0,'source first-batch gate missing')
    if len(index['completed'])>first:
        receipts=record.get('continuation_receipts',[]);require(bool(receipts),'source continuation receipt missing')
        for receipt in receipts:
            r=read(pinner(receipt));require(r.get('status')=='parent_accepted_first_c1_batch_continue' and r.get('authorization_sha256')==record['authorization']['sha256'],'source continuation ownership mismatch')
    rawroot=Path(record.get('raw_directory',paths['index'].parent))
    refs=source_rows(index,rawroot/'index.json',case,record['input']['sha256'],pinner)
    groups=collections.defaultdict(list)
    for p in states:groups[p['key'][1]].append(p)
    for group in index['completed']:
        receipt=read(pinner(dict(path=str(rawroot/group['receipt']),sha256=group['receipt_sha256'])))
        points=sorted(groups[group['key']],key=lambda p:p['x'])
        with h5py.File(pinner(dict(path=str(rawroot/receipt['populations']),sha256=receipt['populations_sha256']))) as pop:
            metadata=json.loads(bytes(pop['metadata'][...]))
            require(metadata['identity']==identity and pop['state_id'].dtype.kind in 'iu' and np.array_equal(pop['state_id'][...],[p['state_id'] for p in points]) and np.array_equal(pop['rho'][...],[p['rho'] for p in points]) and np.array_equal(pop['T'][...],[p['T'] for p in points]),'population original ownership mismatch')
            require(pop['solved'].shape==(len(points),) and np.all(pop['solved'][...]==1) and pop['resolved_n'].shape[0]==len(points),'population incomplete')
            for start in range(0,len(points),8):require(np.isfinite(pop['resolved_n'][start:start+8]).all() and np.all(pop['resolved_n'][start:start+8]>=0),'population nonfinite/negative')
    return dict(id=record['id'],descriptor=record,case=case,index=index,identity=identity,points=byid,references=refs)


def evaluate_coverage(entries,sources,table,feedback_ids):
    """Actual new-table query and errors; generic size for synthetic controls."""
    bysource={s['id']:s for s in sources};require(len(bysource)==len(sources),'duplicate source IDs')
    ncell=int(table.valid.sum());require(len(entries)==4*ncell,'coverage entry count incomplete')
    slots=set();used=set();keys=set();points=[];roles=collections.Counter();cells=collections.Counter()
    for entry in entries:
        cell=entry['target_cell'];i,j=cell;slot=entry['slot'];sid=entry['source_id'];stateid=entry['source_state_id']
        require(type(i) is int and type(j) is int and type(slot) is int and 0<=slot<4 and 0<=i<table.valid.shape[0] and 0<=j<table.valid.shape[1] and table.valid[i,j],'wrong target cell/slot')
        require(sid in bysource and type(stateid) is int and stateid in bysource[sid]['points'],'wrong source/state ID')
        point=bysource[sid]['points'][stateid];key=tuple(point['key'])
        require(entry['key']==point['key'] and table.x[i]<point['x']<table.x[i+1] and table.y[j]<point['y']<table.y[j+1],'coverage key/cell differs from immutable point')
        require((i,j,slot) not in slots and (sid,stateid) not in used and key not in keys,'duplicate cell slot/source point/key')
        role=('validation_informed' if stateid in feedback_ids else 'existing_frozen_not_yet_scored') if sid==IDS[0] else 'new_supplement'
        require(entry['reference_role']==role,'feedback provenance relabelled')
        slots.add((i,j,slot));used.add((sid,stateid));keys.add(key);points.append(point);roles[role]+=1;cells[i,j]+=1
    expected={(int(i),int(j),slot) for i,j in zip(*np.where(table.valid)) for slot in range(4)}
    require(slots==expected and used=={(sid,stateid) for sid,s in bysource.items() for stateid in s['points']},'missing cell/source-key coverage')
    summary,journal=query_rows(entries,points,bysource,table)
    summary['observed_slots_per_cell_histogram']={'4':ncell}
    return summary,journal


def query_rows(entries,points,bysource,table):
    """One shared actual-query/error implementation for random/target/parent."""
    cells=collections.Counter(tuple(e['target_cell']) for e in entries);roles=collections.Counter(e['reference_role'] for e in entries)
    rho=np.asarray([p['rho'] for p in points]);T=np.asarray([p['T'] for p in points]);queries={mean:table.evaluate(rho,T,mean) for mean in ['planck','rosseland']}
    means=np.column_stack([queries[m]['kappa'] for m in ['planck','rosseland']]);D=np.stack([np.column_stack([queries[m]['dlogk_dlogrho'],queries[m]['dlogk_dlogT']]) for m in ['planck','rosseland']],axis=1)
    maximum_mean=np.zeros(2);maximum_D=np.zeros((2,2));maximum_ratio=np.zeros((2,2));failed=[];journal=[]
    for k,(entry,p) in enumerate(zip(entries,points)):
        source=bysource[entry['source_id']];direct,dd,controls=source['references'][tuple(p['key'])]
        me=abs(means[k]/direct-1);de=abs(D[k]-dd);budget=.01*np.maximum(abs(dd),.1);ratio=de/budget
        require(np.isfinite(me).all() and np.isfinite(ratio).all(),'actual table query nonfinite')
        passed=bool(np.all(me<=1e-3) and np.all(ratio<=1));maximum_mean=np.maximum(maximum_mean,me);maximum_D=np.maximum(maximum_D,de);maximum_ratio=np.maximum(maximum_ratio,ratio)
        if not passed:failed.append(dict(coverage_index=k,source_id=entry['source_id'],source_state_id=entry['source_state_id'],key=entry['key'],target_cell=entry['target_cell'],slot=entry.get('slot')))
        journal.append(dict(coverage=entry,original_point=p,source_identity=source['identity'],reference_means=direct.tolist(),reference_log_derivatives=dd.tolist(),reference_controls=controls,table_means=means[k].tolist(),table_log_derivatives=D[k].tolist(),mean_relative_error=me.tolist(),derivative_absolute_error=de.tolist(),derivative_budget_ratio=ratio.tolist(),passed=passed))
    return dict(scored_points=len(entries),observed_cells=len(cells),observed_points_per_cell_histogram={str(n):sum(v==n for v in cells.values()) for n in set(cells.values())},source_point_counts=dict(collections.Counter(e['source_id'] for e in entries)),reference_role_counts=dict(roles),maximum_mean_relative_error=maximum_mean.tolist(),maximum_derivative_absolute_error=maximum_D.tolist(),maximum_derivative_budget_ratio=maximum_ratio.tolist(),failed_identities=failed,numerical_gates_pass=not failed),journal


def training_keys(manifest,table,pinner=checked_pin):
    lineage=read(pinner(manifest['training_lineage']))
    require(manifest['training_lineage']['sha256']==table.metadata['composite_lineage_sha256'] and set(lineage['sources']) in ({'old','new','new_refinement'},ADAPTIVE_OWNERS),'wrong flat training lineage')
    require({p['sha256'] for p in manifest['training_inputs']}=={s['input']['sha256'] for s in lineage['sources'].values()},'training inputs differ from actual lineage')
    training=set()
    for p in manifest['training_inputs']:
        rows=read(pinner(p))['states'];keys={tuple(point['key']) for point in rows}
        require(len(keys)==len(rows) and not keys&training,'training source keys duplicate or overlap');training.update(keys)
    require(len(manifest['training_inputs'])==len(lineage['sources']),'flat training source set missing')
    return training


def adaptive_feedback_contract(manifest,epoch,index,original,table,pinner=checked_pin):
    """The adaptive54 profile consumes the complete failed0ee stream as feedback.

    No new coordinates or holdout composition are created by this validation.
    The original0ee4032 profile remains a distinct immutable historical path.
    """
    require(epoch.get('candidate_epoch')=='adaptive54-full30324-v1' and epoch.get('feedback_epoch')=='full30324-complete-validation-informed-99c72f4c-v1' and epoch.get('complete_original_flow_used_for_refinement') is True,'adaptive complete-stream feedback epoch changed')
    require(original['index']['sha256']==ADAPTIVE_ORIGINAL_INDEX_SHA and epoch['original_source_at_candidate_freeze']['sha256']==ADAPTIVE_ORIGINAL_INDEX_SHA,'adaptive original complete source index changed')
    require(index.get('status')=='all_raw_states_and_mixed_jets_complete_not_opacity_table' and not index.get('cause') and index['identity']['input_sha256']==FROZEN['input_sha256'] and len(index['completed'])==504 and sum(g['states'] for g in index['completed'])==30324,'adaptive complete source history incomplete')
    require(manifest['original_feedback_report']['sha256']==ADAPTIVE_FEEDBACK_SHA and epoch.get('original_feedback_report_sha256')==ADAPTIVE_FEEDBACK_SHA,'adaptive full feedback report replaced')
    feedback=read(pinner(manifest['original_feedback_report']))
    require(feedback.get('source_complete') is True and feedback.get('status')=='parent_refined_interpolation_failed' and len(feedback['families'])==1 and feedback['families'][0]['count']==30324,'adaptive feedback is not the complete failed0ee audit')
    require(epoch['geometry']['sha256']==ADAPTIVE_GEOMETRY_SHA,'adaptive geometry preflight changed')
    geometry=read(pinner(epoch['geometry']))
    require(np.array_equal(geometry['logrho'],table.x) and np.array_equal(geometry['logT'],table.y) and np.array_equal(geometry['valid_cell'],table.valid),'adaptive candidate geometry differs from reviewed54-band preflight')
    lineage=read(pinner(manifest['training_lineage']))
    require(set(lineage['sources'])==ADAPTIVE_OWNERS and lineage['sources']['adaptive54_new_refinement']['input']['sha256']==ADAPTIVE_INPUT_SHA,'adaptive flat-four production source composition changed')



def adaptive_parent_contract(manifest,table,pinner=checked_pin):
    """Require exact1006 old unexposed plus18 replacement composition and exposure."""
    fields={'adaptive_parent_points':ADAPTIVE_PARENT_SHA,'parent_replacement_points':ADAPTIVE_REPLACEMENT_SHA,'parent_exposure_receipt':ADAPTIVE_EXPOSURE_SHA}
    documents={}
    for name,digest in fields.items():
        require(name in manifest and manifest[name].get('sha256')==digest,'mandatory adaptive parent/exposure pin missing or replaced: '+name)
        documents[name]=read(pinner(manifest[name]))
    require(manifest['protected_parent_points']['sha256']=='c1a289537b5a2f550f75f752ef47989a026dae46182f94344ce7dc33222372ca','original parent plan changed')
    original=read(pinner(manifest['protected_parent_points']));replacement=documents['parent_replacement_points'];parent=documents['adaptive_parent_points'];exposure=documents['parent_exposure_receipt']
    require(exposure.get('status')=='intentionally_stopped_prior_candidate_independent_partial' and exposure.get('complete_points')==17 and exposure.get('complete_integrals')==153 and len(set(exposure['completed_ids']))==17 and exposure.get('conservatively_treat_next_inflight_id_as_consumed')==567,'prior parent exposure changed')
    exposed=set(exposure['completed_ids'])|{567};rows=replacement['points'];byold={p['replaces_exposed_id']:p for p in rows}
    require(len(rows)==len(byold)==18 and set(byold)==exposed and {p['id'] for p in rows}==set(range(1024,1042)),'replacement18 does not cover every consumed parent point')
    require(replacement.get('candidate_sha256')==manifest['table']['sha256'],'replacement selected on another candidate')
    for name in ('original_plan_sha256','exposure_sha256'):
        expected=manifest['protected_parent_points']['sha256'] if name=='original_plan_sha256' else ADAPTIVE_EXPOSURE_SHA
        require(parent.get(name)==replacement.get(name)==expected,'parent exposure/original binding changed')
    require(parent.get('replacement_sha256')==ADAPTIVE_REPLACEMENT_SHA and parent.get('status')=='frozen_1006_original_unexposed_plus_18_new','adaptive parent composition not frozen')
    expected=[byold.get(p['id'],p) for p in original['points']]
    require(len(expected)==1024 and expected==parent['points'] and len({p['id'] for p in expected})==1024 and len({tuple(p['key']) for p in expected})==1024,'adaptive parent differs from exact1006+18 composition')
    require(sum(bool(p['independent_integral_and_FD_check']) for p in expected)==32,'adaptive independent32 flags changed')
    for p in original['points']:
        if p['id'] not in exposed:continue
        r=byold[p['id']]
        require(r['original_cell']==p['original_cell'] and r['stratum']==p['stratum'] and r['y']==p['y'] and r['T']==p['T'] and r['independent_integral_and_FD_check']==p['independent_integral_and_FD_check'] and r['x']!=p['x'] and r['rho']!=p['rho'],'replacement physical stratum or unchanged coordinates invalid')
    return expected


def compute(record,table,pinner=checked_pin):
    manifest=read(pinner(record['coverage_manifest']));require(manifest.get('format')=='map.opacity.composed_random_coverage.v1','unknown composed manifest')
    require(record['table']['sha256']==manifest['table']['sha256'],'coverage candidate table mismatch');pinner(manifest['table'])
    require(np.array_equal(manifest['geometry']['logrho'],table.x) and np.array_equal(manifest['geometry']['logT'],table.y) and np.array_equal(manifest['geometry']['valid_cell'],table.valid),'coverage geometry changed')
    profile=manifest.get('profile','T16_prefix5040_v1');adaptive=profile==ADAPTIVE_PROFILE
    require(profile in ('T16_prefix5040_v1',ADAPTIVE_PROFILE),'unknown candidate coverage profile')
    ids=ADAPTIVE_IDS if adaptive else IDS
    descriptors=manifest['sources'];require({s['id'] for s in descriptors}==set(ids) and len(descriptors)==2,'composed source set incomplete')
    original=next(s for s in descriptors if s['id']==ids[0]);require(original['input']['sha256']==FROZEN['input_sha256'],'original frozen input replaced')
    epoch=read(pinner(manifest['feedback_epoch']))
    require(epoch.get('format')=='map.opacity.candidate_feedback_epoch.v1' and epoch.get('status')=='parent_frozen_candidate_feedback' and epoch['table']['sha256']==record['table']['sha256'] and epoch.get('original_input_sha256')==FROZEN['input_sha256'],'candidate feedback epoch changed; re-freeze provenance before scoring')
    pinner(epoch['table'])
    frozen_index=read(pinner(epoch['original_source_at_candidate_freeze']))
    if adaptive:
        adaptive_feedback_contract(manifest,epoch,frozen_index,original,table,pinner)
        feedback_ids=set(range(30324));expected_supplement=17324;expected_cells=11912
    else:
        require(epoch.get('original_feedback_journal_sha256')==FEEDBACK_SHA and epoch.get('complete_original_flow_used_for_refinement') is False,'historical prefix feedback epoch changed')
        require(frozen_index.get('status')=='failed_raw_evidence_preserved' and frozen_index.get('cause')=='KeyboardInterrupt()' and frozen_index['identity']['input_sha256']==FROZEN['input_sha256'] and len(frozen_index['completed'])==80 and sum(g['states'] for g in frozen_index['completed'])==5040,'candidate-freeze source history changed')
        feedback_path=pinner(manifest['original_feedback_journal']);require(manifest['original_feedback_journal']['sha256']==FEEDBACK_SHA,'feedback provenance source changed')
        feedback={r['point']['state_id']:r['point'] for r in map(json.loads,feedback_path.open())};require(len(feedback)==5040,'feedback set incomplete')
        feedback_ids=set(feedback);expected_supplement=4032;expected_cells=8589
    loaded=[load_source(s,table,pinner) for s in descriptors];byid={s['id']:s for s in loaded}
    require(len(byid[ids[0]]['points'])==30324 and len(byid[ids[1]]['points'])==expected_supplement and int(table.valid.sum())==expected_cells,'formal source/grid counts changed')
    if not adaptive:require(all(byid[ids[0]]['points'][sid]==p for sid,p in feedback.items()),'original feedback point identity changed')
    supplement=byid[ids[1]]['case'];require(supplement.get('format')=='map.opacity.composed_random_supplement_input.v1' and supplement['selected_on_table']['sha256']==record['table']['sha256'],'supplement selected on another candidate')
    for k,a in [('logrho',table.x),('logT',table.y),('valid_cell',table.valid)]:require(np.array_equal(supplement[k],a),'supplement geometry changed')
    training=training_keys(manifest,table,pinner)
    if not adaptive:require(set(read(pinner(manifest['training_lineage']))['sources'])=={'old','new','new_refinement'},'historical T16 profile cannot bind a fourth source')
    allkeys={tuple(p['key']) for source in loaded for p in source['points'].values()};require(not allkeys&training,'random points overlap training/auxiliary')
    require(manifest['protected_parent_points']['sha256']=='c1a289537b5a2f550f75f752ef47989a026dae46182f94344ce7dc33222372ca','parent separation plan replaced')
    parent_keys={tuple(p['key']) for p in read(pinner(manifest['protected_parent_points']))['points']}
    if adaptive:
        protected=adaptive_parent_contract(manifest,table,pinner);parent_keys.update(tuple(p['key']) for p in protected)
        physical={(p['rho'],p['T']) for source in loaded for p in source['points'].values()}
        require(not physical&{(p['rho'],p['T']) for p in protected},'random physical coordinates overlap composed independent parent points')
    for p in manifest.get('additional_protected_parent_point_sets',[]):
        rows=read(pinner(p));parent_keys.update(tuple(z['key']) for z in rows['points'])
    require(not allkeys&parent_keys,'random points overlap independent parent points')
    entries=list(map(json.loads,pinner(manifest['coverage_entries']).open()))
    summary,journal=evaluate_coverage(entries,loaded,table,feedback_ids)
    roles=dict(validation_informed=30324,new_supplement=17324) if adaptive else dict(validation_informed=5040,existing_frozen_not_yet_scored=25284,new_supplement=4032)
    require(summary['reference_role_counts']==roles,'formal provenance counts changed')
    return summary,journal,manifest,{s['descriptor']['index']['sha256'] for s in loaded}


MAPPED={
 'mapped_targeted':dict(id='targeted675',count=675,input_sha256='34acf3f2d7013495dc2f9aa0ab2fddd6c6a3e37763f7eafb6ebcc9cd82ca4880',index_sha256='d1b7777abc70388e33b36f206adb1275a461347f8f7013daad5f843b3f473203',role='validation_informed_targeted'),
 'mapped_parent':dict(id='parent1024',count=1024,input_sha256='c1a289537b5a2f550f75f752ef47989a026dae46182f94344ce7dc33222372ca',role='independent_parent_holdout')}

def evaluate_mapped(entries,source,protected,table,role):
    """No old-axis equality: immutable source point plus explicit actual cell."""
    protected_byid={p.get('state_id',p.get('id')):p for p in protected}
    require(len(protected_byid)==len(protected)==len(entries)==len(source['points']),'mapped full point counts incomplete')
    seen=set();used=set();keys=set();points=[]
    for entry in entries:
        pid=entry['protected_id'];sid=entry['source_state_id']
        require(pid in protected_byid and pid not in seen and type(sid) is int and sid in source['points'] and sid not in used,'mapped duplicate/missing protected/source ID')
        original=protected_byid[pid];point=source['points'][sid];key=tuple(point['key'])
        require(entry['source_id']==source['id'] and entry['protected_point']==original and entry['reference_role']==role,'mapped protected identity/role changed')
        require(key not in keys and entry['key']==point['key']==original['key'] and all(point[k]==original[k] for k in ['x','y','rho','T']),'mapped original coordinates changed')
        i=max(0,min(len(table.x)-2,int(np.searchsorted(table.x,point['x'],side='right')-1)));j=max(0,min(len(table.y)-2,int(np.searchsorted(table.y,point['y'],side='right')-1)))
        require(entry['target_cell']==[i,j] and bool(table.valid[i,j]) and table.x[i]<=point['x']<=table.x[i+1] and table.y[j]<=point['y']<=table.y[j+1],'mapped actual final cell wrong')
        seen.add(pid);used.add(sid);keys.add(key);points.append(point)
    require(seen==set(protected_byid) and used==set(source['points']),'mapped original source coverage incomplete')
    summary,journal=query_rows(entries,points,{source['id']:source},table)
    summary['protected_points']=len(protected);summary['complete_original_key_coverage']=True
    return summary,journal


def parent32_checks(manifest,protected,source,table,pinner=checked_pin):
    """Consume existing review_c1_fresh_integrals.py nine-integral schema."""
    report_path=pinner(manifest['parent32_report']);report=read(report_path)
    release_path=pinner(manifest['parent32_release']);release=read(release_path)
    checker_path=pinner(manifest['parent32_checker'])
    require(report.get('status')=='pass' and report.get('release_sha256')==manifest['parent32_release']['sha256'] and release.get('status')=='parent_released_independent_C1_fresh_integrals','independent32 report/release failed or changed')
    files={str(Path(p['path']).resolve()):p for p in release['files']}
    require(len(files)==len(release['files']),'independent32 duplicate release pins')
    for entry in release['files']:pinner(entry)
    required=[checker_path,Path(release['points']),Path(release['table']),*[checker_path.with_name(n) for n in ['opacity_reference.py','potential_reference.py','john_reference.py']]]
    require(all(str(p.resolve()) in files for p in required),'independent32 helper/input pins incomplete')
    require(files[str(Path(release['points']).resolve())]['sha256']==manifest['protected_input']['sha256'] and files[str(Path(release['table']).resolve())]['sha256']==manifest['table']['sha256'],'independent32 points/candidate changed')
    require(files[str(checker_path.resolve())]['sha256']==manifest['parent32_checker']['sha256'],'independent32 checker changed')
    protected_plan=read(pinner(manifest['protected_input']));require(protected_plan.get('seed')==2026111802,'independent32 protected seed changed')
    selected={p['id']:p for p in protected if p['independent_integral_and_FD_check']}
    require(len(selected)==32 and len(report['rows'])==32 and {r['id'] for r in report['rows']}==set(selected),'independent32 full protected subset missing')
    source_bykey={tuple(p['key']):p for p in source['points'].values()};seen=set();spectral_max=np.zeros(2);agreement_max=np.zeros((2,2));FD_max=np.zeros((2,2))
    def near(a,b):return np.shape(a)==np.shape(b) and np.allclose(a,b,rtol=5e-12,atol=1e-13)
    for row in report['rows']:
        pid=row['id'];require(pid not in seen,'independent32 duplicate protected ID');seen.add(pid)
        point=selected[pid];result=read(pinner(dict(path=str(report_path.parent/row['path']),sha256=row['sha256'])))
        require(result.get('status')=='pass' and result['point']==point and len(result['raw'])==9,'independent32 point/raw coverage changed')
        raw=result['raw'];expected=[(point['rho'],point['T'])]
        for h in [2e-4,1e-4]:expected.extend([(point['rho']*np.exp(h),point['T']),(point['rho']*np.exp(-h),point['T']),(point['rho'],point['T']*np.exp(h)),(point['rho'],point['T']*np.exp(-h))])
        values=[]
        for item,coordinate in zip(raw,expected):
            require(np.allclose([item['rho'],item['T']],coordinate,rtol=5e-14,atol=0),'independent32 perturbation coordinates changed')
            v=np.array([item['result'][m] for m in ['planck','rosseland']]);components=item['result']['component_planck']
            require(np.isfinite(v).all() and np.all(v>0) and type(item['result']['intervals']) is int and item['result']['intervals']>0 and components and all(math.isfinite(x) for x in components.values()) and math.isclose(sum(components.values()),v[0],rel_tol=5e-12,abs_tol=0),'independent32 nonpositive/nonfinite source integral')
            values.append(v)
        values=np.array(values);derivatives=[]
        for offset,h in [(1,2e-4),(5,1e-4)]:derivatives.append(np.stack([(np.log(values[offset])-np.log(values[offset+1]))/(2*h),(np.log(values[offset+2])-np.log(values[offset+3]))/(2*h)],axis=-1))
        D=derivatives[1];change=abs(derivatives[0]-D);FD_budget=.001*np.maximum(abs(D),.1)
        actual=[table.evaluate(point['rho'],point['T'],m) for m in ['planck','rosseland']];k=np.array([r['kappa'] for r in actual]);table_D=np.array([[r['dlogk_dlogrho'],r['dlogk_dlogT']] for r in actual]);ke=abs(k/values[0]-1);de=abs(table_D-D);budget=.01*np.maximum(abs(D),.1)
        require(np.all(change<=FD_budget) and np.all(ke<=1e-3) and np.all(de<=budget),'independent32 actual integral/FD/table numeric gate failed')
        saved_reference=np.asarray(result['reference_derivatives']);require(saved_reference.shape==(2,2) and near(saved_reference,D),'independent32 FD reference differs from raw')
        require(len(result['table'])==2,'independent32 table means missing')
        saved_k=np.array([r['kappa'] for r in result['table']]);saved_D=np.array([[r['dlogrho'],r['dlogT']] for r in result['table']])
        require(np.isfinite(saved_k).all() and np.all(saved_k>0) and np.isfinite(saved_D).all(),'independent32 saved query nonfinite')
        # First reproduce parent arithmetic from its own saved original values.
        # Do not compare two cancellation-small errors from different Hermite
        # coefficient representations. Actual new-table gates above stay exact.
        saved_ke=abs(saved_k/values[0]-1);saved_de=abs(saved_D-saved_reference);saved_budget=.01*np.maximum(abs(saved_reference),.1)
        require(near(result['FD_change'],change) and near(result['FD_budget'],.001*np.maximum(abs(saved_reference),.1)) and near(result['kappa_error'],saved_ke) and near(result['derivative_error'],saved_de) and near(result['derivative_budget'],saved_budget),'independent32 saved arithmetic differs from original values')
        require(np.allclose(saved_k,k,rtol=5e-12,atol=0) and np.all(abs(saved_D-table_D)<=5e-12*np.maximum(1,np.maximum(abs(saved_D),abs(table_D)))),'independent32 original query differs from actual table beyond roundoff')
        key=tuple(point['key']);require(key in source_bykey,'independent32 source point missing')
        direct,dd,_=source['references'][key];spectral=abs(values[0]/direct-1);agreement=abs(D-dd)/(.001*np.maximum(abs(dd),.1))
        require(np.all(spectral<=1e-4) and np.all(agreement<=1),'independent32 order6/direct-order4 or FD/direct agreement failed')
        spectral_max=np.maximum(spectral_max,spectral);agreement_max=np.maximum(agreement_max,agreement);FD_max=np.maximum(FD_max,change/FD_budget)
    return dict(independent_parent32_points=32,maximum_independent32_spectral_relative_error=spectral_max.tolist(),maximum_independent32_direct_derivative_budget_ratio=agreement_max.tolist(),maximum_independent32_FD_budget_ratio=FD_max.tolist())


def compute_mapped(record,table,pinner,family):
    profile=MAPPED[family];manifest=read(pinner(record['coverage_manifest']))
    adaptive=manifest.get('profile')==ADAPTIVE_PROFILE
    if adaptive:
        require(family=='mapped_parent','adaptive mapped profile only applies to parent1024')
        profile=dict(profile,input_sha256=ADAPTIVE_PARENT_SHA)
    require(manifest.get('format')=='map.opacity.mapped_reference_coverage.v1' and manifest.get('point_family')==family,'wrong mapped manifest family')
    require(manifest['table']['sha256']==record['table']['sha256'],'mapped candidate table mismatch');pinner(manifest['table'])
    require(manifest['protected_input']['sha256']==profile['input_sha256'],'mapped original protected input replaced')
    protected_input=read(pinner(manifest['protected_input']));protected=protected_input.get('states',protected_input.get('points'))
    if adaptive:require(protected==adaptive_parent_contract(manifest,table,pinner),'mapped adaptive parent composition changed')
    require(isinstance(protected,list) and len(protected)==profile['count'],'mapped protected point count changed')
    descriptor=manifest['source'];require(descriptor['id']==profile['id'],'mapped source family changed')
    if family=='mapped_targeted':require(descriptor['input']['sha256']==profile['input_sha256'] and descriptor['index']['sha256']==profile['index_sha256'],'targeted675 source identity replaced')
    source=load_source(descriptor,table,pinner)
    if adaptive:
        require(source['case'].get('exposure_sha256')==ADAPTIVE_EXPOSURE_SHA and source['case'].get('replacement_sha256')==ADAPTIVE_REPLACEMENT_SHA,'normalized parent source omits exposure binding')
        require(all(p.get('protected_point_id')==p.get('id') for p in source['points'].values()),'normalized parent source relabelled protected IDs')
    entries=list(map(json.loads,pinner(manifest['coverage_entries']).open()))
    summary,journal=evaluate_mapped(entries,source,protected,table,profile['role'])
    if family=='mapped_parent':summary.update(parent32_checks(manifest,protected,source,table,pinner))
    return summary,journal,manifest,{descriptor['index']['sha256']}


def dispatch(record,table,pinner,family):
    return compute(record,table,pinner) if family=='composed_random' else compute_mapped(record,table,pinner,family)


def compare_result(report,summary,journal,pinner=checked_pin):
    require(summary['numerical_gates_pass'],'actual composed numerical query failed')
    numeric={k for k in summary if k.startswith('maximum_')}
    for k,v in summary.items():
        if k in numeric:require(np.allclose(report.get(k),v,rtol=5e-12,atol=1e-10 if 'ratio' in k else 1e-13),'actual numeric maxima differ from report')
        else:require(report.get(k)==v,'actual coverage summary differs from report')
    with pinner(report['scored_points_file']).open() as stream:
        for row in journal:
            line=stream.readline();require(bool(line),'journal missing point');saved=json.loads(line)
            require(set(saved)==set(row),'journal keys changed')
            for k,value in row.items():
                if k in {'table_means','table_log_derivatives','mean_relative_error','derivative_absolute_error','derivative_budget_ratio'}:
                    require(np.allclose(saved[k],value,rtol=5e-12,atol=1e-10 if 'ratio' in k else 1e-13),'journal differs from actual query')
                else:require(saved[k]==value,'journal source/coverage identity changed')
        require(stream.read()=='','journal has extra points')


CHECKER_FILES=['solver/tools/opacity/c1_composed_qualification_replay.py','solver/tools/opacity/c1_qualification_replay.py','solver/tools/rt_stage3/offline_scored_evidence.py','solver/tools/rt_stage3/offline_evidence.py','solver/tools/rt_stage3/final_qualification.py','scripts/opacity_reference.py']


def validate_record(record,data,pinner,expected_family=None):
    """Final-entry re-query, not an outer report pass assertion."""
    require(record['table']['sha256']==data['opacity_table']['sha256'],'wrong final table')
    report=read(pinner(record['report']));table=OpacityReference(pinner(record['table']),record['table']['sha256']);family=report.get('point_family')
    require(family in ('composed_random','mapped_targeted','mapped_parent') and (expected_family is None or family==expected_family),'unknown or swapped composed/mapped family')
    require(report.get('format')==('map.opacity.composed_random_qualification.v1' if family=='composed_random' else 'map.opacity.mapped_reference_qualification.v1') and report.get('mode')=='full' and report.get('complete_requested_coverage') is True and report.get('status')=='full_'+family+'_coverage_pass_not_production_acceptance','composed partial/failed report')
    require(report['table']==record['table'] and report['coverage_manifest']==record['coverage_manifest'],'composed report binding changed')
    for p in report['pins']:pinner(p)
    dependencies=report['checker_dependencies'];require({p['relative'] for p in dependencies}==set(CHECKER_FILES) and len(dependencies)==len(CHECKER_FILES),'checker helper pins incomplete')
    for dependency in dependencies:
        pinner(dependency);require(sha(source_path(ROOT,dependency['relative']))==dependency['sha256'],'checker helper changed')
    pinner(report['checker']);summary,journal,manifest,sources=dispatch(record,table,pinner,family)
    compare_result(report,summary,journal,pinner)
    require(set(report['validated_source_index_sha256'])==sources,'validated source set changed')
    return sources


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--family',choices=['composed_random','mapped_targeted','mapped_parent'],default='composed_random');ap.add_argument('--coverage-manifest',type=Path,required=True);ap.add_argument('--coverage-manifest-sha256',required=True);ap.add_argument('--table',type=Path,required=True);ap.add_argument('--table-sha256',required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args(argv);family=a.family
    require(not a.out.exists(),'new immutable output required');a.out.mkdir(parents=True)
    record=dict(coverage_manifest=dict(path=str(a.coverage_manifest.resolve()),sha256=a.coverage_manifest_sha256),table=dict(path=str(a.table.resolve()),sha256=a.table_sha256));pins=[]
    def pinner(p):
        path=checked_pin(p);pins.append(dict(path=str(path.resolve()),sha256=p['sha256']));return path
    try:
        table=OpacityReference(pinner(record['table']),a.table_sha256);summary,journal,manifest,sources=dispatch(record,table,pinner,family)
        path=a.out/'SCORED_POINTS.jsonl'
        with path.open('x') as f:
            for row in journal:f.write(json.dumps(row,allow_nan=False)+'\n')
        report=dict(format='map.opacity.composed_random_qualification.v1' if a.family=='composed_random' else 'map.opacity.mapped_reference_qualification.v1',point_family=a.family,mode='full',complete_requested_coverage=True,complete_composed_grid_coverage=a.family=='composed_random',status='full_'+a.family+'_coverage_pass_not_production_acceptance' if summary['numerical_gates_pass'] else 'full_'+a.family+'_coverage_failed',**summary,**record,validated_source_index_sha256=sorted(sources),scored_points_file=pin(path),pins=pins,checker=pin(__file__),checker_dependencies=[dict(relative=relative,**pin(ROOT/relative)) for relative in CHECKER_FILES],scope='Historical roles refer to candidate-freeze time; scoring now consumes every listed reference, with no claim they remain unseen. Any subsequent feedback-driven refinement requires a new candidate/feedback epoch. Parent/cutoff/coupled gates separate.',source_or_native_execution=False)
        write(a.out/'REPORT.json',report);return 0 if summary['numerical_gates_pass'] else 2
    except BaseException as error:
        write(a.out/'REPORT.json',dict(format='map.opacity.composed_random_qualification.v1',status='blocked_integrity_or_reference_failure',complete_composed_grid_coverage=False,error=repr(error),**record,source_or_native_execution=False));raise
if __name__=='__main__':raise SystemExit(main())
