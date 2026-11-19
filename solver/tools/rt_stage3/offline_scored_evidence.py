"""Final-entry checks of actual scorer journals, not outer-envelope pass flags.

Historical read-only provenance remains separate. These checks do not execute
source physics and do not replace independent physical acceptance.
"""
import json
import math
from pathlib import Path
from final_qualification import read
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'opacity'))
from c1_qualification_replay import reference_controls


def require(ok,message):
    if not ok:raise ValueError('final scored evidence: '+message)


def bounded(values,limit):
    if isinstance(values,list):return bool(values) and all(bounded(v,limit) for v in values)
    return isinstance(values,(int,float)) and not isinstance(values,bool) and math.isfinite(values) and 0<=values<=limit


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def source_rows(index,index_path,case,input_digest,pinner):
    require(index['identity']['input_sha256']==input_digest,'raw index input identity mismatch')
    expected={tuple(p['key']):p for p in case['states']}
    keys=[g['key'] for g in index['completed']]
    require(len(keys)==len(set(keys)) and set(keys)=={k[1] for k in expected},'raw group keys mismatch')
    seen=set();references={}
    for group in index['completed']:
        receipt_path=Path(index_path).parent/group['receipt']
        receipt=read(pinner(dict(path=str(receipt_path),sha256=group['receipt_sha256'])))
        require(receipt.get('status')=='complete' and receipt['identity']==index['identity'],'raw source receipt failed or different identity')
        actual=[]
        for row in rows(pinner(dict(path=str(receipt_path.parent/receipt['raw']),sha256=receipt['raw_sha256']))):
            point=row['state'];key=tuple(point['key'])
            require(key in expected and key not in seen and point==expected[key] and key[1]==group['key'],'raw point identity/key mismatch')
            references[key]=reference_controls(row)
            seen.add(key);actual.append(key)
        require(len(actual)==receipt['states']==group['states'],'raw source group count mismatch')
    require(seen==set(expected),'raw frozen keys incomplete')
    return references


def tail_receipt(group,index,index_path,pinner):
    receipt_path=Path(index_path).parent/group['receipt']
    receipt=read(pinner(dict(path=str(receipt_path),sha256=group['receipt_sha256'])))
    identity=index['identity']
    if group.get('provenance')=='external_cached_unchanged':
        original_path=pinner(group['original_index']);original=read(original_path)
        identity=original['identity']
        require(group['original_identity']==identity,'cached original identity mismatch')
        matches=[g for g in original['completed'] if g['T_key']==group['T_key']]
        require(len(matches)==1 and matches[0]['receipt_sha256']==group['receipt_sha256'] and (Path(original_path).parent/matches[0]['receipt']).resolve()==receipt_path.resolve(),'cached receipt is not in pinned original index')
        require(identity['input_sha256']==index['identity']['input_sha256'] and identity['raw_index_sha256']==index['identity']['raw_index_sha256'],'cached original source/input mismatch')
    require(receipt.get('status')=='pass' and receipt.get('failed_keys')==[] and receipt['identity']==identity,'tail failed group or wrong original identity')
    return receipt_path,receipt


def replay(record,data,pinner,family):
    require(record['table']==data['opacity_table'],'wrong candidate table binding')
    pinner(record['table'])
    report=read(pinner(record['report']));case=read(pinner(record['input']))
    pinner(report['checker'])
    for pin in report['pins']:pinner(pin)
    require(report.get('table')==record['table'] and report.get('input')==record['input'],'inner table/input mismatch')
    require(report.get('status')=='full_'+family+'_points_pass_not_production_acceptance' and report.get('mode')=='full' and report.get('point_family')==family,'partial, wrong-family or failed scorer report')
    require(report.get('numerical_gates_pass') is True and report.get('failed_state_ids')==[],'numeric failures')
    require(report.get('source_index_status')=='all_raw_states_and_mixed_jets_complete_not_opacity_table' and report.get('source_index_cause') is None,'stopped/incomplete source')
    index=read(pinner(report['raw_index_snapshot']))
    require(index.get('status')==report['source_index_status'] and index.get('cause') is None,'raw index is stopped/incomplete')
    references=source_rows(index,report['observed_index_path'],case,record['input']['sha256'],pinner)
    import h5py
    with h5py.File(data['opacity_table']['path']) as f:
        x=f['logrho'][:];y=f['logT'][:];valid=f['valid_cell'][:]
    require(np.array_equal(case['logrho'],x) and np.array_equal(case['logT'],y) and np.array_equal(case['valid_cell'],valid),'frozen source input geometry differs from candidate table')
    for point in case['states']:
        i,j=point['i'],point['j'];px,py=(float.fromhex(k) for k in point['key'])
        require(0<=i<valid.shape[0] and 0<=j<valid.shape[1] and bool(valid[i,j]) and (x[i]<px<x[i+1] and y[j]<py<y[j+1] if family=='random' else x[i]<=px<=x[i+1] and y[j]<=py<=y[j+1]),'frozen point belongs to a different candidate cell')
    expected={tuple(p['key']) for p in case['states']}
    require(len(expected)==len(case['states']) and len(expected)>0,'duplicate/missing frozen keys')
    groups={p['key'][1] for p in case['states']}
    require(report.get('scored_points')==report.get('expected_total_points')==len(expected) and report.get('completed_T_groups')==report.get('expected_total_T_groups')==len(groups),'incomplete point/group counts')
    require(len(index['completed'])==len(groups) and sum(g['states'] for g in index['completed'])==len(expected),'raw index count mismatch')
    if family=='random':
        require(report.get('complete_final_random_coverage') is True,'not complete final random')
        cells={ (p['i'],p['j']) for p in case['states'] }
        slots={(p['i'],p['j'],p['sample']) for p in case['states']}
        require(len(slots)==len(expected) and {p['sample'] for p in case['states']}==set(range(4)),'random frozen sample slots incomplete')
        require(len(expected)==4*int(valid.sum()) and len(cells)==int(valid.sum()) and report.get('observed_cells')==int(valid.sum()) and report.get('observed_points_per_cell_histogram')=={'4':int(valid.sum())},'wrong frozen random coverage')
    require(bounded(report.get('maximum_mean_relative_error'),1e-3) and bounded(report.get('maximum_derivative_budget_ratio'),1),'failed or absent numeric maxima')
    from opacity_reference import OpacityReference
    actual_ref=OpacityReference(data['opacity_table']['path'],data['opacity_table']['sha256'])
    rho=np.array([p['rho'] for p in case['states']]);temperatures=np.array([p['T'] for p in case['states']]);queried={m:actual_ref.evaluate(rho,temperatures,m) for m in ['planck','rosseland']}
    actual_bykey={tuple(p['key']):(np.array([queried[m]['kappa'][k] for m in ['planck','rosseland']]),np.array([[queried[m]['dlogk_dlogrho'][k],queried[m]['dlogk_dlogT'][k]] for m in ['planck','rosseland']])) for k,p in enumerate(case['states'])}
    seen=set();cells={};frozen={tuple(p['key']):p for p in case['states']};mean_max=np.zeros(2);ratio_max=np.zeros((2,2));absolute_max=np.zeros((2,2))
    for row in rows(pinner(report['scored_points_file'])):
        point=row['point'];key=tuple(point['key'])
        require(key in expected and key not in seen and row.get('passed') is True and point==frozen[key],'journal missing/duplicate/failing or wrong-identity point')
        require(bounded(row.get('mean_relative_error'),1e-3) and bounded(row.get('derivative_budget_ratio'),1),'journal numeric failure')
        direct_means,direct_D,direct_controls=references[key]
        require(np.array_equal(direct_means,row['reference_means']) and np.array_equal(direct_D,row['reference_log_derivatives']) and direct_controls==row['reference_controls'],'journal reference differs from actual raw controls')
        actual_means,actual_D=actual_bykey[key]
        require(np.allclose(row['table_means'],actual_means,rtol=5e-12,atol=1e-13) and np.allclose(row['table_log_derivatives'],actual_D,rtol=5e-12,atol=1e-13),'journal differs from actual candidate table query')
        require(np.all(abs(actual_means/direct_means-1)<=1e-3) and np.all(abs(actual_D-direct_D)/(.01*np.maximum(abs(direct_D),.1))<=1),'actual candidate query numeric failure')
        means=abs(np.asarray(row['table_means'])/np.asarray(row['reference_means'])-1)
        absolute=abs(np.asarray(row['table_log_derivatives'])-np.asarray(row['reference_log_derivatives']))
        ratio=absolute/(.01*np.maximum(abs(np.asarray(row['reference_log_derivatives'])),.1))
        require(np.array_equal(means,row['mean_relative_error']) and np.array_equal(absolute,row['derivative_absolute_error']) and np.array_equal(ratio,row['derivative_budget_ratio']),'journal recorded numeric scores disagree')
        require(bounded(means.tolist(),1e-3) and bounded(ratio.tolist(),1),'recomputed journal numeric failure')
        mean_max=np.maximum(mean_max,means);ratio_max=np.maximum(ratio_max,ratio);absolute_max=np.maximum(absolute_max,absolute)
        seen.add(key);cell=(point['i'],point['j']);cells[cell]=cells.get(cell,0)+1
    require(seen==expected,'journal frozen key coverage incomplete')
    require(np.array_equal(mean_max,report['maximum_mean_relative_error']) and np.array_equal(ratio_max,report['maximum_derivative_budget_ratio']) and np.array_equal(absolute_max,report['maximum_derivative_absolute_error']),'report maxima disagree with actual journal')
    require(report['observed_cells']==len(cells) and report['observed_points_per_cell_histogram']=={str(n):sum(v==n for v in cells.values()) for n in set(cells.values())},'report cell counts disagree with actual journal')
    if family=='random':require(len(cells)==int(valid.sum()) and set(cells.values())=={4},'journal four-per-cell coverage incomplete')
    return report['raw_index_snapshot']['sha256']


def tail(record,data,pinner):
    require(record['table']==data['opacity_table'],'tail wrong candidate table binding');pinner(record['table'])
    case=read(pinner(record['input']));index_path=pinner(record['report']);index=read(index_path)
    require(case.get('mode') in ('full','new_only_tail_supplement'),'pilot cannot qualify final tail')
    require(index.get('status')=='all_finite_cutoff_tail_checks_passed_not_production_acceptance' and index.get('cause') is None,'tail partial/stopped/failed')
    require(index['identity']['input_sha256']==record['input']['sha256'],'tail wrong frozen input')
    require(index['identity']['raw_index_sha256']==record['source_raw_index']['sha256'],'tail wrong source collection')
    source=read(pinner(record['source_raw_index']))
    require(source.get('status')=='all_raw_states_and_mixed_jets_complete_not_opacity_table','tail source incomplete')
    source_input=read(pinner(record['source_input']))
    require(source['identity']['input_sha256']==record['source_input']['sha256']==case['training_input_sha256'],'tail source input identity mismatch')
    expected={tuple(k) for k in case['state_keys']};mono={tuple(k) for k in case['separate_monolithic_same_backend_keys']}
    require(expected=={tuple(p['key']) for p in source_input['states']},'tail frozen keys differ from actual source input')
    require(len(expected)==len(case['state_keys'])==sum(g['states'] for g in source['completed']) and expected and len(mono)==24 and mono<=expected,'tail full frozen keys/checks incomplete')
    seen=set();seen_mono=set()
    for group in index['completed']:
        receipt_path,receipt=tail_receipt(group,index,index_path,pinner)
        state_path=receipt_path.with_suffix('.states.jsonl')
        count=0
        for row in rows(pinner(dict(path=str(state_path),sha256=receipt['states_sha256']))):
            key=tuple(row['key']);require(key in expected and key not in seen and row.get('passed') is True,'tail missing/duplicate/failing state')
            require(bounded(row.get('relative_cutoff_change'),1e-4) and bounded(row.get('tail_quadrature_control'),1e-6) and row.get('integrals_below_envelope') is True,'tail numeric failure')
            bounds=row['source_envelope'];require(bounded(bounds['planck_relative_upper'],1e-4) and bounded(bounds['rosseland_relative_upper'],1e-4),'tail source bound failure')
            if key in mono:
                check=row['separate_monolithic_same_backend'];require(check and check.get('passed') is True and bounded(check['relative_to_tail_addition'],1e-4) and bounded(check['quadrature_relative_change'],1e-4),'tail full-extension failure');seen_mono.add(key)
            seen.add(key);count+=1
        require(count==group['states']==receipt['states'] and count==len(receipt['keys']),'tail group count mismatch')
    require(seen==expected and seen_mono==mono,'tail full key coverage incomplete')
    return record['source_raw_index']['sha256']


def final_query_record(record,data,pinner,role):
    contracts={'random':('composed_random_v1','composed_random'),'targeted':('mapped_targeted_v1','mapped_targeted'),'parent':('mapped_parent_v1','mapped_parent')}
    if record.get('contract'):
        contract,family=contracts[role]
        require(record['contract']==contract,'query contract/role mismatch')
        from c1_composed_qualification_replay import validate_record
        return validate_record(record,data,pinner,expected_family=family)
    return {replay(record,data,pinner,role)}


def validate_final_scored_reports(envelope,data,gate,pinner):
    if gate not in ('opacity_global_values_derivatives','opacity_spectral_cutoffs','opacity_parent_holdout'):return set()
    records=envelope.get('final_scored_reports')
    require(isinstance(records,list) and records,'missing final_scored_reports')
    if gate=='opacity_global_values_derivatives':
        require(len(records)==2 and {r.get('role') for r in records}=={'random','targeted'},'require separate full random and targeted reports')
        return set().union(*(final_query_record(record,data,pinner,record['role']) for record in records))
    elif gate=='opacity_parent_holdout':
        require(len(records)==1 and records[0].get('role')=='parent','require independent full parent scorer report')
        return final_query_record(records[0],data,pinner,'parent')
    else:
        require(all(r.get('role')=='tail' for r in records),'wrong cutoff report role')
        # Source coverage must be the candidate's validated flat raw lineage,
        # never a freely chosen small pilot or subset collection.
        import h5py
        with h5py.File(data['opacity_table']['path']) as f:meta=json.loads(bytes(f['metadata'][...]))
        if envelope['generation'].get('identity_scope')=='composite_lineage_v1':
            lineage=read(pinner(envelope['generation']['lineage_receipt']))
            expected={source['index']['sha256'] for source in lineage['sources'].values()}
        else:expected={meta['raw_index_sha256']}
        evidence=envelope.get('qualification_envelopes',[])
        referenced={}
        for pin in evidence:
            inner=read(pinner(pin));name=inner.get('gate')
            require(name in ('opacity_global_values_derivatives','opacity_parent_holdout') and name not in referenced and inner.get('status')=='pass' and inner.get('identities')==envelope.get('identities'),'wrong/duplicate qualification envelope')
            referenced[name]=inner
            expected.update(validate_final_scored_reports(inner,data,name,pinner))
        require(set(referenced)=={'opacity_global_values_derivatives','opacity_parent_holdout'},'tail missing actual random/targeted/parent qualification sources')
        actual=[tail(record,data,pinner) for record in records]
        require(len(actual)==len(set(actual)) and set(actual)==expected,'tail does not cover each actual candidate source')
