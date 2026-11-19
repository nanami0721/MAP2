#!/usr/bin/env python3
"""Normalize verified native suite evidence; never fabricate missing raw cases."""
import argparse
import json
import os
import sys
from pathlib import Path
from final_qualification import ROOT, read, write, sha, source_sha


def inspect_failure_raw(row,path):
    """Re-read typed events/statuses and immutable rollback, not pass labels."""
    name=row['case']['id'];typed=[];log=path/'run.log'
    if not log.is_file() or not log.read_bytes():raise ValueError('native raw log missing')
    if row.get('timeout'):raise ValueError('timeout is never a native failure success')
    reasons={'wrong-eos_table_sha256':'EOS potential table SHA256 mismatch',
        'wrong-opacity_table_sha256':'opacity table SHA256 mismatch',
        'wrong-opacity_model_sha256':'opacity physical identity mismatch: continuum_model_sha256'}
    reason=row['case'].get('reason') or reasons.get(name)
    material=[(p,read(p)) for p in path.glob('radiation_material_failure_*.json')]
    if reason and reason not in log.read_text() and not any(reason in p.read_text() for p,_ in material):
        raise ValueError('native typed expected failure reason absent')
    if name.startswith('EOS-one-shot'):
        if len(material)!=1 or material[0][1]['EOS_status_name']!='nonconverged' or material[0][1]['rank']!=1 or material[0][1]['stage']!=int(name[-1]):
            raise ValueError('actual EOS iteration exhaustion was not observed')
    if name.startswith('RT-one-shot') or name=='RT-persistent':
        sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
        import h5py
        folders=list(path.glob('radiation_failed_medium_step_*'))
        if len(folders)!=(9 if name=='RT-persistent' else 1):raise ValueError('actual failed RT medium missing')
        for folder in folders:
            manifest=read(folder/'manifest.json');negative=False
            for shard in manifest['shards']:
                file=folder/shard['file']
                if sha(file)!=shard['sha256']:raise ValueError('failed RT material shard changed')
                with h5py.File(file) as f:negative |= bool((f['chi'][:]<0).any())
            if not negative:raise ValueError('RT invalid-chi injection was not actually present')
            typed.append(dict(path=str(folder/'manifest.json'),sha256=sha(folder/'manifest.json')))
    if name.startswith('opacity-one-shot'):
        if len(material)!=1 or material[0][1]['opacity_status_name']!='unavailable':raise ValueError('opacity failure not observed')
    if name.startswith('natural-opacity-'):
        expected='out_of_domain' if name.endswith('outdomain') else 'invalid_cell'
        if len(material)!=1 or material[0][1]['opacity_status_name']!=expected:raise ValueError('natural opacity status missing')
    if name.startswith('EOS-range-candidate') or name.startswith('nonfinite-candidate-E'):
        record=read(path/'failure_step_0_attempt_0.json');expected='finite_EOS_inverse_out_of_range' if name.startswith('EOS-range') else 'actual_candidate_field_corruption'
        if record['failure_kind']!=expected or record['invalid_count']<1:raise ValueError('actual candidate failure not observed')
    for p,_ in material:typed.append(dict(path=str(p),sha256=sha(p)))
    proofs=[p for file in path.glob('rollback_step_*.json') for p in read(file)]
    expected_proofs=4 if row['case'].get('reference') else 36 if row['case']['expected']=='persistent' else 0 if '--control-retry' in row['case'].get('extra',[]) else None
    if expected_proofs is not None and len(proofs)!=expected_proofs:raise ValueError('all-rank rollback proof count incomplete')
    if any(p['changed_global'] or p['before_sha256']!=p['after_sha256'] for p in proofs):raise ValueError('rejection changed accepted fields')
    statuses=[read(p)['status'] for p in path.glob('radiation_audit/step_*/attempt_status.json')]
    if row['case'].get('reference') and statuses.count('rejected')!=1:raise ValueError('transient rejection status absent')
    if row['case']['expected']=='persistent' and statuses!=['rejected']*9:raise ValueError('persistent nine-rejection ledger incomplete')
    if name=='fatal-step-ledger':
        fatal=list(path.glob('fatal_ledger_rollback_step_*.json'))
        if len(fatal)!=1 or len(read(fatal[0]))!=4:raise ValueError('fatal ledger lacks all-rank proof')
        if any(p['changed_global'] or p['before_sha256']!=p['after_sha256'] or p['accepted_step']!=0 or p['accepted_time']!=0 or any(p['radiation_cumulative_budget'].values()) for p in read(fatal[0])):
            raise ValueError('fatal ledger committed fields/clock/budget')
        typed.append(dict(path=str(fatal[0]),sha256=sha(fatal[0])))
    typed.append(dict(path=str(log),sha256=sha(log)))
    return typed


def failure(a):
    rows=read(a.matrix/'results.json');summary=read(a.matrix/'summary.json')
    matches=[r for r in rows if r['case']['id']==a.case]
    if len(matches)!=1 or summary['status']!='pass':raise ValueError('fault matrix/case absent or failed')
    row=matches[0];source=source_sha(ROOT)
    if not row['pass'] or row['source_sha256']!=source or summary['source_sha256']!=source:
        raise ValueError('fault case numerical/source mismatch')
    path=Path(row['run']);input=path.parent/'input.ini'
    if sha(input)!=row['input_sha256']:raise ValueError('fault input changed')
    # Positive controls must be actual native summaries and normal validators;
    # expected negative exits need their retained log and no success summary.
    if row['case']['expected']=='success':
        native=read(path/'run_summary.json')
        if (row['returncode']!=0 or row['validation']['status']!='pass' or
            native['source_sha256']!=source or native['binary_sha256']!=row['binary_sha256']):
            raise ValueError('successful fault/control missing actual validation')
    elif row['returncode']!=2 or (path/'run_summary.json').exists() or not (path/'run.log').is_file():
        raise ValueError('negative native exit/raw proof missing')
    typed=inspect_failure_raw(row,path)
    report=dict(status='pass',source_sha256=source,case=a.case,binary_sha256=row['binary_sha256'],
        matrix_plan_sha256=sha(a.matrix/'plan.json'),matrix_results_sha256=sha(a.matrix/'results.json'),
        matrix_summary_sha256=sha(a.matrix/'summary.json'),input_sha256=row['input_sha256'],
        typed_raw_receipts=typed,scope='final-source failure fixture; no opacity-data qualification inferred')
    if a.output.exists():raise ValueError('preserve existing suite report')
    write(a.output,report);print(json.dumps(report))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='kind',required=True)
    q=sub.add_parser('failure');q.add_argument('--matrix',type=Path,required=True);q.add_argument('--case',required=True);q.add_argument('--output',type=Path,required=True)
    a=p.parse_args();globals()[a.kind](a)


if __name__=='__main__':main()
