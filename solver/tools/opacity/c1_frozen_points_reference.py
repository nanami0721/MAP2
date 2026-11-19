#!/usr/bin/env python3
"""Direct references at separately frozen exact points; never resample points.

Uses the accepted collection contractions, with one spectral basis per order
and shared temperature. No candidate interpolation influences source samples.
An independent parent release is required even when raw training is complete.
"""
import argparse,json,os,time
from pathlib import Path
from continuum import Continuum,SOLVER
from sources import sha256
from c1_collect_states import collect,validate_shard,atomic_json,rss

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--points',type=Path,required=True);ap.add_argument('--points-sha256',required=True)
    ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True)
    ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--reference-acceptance',type=Path,required=True)
    ap.add_argument('--output-directory',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    if sha256(args.points)!=args.points_sha256 or sha256(args.authorization)!=args.authorization_sha256:raise ValueError('points/release changed')
    auth=json.loads(args.authorization.read_text());points=json.loads(args.points.read_text())
    if auth['status']!='parent_authorized_frozen_c1_direct_references' or auth['points_sha256']!=args.points_sha256 or auth['runner_sha256']!=sha256(__file__):raise ValueError('exact direct-reference run not released')
    helper=Path(__file__).with_name('c1_collect_states.py')
    if sha256(helper)!=auth['collection_helper_sha256']:raise ValueError('collection helper changed')
    accepted=json.loads(args.reference_acceptance.read_text())
    if accepted['status']!='parent_accepted_direct_derivative_reference':raise ValueError('reference not accepted')
    for field,name in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:
        if accepted[field]!=sha256(Path(__file__).with_name(name)):raise ValueError('reference helper changed')
    for name,expected in auth['source_sha256'].items():
        if sha256(args.sources/name)!=expected:raise ValueError('physical source changed')
    if sha256(SOLVER/'data/eos/generated/solar-potential-v3.h5')!=auth['eos_table_sha256']:raise ValueError('EOS changed')
    for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        if os.environ.get(key)!='1':raise ValueError(key+' must equal1')
    states=[];seen=set();groups={};limits=auth['limits']
    for p in points['points']:
        if p['key']!=[float(p[k]).hex() for k in ('x','y')]:raise ValueError('point coordinate/key mismatch')
        if tuple(p['key']) in seen:raise ValueError('duplicate frozen point')
        seen.add(tuple(p['key']));state=dict(p,state_id=p['id']);states.append(state);groups.setdefault(p['key'][1],[]).append(state)
    if len(states)>limits['max_new_states'] or len(groups)>limits['max_distinct_T'] or limits['workers']!=1:raise ValueError('frozen-reference state/T/worker cap')
    identity=dict(points_sha256=args.points_sha256,runner_sha256=sha256(__file__),collection_helper_sha256=sha256(helper),authorization_sha256=args.authorization_sha256,reference_acceptance_sha256=sha256(args.reference_acceptance))
    out=args.output_directory;out.mkdir(parents=True,exist_ok=True);index=out/'index.json';started=time.perf_counter();completed=[];previous_elapsed=0.
    if index.exists():
        if not args.resume:raise ValueError('explicit resume required')
        previous=json.loads(index.read_text())
        if previous['identity']!=identity:raise ValueError('resume identity mismatch')
        previous_elapsed=previous['elapsed_seconds']
    elapsed=lambda:previous_elapsed+time.perf_counter()-started
    def guard():
        if elapsed()>limits['max_wall_seconds']:raise RuntimeError('cumulative wall cap')
        if rss()>limits['max_RSS_bytes']:raise RuntimeError('RSS cap')
        if sum(p.stat().st_size for p in out.iterdir() if p.is_file())>limits['max_disk_bytes']:raise RuntimeError('disk cap')
    def progress(current):atomic_json(index,dict(status='running_frozen_reference_points',identity=identity,completed=completed,current=current,elapsed_seconds=elapsed(),process_peak_RSS_bytes=rss()))
    try:
        model=Continuum(args.sources)
        for gid,(key,group) in enumerate(sorted(groups.items(),key=lambda z:float.fromhex(z[0]))):
            guard();group.sort(key=lambda s:s['x']);base=out/f'T{gid:04d}';receipt=base.with_suffix('.json')
            if receipt.exists():
                if not args.resume:raise ValueError('existing shard without resume')
                r=validate_shard(receipt,group,identity)
            else:r=collect(model,group,base,identity,guard,progress)
            completed.append(dict(T_key=key,receipt=receipt.name,receipt_sha256=sha256(receipt),states=r['states']));progress(dict(T_group=gid,complete=True));print('completed',gid+1,'/',len(groups),flush=True)
        if sum(g['states'] for g in completed)!=len(states):raise ValueError('point coverage incomplete')
        atomic_json(index,dict(status='all_frozen_direct_references_complete_not_interpolation_acceptance',identity=identity,completed=completed,points=len(states),distinct_T=len(groups),elapsed_seconds=elapsed(),process_peak_RSS_bytes=rss()))
    except BaseException as error:
        atomic_json(index,dict(status='failed_frozen_references_raw_preserved',identity=identity,completed=completed,cause=repr(error),elapsed_seconds=elapsed(),process_peak_RSS_bytes=rss()));raise

if __name__=='__main__':main()
