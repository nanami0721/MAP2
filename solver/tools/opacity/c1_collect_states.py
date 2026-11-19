#!/usr/bin/env python3
"""Frozen bounded C1 raw-state collection, atomic per-T checkpoint and resume.

No interpolating HDF is published by this program. A separate read-only
assembler certifies mixed jets and runs cached-reference qualification.
"""
import argparse,gc,json,os,resource,sys,time
from pathlib import Path
import h5py
import numpy as np
from continuum import Continuum,SOLVER
from batched_derivatives import BatchedDerivativeSpectrum,response_packet
from sources import sha256
from c1_mixed_certify import certify,required_keys

def rss():return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def coarse_packet(packet):
    out=dict(packet);c=packet['coefficients'].copy();c[3:5]=c[1:3];out['coefficients']=c;return out

def validate_shard(path,expected,identity):
    receipt=json.loads(path.read_text())
    if receipt['status']!='complete' or receipt['identity']!=identity:raise ValueError('completed shard identity/status mismatch')
    for kind in ('raw','populations'):
        if sha256(path.parent/receipt[kind])!=receipt[kind+'_sha256']:raise ValueError('completed shard SHA mismatch')
    rows=[json.loads(l) for l in (path.parent/receipt['raw']).open()]
    if [r['state']['key'] for r in rows]!=[s['key'] for s in expected]:raise ValueError('completed shard state-key mismatch')
    if not all(r['controls']['passed'] for r in rows):raise ValueError('completed shard reference failure')
    with h5py.File(path.parent/receipt['populations']) as f:
        if not np.all(f['solved'][...]==1) or not np.all(np.isfinite(f['resolved_n'][...])):raise ValueError('completed shard incomplete populations')
    return receipt

def collect(model,group,base,identity,guard,progress):
    raw=base.with_suffix('.states.jsonl.partial');popfile=base.with_suffix('.populations.h5.partial')
    if raw.exists() or popfile.exists():raise ValueError('incomplete shard preserved; explicit quarantine required before retry')
    timing=dict(prepare_seconds=0.,EOS_seconds=0.,response_seconds=0.,spectral_seconds=0.);started=time.perf_counter();peak=0
    packets=[];eq=[];references={2:[],4:[]};guess=None;T=group[0]['T']
    with raw.open('x') as journal,h5py.File(popfile,'x') as pop:
        N=len(group);nm=len(model.model.states)
        pop.create_dataset('metadata',data=np.frombuffer(json.dumps(dict(format='map.opacity.raw_equilibrium_shard.v1',status='raw_not_opacity_table',identity=identity)).encode(),dtype='u1'))
        pop.create_dataset('state_id',data=np.array([s['state_id'] for s in group],dtype='<i8'))
        density=pop.create_dataset('rho',(N,),dtype='<f8');temperature=pop.create_dataset('T',(N,),dtype='<f8')
        ne_data=pop.create_dataset('ne',(N,),dtype='<f8');n_data=pop.create_dataset('resolved_n',(N,nm),dtype='<f8',chunks=(1,nm),compression='gzip',shuffle=True,fillvalue=np.nan)
        u_data=pop.create_dataset('stationary_u',(N,8),dtype='<f8');solved=pop.create_dataset('solved',(N,),dtype='u1')
        for order in (2,4):
            guard();t0=time.perf_counter();spectrum=BatchedDerivativeSpectrum(model,T,order);timing['prepare_seconds']+=time.perf_counter()-t0;peak=max(peak,spectrum.memory_bytes);guard()
            if order==2:
                for sid,state in enumerate(group):
                    guard();t0=time.perf_counter();q=model.equilibrium(state['rho'],T,guess);guess=q['stationary_u'];timing['EOS_seconds']+=time.perf_counter()-t0
                    t0=time.perf_counter();packets.append(response_packet(spectrum,state['rho'],q));timing['response_seconds']+=time.perf_counter()-t0
                    density[sid]=state['rho'];temperature[sid]=T;ne_data[sid]=q['ne'];n_data[sid,:]=q['_n'];u_data[sid,:]=q['stationary_u'];solved[sid]=1
                    eq.append({k:q[k] for k in ['rho','T','ne','iterations','initialization','stationary_u','element_residual','charge_residual','moment_residual','chemical_macro_reaction_residual']})
                    pop.flush();progress(dict(T=T,order=order,equilibrium_completed=sid+1,spectral_completed=0))
            for start in range(0,len(group),4):
                guard();chunk=packets[start:start+4];t0=time.perf_counter();fine=spectrum.evaluate_packets(chunk);coarse=spectrum.evaluate_packets([coarse_packet(p) for p in chunk],False);timing['spectral_seconds']+=time.perf_counter()-t0
                references[order].extend([dict(fine=f,coarse_forcing=dict(means=c['means'],log_derivatives=c['log_derivatives'])) for f,c in zip(fine,coarse)])
                progress(dict(T=T,order=order,equilibrium_completed=len(eq),spectral_completed=min(start+4,len(group))))
            del spectrum;gc.collect()
        bad=[]
        for state,qraw,low,high in zip(group,eq,references[2],references[4]):
            d=np.asarray(high['fine']['log_derivatives']);dl=np.asarray(low['fine']['log_derivatives']);dc=np.asarray(high['coarse_forcing']['log_derivatives']);budget=np.maximum(1e-5,.001*abs(d))
            mean_change=max(abs(high['fine']['means'][m]/low['fine']['means'][m]-1) for m in ('planck','rosseland'))
            okay=bool(np.all(abs(d-dl)<=budget) and np.all(abs(d-dc)<=budget) and mean_change<=1e-4 and max(high['fine']['UV_envelope'].values())<=1e-3)
            row=dict(state=state,equilibrium=qraw,reference={'order2':low,'order4':high},controls=dict(reference_budget=budget.tolist(),spectral_mean_relative_change=mean_change,spectral_derivative_change=abs(d-dl).tolist(),forcing_derivative_change=abs(d-dc).tolist(),passed=okay))
            journal.write(json.dumps(row,allow_nan=False)+'\n')
            if not okay:bad.append(state['state_id'])
        journal.flush();pop.flush()
        if bad:raise ValueError('source/reference controls failed IDs '+str(bad))
    finalraw=base.with_suffix('.states.jsonl');finalpop=base.with_suffix('.populations.h5');os.replace(raw,finalraw);os.replace(popfile,finalpop)
    receipt=dict(status='complete',identity=identity,states=len(group),T=T,raw=finalraw.name,raw_sha256=sha256(finalraw),populations=finalpop.name,populations_sha256=sha256(finalpop),timing=timing,elapsed_seconds=time.perf_counter()-started,peak_basis_bytes=peak,process_peak_RSS_bytes=rss())
    atomic_json(base.with_suffix('.json'),receipt);return receipt

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--input-sha256',required=True);ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True)
    ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--reference-acceptance',type=Path,required=True);ap.add_argument('--output-directory',type=Path,required=True);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--first-batch-release',type=Path);ap.add_argument('--first-batch-release-sha256');args=ap.parse_args()
    if sha256(args.input)!=args.input_sha256 or sha256(args.authorization)!=args.authorization_sha256:raise ValueError('input/authorization SHA changed')
    auth=json.loads(args.authorization.read_text());case=json.loads(args.input.read_text())
    if auth['status']!='parent_authorized_global_c1_raw_collection' or auth['input_sha256']!=args.input_sha256 or auth['runner_sha256']!=sha256(__file__):raise ValueError('exact global runner/input not authorized')
    if auth['mixed_certifier_sha256']!=sha256(Path(__file__).with_name('c1_mixed_certify.py')):raise ValueError('mixed certifier changed')
    released=False
    if args.first_batch_release is not None:
        if sha256(args.first_batch_release)!=args.first_batch_release_sha256:raise ValueError('first-batch release SHA changed')
        release=json.loads(args.first_batch_release.read_text())
        if release['status']!='parent_accepted_first_c1_batch_continue' or release['authorization_sha256']!=args.authorization_sha256:raise ValueError('first batch not released')
        released=True
    limits=auth['limits'];states=case['states'];groups={}
    for s in states:groups.setdefault(s['key'][1],[]).append(s)
    if len(states)>limits['max_new_states'] or len(groups)>limits['max_distinct_T'] or limits['workers']!=1:raise ValueError('state/T/worker cap')
    for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        if os.environ.get(key)!='1':raise ValueError(key+' must equal1')
    accept=json.loads(args.reference_acceptance.read_text())
    if accept['status']!='parent_accepted_direct_derivative_reference':raise ValueError('reference not accepted')
    for field,name in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:
        if accept[field]!=sha256(Path(__file__).with_name(name)):raise ValueError('reference helper changed')
    for name,digest in auth['source_sha256'].items():
        if sha256(args.sources/name)!=digest:raise ValueError('source changed '+name)
    if sha256(SOLVER/'data/eos/generated/solar-potential-v3.h5')!=auth['eos_table_sha256']:raise ValueError('EOS changed')
    identity=dict(input_sha256=args.input_sha256,runner_sha256=sha256(__file__),authorization_sha256=args.authorization_sha256,reference_acceptance_sha256=sha256(args.reference_acceptance))
    out=args.output_directory;out.mkdir(parents=True,exist_ok=True);index=out/'index.json';started=time.perf_counter();completed=[];new_states=0;previous_elapsed=0.
    if index.exists() and not args.resume:raise ValueError('output exists; explicit resume required')
    if index.exists():
        previous=json.loads(index.read_text())
        if previous['identity']!=identity:raise ValueError('resume identity mismatch')
        previous_elapsed=previous['elapsed_seconds']
    elapsed=lambda:previous_elapsed+time.perf_counter()-started
    raw_rows={};certified={};protocol=json.loads((SOLVER/'data/opacity/c1-mixed-protocol-v1.json').read_text())
    if sha256(SOLVER/'data/opacity/c1-mixed-protocol-v1.json')!=case['identity']['protocol_sha256']:raise ValueError('mixed protocol changed')
    wanted={(n['i'],n['j']):required_keys(n) for n in case['nodes']}
    def early_mixed():
        for node in case['nodes']:
            key=(node['i'],node['j'])
            if key in certified or not wanted[key].issubset(raw_rows):continue
            report=certify(node,case,raw_rows,protocol);report['identity']=identity
            target=out/f'jet-{key[0]:03d}-{key[1]:03d}.json'
            if target.exists() and json.loads(target.read_text())!=report:raise ValueError('existing mixed certificate mismatch')
            atomic_json(target,report);certified[key]=report['certified']
            if not report['certified']:raise ValueError('mixed certification failed at node '+str(key))
    def guard():
        if elapsed()>limits['max_wall_seconds']:raise RuntimeError('wall cap')
        if rss()>limits['max_RSS_bytes']:raise RuntimeError('RSS cap')
        if sum(p.stat().st_size for p in out.iterdir() if p.is_file())>limits['max_disk_bytes']:raise RuntimeError('disk cap')
    def progress(current):atomic_json(index,dict(status='running',identity=identity,completed=completed,current=current,new_states=new_states,certified_nodes=len(certified),elapsed_seconds=elapsed(),process_peak_RSS_bytes=rss()))
    try:
        model=Continuum(args.sources)
        for gid,(key,group) in enumerate(sorted(groups.items(),key=lambda p:float.fromhex(p[0]))):
            group.sort(key=lambda s:s['x']);base=out/f'T{gid:04d}';receiptpath=base.with_suffix('.json');guard()
            if receiptpath.exists():
                if not args.resume:raise ValueError('existing shard without resume')
                receipt=validate_shard(receiptpath,group,identity)
            else:
                receipt=collect(model,group,base,identity,guard,progress);new_states+=len(group)
            for row in map(json.loads,(out/receipt['raw']).open()):raw_rows[tuple(row['state']['key'])]=row
            early_mixed()
            completed.append(dict(group=gid,key=key,receipt=receiptpath.name,receipt_sha256=sha256(receiptpath),states=receipt['states']));progress(dict(group=gid,complete=True));print('completed',gid+1,'/',len(groups),'states',sum(s['states'] for s in completed),flush=True)
            if gid+1>=auth['first_batch_T_groups'] and not released:
                atomic_json(index,dict(status='awaiting_parent_first_batch_review',identity=identity,completed=completed,new_states=new_states,certified_nodes=len(certified),elapsed_seconds=elapsed(),process_peak_RSS_bytes=rss()));return
        if len(certified)!=len(case['nodes']):raise ValueError('mixed certification coverage incomplete')
        atomic_json(index,dict(status='all_raw_states_and_mixed_jets_complete_not_opacity_table',identity=identity,completed=completed,new_states=new_states,certified_nodes=len(certified),elapsed_seconds=elapsed(),process_peak_RSS_bytes=rss()))
    except BaseException as error:
        atomic_json(index,dict(status='failed_raw_evidence_preserved',identity=identity,completed=completed,cause=repr(error),new_states=new_states,certified_nodes=len(certified),elapsed_seconds=elapsed(),process_peak_RSS_bytes=rss()));raise

if __name__=='__main__':main()
