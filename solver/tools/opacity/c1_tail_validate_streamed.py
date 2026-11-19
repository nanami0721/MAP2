#!/usr/bin/env python3
"""Bounded streamed tails, exact original GL grid, immutable external cache.

No equilibrium solve or KKT response is called. A complete reviewed raw
collection and a new exact-code authorization are prerequisites.
"""
import argparse,gc,hashlib,json,math,os,time
from pathlib import Path
import h5py
import numpy as np
from continuum import Continuum,SOLVER,KB,EV
from prepared import PreparedSpectrum
from direct_derivatives import DerivativeSpectrum
from c1_collect_states import atomic_json,rss
from c1_tail_bounds import LOW,HIGH,source_envelope,bound_state
from sources import sha256

ROOT=SOLVER.parent

from c1_tail_validate import TailModel,FixedKnotsModel,contractions


def grid_digest(values):return hashlib.sha256(np.asarray(values,dtype='<f8').tobytes()).hexdigest()


def cached_rows(directory,group,selected,identity):
    rp=directory/group['receipt']
    if sha256(rp)!=group['receipt_sha256']:raise ValueError('external cached tail receipt changed')
    receipt=json.loads(rp.read_text());sp=rp.with_suffix('.states.jsonl')
    if receipt['status']!='pass' or receipt['identity']!=identity or sha256(sp)!=receipt['states_sha256']:raise ValueError('external cached tail evidence invalid')
    with sp.open() as journal:rows=[json.loads(line) for line in journal]
    if len(rows)!=len(selected) or {tuple(r['key']) for r in rows}!=selected or not all(r['passed'] for r in rows):raise ValueError('external tail point coverage/control mismatch')
    return rp,receipt,rows




class TailProgress:
    """Fast per-batch resource checks; synchronized disk checks and bounded journaling."""
    def __init__(self,limits,elapsed,peak_rss,disk_bytes,write_checkpoint,interval=1.):
        self.limits=limits;self.elapsed=elapsed;self.peak_rss=peak_rss;self.disk_measure=disk_bytes;self.writer=write_checkpoint;self.interval=interval
        self.last_checkpoint=-float('inf');self.accounted_disk_bytes=None
        self.counts=dict(resource_checks=0,disk_scans=0,checkpoint_calls=0,checkpoint_write_attempts=0,checkpoint_writes=0,checkpoint_throttled=0,known_index_growth_checks=0)
    def scan_disk(self,allow_exceeded=False):
        self.counts['disk_scans']+=1;self.accounted_disk_bytes=self.disk_measure()
        if not allow_exceeded and self.accounted_disk_bytes>self.limits['max_disk_bytes']:raise RuntimeError('tail disk cap')
    def guard(self,sync_disk=False):
        self.counts['resource_checks']+=1
        if self.elapsed()>self.limits['max_wall_seconds']:raise RuntimeError('tail cumulative wall cap')
        if self.peak_rss()>self.limits['max_RSS_bytes']:raise RuntimeError('tail RSS cap')
        if sync_disk:self.scan_disk()
    def reserve_index_write(self,new_bytes,old_bytes,old_tmp_bytes,allow_failure=False):
        # Between synchronized shard writes only this atomic index changes.
        # Account its temporary peak without scanning the entire directory.
        if self.accounted_disk_bytes is None:self.scan_disk(allow_exceeded=allow_failure)
        peak=self.accounted_disk_bytes+max(0,new_bytes-old_tmp_bytes)
        if not allow_failure and peak>self.limits['max_disk_bytes']:raise RuntimeError('tail disk cap during atomic checkpoint')
        return new_bytes-old_bytes-old_tmp_bytes
    def checkpoint(self,status,current=None,cause=None,force=False):
        self.counts['checkpoint_calls']+=1;now=self.elapsed()
        forced=force or status!='running_finite_cutoff_tails'
        if not forced and now-self.last_checkpoint<self.interval:
            self.counts['checkpoint_throttled']+=1;return False
        self.counts['checkpoint_write_attempts']+=1;self.counts['known_index_growth_checks']+=1
        statistics=dict(self.counts);statistics['checkpoint_writes']+=1
        self.writer(status,current,cause,statistics)
        self.counts['checkpoint_writes']+=1;self.last_checkpoint=now;return True


def validate_provenance_modes(case,auth,args):
    """Reject omitted or unauthorized provenance modes before any source work."""
    comparison_declared=any(name in contract for contract in (case,auth)
                            for name in ('original_tail_comparison_keys','compare_original_pilot_index_sha256'))
    comparison_requested=(args.compare_original_pilot_directory is not None or
                          args.compare_original_pilot_index_sha256 is not None)
    if comparison_declared != comparison_requested:
        raise ValueError('original pilot comparison mode must be explicitly authorized and supplied')
    if comparison_declared:
        if (args.compare_original_pilot_directory is None or
            args.compare_original_pilot_index_sha256 is None or
            not auth.get('compare_original_pilot_index_sha256') or
            not auth.get('compare_original_pilot_input_sha256') or
            not case.get('original_tail_comparison_keys')):
            raise ValueError('original pilot comparison contract/arguments incomplete')
    cache_declared=('external_cache_index_sha256' in auth or
                    'external_cache_runner_sha256' in auth)
    cache_requested=(args.cache_directory is not None or args.cache_index_sha256 is not None)
    if cache_declared != cache_requested:
        raise ValueError('external cache mode must be explicitly authorized and supplied')
    if cache_declared:
        if (args.cache_directory is None or args.cache_index_sha256 is None or
            not auth.get('external_cache_index_sha256') or
            not auth.get('external_cache_runner_sha256')):
            raise ValueError('external cache contract/arguments incomplete')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--input-sha256',required=True)
    ap.add_argument('--raw-directory',type=Path,required=True);ap.add_argument('--raw-index-sha256',required=True)
    ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True)
    ap.add_argument('--reference-acceptance',type=Path,required=True);ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--output-directory',type=Path,required=True);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--cache-directory',type=Path);ap.add_argument('--cache-index-sha256')
    ap.add_argument('--tail-chunk-intervals',type=int,default=32768)
    ap.add_argument('--compare-original-pilot-directory',type=Path);ap.add_argument('--compare-original-pilot-index-sha256');args=ap.parse_args()
    paths=[(args.input,args.input_sha256),(args.authorization,args.authorization_sha256),(args.raw_directory/'index.json',args.raw_index_sha256)]
    for p,d in paths:
        if sha256(p)!=d:raise ValueError('frozen input changed '+str(p))
    case=json.loads(args.input.read_text());auth=json.loads(args.authorization.read_text());rawindex=json.loads((args.raw_directory/'index.json').read_text())
    validate_provenance_modes(case,auth,args)
    if rawindex['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table':raise ValueError('large raw job incomplete; no concurrent tail integration allowed')
    if auth['status']!='parent_authorized_c1_cutoff_tails_streamed' or auth['input_sha256']!=args.input_sha256 or auth['raw_index_sha256']!=args.raw_index_sha256:raise ValueError('tail run not separately released')
    if not 1<=args.tail_chunk_intervals<=32768 or auth['tail_chunk_intervals']!=args.tail_chunk_intervals:raise ValueError('tail chunk cap not exactly authorized')
    if auth['runner_sha256']!=sha256(__file__) or auth['bounds_helper_sha256']!=sha256(Path(__file__).with_name('c1_tail_bounds.py')):raise ValueError('tail code changed')
    for pin in auth['generator_dependencies']:
        path=Path(pin['path'])
        if path.is_absolute() or '..' in path.parts or sha256(ROOT/path)!=pin['sha256']:raise ValueError('frozen generator dependency changed')
    if sha256(args.reference_acceptance)!=rawindex['identity']['reference_acceptance_sha256']:raise ValueError('raw reference identity changed')
    accepted=json.loads(args.reference_acceptance.read_text())
    if accepted['status']!='parent_accepted_direct_derivative_reference' or sha256(Path(__file__).with_name('direct_derivatives.py'))!=accepted['derivative_helper_sha256']:raise ValueError('accepted coefficient helper changed')
    for name,digest in auth['source_sha256'].items():
        if sha256(args.sources/name)!=digest:raise ValueError('source data changed')
    if sha256(SOLVER/'data/eos/generated/solar-potential-v3.h5')!=auth['eos_table_sha256']:raise ValueError('EOS identity changed')
    for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        if os.environ.get(key)!='1':raise ValueError(key+' must equal1')
    if case['baseline_x']!=[1e-8,100] or case['extended_x']!=[1e-10,150] or case['mean_cutoff_budget']!=1e-4 or case['tail_quadrature_control']!=1e-6:raise ValueError('frozen cutoff definition changed')
    if case['monolithic_chunk_intervals']!=32768:raise ValueError('full-grid streaming chunk changed')
    cache_groups={};cache_identity=None;cache_pin=None
    if args.cache_directory is not None:
        cp=args.cache_directory/'index.json'
        if sha256(cp)!=args.cache_index_sha256 or args.cache_index_sha256!=auth['external_cache_index_sha256']:raise ValueError('external cache index not frozen')
        cache=json.loads(cp.read_text());cache_identity=cache['identity']
        if cache_identity['input_sha256']!=args.input_sha256 or cache_identity['raw_index_sha256']!=args.raw_index_sha256 or cache_identity['bounds_helper_sha256']!=auth['bounds_helper_sha256'] or cache_identity['runner_sha256']!=auth['external_cache_runner_sha256']:raise ValueError('external tail cache physical/input/method provenance mismatch')
        cache_groups={g['T_key']:g for g in cache['completed']};cache_pin=dict(path=str(cp.resolve()),sha256=args.cache_index_sha256)
    original={};original_pin=None
    if args.compare_original_pilot_directory is not None:
        cp=args.compare_original_pilot_directory/'index.json'
        if sha256(cp)!=args.compare_original_pilot_index_sha256 or args.compare_original_pilot_index_sha256!=auth['compare_original_pilot_index_sha256']:raise ValueError('original pilot comparison not frozen')
        old=json.loads(cp.read_text())
        if old['status']!='all_finite_cutoff_tail_checks_passed_not_production_acceptance' or old['identity']['input_sha256']!=auth['compare_original_pilot_input_sha256'] or old['identity']['raw_index_sha256']!=args.raw_index_sha256 or old['identity']['bounds_helper_sha256']!=auth['bounds_helper_sha256']:raise ValueError('original pilot provenance mismatch')
        for g in old['completed']:
            rp=args.compare_original_pilot_directory/g['receipt'];rec=json.loads(rp.read_text());selected={tuple(k) for k in rec['keys']};_,_,records=cached_rows(args.compare_original_pilot_directory,g,selected,old['identity'])
            original.update((tuple(row['key']),row) for row in records)
        original_pin=dict(path=str(cp.resolve()),sha256=args.compare_original_pilot_index_sha256)
    keys=[tuple(k) for k in case['state_keys']];wanted=set(keys);monolithic_keys={tuple(k) for k in case['separate_monolithic_same_backend_keys']}
    if len(wanted)!=len(keys) or not monolithic_keys<=wanted:raise ValueError('duplicate or nontraining full-check point')
    if args.compare_original_pilot_directory is not None and (set(original)!={tuple(k) for k in case['original_tail_comparison_keys']} or not set(original)<=wanted):raise ValueError('original comparison must cover exactly the declared old-point subset')
    byT={}
    for key in keys:byT.setdefault(key[1],set()).add(key)
    limits=auth['limits']
    if len(keys)>limits['max_states'] or len(byT)>limits['max_distinct_T'] or limits['workers']!=1:raise ValueError('tail state/T/worker cap')
    if len(monolithic_keys)>limits['max_full_extended_checks']:raise ValueError('separate full-extension check cap')
    identity=dict(input_sha256=args.input_sha256,raw_index_sha256=args.raw_index_sha256,authorization_sha256=args.authorization_sha256,runner_sha256=sha256(__file__),bounds_helper_sha256=auth['bounds_helper_sha256'],external_cache_index=cache_pin,original_pilot_comparison_index=original_pin,tail_chunk_intervals=args.tail_chunk_intervals)
    out=args.output_directory;out.mkdir(parents=True,exist_ok=True);indexpath=out/'index.json';started=time.perf_counter();prior=0.;completed=[];new_basis=0;timing=dict(prepare_seconds=0.,contraction_seconds=0.,envelope_seconds=0.,population_read_seconds=0.,separate_monolithic_seconds=0.)
    if indexpath.exists():
        if not args.resume:raise ValueError('tail output exists; explicit resume required')
        previous=json.loads(indexpath.read_text())
        if previous['identity']!=identity:raise ValueError('tail resume identity mismatch')
        prior=previous['elapsed_seconds']
    elapsed=lambda:prior+time.perf_counter()-started
    def write_checkpoint(status,current,cause,statistics):
        payload=dict(status=status,identity=identity,completed=completed,current=current,cause=cause,elapsed_seconds=elapsed(),process_peak_RSS_bytes=rss(),new_basis_builds_this_execution=new_basis,timing_this_execution=timing,new_equilibrium_solves=0,new_KKT_responses=0,generator_dependencies=auth['generator_dependencies'],generation=auth.get('generation'),bookkeeping=statistics,progress_checkpoint_min_interval_seconds=1.)
        encoded=json.dumps(payload,indent=2,allow_nan=False)+'\n';size=len(encoded.encode());tmp=indexpath.with_suffix(indexpath.suffix+'.tmp')
        old_size=indexpath.stat().st_size if indexpath.exists() else 0;old_tmp=tmp.stat().st_size if tmp.exists() else 0
        delta=ledger.reserve_index_write(size,old_size,old_tmp,allow_failure=status=='finite_cutoff_failed_raw_evidence_preserved')
        tmp.write_text(encoded);os.replace(tmp,indexpath);ledger.accounted_disk_bytes+=delta
    ledger=TailProgress(limits,elapsed,rss,lambda:sum(p.stat().st_size for p in out.iterdir() if p.is_file()),write_checkpoint)
    guard=ledger.guard;checkpoint=ledger.checkpoint
    try:
        model=Continuum(args.sources);proxy=TailModel(model);groups={g['key']:g for g in rawindex['completed']}
        for gid,(Tkey,selected) in enumerate(sorted(byT.items(),key=lambda z:float.fromhex(z[0]))):
            guard(sync_disk=True);stem=out/f'T{gid:04d}';receiptpath=stem.with_suffix('.json');statepath=stem.with_suffix('.states.jsonl')
            if Tkey in cache_groups:
                rp,receipt,_=cached_rows(args.cache_directory,cache_groups[Tkey],selected,cache_identity)
                completed.append(dict(T_key=Tkey,receipt=str(rp.resolve()),receipt_sha256=sha256(rp),states=receipt['states'],provenance='external_cached_unchanged',original_identity=cache_identity,original_index=cache_pin))
                checkpoint('running_finite_cutoff_tails',dict(T_group=gid,external_cache_reused=True),force=True);continue
            if receiptpath.exists():
                if not args.resume:raise ValueError('existing tail group without resume')
                receipt=json.loads(receiptpath.read_text())
                if receipt['status']!='pass' or receipt['identity']!=identity or sha256(statepath)!=receipt['states_sha256'] or {tuple(k) for k in receipt['keys']}!=selected:raise ValueError('tail resume shard changed')
            else:
                if statepath.exists() or statepath.with_suffix('.jsonl.partial').exists():raise ValueError('partial tail evidence preserved; explicit quarantine required')
                g=groups[Tkey];rawreceipt=args.raw_directory/g['receipt']
                if sha256(rawreceipt)!=g['receipt_sha256']:raise ValueError('raw group receipt changed')
                rr=json.loads(rawreceipt.read_text())
                if rr['status']!='complete' or rr['identity']!=rawindex['identity']:raise ValueError('raw source group incomplete/identity mismatch')
                for kind in ('raw','populations'):
                    if sha256(args.raw_directory/rr[kind])!=rr[kind+'_sha256']:raise ValueError('raw source shard changed')
                rows=[json.loads(l) for l in (args.raw_directory/rr['raw']).open()];positions=[i for i,row in enumerate(rows) if tuple(row['state']['key']) in selected]
                if len(positions)!=len(selected):raise ValueError('tail point absent from frozen raw group')
                T=rows[positions[0]]['state']['T'];coefficients=[];chosen=[];t0=time.perf_counter()
                with h5py.File(args.raw_directory/rr['populations']) as pop:
                    for pos in positions:
                        row=rows[pos]
                        if not row['controls']['passed'] or not pop['solved'][pos] or int(pop['state_id'][pos])!=row['state']['state_id']:raise ValueError('raw population/reference status invalid')
                        if pop['rho'][pos]!=row['state']['rho'] or pop['T'][pos]!=T:raise ValueError('raw population coordinate mismatch')
                        q={'_n':pop['resolved_n'][pos,:],'ne':float(pop['ne'][pos])};duck=type('CoefficientContext',(),{'model':model,'T':T})()
                        c=DerivativeSpectrum.coefficients(duck,row['state']['rho'],q)
                        if not np.all(np.isfinite(c)) or np.any(c<0):raise ValueError('saved physical coefficients invalid')
                        coefficients.append(c);chosen.append(row)
                timing['population_read_seconds']+=time.perf_counter()-t0;coefficients=np.asarray(coefficients);tail={band:{order:[] for order in (2,4)} for band in ('low','high')}
                minimum_threshold=min([b for _,_,_,b,_ in model.transitions]+[model.model.data['Hminus']['electron_affinity_eV']])
                if LOW[1]*T*KB/EV>=minimum_threshold:raise ValueError('low tail has a bound-free threshold; envelope assumption invalid')
                maximum_energy=HIGH[1]*T*KB/EV
                hm_coverage=model.hm.energy[-1]-model.hm.threshold+model.model.data['Hminus']['electron_affinity_eV']
                if maximum_energy>min(model.maximum_covered_energy,hm_coverage):raise ValueError('extended photons outside complete source coverage')
                t0=time.perf_counter();envelope=source_envelope(model,T);timing['envelope_seconds']+=time.perf_counter()-t0
                grid_proofs={}
                for band,bounds in [('low',LOW),('high',HIGH)]:
                    edges=proxy.knots(T,bounds[0],bounds[1]);grid_proofs[band]={}
                    for order in (2,4):
                        # A single original TailModel grid; split storage only.
                        gl,gw=np.polynomial.legendre.leggauss(order);middle=(edges[:-1]+edges[1:])/2;half=np.diff(edges)/2
                        expected_nodes=(middle[:,None]+half[:,None]*gl).ravel();expected_weights=(half[:,None]*gw).ravel()
                        expected_x_sha=grid_digest(expected_nodes);expected_w_sha=grid_digest(expected_weights);del expected_nodes,expected_weights,middle,half
                        xhasher=hashlib.sha256();whasher=hashlib.sha256();pieces=[[] for _ in chosen];chunks=0
                        for edge_start in range(0,len(edges)-1,args.tail_chunk_intervals):
                            guard();sub=edges[edge_start:min(edge_start+args.tail_chunk_intervals,len(edges)-1)+1];context=FixedKnotsModel(model,sub)
                            t0=time.perf_counter();spectrum=PreparedSpectrum(context,T,order,xmin=float(sub[0]),xmax=float(sub[-1]));timing['prepare_seconds']+=time.perf_counter()-t0;new_basis+=1;chunks+=1;guard()
                            xhasher.update(np.asarray(spectrum.x,dtype='<f8').tobytes());whasher.update(np.asarray(spectrum.w,dtype='<f8').tobytes())
                            for start in range(0,len(chosen),4):
                                guard();t0=time.perf_counter();values=contractions(spectrum,coefficients[start:start+4]);timing['contraction_seconds']+=time.perf_counter()-t0
                                for offset,value in enumerate(values):pieces[start+offset].append(value)
                                checkpoint('running_finite_cutoff_tails',dict(T_group=gid,T=T,band=band,order=order,chunk=chunks,states_done=min(start+4,len(chosen))))
                            del spectrum;gc.collect()
                        if xhasher.hexdigest()!=expected_x_sha or whasher.hexdigest()!=expected_w_sha:raise ValueError('streamed tail changed original GL nodes/weights')
                        tail[band][order]=[(math.fsum(p[0] for p in values),math.fsum(p[1] for p in values)) for values in pieces]
                        grid_proofs[band][str(order)]=dict(original_knot_sha256=grid_digest(edges),expected_GL_node_sha256=expected_x_sha,actual_GL_node_sha256=xhasher.hexdigest(),expected_GL_weight_sha256=expected_w_sha,actual_GL_weight_sha256=whasher.hexdigest(),intervals=len(edges)-1,GL_order=order,chunks=chunks,chunk_intervals_cap=args.tail_chunk_intervals,GL_nodes_weights_bitwise_identical=True)
                full={};full_positions=[i for i,row in enumerate(chosen) if tuple(row['state']['key']) in monolithic_keys];full_grid_intervals=0
                if full_positions:
                    # One original full-grid knot set; only its storage is
                    # streamed. Each accepted GL node/weight is unchanged.
                    edges=model.knots(T,1e-10,150);full_grid_intervals=len(edges)-1
                    for order in (2,4):
                        guard();t0=time.perf_counter();pieces={k:[] for k in full_positions}
                        for edge_start in range(0,len(edges)-1,32768):
                            guard();sub=edges[edge_start:min(edge_start+32768,len(edges)-1)+1];context=FixedKnotsModel(model,sub)
                            spectrum=PreparedSpectrum(context,T,order,xmin=float(sub[0]),xmax=float(sub[-1]));new_basis+=1;guard()
                            for start in range(0,len(full_positions),4):
                                guard();ids=full_positions[start:start+4];vals=contractions(spectrum,coefficients[ids,:])
                                for k,pair in zip(ids,vals):pieces[k].append(pair)
                            del spectrum;gc.collect()
                        for k,parts in pieces.items():full[(k,order)]=np.array([math.fsum(p[0] for p in parts),1/math.fsum(p[1] for p in parts)])
                        timing['separate_monolithic_seconds']+=time.perf_counter()-t0
                outputs=[];bad=[]
                for k,row in enumerate(chosen):
                    base=row['reference']['order4']['fine']['means'];P0=base['planck'];R0=base['rosseland'];p2=sum(tail[b][2][k][0] for b in ('low','high'));p4=sum(tail[b][4][k][0] for b in ('low','high'));i2=sum(tail[b][2][k][1] for b in ('low','high'));i4=sum(tail[b][4][k][1] for b in ('low','high'));q=R0*i4
                    rel=np.array([p4/P0,q/(1+q)]);control=np.array([abs(p4-p2)/P0,R0*abs(i4-i2)]);bound=bound_state(coefficients[k],envelope,P0,R0)
                    envelope_ok=p4<=bound['deltaP_upper']*(1+1e-8) and i4<=bound['deltaI_upper']*(1+1e-8)
                    fullcheck=None;full_ok=True
                    if (k,4) in full:
                        added=np.array([P0+p4,R0/(1+q)]);mono=abs(full[(k,4)]/added-1);monoquad=abs(full[(k,4)]/full[(k,2)]-1);full_ok=bool(np.all(mono<=1e-4) and np.all(monoquad<=1e-4));fullcheck=dict(order2=full[(k,2)].tolist(),order4=full[(k,4)].tolist(),relative_to_tail_addition=mono.tolist(),quadrature_relative_change=monoquad.tolist(),backend='Same PreparedSpectrum/contractions; original full-grid nodes streamed without changing quadrature',full_grid_intervals=full_grid_intervals,maximum_chunk_intervals=32768,passed=full_ok)
                    okay=bool(np.all(rel<=1e-4) and np.all(control<=1e-6) and bound['planck_relative_upper']<=1e-4 and bound['rosseland_relative_upper']<=1e-4 and envelope_ok and full_ok)
                    output=dict(key=row['state']['key'],state_id=row['state']['state_id'],rho=row['state']['rho'],T=T,baseline_means=base,tail_integrals={b:{str(o):dict(deltaP=tail[b][o][k][0],deltaI=tail[b][o][k][1]) for o in (2,4)} for b in ('low','high')},relative_cutoff_change=rel.tolist(),tail_quadrature_control=control.tolist(),source_envelope=bound,integrals_below_envelope=bool(envelope_ok),separate_monolithic_same_backend=fullcheck,passed=okay);outputs.append(output)
                    if original and tuple(output['key']) in original:
                        old=original[tuple(output['key'])]
                        comparisons=[]
                        for band in ('low','high'):
                            for order in ('2','4'):
                                for field in ('deltaP','deltaI'):
                                    before=old['tail_integrals'][band][order][field];after=output['tail_integrals'][band][order][field]
                                    relative=abs(after-before)/abs(before) if before!=0 else (0. if after==0 else float('inf'))
                                    normalized=abs(after-before)/P0 if field=='deltaP' else R0*abs(after-before)
                                    comparisons.append(dict(band=band,order=int(order),integral=field,original=before,streamed=after,relative_difference=relative,baseline_normalized_absolute_difference=normalized,passed=bool(relative<=1e-11 and normalized<=1e-12)))
                        output['streamed_vs_original_tail_integrals']=comparisons
                        output['passed']=bool(output['passed'] and all(c['passed'] for c in comparisons))
                    elif original:
                        output['streamed_vs_original_tail_integrals']=dict(status='not_available_new_stress_point',reason='Original high-memory run stopped before this T group; no old integral is fabricated or rerun.')
                    if not output['passed']:bad.append(output['key'])
                partial=statepath.with_suffix('.jsonl.partial')
                with partial.open('x') as journal:
                    for row in outputs:journal.write(json.dumps(row,allow_nan=False)+'\n')
                os.replace(partial,statepath);guard(sync_disk=True);receipt=dict(status='pass' if not bad else 'fail',identity=identity,keys=[row['key'] for row in outputs],states=len(outputs),states_sha256=sha256(statepath),source_raw_receipt_sha256=g['receipt_sha256'],source_envelope=envelope,tail_quadrature_grid_proofs=grid_proofs,failed_keys=bad,separate_monolithic_same_backend_checks=len(full_positions),maximum_relative_cutoff_change=np.max([row['relative_cutoff_change'] for row in outputs],axis=0).tolist(),maximum_tail_quadrature_control=np.max([row['tail_quadrature_control'] for row in outputs],axis=0).tolist())
                atomic_json(receiptpath,receipt);guard(sync_disk=True)
                if bad:raise ValueError('finite-cutoff source/control failure at keys '+str(bad))
            completed.append(dict(T_key=Tkey,receipt=receiptpath.name,receipt_sha256=sha256(receiptpath),states=receipt['states']));checkpoint('running_finite_cutoff_tails',dict(T_group=gid,complete=True),force=True);print('tail group',gid+1,'/',len(byT),'states',sum(g['states'] for g in completed),flush=True)
        if sum(g['states'] for g in completed)!=len(wanted):raise ValueError('tail coverage incomplete')
        guard(sync_disk=True)
        checkpoint('all_finite_cutoff_tail_checks_passed_not_production_acceptance',force=True)
    except BaseException as error:
        checkpoint('finite_cutoff_failed_raw_evidence_preserved',cause=repr(error),force=True);raise

if __name__=='__main__':main()
