#!/usr/bin/env python3
"""Bounded physical C0-forest prototype; never a production table.

The last completely evaluated mesh is retained on any resource limit. Numerical
failures remain failures, not physical masks. One exact T basis at a time;
source results cache by point, with all requested T/build counts recorded.
"""
import argparse,copy,gc,hashlib,json,time,resource,sys
from pathlib import Path
import h5py
import numpy as np
from c0_forest import Forest,PilotLimit
from continuum import Continuum,SOLVER
from batched_derivatives import BatchedDerivativeSpectrum,response_packet
from generate import eos_cell_valid
from sources import sha256


def pkey(point):return tuple(float(v).hex() for v in point)


def fraction(seed,key):
    digest=hashlib.sha256(json.dumps([seed,key],sort_keys=True).encode()).digest()
    return float(np.random.default_rng(int.from_bytes(digest[:8],'little')).uniform(.05,.95))


class Oracle:
    def __init__(self,model,limits,journal):
        self.model=model;self.limits=limits;self.journal=journal;self.started=time.perf_counter();self.cache={};self.Tset=set()
        self.builds=0;self.prepare_seconds=0.;self.EOS_seconds=0.;self.response_seconds=0.;self.spectral_seconds=0.;self.peak_basis_bytes=0
        with h5py.File(SOLVER/'data/eos/generated/solar-potential-v3.h5') as f:
            self.ex=np.array(f['logrho']);self.ey=np.array(f['logT']);self.ev=np.array(f['valid'])
    def guard(self):
        if time.perf_counter()-self.started>=self.limits['max_wall_seconds']:raise PilotLimit('physical oracle wall-clock cap reached')
    def ensure(self,points):
        points={pkey(p):tuple(map(float,p)) for p in points if pkey(p) not in self.cache}
        groups={}
        for key,point in points.items():groups.setdefault(key[1],[]).append((key,point))
        if len(self.Tset|set(groups))>self.limits['max_unique_T_basis']:
            raise PilotLimit('unique requested T-basis cap would be exceeded before publishing next mesh')
        for Tkey,rows in sorted(groups.items(),key=lambda item:float.fromhex(item[0])):
            self.guard();T=float(np.exp(float.fromhex(Tkey)));t0=time.perf_counter()
            spectrum=BatchedDerivativeSpectrum(self.model,T,4);self.prepare_seconds+=time.perf_counter()-t0
            self.Tset.add(Tkey);self.builds+=1;self.peak_basis_bytes=max(self.peak_basis_bytes,spectrum.memory_bytes)
            rows.sort(key=lambda r:r[1][0]);guess=None
            for start in range(0,len(rows),4):
                self.guard();batch=rows[start:start+4];packets=[]
                for key,point in batch:
                    rho=float(np.exp(point[0]));t0=time.perf_counter();q=self.model.equilibrium(rho,T,guess)
                    guess=q['stationary_u'];self.EOS_seconds+=time.perf_counter()-t0
                    t0=time.perf_counter();packets.append(response_packet(spectrum,rho,q));self.response_seconds+=time.perf_counter()-t0
                t0=time.perf_counter();reference=spectrum.evaluate_packets(packets);self.spectral_seconds+=time.perf_counter()-t0
                for (key,point),value in zip(batch,reference):
                    result=dict(point=list(point),logkappa=np.log([value['means']['planck'],value['means']['rosseland']]).tolist(),
                        log_derivatives=value['log_derivatives'],UV_envelope=value['UV_envelope'],
                        equilibrium_residuals=value['equilibrium_residuals'],KKT=value['KKT'],
                        response_h_halving_change=value['response_h_halving_change'])
                    budget=np.maximum(1e-5,.001*np.abs(value['log_derivatives']))
                    if np.any(np.array(value['response_h_halving_change'])>budget):raise RuntimeError('prototype direct response reference did not converge')
                    self.cache[key]=result;self.journal.write(json.dumps(result,allow_nan=False)+'\n')
                self.journal.flush()
            del spectrum;gc.collect()
    def stats(self):
        return dict(unique_T_basis_count=len(self.Tset),actual_T_basis_build_count=self.builds,
           cached_source_points=len(self.cache),prepare_seconds=self.prepare_seconds,EOS_seconds=self.EOS_seconds,
           response_seconds=self.response_seconds,spectral_seconds=self.spectral_seconds,peak_basis_bytes=self.peak_basis_bytes,
           elapsed_seconds=time.perf_counter()-self.started,
           process_peak_RSS_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)))


def leaf_samples(forest,index,seed):
    n=forest.nodes[index];x0,x1,y0,y1=forest.bounds(index);points=[forest.vertices[k] for k in forest.corner_keys(index)]
    for sample in range(4):
        a=.5 if sample==0 else fraction(seed,['x',n.i,n.j,n.level,n.ix,n.iy,sample])
        b=.5 if sample==0 else fraction(seed,['y',n.j,n.level,n.iy,sample])
        points.append(((1-a)*x0+a*x1,(1-b)*y0+b*y1))
    return points


def check_mesh(forest,oracle,seed):
    samples={leaf:leaf_samples(forest,leaf,seed) for leaf in forest.leaves}
    seams=forest.seam_points()
    for point,a,b in seams:samples[a].append(point);samples[b].append(point)
    oracle.ensure(p for points in samples.values() for p in points)
    direct={key:oracle.cache[pkey(xy)] for key,xy in forest.vertices.items()}
    values,constraints=forest.constrained_values(direct);C0=forest.c0_report(values)
    if not C0['passed']:raise RuntimeError('C0 seam check failed; cannot certify local representation')
    errors={};reasons={};neighbor_forced=set();seam_owner={}
    for _,_,a,b,_,_ in forest.neighbors():
        if forest.nodes[a[2]].level!=forest.nodes[b[2]].level:
            coarse=a[2] if forest.nodes[a[2]].level<forest.nodes[b[2]].level else b[2]
            for leaf in (a[2],b[2]):seam_owner.setdefault(leaf,set()).add(coarse)
    for leaf,points in samples.items():
        error=0.;mean_max=0.;Dmax=0.;source_flags=0;worst=None
        bounds=forest.bounds(leaf)
        if not eos_cell_valid(*bounds,oracle.ex,oracle.ey,oracle.ev):source_flags|=1
        for point in points:
            ref=oracle.cache[pkey(point)];actual=np.asarray(ref['logkappa']);Dactual=np.asarray(ref['log_derivatives'])
            value,D=forest.evaluate_leaf(leaf,*point,values);mean=np.abs(np.expm1(value-actual));de=abs(D-Dactual);budget=.01*np.maximum(abs(Dactual),.1)
            ratio=max(float(np.max(mean)/1e-3),float(np.max(de/budget)))
            if ratio>error:error=ratio;worst=dict(point=list(point),mean_relative_error=mean.tolist(),derivative_absolute_error=de.tolist(),derivative_budget=budget.tolist())
            mean_max=max(mean_max,float(np.max(mean)));Dmax=max(Dmax,float(np.max(de)))
            if max(ref['UV_envelope'].values())>1e-3:source_flags|=8
        errors[leaf]=dict(maximum_budget_ratio=error,maximum_mean_relative_error=mean_max,maximum_derivative_absolute_error=Dmax,worst=worst)
        reasons[leaf]=source_flags
        if source_flags==0 and error>1:neighbor_forced.update(seam_owner.get(leaf,()))
    failed={leaf for leaf in forest.leaves if reasons[leaf]==0 and errors[leaf]['maximum_budget_ratio']>1}
    return dict(values=values,direct=direct,constraints=constraints,C0=C0,errors=errors,reasons=reasons,
                failed=failed,neighbor_forced=neighbor_forced)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--cases',type=Path,required=True);ap.add_argument('--reference-acceptance',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--receipt',type=Path,required=True)
    args=ap.parse_args();case=json.loads(args.cases.read_text());accept=json.loads(args.reference_acceptance.read_text())
    if case['status']!='parent_authorized_prototype_only' or accept['status']!='parent_accepted_direct_derivative_reference':raise ValueError('prototype/reference authorization required')
    for field,file in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:
        if accept[field]!=sha256(Path(__file__).with_name(file)):raise ValueError('accepted direct-reference identity changed')
    if args.output.exists() or args.receipt.exists() or args.receipt.with_suffix('.points.jsonl').exists():raise ValueError('new immutable pilot paths required')
    limits=case['limits']
    if limits['max_leaves']>10000 or limits['max_depth']>12:raise ValueError('parent small-pilot caps exceeded')
    forest=Forest(case['logrho'],case['logT']);args.receipt.parent.mkdir(parents=True,exist_ok=True)
    history=[];last=None;stop_reason=None;model=Continuum(args.sources)
    raw=args.receipt.with_suffix('.points.jsonl')
    with raw.open('x') as journal:
        oracle=Oracle(model,limits,journal)
        for iteration in range(limits['max_iterations']):
            try:
                oracle.guard();check=check_mesh(forest,oracle,case['seed'])
                last=(copy.deepcopy(forest),check)
                row=dict(iteration=iteration,leaves=len(forest.leaves),nodes=len(forest.nodes),
                    constraints=len(check['constraints']),balance_splits=forest.balance_splits,error_splits=forest.error_splits,
                    physical_excluded_leaves=sum(v!=0 for v in check['reasons'].values()),failed_leaves=len(check['failed']),
                    maximum_budget_ratio=max(v['maximum_budget_ratio'] for v in check['errors'].values()),
                    maximum_mean_relative_error=max(v['maximum_mean_relative_error'] for v in check['errors'].values()),
                    maximum_derivative_absolute_error=max(v['maximum_derivative_absolute_error'] for v in check['errors'].values()),
                    maximum_C0_log_difference=check['C0']['maximum_log_value_difference'],max_depth=max(n.level for n in forest.nodes),
                    **oracle.stats())
                history.append(row);args.receipt.write_text(json.dumps(dict(status='prototype_running_not_production',history=history),indent=2)+'\n')
                print(json.dumps(row),flush=True)
                if not check['failed']:stop_reason='all_prototype_samples_passed_pending_production_reference_qualification';break
                mark=check['failed']|check['neighbor_forced'];forest.split(mark,limits['max_leaves'],limits['max_depth']);forest.balance(limits['max_leaves'],limits['max_depth'])
            except PilotLimit as limit:
                stop_reason=str(limit);break
        else:stop_reason='iteration cap reached with unresolved numerical failures'
        stats=oracle.stats()
    if last is None:raise RuntimeError('pilot stopped before one complete evaluated mesh; raw source points retained')
    forest,check=last
    metadata=dict(identity=case['identity'],source_ledger=case['source_sha256'],model='same_frozen_HHe_continuum',
       prototype_case_sha256=sha256(args.cases),direct_reference_acceptance_sha256=sha256(args.reference_acceptance),
       pilot_stop_reason=stop_reason,unresolved_numerical_leaf_count=len(check['failed']),
       reference_precision='accepted order4/KKT h,h2 prototype; full production spectral checks not claimed')
    forest.write_hdf5(args.output,check['values'],check['direct'],check['constraints'],metadata,check['reasons'])
    report=dict(status='prototype_only_unqualified' if check['failed'] else 'prototype_samples_passed_not_production_accepted',
       stop_reason=stop_reason,table_sha256=sha256(args.output),case_sha256=sha256(args.cases),raw_points=str(raw),raw_points_sha256=sha256(raw),
       source_oracle_stats=stats,history=history,final_leaf_errors=check['errors'],failed_leaves=sorted(check['failed']),
       final_constraints=len(check['constraints']),balance_splits=forest.balance_splits,
       C0_maximum_log_difference=check['C0']['maximum_log_value_difference'],C0_seam_sample_count=check['C0']['seam_sample_count'])
    args.receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('pilot complete '+str(args.receipt),flush=True)


if __name__=='__main__':main()
