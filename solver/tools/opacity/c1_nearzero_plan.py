#!/usr/bin/env python3
"""Read-only all-cell derivative screening and bounded-slice target proposals.

Uses the parent's existing independent polynomial helper. Plans compare cost
and coverage; they are not a physical error certificate or a source release.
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
import numpy as np
sys.path.insert(0,str(ROOT/'scripts'))
from opacity_reference import OpacityReference
from c1_final_fresh_plan import cost
FRACTIONS=(.05,.25,.5,.75,.95)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def checked(path,digest):
    if sha(path)!=digest:raise ValueError('pinned input changed: '+str(path))
    return pin(path)

def derivative(c,axis,width):
    return np.polynomial.polynomial.polyder(c,axis=axis)/width

def bernstein_range(p,padding=None):
    def transform(n):return np.array([[math.comb(i,k)/math.comb(n,k) if k<=i else 0 for k in range(n+1)] for i in range(n+1)])
    b=transform(p.shape[0]-1)@p@transform(p.shape[1]-1).T
    pad=1e-12*max(1.,float(abs(p).sum())) if padding is None else padding
    return [float(b.min()-pad),float(b.max()+pad)]


def restrict(p,box):
    def affine(n,a,b):return np.array([[math.comb(k,i)*a**(k-i)*(b-a)**i if k>=i else 0. for k in range(n+1)] for i in range(n+1)])
    a,b,c,d=box
    return affine(p.shape[0]-1,a,b)@p@affine(p.shape[1]-1,c,d).T


def subdomain_probe(p,max_depth=8):
    """Deterministic quadtree Bernstein subdivision; unresolved boxes stay visible."""
    padding=1e-12*max(1.,float(abs(p).sum()));queue=collections.deque([(0,(0.,1.,0.,1.))]);visited=0;leaves=[];best=None
    while queue:
        depth,box=queue.popleft();visited+=1;bounds=bernstein_range(restrict(p,box),padding)
        if bounds[0]>.1 or bounds[1]<-.1:continue
        a,b,c,d=box;u=(a+b)/2;v=(c+d)/2;value=float(np.polynomial.polynomial.polyval2d(u,v,p))
        probe=dict(u=u,v=v,table_derivative=value,kind='bernstein_subdomain_nearzero_probe',table_slice_sign_change=False,fixed_fraction=v)
        if best is None or abs(value)<abs(best['table_derivative']):best=probe
        if abs(value)<=.1:return dict(classification='located_nearzero_subdomain',probe=probe,boxes_visited=visited,depth=depth,padding=padding)
        if depth>=max_depth:leaves.append(dict(box=list(box),range=bounds));continue
        um=(a+b)/2;vm=(c+d)/2
        queue.extend((depth+1,child) for child in [(a,um,c,vm),(a,um,vm,d),(um,b,c,vm),(um,b,vm,d)])
    if leaves:
        best=dict(best,kind='conservative_unresolved_hull_probe')
        return dict(classification='unresolved_hull_with_conservative_probe',probe=best,boxes_visited=visited,max_depth=max_depth,padding=padding,remaining_boxes=leaves)
    return dict(classification='excluded_interpolant_nearzero_by_subdomain_hulls',boxes_visited=visited,max_depth=max_depth,padding=padding)


def real_unit_roots(coefs):
    coefs=np.asarray(coefs,dtype=float)
    if not np.isfinite(coefs).all():raise ValueError('nonfinite slice polynomial')
    if not np.any(coefs):return []
    return [float(z.real) for z in np.polynomial.polynomial.polyroots(coefs) if abs(z.imag)<=1e-10 and 0<z.real<1]

def slice_candidate(p,orientation):
    candidates=[]
    for fixed in FRACTIONS:
        coefs=np.array([np.polynomial.polynomial.polyval(fixed,row) for row in p]) if orientation=='fixed_T' else np.array([np.polynomial.polynomial.polyval(fixed,p[:,k]) for k in range(p.shape[1])])
        variable=[(r,'derivative_root') for r in real_unit_roots(coefs)]
        variable += [(r,'slice_stationary_derivative') for r in real_unit_roots(np.polynomial.polynomial.polyder(coefs))]
        variable += [(r,'nearzero_slice') for r in FRACTIONS]
        for moving,kind in variable:
            u,v=(moving,fixed) if orientation=='fixed_T' else (fixed,moving);D=float(np.polynomial.polynomial.polyval2d(u,v,p))
            if abs(D)>.1:continue
            delta=min(.01,.25*min(moving,1-moving));left=np.polynomial.polynomial.polyval(moving-delta,coefs);right=np.polynomial.polynomial.polyval(moving+delta,coefs)
            candidates.append(dict(u=u,v=v,table_derivative=D,kind=kind,table_slice_sign_change=bool(left*right<0),fixed_fraction=fixed))
    if not candidates:return None
    return min(candidates,key=lambda q:(0. if abs(q['table_derivative'])<=1e-9 else abs(q['table_derivative']),abs(q['fixed_fraction']-.5),abs(q['u']-.5)+abs(q['v']-.5),q['u'],q['v']))

def reference_inventory(global_input,nested_input,cached_path,fresh_input,fresh_index,table):
    inventory={};pins=[];offgrid={}
    def add(key,record):inventory.setdefault(tuple(key),[]).append(record)
    for owner,path in [('original_training',global_input),('nested_training',nested_input)]:
        case=read(path);source_pin=pin(path);pins.append(source_pin)
        for state in case['states']:add(state['key'],dict(origin=owner,source_input=source_pin,source_state_id=state['state_id'],rho=state['rho'],T=state['T']))
    # Keep original reference identity and sample IDs; no relabelled fresh data.
    cached_pin=pin(cached_path);pins.append(cached_pin)
    with cached_path.open() as stream:
        for line in stream:
            row=json.loads(line);x,y=row['logrho'],row['logT'];rho=float(np.exp(x));T=float(np.exp(y));key=(float(x).hex(),float(y).hex())
            origin=dict(origin='original_cached_reference_validation_informed',samples=cached_pin,original_cell=[row['i'],row['j']],sample=row['sample'],rho=rho,T=T)
            add(key,origin)
            i=min(int(np.searchsorted(table.x,x,side='right')-1),len(table.x)-2);j=min(int(np.searchsorted(table.y,y,side='right')-1),len(table.y)-2)
            if 0<=i<table.valid.shape[0] and 0<=j<table.valid.shape[1] and table.valid[i,j] and table.x[i]<x<table.x[i+1] and table.y[j]<y<table.y[j+1]:
                offgrid.setdefault((i,j),[]).append(dict(key=list(key),x=x,y=y,rho=rho,T=T,u=float((x-table.x[i])/(table.x[i+1]-table.x[i])),v=float((y-table.y[j])/(table.y[j+1]-table.y[j])),direct_derivatives=row['reference_log_derivatives'],origin=origin))
    if fresh_input and fresh_index:
        case=read(fresh_input);fresh_pin=pin(fresh_input);blob=fresh_index.read_bytes();index=json.loads(blob);pins.extend([fresh_pin,dict(path=str(fresh_index.resolve()),sha256=hashlib.sha256(blob).hexdigest())]);complete={row['key'] for row in index['completed']}
        if index['identity']['input_sha256']!=sha(fresh_input):raise ValueError('fresh prefix input/index identity mismatch')
        for state in case['states']:
            if state['key'][1] in complete:add(state['key'],dict(origin='fresh_validation_prefix_not_independent_after_refinement_design',source_input=fresh_pin,source_index_snapshot_sha256=hashlib.sha256(blob).hexdigest(),source_state_id=state['state_id'],rho=state['rho'],T=state['T']))
    return inventory,pins,offgrid

def prepare(args):
    if args.out.exists():raise ValueError('fresh planning output required')
    pins=[checked(args.table,args.table_sha256),pin(ROOT/'scripts/opacity_reference.py')]
    reference=OpacityReference(args.table,args.table_sha256)
    class MeanCells:
        def __init__(self,mean):self.mean=mean;self.x=reference.x;self.y=reference.y;self.valid=reference.valid
        def polynomial(self,i,j):return reference.polynomial(i,j,self.mean)
    tables=[MeanCells(mean) for mean in ['planck','rosseland']];table=tables[0]
    nested=read(args.nested_input)
    if not np.array_equal(table.x,nested['logrho']) or not np.array_equal(table.y,nested['logT']) or not np.array_equal(table.valid,nested['valid_cell']):raise ValueError('nested/table geometry identity mismatch')
    inventory,refs,offgrid=reference_inventory(args.global_input,args.nested_input,args.cached_samples,args.fresh_input,args.fresh_index,table);pins+=refs;
    pins.append(pin(args.global_raw_index))
    if read(args.global_raw_index)['identity']['input_sha256']!=sha(args.global_input):raise ValueError('global timing/input identity mismatch')
    records=[];plans={name:{} for name in ['fixed_T','fixed_rho']};unlocated={name:[] for name in plans};excluded={name:[] for name in plans}
    for m,t in enumerate(tables):
        for i,j in zip(*np.where(t.valid)):
            i,j=int(i),int(j);c=t.polynomial(i,j)
            for axis,width in [(0,t.x[i+1]-t.x[i]),(1,t.y[j+1]-t.y[j])]:
                p=derivative(c,axis,width);bounds=bernstein_range(p)
                if bounds[0]>.1 or bounds[1]<-.1:continue
                record=dict(mean=['planck','rosseland'][m],axis=['Fx','Fy'][axis],i=i,j=j,derivative_bernstein_range=bounds,zero_in_hull=bool(bounds[0]<=0<=bounds[1]));records.append(record)
                resolution=None
                for name,lookup in plans.items():
                    cached_platform=[]
                    if axis==0:
                        for probe in offgrid.get((i,j),[]):
                            direct=float(probe['direct_derivatives'][m][axis]);value=float(np.polynomial.polynomial.polyval2d(probe['u'],probe['v'],p))
                            if abs(direct)<=.1 and abs(value)<=.1:cached_platform.append(dict(u=probe['u'],v=probe['v'],table_derivative=value,kind='cached_offnode_nearzero_platform',table_slice_sign_change=False,fixed_fraction=probe['v'] if name=='fixed_T' else probe['u'],source_direct_derivative=direct))
                    q=min(cached_platform,key=lambda q:(abs(q['source_direct_derivative']),abs(q['u']-.5)+abs(q['v']-.5),q['u'],q['v'])) if cached_platform else slice_candidate(p,name)
                    if q is None:
                        if resolution is None:resolution=subdomain_probe(p)
                        if resolution['classification']=='excluded_interpolant_nearzero_by_subdomain_hulls':excluded[name].append(dict(record,resolution=resolution));continue
                        q=resolution['probe']
                        if resolution['classification']=='unresolved_hull_with_conservative_probe':unlocated[name].append(dict(record,resolution=resolution))

                    if q['kind']=='cached_offnode_nearzero_platform':
                        probe=next(probe for probe in offgrid[(i,j)] if probe['u']==q['u'] and probe['v']==q['v']);xx=float(probe['x']);yy=float(probe['y'])
                    else:xx=float((1-q['u'])*t.x[i]+q['u']*t.x[i+1]);yy=float((1-q['v'])*t.y[j]+q['v']*t.y[j+1])
                    key=(xx.hex(),yy.hex());rho=float(np.exp(xx));T=float(np.exp(yy))
                    if key not in lookup:
                        exact=[r for r in inventory.get(key,[]) if float(r['rho']).hex()==rho.hex() and float(r['T']).hex()==T.hex()]
                        lookup[key]=dict(key=list(key),x=xx,y=yy,rho=rho,T=T,i=i,j=j,targets=[],existing_references=exact)
                    lookup[key]['targets'].append(dict(record,**q))
    args.out.mkdir(parents=True);write(args.out/'POTENTIAL_NEARZERO_CELLS.json',records);summary={}
    rawindex=read(args.global_raw_index)
    for name,lookup in plans.items():
        folder=args.out/name;folder.mkdir();points=sorted(lookup.values(),key=lambda row:(row['y'],row['x']));new=[p for p in points if not p['existing_references']];reused=[p for p in points if p['existing_references']]
        for sid,p in enumerate(new):p['state_id']=sid
        allgroups={};newgroups={}
        for point in points:allgroups.setdefault(point['key'][1],[]).append(point)
        for point in new:newgroups.setdefault(point['key'][1],[]).append(point)
        estimate=cost(newgroups,rawindex,args.global_raw_index.parent) if new else dict(estimated_total_seconds=0.,spectral_basis_builds_2_and_4=0)
        state_input=dict(format='map.opacity.c1_targeted_source_input.v1',status='DRAFT_TARGETED_POINTS_NOT_AUTHORIZED',identity=dict(nested['identity'],script_sha256=sha(__file__)),logrho=nested['logrho'],logT=nested['logT'],valid_cell=nested['valid_cell'],mask_reason_flags=nested['mask_reason_flags'],nodes=[],states=new,
            selected_on_table=pin(args.table),selection_scope='deterministic targeted validation, not random or root-locus proof; if used to choose refinement then validation-informed, never relabel as new independent holdout')
        write(folder/'NEW_SOURCE_INPUT_DRAFT.json',state_input);write(folder/'ALL_TARGET_POINTS.json',points);write(folder/'REUSED_REFERENCES.json',reused);write(folder/'UNLOCATED_HULL_CANDIDATES.json',unlocated[name]);write(folder/'EXCLUDED_BY_SUBDOMAIN_HULLS.json',excluded[name])
        summary[name]=dict(targeted_records=sum(len(p['targets']) for p in points),excluded_interpolant_hull_records=len(excluded[name]),targeted_distinct_cells=len({(q['i'],q['j']) for p in points for q in p['targets']}),probe_kinds=dict(collections.Counter(q['kind'] for p in points for q in p['targets'])),unique_points=len(points),existing_exact_reference_points=len(reused),new_source_states=len(new),distinct_T_all=len(allgroups),distinct_T_new=len(newgroups),basis_builds_2_and_4=2*len(newgroups),unlocated_hull_candidates=len(unlocated[name]),cost={k:v for k,v in estimate.items() if k!='receipt_pins'},new_input=pin(folder/'NEW_SOURCE_INPUT_DRAFT.json'),all_points=pin(folder/'ALL_TARGET_POINTS.json'))
    report=dict(status='read_only_nearzero_target_proposals_no_execution_release',table=pin(args.table),valid_cells=int(table.valid.sum()),means=['planck','rosseland'],axes=['Fx','Fy'],threshold_abs_derivative=.1,potential_records=len(records),potential_distinct_cells=len({(r['i'],r['j']) for r in records}),fixed_slice_fractions=list(FRACTIONS),plans=summary,dependencies=pins,planner=pin(__file__),
        semantics='Bernstein derivative hull is a conservative screen; roots/stationary points are located only on deterministic slices. Initial slice misses undergo depth<=8 deterministic quadtree Bernstein subdomain screening with fixed per-cell numerical padding. Remaining hull intersections get an explicit conservative probe and stay unresolved; only polynomial-hull exclusion is labelled, not physical-source safety. No continuous physical-error or root-trajectory coverage claimed; parent chooses bounded targeted plan after cost/coverage review.',
        reuse='Fx nearzero positive platforms prefer existing strictly offnode cached points with direct and table abs(D)<=.1; no zero-root-only omission. Only existing exact log keys AND physical float64 rho/T pairs are reusable. Old training, old cache and completed fresh-prefix identities stay distinct. Reuse needs read-only scored-reference validation; this plan does not manufacture new raw under a new identity.',
        failure_preservation='State2520 and all completed fresh samples remain immutable. On any grid chosen using these errors they are validation-informed; new grid cell/sample coverage must be described separately. Parent1024 source holdouts remain independently owned.',
        source_recipe='After separate parent target-plan/cost freeze: unchanged c1_collect_states.py on NEW_SOURCE_INPUT_DRAFT nodes=[] with a real exact-input authorization; then c1_qualification_replay.py --point-family targeted for new records. Reused-reference scoring must keep each original source identity and join by target key; do not copy old raw into a new collector identity.',
        new_equilibrium_solves=0,new_spectral_basis_builds=0,native_runs=0)
    for entry in pins:checked(entry['path'],entry['sha256'])
    write(args.out/'PLAN_REPORT.json',report);print(json.dumps({k:report[k] for k in ['status','potential_records','potential_distinct_cells','plans','new_equilibrium_solves','new_spectral_basis_builds','native_runs']}))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--table',type=Path,required=True);p.add_argument('--table-sha256',required=True)
    p.add_argument('--global-input',type=Path,required=True);p.add_argument('--nested-input',type=Path,required=True);p.add_argument('--cached-samples',type=Path,required=True);p.add_argument('--global-raw-index',type=Path,required=True)
    p.add_argument('--fresh-input',type=Path);p.add_argument('--fresh-index',type=Path);p.add_argument('--out',type=Path,required=True);prepare(p.parse_args())
if __name__=='__main__':main()
