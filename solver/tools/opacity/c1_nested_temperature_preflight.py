#!/usr/bin/env python3
"""Temperature-only nested support/cache audit; no chemistry or opacity spectra."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent-input',type=Path,required=True);ap.add_argument('--parent-input-sha256',required=True)
    ap.add_argument('--parent-raw-directory',type=Path,required=True);ap.add_argument('--parent-raw-index-sha256',required=True)
    ap.add_argument('--cached-errors',type=Path,required=True);ap.add_argument('--cached-errors-sha256',required=True)
    ap.add_argument('--output-prefix',type=Path,required=True);a=ap.parse_args()
    if digest(a.parent_input)!=a.parent_input_sha256 or digest(a.cached_errors)!=a.cached_errors_sha256 or digest(a.parent_raw_directory/'index.json')!=a.parent_raw_index_sha256:raise ValueError('immutable parent evidence changed')
    parent=json.loads(a.parent_input.read_text());rawindex=json.loads((a.parent_raw_directory/'index.json').read_text())
    if rawindex['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table' or rawindex['identity']['input_sha256']!=a.parent_input_sha256:raise ValueError('parent raw incomplete')
    failures=[json.loads(l) for l in a.cached_errors.open() if l.strip()];failed=[r for r in failures if not r['passed']]
    if len(failures)!=4*sum(map(sum,parent['valid_cell'])):raise ValueError('original cached coverage incomplete')
    if not failed or any(max(r['mean_relative_error'])>1e-3 or max(m[0] for m in r['derivative_budget_ratio'])>1 for r in failed):raise ValueError('temperature-only proposal requires only Ty failures')
    splits=sorted({r['j'] for r in failed});oldx=np.asarray(parent['logrho']);oldy=np.asarray(parent['logT']);x=oldx.copy();values=[];old_to_new=[]
    for j,yv in enumerate(oldy):
        old_to_new.append(len(values));values.append(float(yv))
        if j in splits:values.append(float((oldy[j]+oldy[j+1])/2))
    y=np.asarray(values);parent_j=np.searchsorted(oldy,(y[:-1]+y[1:])/2,side='right')-1
    oldmask=np.asarray(parent['valid_cell'],dtype=bool);oldreasons=np.asarray(parent['mask_reason_flags'],dtype='<u2');mask=oldmask[:,parent_j];reasons=oldreasons[:,parent_j]
    if not np.array_equal(x.view('u8'),oldx.view('u8')) or not np.array_equal(y[old_to_new].view('u8'),oldy.view('u8')):raise ValueError('original axis bits not retained')
    for j,pj in enumerate(parent_j):
        if not oldy[pj]<=y[j]<y[j+1]<=oldy[pj+1]:raise ValueError('child straddles physical parent')
    oldnodes={tuple(n['base_state_key']):n for n in parent['nodes']};oldstates={tuple(st['key']):st for st in parent['states']};reuse=[]
    old=ROOT.parent/'build/rt-stage3-opacity-formal/continuum-v3-coarse.h5'
    eos=ROOT/'data/eos/generated/solar-potential-v3.h5';bundle=ROOT/'data/eos/solar-nonideal-microphysics-v3.json'
    protocol=ROOT/'data/opacity/c1-mixed-protocol-v1.json'
    if np.any(reasons & ~np.uint16(1|8)):raise ValueError('old mask contains nonphysical/numerical reasons; parent review required')
    if not np.array_equal(mask,reasons==0):raise ValueError('mask/reason mismatch')
    with h5py.File(eos) as f:ex=f['logrho'][...];ey=f['logT'][...];ev=f['valid'][...].astype(bool)
    data=json.loads(bundle.read_text());parts={k:data['molecules'][k]['partition']['log_temperature'] for k in ('H2','H2plus')}
    proto=json.loads(protocol.read_text());steps=proto['mixed_steps']
    consumed=np.zeros((len(x),len(y)),bool)
    for di,dj in ((0,0),(1,0),(0,1),(1,1)):consumed[di:di+mask.shape[0],dj:dj+mask.shape[1]]|=mask
    # Source Gaunt table axes, read only the small header (no spectrum).
    source=ROOT.parent.parent/'rt-stage3-review/opacity-sources/gauntff.dat'
    lines=[s.split('#')[0].strip() for s in source.read_text().splitlines()];lines=[s for s in lines if s]
    ng,nu=map(int,lines[1].split());g=float(lines[2])+float(lines[4])*np.arange(ng)
    def branch(yv):
        T=math.exp(yv)
        return dict([(f'gauntZ{z}',int(np.clip(np.searchsorted(g,math.log10(z*z*13.605693122994*1.602176634e-12/(1.380649e-16*T)),side='right')-2,0,ng-4))) for z in (1,2)]+[(k,int(np.searchsorted(v,yv,side='right')-1)) for k,v in parts.items()])
    def support(xv,yv):
        # Full EOS cell validity, including incident-cell alternatives only at exact knots.
        if not x[0]<=xv<=x[-1] or not y[0]<=yv<=y[-1]:return 'target_boundary'
        ii=int(np.searchsorted(ex,xv,side='right')-1);jj=int(np.searchsorted(ey,yv,side='right')-1)
        iset=[min(ii,len(ex)-2)];jset=[min(jj,len(ey)-2)]
        if ii>0 and ii<len(ex) and xv==ex[ii]:iset.append(ii-1)
        if jj>0 and jj<len(ey) and yv==ey[jj]:jset.append(jj-1)
        if not any(np.all(ev[i:i+2,j:j+2]) for i in iset for j in jset):return 'EOS_physical_cell_support'
        return None
    states={};nodes=[];rejected=collections.Counter();modes=collections.Counter();unsupported=[]
    def add(xv,yv):
        key=(float(xv).hex(),float(yv).hex())
        states.setdefault(key,dict(key=list(key),x=float(xv),y=float(yv),rho=math.exp(xv),T=math.exp(yv),source_branch=branch(yv)))
        return list(key)
    for i,j in zip(*np.where(consumed)):
        xv=float(x[i]);yv=float(y[j]);key=(xv.hex(),yv.hex())
        if key in oldnodes:
            previous=oldnodes[key];ci,cj=previous['i'],previous['j'];cp=a.parent_raw_directory/f'jet-{ci:03d}-{cj:03d}.json';cert=json.loads(cp.read_text())
            if not cert['certified'] or cert['identity']!=rawindex['identity']:raise ValueError('old certificate invalid')
            budgets=[]
            for ii in (i-1,i):
                for jj in (j-1,j):
                    if 0<=ii<len(x)-1 and 0<=jj<len(y)-1 and mask[ii,jj]:
                        hx=x[ii+1]-x[ii];hy=y[jj+1]-y[jj];budgets.append(min(16*np.log1p(1e-4)/(hx*hy),4e-4/hy,4e-4/hx))
            budget=float(min(budgets));uncertainty=[h['empirical_uncertainty'] for h in cert['hierarchy']]
            if max(uncertainty)>budget:raise ValueError('old mixed certificate does not meet refined incident budget')
            reuse.append(dict(i=int(i),j=int(j),original_i=ci,original_j=cj,point_key=list(key),original_base_state_id=oldstates[key]['state_id'],certificate=dict(path=str(cp.resolve()),sha256=digest(cp)),original_identity=cert['identity'],new_incident_mixed_budget=budget,original_empirical_uncertainty=uncertainty,maximum_uncertainty_budget_ratio=max(uncertainty)/budget))
            continue
        node=dict(i=int(i),j=int(j),base_state_key=add(xv,yv),stencils={});base=branch(yv)
        for axis in ('rho','T'):
            chosen=None;failures=[]
            for mode in ('centered','forward','backward'):
                s=proto[mode];levels=[];bad=set()
                for h in steps:
                    keys=[]
                    for off in s['offsets']:
                        xx=xv+off*h if axis=='rho' else xv;yy=yv+off*h if axis=='T' else yv
                        reason=support(xx,yy)
                        if reason:bad.add(reason)
                        for k,v in branch(yy).items():
                            if v!=base[k]:bad.add('branch_crossing_'+k)
                        keys.append((xx,yy))
                    levels.append((h,keys))
                if bad:
                    for reason in bad:rejected[axis+':'+mode+':'+reason]+=1
                    failures.append(dict(mode=mode,reasons=sorted(bad)));continue
                chosen=dict(mode=mode,offsets=s['offsets'],weights=s['weights'],levels=[dict(h=h,state_keys=[add(xx,yy) for xx,yy in keys]) for h,keys in levels]);break
            if chosen is None:unsupported.append(dict(i=int(i),j=int(j),axis=axis,attempts=failures))
            else:node['stencils'][axis]=chosen;modes[axis+':'+chosen['mode']]+=1
        nodes.append(node)
    states=sorted(states.values(),key=lambda z:(z['y'],z['x']))
    for sid,s in enumerate(states):s['state_id']=sid
    seams=parent['seams']
    overlap=set(states_key for states_key in oldstates)&{tuple(st['key']) for st in states}
    if overlap:raise ValueError('new-only input overlaps old raw keys; explicit cache handling required')
    identity=dict(old_table_sha256=digest(old),EOS_table_sha256=digest(eos),bundle_sha256=digest(bundle),protocol_sha256=digest(protocol),gaunt_source_sha256=digest(source),script_sha256=digest(__file__),axes_sha256=hashlib.sha256(x.astype('<f8').tobytes()+y.astype('<f8').tobytes()).hexdigest(),physical_mask_sha256=hashlib.sha256(mask.astype('u1').tobytes()+reasons.astype('<u2').tobytes()).hexdigest())
    child_map=[[[i,int(parent_j[j])] for j in range(len(y)-1)] for i in range(len(x)-1)]
    old_cache_points={tuple(float(z).hex() for z in r['point']) for r in failures};all_training=set(oldstates)|{tuple(st['key']) for st in states}
    out=dict(format='map.opacity.nested_temperature_new_source_input.v1',status='support_preflight_only_no_physical_solves',identity=identity,shape=[len(x),len(y)],logrho=x.tolist(),logT=y.tolist(),valid_cell=mask.astype(int).tolist(),mask_reason_flags=reasons.tolist(),physical_parent_cell=child_map,split_original_T_intervals=splits,original_T_node_new_indices=old_to_new,original_rho_bits_retained=True,original_T_bits_retained=True,physical_mask_inherited_without_reassessment=True,
        parent_evidence=dict(input_path=str(a.parent_input.resolve()),input_sha256=a.parent_input_sha256,raw_index_path=str((a.parent_raw_directory/'index.json').resolve()),raw_index_sha256=a.parent_raw_index_sha256,cached_errors_path=str(a.cached_errors.resolve()),cached_errors_sha256=a.cached_errors_sha256),
        counts=dict(valid_cells=int(mask.sum()),invalid_cells=int((~mask).sum()),consumed_nodes=int(consumed.sum()),unused_nodes=int((~consumed).sum()),reused_node_certificates=len(reuse),new_nodes=len(nodes),states=len(states),distinct_T=len({st['key'][1] for st in states}),basis_builds_2_and_4=2*len({st['key'][1] for st in states}),unsupported_node_axes=len(unsupported),old_raw_states_retained=len(oldstates),combined_training_provenance_states=len(all_training),old_T_groups_with_new_states=len({st['key'][1] for st in states}&{st['key'][1] for st in parent['states']}),old_cached_qualification_points_overlapping_training=len(old_cache_points&all_training)),
        stencil_modes=dict(modes),rejected_attempts=dict(rejected),unsupported=unsupported,inherited_source_seams_with_original_indices=seams,nodes=nodes,states=states,reused_nodes=reuse,
        state_id_scope='states contains only new-only proposed generation states with fresh IDs0..N-1. Original raw IDs/receipts and jet certificates are never modified; reused_nodes references their exact provenance.',
        source_guards='New states require all unchanged chemistry,source,UV,spectral,KKT controls during separately authorized source collection. This geometry-only preflight does not claim those controls have run.',
        interpolation_prediction=dict(leading_T_Hermite_derivative_error_factor=.125,prior_maximum_T_budget_ratio=[3.8464284171400993,2.170422741922154],leading_order_prediction=[3.8464284171400993/8,2.170422741922154/8],scope='Prior asymptotic prediction only: T-direction derivative error scales hT^3 for smooth source. Density-direction interpolation/mixed/reference errors are not reduced; source seams and nearzero cancellations need replay and fresh direct checks. No assertion that refinement passes.'))
    a.output_prefix.parent.mkdir(parents=True,exist_ok=True);p=a.output_prefix.with_suffix('.json')
    with p.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(dict(path=str(p),sha256=digest(p),counts=out['counts'],stencil_modes=out['stencil_modes'],rejected_attempts=out['rejected_attempts']),indent=2))

if __name__=='__main__':main()
