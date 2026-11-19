#!/usr/bin/env python3
"""Support/coordinate audit only: no chemistry or opacity spectrum imports."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-prefix',type=Path,required=True);a=ap.parse_args()
    old=ROOT.parent/'build/rt-stage3-opacity-formal/continuum-v3-coarse.h5'
    eos=ROOT/'data/eos/generated/solar-potential-v3.h5';bundle=ROOT/'data/eos/solar-nonideal-microphysics-v3.json'
    protocol=ROOT/'data/opacity/c1-mixed-protocol-v1.json'
    with h5py.File(old) as f:
        x=f['logrho'][...];y=f['logT'][...];mask=f['valid_cell'][...].astype(bool);reasons=f['mask_reason_flags'][...]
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
        xv=float(x[i]);yv=float(y[j]);node=dict(i=int(i),j=int(j),base_state_key=add(xv,yv),stencils={});base=branch(yv)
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
    seams=[]
    for kind,knots in parts.items():
        for knot in knots:
            if y[0]<knot<y[-1]:seams.append(dict(kind=kind,y=knot,T=math.exp(knot),first_derivative_continuity='partition lnU,dlnU analytically C1; opacity response limit not measured'))
    for z in (1,2):
        for k in range(2,len(g)-2):
            knot=math.log(z*z*13.605693122994*1.602176634e-12/1.380649e-16)-g[k]*math.log(10)
            if y[0]<knot<y[-1]:seams.append(dict(kind=f'gauntZ{z}',y=knot,T=math.exp(knot),first_derivative_continuity='piecewise four-point Lagrange: first derivative jump possible; direct opacity limits not measured'))
    for s in seams:
        j=int(np.searchsorted(y,s['y'])-1);s.update(temperature_cell=j,physical_cell_count=int(mask[:,j].sum()),rho_node_indices=np.where(consumed[:,j]|consumed[:,j+1])[0].tolist())
    identity=dict(old_table_sha256=digest(old),EOS_table_sha256=digest(eos),bundle_sha256=digest(bundle),protocol_sha256=digest(protocol),gaunt_source_sha256=digest(source),script_sha256=digest(__file__),axes_sha256=hashlib.sha256(x.astype('<f8').tobytes()+y.astype('<f8').tobytes()).hexdigest(),physical_mask_sha256=hashlib.sha256(mask.astype('u1').tobytes()+reasons.astype('<u2').tobytes()).hexdigest())
    out=dict(status='support_preflight_only_no_physical_solves',identity=identity,shape=[len(x),len(y)],logrho=x.tolist(),logT=y.tolist(),valid_cell=mask.astype(int).tolist(),mask_reason_flags=reasons.tolist(),counts=dict(valid_cells=int(mask.sum()),invalid_cells=int((~mask).sum()),consumed_nodes=int(consumed.sum()),unused_nodes=int((~consumed).sum()),states=len(states),distinct_T=len({s['key'][1] for s in states}),basis_builds_2_and_4=2*len({s['key'][1] for s in states}),unsupported_node_axes=len(unsupported)),stencil_modes=dict(modes),rejected_attempts=dict(rejected),unsupported=unsupported,seams=seams,nodes=nodes,states=states)
    a.output_prefix.parent.mkdir(parents=True,exist_ok=True);p=a.output_prefix.with_suffix('.json')
    with p.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(dict(path=str(p),sha256=digest(p),counts=out['counts'],stencil_modes=out['stencil_modes'],rejected_attempts=out['rejected_attempts'],seams=seams),indent=2))

if __name__=='__main__':main()
