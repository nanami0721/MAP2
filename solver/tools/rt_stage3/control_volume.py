"""Development fixed-control-volume audit from actual U and stored fluxes."""
import json,hashlib
from pathlib import Path
import os,sys
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',Path(__file__).resolve().parents[3]/'build/step2'))/'validation-python'))
import h5py,numpy as np


def checked(folder,manifest):
    for sh in manifest['shards']:
        p=folder/sh['file']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=sh['sha256']:raise ValueError('CV shard hash mismatch')
        yield p


def slc(bid,shape,block,size=None):
    nb=shape//block;start=np.array([bid%nb[0],bid//nb[0]%nb[1],bid//(nb[0]*nb[1])])*block
    size=block if size is None else size
    return tuple(slice(start[d],start[d]+size[d]) for d in [2,1,0])


def stage(folder):
    m=json.load(open(folder/'fluid_manifest.json'));U=None;F={};seen=None;c=None
    if m['status']!='success':raise ValueError('uncommitted CV stage')
    for path in checked(folder,m):
      with h5py.File(path) as f:
        meta=json.loads(bytes(f['metadata'][:]));c=meta['config'];D=c['ndim'];shape=np.array(c['global_shape']);block=np.array(c['block_shape'])
        if U is None:U=np.full((f['U'].shape[1],*shape[::-1]),np.nan);seen=np.zeros(tuple(shape[::-1]),int)
        for local,bid in enumerate(f['block_ids'][:]):
            at=slc(bid,shape,block);U[(slice(None),)+at]=f['U'][local];seen[at]+=1
            if meta['hydro_rhs_zero']:continue
            for d in range(D):
                size=block.copy();size[d]+=1;full=shape.copy();full[d]+=1
                if d not in F:F[d]=np.full((U.shape[0],*full[::-1]),np.nan)
                at=(slice(None),)+slc(bid,shape,block,size);value=f['fluid_flux_'+'xyz'[d]][local];old=F[d][at];common=np.isfinite(old)
                if np.any(common) and not np.allclose(old[common],value[common],rtol=1e-12,atol=1e-14):raise ValueError('CV shared flux mismatch')
                F[d][at]=value
    if np.any(seen!=1) or not np.isfinite(U).all():raise ValueError('CV U ownership invalid')
    dx=np.array([(c['bounds'][2*d+1]-c['bounds'][2*d])/shape[d] for d in range(D)]);vol=float(np.prod(dx));left,right=shape[0]//4,3*shape[0]//4
    if shape[0]%4:raise ValueError('CV endpoints do not align with faces')
    net=np.zeros(U.shape[0]);absolute=np.zeros_like(net);rhs=np.zeros_like(U)
    for d,flux in F.items():
        if not np.isfinite(flux).all():raise ValueError('CV flux ownership invalid')
        rhs-=np.diff(flux,axis=3-d)/dx[d]
        if d==0:lo,hi=flux[:,:,:,left],flux[:,:,:,right]
        else:
            # Fixed CV covers all transverse cells; only its x slab contributes.
            axis=3-d;lo=np.take(flux,0,axis=axis)[...,left:right];hi=np.take(flux,-1,axis=axis)[...,left:right]
        area=vol/dx[d];net+=(hi.sum(axis=tuple(range(1,hi.ndim)))-lo.sum(axis=tuple(range(1,lo.ndim))))*area
        absolute+=(abs(hi).sum(axis=tuple(range(1,hi.ndim)))+abs(lo).sum(axis=tuple(range(1,lo.ndim))))*area
    rm=json.load(open(folder/'manifest.json'));aug=shape.copy()
    for d in range(D):aug[d]+=2*(c['boundary'][d]!='periodic')
    q=np.full(int(np.prod(aug)),np.nan);qs=np.zeros(q.size,int)
    for path in checked(folder,rm):
      with h5py.File(path) as f:
        ids=f['global_node_ids'][:].astype(int);q[ids]=f['Qrad'][:];qs[ids]+=1
    if np.any(qs!=1) or not np.isfinite(q).all():raise ValueError('CV radiation ownership invalid')
    cut=tuple(slice(1,-1) if d<D and c['boundary'][d]!='periodic' else slice(None) for d in [2,1,0]);heatunit=c['unit_density']*c['unit_velocity']**3/c['unit_length'];q=q.reshape(tuple(aug[::-1]))[cut]/heatunit
    EN=1+c['ncomp'];source=np.zeros(U.shape[0]);abssource=np.zeros_like(source);source[EN]=float(np.sum(q[...,left:right]))*vol;abssource[EN]=float(np.sum(abs(q[...,left:right])))*vol;rhs[EN]+=q
    return dict(U=U,rhs=rhs,net=net,absolute=absolute,source=source,absolute_source=abssource,volume=vol,left=left,right=right,config=c)


def endpoint(run,template,time):
    manifests=list(run.glob('event_*/manifest.json'));path=max(manifests,key=lambda p:json.load(open(p))['clock']['time']);m=json.load(open(path));c=template['config'];
    if m['config']!=c or abs(m['clock']['time']-time)>1e-12*max(abs(time),1.):raise ValueError('CV endpoint time/config identity mismatch')
    shape=np.array(c['global_shape']);block=np.array(c['block_shape']);U=np.full_like(template['U'],np.nan);seen=np.zeros(tuple(shape[::-1]),int)
    for p in checked(path.parent,m):
      with h5py.File(p) as f:
        for local,bid in enumerate(f['block_ids'][:]):at=slc(bid,shape,block);U[(slice(None),)+at]=f['U'][local];seen[at]+=1
    if np.any(seen!=1) or not np.isfinite(U).all():raise ValueError('CV actual endpoint ownership invalid')
    return U


def audit(run):
    run=Path(run);steps=[json.loads(x) for x in (run/'radiation_steps.jsonl').read_text().splitlines()];data=[]
    for row in steps:
        entry=row['stages'][0];base=run/'radiation_audit'/f"step_{entry['state_version']}_attempt_{entry['attempt']}";data.append((stage(base/'stage_0'),stage(base/'stage_1')))
    final=endpoint(run,data[0][0],steps[-1]['time_end']);rows=[];signed=None;allowance=None
    for i,(row,(a,b)) in enumerate(zip(steps,data)):
        end=data[i+1][0]['U'] if i+1<len(data) else final;dt=row['dt_solver'];left,right=a['left'],a['right'];vol=a['volume'];EN=1+a['config']['ncomp'];D=a['config']['ndim']
        delta=np.sum((end-a['U'])[...,left:right],axis=(1,2,3))*vol;boundary=.5*dt*(a['net']+b['net']);source=.5*dt*(a['source']+b['source']);denom=.5*dt*(a['absolute']+b['absolute']+a['absolute_source']+b['absolute_source']);defect=delta+boundary-source
        if signed is None:signed=np.zeros_like(defect);allowance=np.zeros_like(defect)
        signed+=defect;allowance+=1e-10*denom
        first=float(np.max(abs(b['U']-(a['U']+dt*a['rhs']))));last=float(np.max(abs(end-(.5*a['U']+.5*(b['U']+dt*b['rhs'])))));scale=max(float(np.max(abs(a['U']))),1.)
        if max(first,last)>1e-12*scale:raise ValueError('CV raw U/RK update mismatch')
        if abs(defect[EN])>1e-10*denom[EN]:raise ValueError('CV strict energy budget failure')
        rows.append(dict(step=row['step'],conserved_delta_solver=delta.tolist(),outward_flux_integral_solver=boundary.tolist(),source_integral_solver=source.tolist(),absolute_budget_solver=denom.tolist(),signed_defect_solver=defect.tolist(),energy_relative_defect=float(abs(defect[EN])/max(denom[EN],1e-300)),raw_RK_max_scaled=max(first,last)/scale))
    EN=1+data[0][0]['config']['ncomp']
    if abs(signed[EN])>allowance[EN]:raise ValueError('CV cumulative strict energy budget failure')
    config=data[0][0]['config'];D=config['ndim'];V=config['ncomp'];lo,hi=config['bounds'][:2]
    fields=['rho']+['mom_'+x for x in 'xyz'[:V]]+['energy']
    if config['physics']=='ideal_mhd':fields+=['B_'+x for x in 'xyz'[D:V]]
    return dict(status='pass',fixed_control_volume_fraction=[.25,.75],fixed_control_volume_x_cm=[(lo+.25*(hi-lo))*config['unit_length'],(lo+.75*(hi-lo))*config['unit_length']],moving_surface=False,conserved_field_order=fields,source_applied_to='total_energy_only',energy_units='erg cm^-2' if D==1 else 'erg cm^-1' if D==2 else 'erg',steps=len(rows),rows=rows,cumulative_signed_defect_solver=signed.tolist(),maximum_energy_relative_defect=max(r['energy_relative_defect'] for r in rows),maximum_raw_RK_scaled=max(r['raw_RK_max_scaled'] for r in rows))


if __name__=='__main__':
    import argparse,os,sys
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.run);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
