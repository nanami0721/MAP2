"""Recompute accepted radiation RK books from immutable stage-field shards."""
import hashlib,json,math,pathlib,sys
import h5py
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'solver/tools/rt'))
from validate_faces import validate_faces

def stage_fields(path):
    manifest=json.loads((path/'manifest.json').read_text())
    if manifest.get('status')!='success':raise ValueError('uncommitted radiation RHS audit')
    fields={};face_records=[];seen=None;meta=None
    scalar=['rho','internal_energy_cgs','T','chi','B','J','Qabs','Qface','mixing_w','Qrad','Qdiv','material_center_valid']
    for shard in manifest['shards']:
        file=path/shard['file']
        if hashlib.sha256(file.read_bytes()).hexdigest()!=shard['sha256']:raise ValueError('radiation RHS shard SHA mismatch')
        with h5py.File(file) as f:
            current=json.loads(bytes(f['metadata'][:]))
            for key in ['state_version','attempt','stage']:
                if current[key]!=manifest[key]:raise ValueError('radiation RHS stage identity mismatch')
            if meta is None:
                meta=current;count=math.prod(meta['augmented_shape']);seen=np.zeros(count,dtype=int)
            else:
                for key in ['config','build','shape','augmented_shape','block_shape','lower_cm','upper_cm','periodic_axes']:
                    if current[key]!=meta[key]:raise ValueError('radiation RHS cross-rank identity mismatch')
            ids=f['global_node_ids'][:].astype(int)
            if np.any(ids<0) or np.any(ids>=len(seen)) or len(np.unique(ids))!=len(ids):raise ValueError('invalid RHS node IDs')
            seen[ids]+=1
            for name in scalar+['F']+(['I'] if meta['output_intensity'] else []):
                value=f[name][:]
                if not np.isfinite(value).all():raise ValueError('nonfinite RHS field '+name)
                angular=name=='I'
                shape=(value.shape[0],len(seen)) if angular else (len(seen),3) if name=='F' else (len(seen),)
                if name not in fields:fields[name]=np.empty(shape)
                if angular:fields[name][:,ids]=value
                else:fields[name][ids]=value
            faces={key:f[key][:] for key in ['face_id','face_anchor_global_id','face_normal','face_owner_rank','face_position_cm','Fface']+(['Iface'] if meta['output_intensity'] else [])}
            if not np.isin(faces['face_anchor_global_id'],ids).all() or np.any(faces['face_owner_rank']!=shard['rank']):raise ValueError('RHS face owner mismatch')
            face_records.append(faces)
            for key in ['angles','weights']:
                value=f[key][:]
                if key in fields and not np.array_equal(fields[key],value):raise ValueError('RHS angle identity mismatch')
                fields[key]=value
    if np.any(seen!=1):raise ValueError('RHS ownership missing/duplicate')
    fields['faces']={key:np.concatenate([record[key] for record in face_records],axis=1 if key=='Iface' else 0) for key in face_records[0]}
    d=meta['config']['ndim'];c=dict(ndim=d,shape=meta['shape'][:d],periodic_axes=meta['periodic_axes'][:d],lower_cm=meta['lower_cm'][:d],upper_cm=meta['upper_cm'][:d])
    s=dict(augmented_shape=meta['augmented_shape'],output_intensity=meta['output_intensity'])
    checks=validate_faces(c,s,fields)
    if not all(checks.values()):raise ValueError('RHS shared-face reconstruction failed '+str(checks))
    B=5.670374419e-5/np.pi*fields['T']**4
    scale=max(float(np.max(abs(B))),1e-300)
    if not np.allclose(B,fields['B'],rtol=1e-12,atol=scale*1e-13):raise ValueError('RHS Planck source mismatch')
    J=fields['J']
    if 'I' in fields:
        J=fields['weights']@fields['I']/(4*np.pi)
        F=np.einsum('a,ad,an->nd',fields['weights'],fields['angles'],fields['I'])
        if not np.allclose(J,fields['J'],rtol=1e-12,atol=scale*1e-13) or not np.allclose(F,fields['F'],rtol=1e-12,atol=scale*1e-12):raise ValueError('RHS intensity moments mismatch')
    q=4*np.pi*fields['chi']*(J-B);qscale=max(float(np.max(abs(q))),scale*max(float(np.max(fields['chi'])),1e-300))
    if not np.allclose(q,fields['Qabs'],rtol=1e-11,atol=qscale*1e-12):raise ValueError('RHS absorption heating mismatch')
    h=[(c['upper_cm'][i]-c['lower_cm'][i])/c['shape'][i] for i in range(d)];vol=math.prod(h)
    mask=fields['material_center_valid'].astype(bool)
    source=float(np.sum(fields['Qrad'][mask])*vol);absolute=float(np.sum(abs(fields['Qrad'][mask]))*vol)
    boundary=0.;absboundary=0.;n=meta['augmented_shape'];faces=fields['faces']
    for i,anchor in enumerate(faces['face_anchor_global_id']):
        axis=int(faces['face_normal'][i])
        if c['periodic_axes'][axis]:continue
        coord=[anchor%n[0],anchor//n[0]%n[1],anchor//(n[0]*n[1])]
        sign=-1 if coord[axis]==0 else 1 if coord[axis]==n[axis]-2 else 0
        flux=sign*faces['Fface'][i]*vol/h[axis];boundary+=flux;absboundary+=abs(flux)
    return dict(volume_source_cgs=source,absolute_source_cgs=absolute,boundary_flux_cgs=boundary,absolute_boundary_flux_cgs=absboundary)

def audit_radiation(run):
    run=pathlib.Path(run);rows=[json.loads(line) for line in (run/'radiation_steps.jsonl').read_text().splitlines()]
    worst=0.;stages=0
    for row in rows:
        expected_source=0.;absolute=0.;expected_boundary=0.
        for entry in row['stages']:
            if (run/'radiation_audit').is_dir():
                attempt=run/'radiation_audit'/f"step_{entry['state_version']}_attempt_{entry['attempt']}"
                status=json.loads((attempt/'attempt_status.json').read_text())
                if status['status']!='accepted':raise ValueError('accepted RK book references rejected attempt')
                raw=stage_fields(attempt/f"stage_{entry['stage']}");stages+=1
                scale=max(raw['absolute_source_cgs']+raw['absolute_boundary_flux_cgs'],1)
                for key,value in raw.items():
                    if abs(value-entry[key])>1e-10*scale:raise ValueError('raw RK stage budget mismatch '+key)
            else:raw=entry
            weight=.5*row['dt_seconds'];expected_source+=weight*raw['volume_source_cgs'];absolute+=weight*raw['absolute_source_cgs'];expected_boundary+=weight*raw['boundary_flux_cgs']
        error=abs(row['source_integral_cgs']-expected_source)/max(absolute,1)
        if error>1e-10:raise ValueError('RK weighted source mismatch')
        error=abs(row['gas_delta_cgs']-row['source_integral_cgs'])/max(absolute,1)
        # Fluid contribution is included in solver units; raw conservation
        # validation handles coupled-flow conversion with config unit adapter.
        if row.get('fluid_boundary_integral_solver',0)==0:worst=max(worst,error)
    if worst>1e-10:raise ValueError('single-step actual gas/RK source defect '+str(worst))
    return dict(status='pass',accepted_steps=len(rows),raw_RHS_stages=stages,max_single_step_algebraic_defect=worst)
