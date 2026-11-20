"""Recompute accepted radiation RK books from immutable stage-field shards."""
import hashlib,json,math,pathlib,sys
import h5py
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'solver/tools/rt'))
from validate_faces import validate_faces

def stage_fields(path, return_fields=False):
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
    budgets=dict(volume_source_cgs=source,absolute_source_cgs=absolute,boundary_flux_cgs=boundary,absolute_boundary_flux_cgs=absboundary)
    return (budgets,fields,meta) if return_fields else budgets

def audit_radiation(run):
    from radiation_fluid_metrics import read_stage_energy,read_endpoint_energy,weak_wave_allowance
    run=pathlib.Path(run);rows=[json.loads(line) for line in (run/'radiation_steps.jsonl').read_text().splitlines()]
    worst=0.;stages=0;books=[]
    summary=json.loads((run/'run_summary.json').read_text())
    previous=None
    for row in rows:
        if len(row['stages'])!=2 or [e['stage'] for e in row['stages']] != [0,1]:
            raise ValueError('accepted RK stage order/coverage mismatch')
        if (not math.isfinite(row['dt_solver']) or row['dt_solver']<=0 or
            not math.isfinite(row['dt_seconds']) or row['dt_seconds']<=0 or
            any(e['state_version']!=row['step']-1 or e['attempt']!=row['attempt'] for e in row['stages'])):
            raise ValueError('accepted RK ledger identity mismatch')
        if previous is not None and (row['step']!=previous['step']+1 or row['time_start']!=previous['time_end']):
            raise ValueError('accepted RK trajectory gap')
        previous=row
        if not math.isclose(row['time_end']-row['time_start'],row['dt_solver'],rel_tol=32*np.finfo(float).eps,abs_tol=32*np.finfo(float).eps*max(abs(row['time_end']),abs(row['time_start']),row['dt_solver'])): raise ValueError('RK accepted clock interval mismatch')
        expected_source=0.;absolute=0.;expected_boundary=0.;fluid_stages=[];fluid_folders=[]
        for entry in row['stages']:
            if (run/'radiation_audit').is_dir():
                attempt=run/'radiation_audit'/f"step_{entry['state_version']}_attempt_{entry['attempt']}"
                status=json.loads((attempt/'attempt_status.json').read_text())
                if status.get('state_version')!=entry['state_version'] or status.get('attempt')!=entry['attempt']: raise ValueError('attempt status identity mismatch')
                if status['status']!='accepted':raise ValueError('accepted RK book references rejected attempt')
                folder=attempt/f"stage_{entry['stage']}"
                raw,fields,meta=stage_fields(folder,True);stages+=1
                if meta['config']!=summary['config'] or meta['build']!=summary['build']: raise ValueError('raw/run execution config/build mismatch')
                c=meta['config']
                if row['dt_seconds']!=row['dt_solver']*(c['unit_length']/c['unit_velocity']): raise ValueError('RK dt unit mismatch')
                if any(meta[k]!=entry[k] for k in ['state_version','attempt','stage']): raise ValueError('raw/ledger stage identity mismatch')
                scale=max(raw['absolute_source_cgs']+raw['absolute_boundary_flux_cgs'],1)
                for key,value in raw.items():
                    if abs(value-entry[key])>1e-10*scale:raise ValueError('raw RK stage budget mismatch '+key)
                if meta['config']['radiation']['mode']=='coupled':
                    fluid_stages.append(read_stage_energy(folder,fields,meta));fluid_folders.append(folder)
            else:raw=entry
            weight=.5*row['dt_seconds'];expected_source+=weight*raw['volume_source_cgs'];absolute+=weight*raw['absolute_source_cgs'];expected_boundary+=weight*raw['boundary_flux_cgs']
        error=abs(row['source_integral_cgs']-expected_source)/max(absolute,1)
        if error>1e-10:raise ValueError('RK weighted source mismatch')
        books.append(dict(row=row,source=expected_source,absolute=absolute,fluid=fluid_stages,fluid_folders=fluid_folders))
    branch=[];exact_branch=[];original_failures=[];cumulative_residual=0.;cumulative_limit=0.
    for i,book in enumerate(books):
        row=book['row'];absolute=book['absolute'];source=book['source']
        allowance=0.;absfluid=0.;fluid_cgs=0.;gas=row['gas_delta_cgs']
        if book['fluid']:
            a,b=book['fluid'];dt=row['dt_solver'];scale=a['energy_unit']
            if 'fluid_reconstruction_mode' in row and any(s['reconstruction_mode']!=row['fluid_reconstruction_mode'] for s in [a,b]):
                raise ValueError('accepted ledger fluid reconstruction mode mismatch')
            fluid_cgs=.5*dt*(a['boundary']+b['boundary'])*scale
            absfluid=.5*dt*(a['absolute_boundary']+b['absolute_boundary'])*scale
            if abs(fluid_cgs-row['fluid_boundary_integral_solver']*scale)>1e-12*max(absfluid,1.):
                raise ValueError('raw fluid boundary ledger mismatch')
            if i+1<len(books):
                nxt=books[i+1]['fluid'][0]
                if nxt['config']!=a['config'] or nxt['build']!=a['build'] or nxt['state_version']!=a['state_version']+1: raise ValueError('accepted endpoint link identity mismatch')
                end=nxt['E']
            else: end=read_endpoint_energy(run,a,row['time_end'])
            gas=float(np.sum(end-a['E']))*a['volume']*scale
            delta_scale=float(np.sum(abs(end)+abs(a['E'])))*a['volume']*scale
            if abs(gas-row['gas_delta_cgs'])>8*np.finfo(float).eps*delta_scale:
                raise ValueError('actual endpoint gas delta differs from logged increment')
            if a['config']['problem']=='radiation_wave':
                detail=weak_wave_allowance(a,b,end,dt);allowance=detail['allowance_cgs']
                branch.append(dict(step=row['step'],**detail))
        else:
            # Without immutable fluid stages the original absolute-source gate
            # remains applicable; a weak-wave allowance cannot be inferred.
            c=json.loads((run/'run_summary.json').read_text())['config']
            scale=c['unit_density']*c['unit_velocity']**2*c['unit_length']**c['ndim']
            fluid_cgs=row.get('fluid_boundary_integral_solver',0)*scale
        residual=abs(gas+fluid_cgs-source)
        relative=residual/max(absolute+absfluid,1e-300)
        worst=max(worst,relative)
        limit=1e-10*((absolute+absfluid) if allowance else max(absolute+absfluid,1.))+allowance
        if residual>limit:
            original=dict(step=row['step'],status='FAIL',absolute_residual_cgs=residual,
                          original_limit_cgs=limit,original_scaled_defect=relative)
            original_failures.append(original)
            # Option A is separate from the historical frozen weak-wave branch.
            # Only independently authenticated raw coupled cells can qualify.
            if not book['fluid'] or allowance:
                raise ValueError('single-step original FAIL; exact storage certificate unavailable '+str(original))
            from radiation_exact_certificate import exact_storage_certificate
            try:
                proof=[]
                for folder in book['fluid_folders']:
                    _,raw_fields,raw_meta=stage_fields(folder,True)
                    proof.append(read_stage_energy(folder,raw_fields,raw_meta,retain_raw=True))
                detail=exact_storage_certificate(*proof,end,dt,original_limit_cgs=limit,
                                                 dt_seconds=row['dt_seconds'],normalization_cgs=absolute+absfluid)
            except Exception as exc:
                raise ValueError('single-step original FAIL; exact certificate failed '+str(original)+'; '+str(exc)) from exc
            accepted_limit=limit+detail['storage_bound_cgs']
            detail.update(original, status='qualified_with_exact_storage_bound',
                          original_status='FAIL',qualified_limit_cgs=accepted_limit)
            exact_branch.append(detail)
            if residual>accepted_limit:
                raise ValueError('single-step original FAIL exceeds exact storage bound '+str(detail))
        cumulative_residual+=gas+fluid_cgs-source;cumulative_limit+=limit
        if allowance:
            branch[-1].update(unfloored_source_relative_error=residual/max(absolute,1e-300),
                              absolute_residual_cgs=residual,ratio_to_accepted_bound=residual/limit)
    if abs(cumulative_residual)>cumulative_limit:
        raise ValueError('cumulative actual gas/fluid/RK source defect')
    return dict(status='pass',accepted_steps=len(rows),raw_RHS_stages=stages,
                max_single_step_algebraic_defect=worst,
                weak_wave_arithmetic_branch=branch,
                original_single_step_failures=original_failures,
                exact_storage_certificate_branch=exact_branch,
                cumulative_storage_allowance_cgs=0.,
                cumulative_signed_energy_residual_cgs=cumulative_residual,
                cumulative_accepted_error_bound_cgs=cumulative_limit)
