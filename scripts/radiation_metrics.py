"""Validate radiation ledgers, raw RK stages, and accepted output fields."""
import hashlib,json,math,pathlib,sys
import h5py
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'solver/tools/rt'))
from validate_faces import validate_faces

def checked_integer(value, name, minimum=0):
    if type(value) is not int or value<minimum:
        raise ValueError('invalid integer identity '+name)
    return value


def checked_number(value, name):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('nonfinite/non-numeric '+name)
    return value


def integer_ids(dataset, name):
    value=dataset[:]
    if value.dtype.kind not in 'iu' or value.ndim!=1:
        raise ValueError('invalid integral dataset '+name)
    if value.size and (np.any(value<0) or np.any(value>np.iinfo(np.int64).max)):
        raise ValueError('out-of-range integral dataset '+name)
    return value.astype(np.int64)


def stage_identity(record, accepted_output=False):
    for key in ('state_version','attempt'):checked_integer(record[key],key)
    allowed=(-1,) if accepted_output else (0,1)
    if type(record['stage']) is not int or record['stage'] not in allowed:raise ValueError('invalid RK/output stage identity')


def accepted_output_context(path,manifest,context):
    from nd_metrics import assemble
    if path.name!=f"state_{manifest['state_version']}":raise ValueError('accepted directory/state_version mismatch')
    if type(manifest['attempt']) is not int or manifest['attempt']!=0:raise ValueError('accepted output attempt must be zero')
    if context is None:raise ValueError('accepted output needs actual output context')
    context=pathlib.Path(context);run=path.parent.parent
    if context.name!='manifest.json' or context.parent.parent.resolve()!=run.resolve() or not (context.parent.name.startswith('event_') or context.parent.name=='snapshot_final'):
        raise ValueError('accepted output context is not same-run committed output')
    actual=assemble(context);m=actual['metadata']
    if type(m['clock']['nstep']) is not int or m['clock']['nstep']!=manifest['state_version']:
        raise ValueError('accepted context state_version mismatch')
    return actual


def stage_fields(path, return_fields=False, accepted_context=None):
    manifest=json.loads((path/'manifest.json').read_text())
    accepted_output=path.parent.name=='radiation_accepted'
    stage_identity(manifest,accepted_output)
    output=accepted_output_context(path,manifest,accepted_context) if accepted_output else None
    if not accepted_output and accepted_context is not None:raise ValueError('RHS cannot take accepted output context')
    if manifest.get('format')!='map.radiation.rhs.audit.v1':raise ValueError('unsupported radiation RHS format')
    if manifest.get('status')!='success':raise ValueError('uncommitted radiation RHS audit')
    fields={};face_records=[];cut_records=[];hybrid_records=[];seen=None;meta=None
    hybrid=None
    scalar=['rho','internal_energy_cgs','T','chi','B','J','Qabs','Qface','mixing_w','Qrad','Qdiv','material_center_valid']
    if not isinstance(manifest['shards'],list) or not manifest['shards']:raise ValueError('empty radiation shards')
    shard_ranks=set();shard_files=set()
    for shard in manifest['shards']:
        rank=checked_integer(shard['rank'],'radiation shard rank');name=shard['file']
        if not isinstance(name,str) or pathlib.Path(name).name!=name or name in shard_files or rank in shard_ranks:raise ValueError('unsafe/duplicate radiation shard identity')
        shard_files.add(name);shard_ranks.add(rank)
        file=path/name
        if file.resolve().parent!=path.resolve():raise ValueError('unsafe radiation shard path')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=shard['sha256']:raise ValueError('radiation RHS shard SHA mismatch')
        with h5py.File(file) as f:
            current=json.loads(bytes(f['metadata'][:]))
            stage_identity(current,accepted_output)
            if accepted_output:
                if current.get('accepted_state') is not True or current['attempt']!=0:raise ValueError('accepted output flag/attempt mismatch')
                if current['config']!=output['metadata']['config'] or current['build']!=output['metadata']['build']:raise ValueError('accepted output config/build mismatch')
            if not accepted_output and current.get('accepted_state') is True:raise ValueError('RHS audit cannot be an accepted output')
            if current.get('format')!=manifest['format'] or checked_integer(current['rank'],'radiation metadata rank')!=rank:raise ValueError('radiation shard format/rank mismatch')
            for key in ['state_version','attempt','stage']:
                if current[key]!=manifest[key]:raise ValueError('radiation RHS stage identity mismatch')
            if meta is None:
                meta=current;count=math.prod(meta['augmented_shape']);seen=np.zeros(count,dtype=int)
                hybrid=meta['config']['radiation'].get('hybrid')
                if hybrid is not None:
                    scalar.append('Q_SC_defect')
            else:
                for key in ['config','build','shape','augmented_shape','block_shape','lower_cm','upper_cm','periodic_axes']:
                    if current[key]!=meta[key]:raise ValueError('radiation RHS cross-rank identity mismatch')
            ids=integer_ids(f['global_node_ids'],'global_node_ids')
            if f['Qrad'].dtype.kind!='f' or f['Qrad'].dtype.itemsize!=8:raise ValueError('raw Qrad is not binary64')
            if np.any(ids<0) or np.any(ids>=len(seen)) or len(np.unique(ids))!=len(ids):raise ValueError('invalid RHS node IDs')
            seen[ids]+=1
            for name in scalar+['F']+(['I'] if meta['output_intensity'] else []):
                value=f[name][:]
                if not np.isfinite(value).all():raise ValueError('nonfinite RHS field '+name)
                if name!='I' and value.shape!=((len(ids),3) if name=='F' else (len(ids),)):raise ValueError('RHS field shape mismatch '+name)
                angular=name=='I'
                shape=(value.shape[0],len(seen)) if angular else (len(seen),3) if name=='F' else (len(seen),)
                if name not in fields:fields[name]=np.empty(shape)
                if angular:fields[name][:,ids]=value
                else:fields[name][ids]=value
            faces={key:f[key][:] for key in ['face_id','face_anchor_global_id','face_normal','face_owner_rank','face_position_cm','Fface']+(['Iface'] if meta['output_intensity'] else [])}
            for key in ['face_id','face_anchor_global_id','face_normal','face_owner_rank']:
                faces[key]=integer_ids(f[key],key)
            if any(len(faces[key])!=len(faces['face_id']) for key in ['face_anchor_global_id','face_normal','face_owner_rank','Fface','face_position_cm']):raise ValueError('RHS face field coverage mismatch')
            if not np.isfinite(faces['Fface']).all() or not np.isfinite(faces['face_position_cm']).all():raise ValueError('nonfinite RHS face field')
            if not np.isin(faces['face_anchor_global_id'],ids).all() or np.any(faces['face_owner_rank']!=shard['rank']):raise ValueError('RHS face owner mismatch')
            if hybrid is not None:
                hybrid_records.append(current.get('hybrid'))
                for key in ('Fface_native_SC','Fface_native_diffusion','Fface_weight_SC'):
                    value=f[key][:]
                    if value.shape != (len(faces['face_id']),) or not np.isfinite(value).all():
                        raise ValueError('invalid hybrid face field '+key)
                    faces[key]=value
                cut_keys = ('hybrid_cut_anchor_global_id','hybrid_cut_B_chi_gradB_cgs')
                if accepted_output or any(key in f for key in cut_keys):
                    cut_ids = integer_ids(f[cut_keys[0]],cut_keys[0])
                    cut_data=f[cut_keys[1]][:]
                    stride=math.prod(meta['augmented_shape'][:meta['config']['ndim']-1])
                    if (cut_data.shape!=(len(cut_ids),5) or not np.isfinite(cut_data).all() or
                            np.any(cut_data[:,:2]<=0.) or not np.isin(cut_ids+stride,ids).all()):
                        raise ValueError('invalid hybrid photospheric cut material')
                    cut_records.append((cut_ids,cut_data))
            face_records.append(faces)
            for key in ['angles','weights']:
                value=f[key][:]
                if not np.isfinite(value).all():raise ValueError('nonfinite RHS angular field '+key)
                if key in fields and not np.array_equal(fields[key],value):raise ValueError('RHS angle identity mismatch')
                fields[key]=value
    if np.any(seen!=1):raise ValueError('RHS ownership missing/duplicate')
    fields['faces']={key:np.concatenate([record[key] for record in face_records],axis=1 if key=='Iface' else 0) for key in face_records[0]}
    if cut_records:
        cut_ids = np.concatenate([item[0] for item in cut_records])
        cut_data = np.concatenate([item[1] for item in cut_records])
        order = np.argsort(cut_ids)
        cut = hybrid['cut_cells']
        expected = np.arange(cut*stride,(cut+1)*stride)
        if not np.array_equal(cut_ids[order],expected):
            raise ValueError('hybrid photospheric cut ownership missing/duplicate')
        fields['hybrid_cut_anchor_global_id']=cut_ids[order]
        fields['hybrid_cut_B_chi_gradB_cgs']=cut_data[order]
    if accepted_output:
        mask=fields['material_center_valid'].astype(bool)
        if not np.array_equal(fields['T'][mask].reshape(tuple(meta['config']['global_shape'][::-1])),output['radiation_diagnostics'][0]):raise ValueError('accepted output T differs from actual same-version output')
    d=meta['config']['ndim'];c=dict(ndim=d,shape=meta['shape'][:d],periodic_axes=meta['periodic_axes'][:d],lower_cm=meta['lower_cm'][:d],upper_cm=meta['upper_cm'][:d])
    s=dict(augmented_shape=meta['augmented_shape'],output_intensity=meta['output_intensity'],hybrid=hybrid)
    s['heating_depth_rule']=meta.get('heating_depth_rule','local_cell')
    checks=validate_faces(c,s,fields)
    if not all(checks.values()):raise ValueError('RHS shared-face reconstruction failed '+str(checks))
    B=5.670374419e-5/np.pi*fields['T']**4
    source_nodes = np.ones(B.shape,dtype=bool) if hybrid is None else fields['chi'] > 0.
    scale=max(float(np.max(abs(B[source_nodes]))),1e-300)
    if not np.allclose(B[source_nodes],fields['B'][source_nodes],rtol=1e-12,atol=scale*1e-13):
        raise ValueError('RHS Planck source mismatch')
    J=fields['J']
    if 'I' in fields:
        J=fields['weights']@fields['I']/(4*np.pi)
        F=np.einsum('a,ad,an->nd',fields['weights'],fields['angles'],fields['I'])
        if not np.allclose(J,fields['J'],rtol=1e-12,atol=scale*1e-13) or not np.allclose(F,fields['F'],rtol=1e-12,atol=scale*1e-12):raise ValueError('RHS intensity moments mismatch')
    q=4*np.pi*fields['chi']*(J-B);qscale=max(float(np.max(abs(q))),scale*max(float(np.max(fields['chi'])),1e-300))
    material = np.ones(q.shape,dtype=bool) if hybrid is None else fields['material_center_valid'].astype(bool)
    if not np.allclose(q[material],fields['Qabs'][material],rtol=1e-11,atol=qscale*1e-12):
        raise ValueError('RHS absorption heating mismatch')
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
    if not all(math.isfinite(v) for v in budgets.values()):raise ValueError('nonfinite reconstructed radiation budget')
    if hybrid is not None:
        from hybrid_flux_admission import replay_flux_admission,verify_flux_admission
        flux_admission = replay_flux_admission(fields,meta)
        if flux_admission is not None:
            for recorded in hybrid_records:
                verify_flux_admission(flux_admission,recorded)
            fields["hybrid_flux_admission"] = flux_admission
    return (budgets,fields,meta) if return_fields else budgets

def audit_input_mode(summary):
    """Recover audit request from the hash-authenticated original solver input."""
    command=summary.get('command',[])
    if not isinstance(command,list) or command.count('--input')!=1:raise ValueError('audit mode input identity unavailable')
    at=command.index('--input')
    if at+1>=len(command) or not isinstance(command[at+1],str):raise ValueError('audit input path unavailable')
    path=pathlib.Path(command[at+1])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=summary.get('input_sha256'):
        raise ValueError('audit mode input hash unavailable/mismatch')
    options={}
    for line in path.read_text().splitlines():
        line=line.split('#',1)[0].strip()
        if not line:continue
        if '=' not in line:raise ValueError('malformed audit input')
        key,value=(x.strip() for x in line.split('=',1))
        if key in options:raise ValueError('duplicate audit input key')
        options[key]=value
    mode=options.get('radiation_audit','none')
    if mode not in ('none','stages','moments','events'):raise ValueError('unsupported audit input mode')
    if summary.get('radiation_audit_mode',mode)!=mode:raise ValueError('radiation audit mode disagrees with input')
    return mode


def audit_accepted_events(run, summary):
    from nd_metrics import events
    manifests = {}
    for event in events(run):
        context = json.loads(event.read_text())
        if context['config']!=summary['config'] or context['build']!=summary['build']:
            raise ValueError('accepted radiation event/run config/build mismatch')
        if context['input_sha256']!=summary['input_sha256']:
            raise ValueError('accepted radiation event/run input mismatch')
        step = checked_integer(context['clock']['nstep'],'accepted event nstep')
        manifests.setdefault(f'state_{step}',event)
    root = run/'radiation_accepted'
    if not root.is_dir() or {item.name for item in root.iterdir()}!=manifests.keys():
        raise ValueError('accepted radiation event coverage mismatch')
    for name,event in manifests.items():
        directory = root/name
        manifest = json.loads((directory/'manifest.json').read_text())
        if manifest.get('output_mode')!='moments_faces':
            raise ValueError('accepted radiation event requires moments and faces')
        _, _, meta = stage_fields(directory, return_fields=True, accepted_context=event)
        if meta['output_intensity'] is not False:
            raise ValueError('unexpected angular intensity in accepted radiation event')
    return len(manifests)


def audit_quiet_endpoint(run, summary, final_manifest):
    """Check the saved energy budget in an explicitly requested timing run."""
    if ('radiation' not in summary['config'] or
        '--benchmark-quiet' not in summary['command'] or
        summary.get('radiation_scalar_trace') != 'off_benchmark_quiet' or
        audit_input_mode(summary) != 'none'):
        raise ValueError('performance validation requires quiet radiation with audit=none')
    for name in ('radiation_steps.jsonl', 'radiation_audit', 'radiation_accepted'):
        if (run / name).exists():
            raise ValueError('unexpected trace in quiet timing output: ' + name)
    clock = json.loads(pathlib.Path(final_manifest).read_text())['clock']
    budget = json.loads((run / 'radiation_budget.json').read_text())
    if (clock['nstep'] != summary['nstep'] or budget['accepted_steps'] != clock['nstep']
        or budget['time'] != clock['time'] or budget['rejected_attempts'] != summary['rejected_attempts']):
        raise ValueError('quiet endpoint budget clock mismatch')
    for key in ('source_cgs', 'absolute_source_cgs', 'boundary_cgs', 'absolute_boundary_cgs'):
        value = checked_number(budget[key], key)
        if value != clock['radiation_budget'][key] or value != summary['radiation_cumulative_budget'][key]:
            raise ValueError('quiet endpoint radiation budget mismatch: ' + key)
    return dict(status='pass', evidence_mode='quiet_endpoint_only', endpoint_step=clock['nstep'],
                independently_certified_raw_stages=0, per_step_energy_checked=False)


def audit_radiation(run):
    from radiation_fluid_metrics import read_stage_energy,read_endpoint_energy,weak_wave_allowance
    run=pathlib.Path(run);summary=json.loads((run/'run_summary.json').read_text())
    accepted=checked_integer(summary['new_accepted_steps'],'new_accepted_steps')
    terminal_step=checked_integer(summary['nstep'],'terminal nstep')
    terminal_time=checked_number(summary['time'],'terminal time')
    parent=summary.get('restart_parent')
    if parent is None:initial_step=0;initial_time=0.
    elif isinstance(parent,dict):
        initial_step=checked_integer(parent['nstep'],'restart nstep');initial_time=checked_number(parent['time'],'restart time')
    else:raise ValueError('malformed restart parent clock')
    if terminal_step-initial_step!=accepted or terminal_time<initial_time:raise ValueError('accepted summary step/time range mismatch')
    ledger=run/'radiation_steps.jsonl'
    rows=[json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    if len(rows)!=accepted:raise ValueError('accepted radiation ledger coverage mismatch')
    if not accepted and terminal_time!=initial_time:raise ValueError('zero-step accepted clock mismatch')
    solar_rows = None
    if 'solar_column' in summary['config']:
        from solar_metrics import accepted_solar_steps
        solar_rows = {row['step']:row for row in accepted_solar_steps(run, summary)}
    raw_available=(run/'radiation_audit').is_dir()
    mode = None
    if 'radiation_audit_mode' in summary or (accepted and not raw_available):
        mode = audit_input_mode(summary)
    accepted_events = 0
    if mode == 'events':
        if (run/'radiation_audit').exists():
            raise ValueError('unexpected radiation RK stage audits in events mode')
        accepted_events = audit_accepted_events(run,summary)
    elif accepted and not raw_available and mode != 'none':
        raise ValueError('required accepted radiation raw audits missing')
    worst=0.;stages=0;books=[]
    previous=None;snap_proofs=[]
    for row in rows:
        checked_integer(row['step'],'accepted step',1);checked_integer(row['attempt'],'accepted attempt')
        for key in ['dt_solver','dt_seconds','time_start','time_end','gas_delta_cgs','source_integral_cgs','fluid_boundary_integral_solver']:checked_number(row[key],key)
        c=summary['config']
        solar = None if solar_rows is None else solar_rows[row['step']]
        if solar is not None and any(solar[key]!=row[key] for key in ('attempt','dt_solver','time_start')):
            raise ValueError('solar/radiation accepted stage identity mismatch')
        if row['dt_seconds']!=row['dt_solver']*(c['unit_length']/c['unit_velocity']):raise ValueError('RK dt unit mismatch')
        if row['step']!=initial_step+len(books)+1:raise ValueError('accepted step range mismatch')
        if row is rows[0] and row['time_start']!=initial_time:raise ValueError('accepted initial clock mismatch')
        if not isinstance(row['stages'],list):raise ValueError('invalid accepted stages')
        for entry in row['stages']:
            stage_identity(entry)
            for key in ['volume_source_cgs','absolute_source_cgs','boundary_flux_cgs','absolute_boundary_flux_cgs']:checked_number(entry[key],key)
            if entry['absolute_source_cgs']<0 or entry['absolute_boundary_flux_cgs']<0:raise ValueError('negative absolute RK budget')
        if len(row['stages'])!=2 or [e['stage'] for e in row['stages']] != [0,1]:
            raise ValueError('accepted RK stage order/coverage mismatch')
        if (not math.isfinite(row['dt_solver']) or row['dt_solver']<=0 or
            not math.isfinite(row['dt_seconds']) or row['dt_seconds']<=0 or
            any(e['state_version']!=row['step']-1 or e['attempt']!=row['attempt'] for e in row['stages'])):
            raise ValueError('accepted RK ledger identity mismatch')
        if previous is not None:
            if row['step']!=previous['step']+1:raise ValueError('accepted RK trajectory gap')
            if row['time_start']!=previous['time_end']:
                from radiation_clock import event_snap
                snap_proofs.append(event_snap(run,summary,previous,row['time_start']))
        previous=row
        if row['time_end']!=row['time_start']+row['dt_solver']:raise ValueError('RK accepted clock is not actual pre-snap dt sum')
        expected_source=0.;absolute=0.;expected_boundary=0.;fluid_stages=[];fluid_folders=[]
        for entry in row['stages']:
            if raw_available:
                attempt=run/'radiation_audit'/f"step_{entry['state_version']}_attempt_{entry['attempt']}"
                status=json.loads((attempt/'attempt_status.json').read_text())
                for key in ['state_version','attempt']:checked_integer(status[key],'attempt status '+key)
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
                if "hybrid_flux_admission" in fields:
                    from hybrid_flux_admission import verify_flux_admission
                    verify_flux_admission(fields["hybrid_flux_admission"],entry.get("hybrid"))
                if meta['config']['radiation']['mode'] in ('coupled','thermal_only'):
                    stage_fluid = read_stage_energy(folder,fields,meta)
                    if solar is not None:
                        stage_solar = solar['stages'][entry['stage']]
                        work_scale = max(stage_fluid['absolute_gravity_work'], 1e-300)
                        if abs(stage_solar['gravity_work']-stage_fluid['gravity_work']) > 1e-11 * work_scale:
                            raise ValueError('raw solar gravity-work stage mismatch')
                        for i, side in enumerate(('lower','upper')):
                            for key, values in [('mass',stage_fluid['solar_mass']),
                                                ('potential',stage_fluid['solar_potential'])]:
                                expected = values[i]
                                actual = stage_solar[key+'_'+side]
                                if abs(expected-actual)>1e-11*max(abs(expected),abs(actual),1.):
                                    raise ValueError('raw solar '+key+' stage mismatch')
                    fluid_stages.append(stage_fluid);fluid_folders.append(folder)
            else:raw=entry
            weight=.5*row['dt_seconds'];expected_source+=weight*raw['volume_source_cgs'];absolute+=weight*raw['absolute_source_cgs'];expected_boundary+=weight*raw['boundary_flux_cgs']
        if solar is not None:
            energy_unit = (c['unit_density'] * c['unit_velocity']**2 * c['unit_length']**c['ndim'])
            solar_integrals = solar['integrals']
            if abs(solar_integrals['radiation_heating']*energy_unit-expected_source) > 1e-10*max(absolute,1.):
                raise ValueError('solar and radiation RK heating ledgers disagree')
            outward = (solar_integrals['radiation_lower']+solar_integrals['radiation_upper'])*energy_unit
            if abs(outward-expected_boundary) > 1e-10*max(absolute,abs(expected_boundary),1.):
                raise ValueError('solar and radiation RK boundary ledgers disagree')
        error=abs(row['source_integral_cgs']-expected_source)/max(absolute,1)
        if error>1e-10:raise ValueError('RK weighted source mismatch')
        books.append(dict(row=row,source=expected_source,absolute=absolute,fluid=fluid_stages,fluid_folders=fluid_folders))
    if rows:
        if rows[-1]['step']!=terminal_step:raise ValueError('accepted terminal step mismatch')
        if rows[-1]['time_end']!=terminal_time:
            from radiation_clock import event_snap
            snap_proofs.append(event_snap(run,summary,rows[-1],terminal_time))
    branch=[];exact_branch=[];original_failures=[];cumulative_residual=0.;cumulative_limit=0.
    for i,book in enumerate(books):
        row=book['row'];absolute=book['absolute'];source=book['source']
        allowance=0.;absfluid=0.;fluid_cgs=0.;gravity_cgs=0.;gas=row['gas_delta_cgs']
        if book['fluid']:
            a,b=book['fluid'];dt=row['dt_solver'];scale=a['energy_unit']
            if 'fluid_reconstruction_mode' in row and any(s['reconstruction_mode']!=row['fluid_reconstruction_mode'] for s in [a,b]):
                raise ValueError('accepted ledger fluid reconstruction mode mismatch')
            fluid_cgs=.5*dt*(a['boundary']+b['boundary'])*scale
            absfluid=.5*dt*(a['absolute_boundary']+b['absolute_boundary'])*scale
            gravity_cgs=.5*dt*(a['gravity_work']+b['gravity_work'])*scale
            if abs(fluid_cgs-row['fluid_boundary_integral_solver']*scale)>1e-12*max(absfluid,1.):
                raise ValueError('raw fluid boundary ledger mismatch')
            if i+1<len(books):
                nxt=books[i+1]['fluid'][0]
                if nxt['config']!=a['config'] or nxt['build']!=a['build'] or nxt['state_version']!=a['state_version']+1: raise ValueError('accepted endpoint link identity mismatch')
                end=nxt['E']
            else: end=read_endpoint_energy(run,a,terminal_time)
            for proof in snap_proofs:
                state=a['E'] if proof['state_version']==a['state_version'] else end if proof['state_version']==row['step'] else None
                if state is not None and hashlib.sha256(state.tobytes()).hexdigest()!=proof['energy_sha256']:raise ValueError('event snap raw energy is not the same accepted state')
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
            if solar_rows is not None:
                gravity_cgs=solar_rows[row['step']]['integrals']['gravity_work']*scale
        residual=abs(gas+fluid_cgs-source-gravity_cgs)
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
        cumulative_residual+=gas+fluid_cgs-source-gravity_cgs;cumulative_limit+=limit
        if allowance:
            branch[-1].update(unfloored_source_relative_error=residual/max(absolute,1e-300),
                              absolute_residual_cgs=residual,ratio_to_accepted_bound=residual/limit)
    if abs(cumulative_residual)>cumulative_limit:
        raise ValueError('cumulative actual gas/fluid/RK source defect')
    evidence = 'accepted_events_and_ledger' if mode == 'events' else (
        'zero_step_no_rhs' if not accepted else 'independent_raw' if raw_available else 'ledger_only')
    return dict(status='pass',accepted_steps=len(rows),raw_RHS_stages=stages,
                authenticated_radiation_events=accepted_events,
                max_single_step_algebraic_defect=worst,
                weak_wave_arithmetic_branch=branch,
                original_single_step_failures=original_failures,
                exact_storage_certificate_branch=exact_branch,
                evidence_mode=evidence,
                independently_certified_raw_stages=stages,
                authenticated_event_clock_snaps=snap_proofs,
                cumulative_storage_allowance_cgs=0.,
                cumulative_signed_energy_residual_cgs=cumulative_residual,
                cumulative_accepted_error_bound_cgs=cumulative_limit)
