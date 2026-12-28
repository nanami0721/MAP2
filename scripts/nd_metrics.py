"""Raw-field reader and checks for D/V production manifests (schemas 3–6)."""
import hashlib,json,pathlib
import h5py
import numpy as np
from radiation_arithmetic import qabs_identity_consistent

EOS_TABLE_OVERRIDE=None
EOS_DEFAULTS={'eos':'ideal_gas','unit_density':1,'unit_length':1,'unit_velocity':1,'eos_table_sha256':'none','eos_atomic_sha256':'none','eos_abundance_sha256':'none','eos_energy_zero':'ideal-gas-thermal-zero'}
CONSERVATION_TOL = 2e-11
def set_table_override(path):
    global EOS_TABLE_OVERRIDE
    EOS_TABLE_OVERRIDE=path
def canonical_eos_config(config):
    result=dict(EOS_DEFAULTS);result.update(config);return result

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def events(run):
    p=pathlib.Path(run)
    if p.is_file():return [p]
    out=sorted(x for x in p.glob('event_*/manifest.json') if not x.parent.name.endswith('.tmp'))
    if (p/'snapshot_final/manifest.json').exists():out.append(p/'snapshot_final/manifest.json')
    if not out:raise ValueError('no committed field events')
    return out

def is_schema3(run):
    try:return json.loads(events(run)[0].read_text()).get('schema_version') in (3,4,5,6)
    except (ValueError,FileNotFoundError):return False

def validate_deep_metadata(manifest):
    config = manifest['config']
    identity = config['deep_convection']
    if (config['problem'] != 'deep_convection' or config['ndim'] != 3 or
            config['ncomp'] != 3 or config['eos'] != 'ideal_gas' or
            config['boundary'] != ['periodic', 'periodic', 'closed'] or
            config['bounds'][4:] != [0, 2.2] or identity['vertical_axis'] != 2 or
            identity['gravity_solver'] != -1 or 'solar_column' in config):
        raise ValueError('invalid deep convection physical identity')
    encoded = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(encoded).hexdigest() != manifest['deep_identity_sha256']:
        raise ValueError('deep convection physical identity hash mismatch')
    if identity['forcing_scheme'] != 'deep_fv_pressure_gaussian_v1':
        raise ValueError('unrecognized deep forcing scheme')
    budget = manifest['clock']['deep_budget']
    nz = config['global_shape'][2]
    for name, count, sign in (
            ('mass_flux_integral', nz + 1, 0),
            ('energy_flux_integral', nz + 1, 0),
            ('heating_integral', nz, 1), ('cooling_integral', nz, -1)):
        values = np.asarray(budget[name], dtype=float)
        if (values.shape != (count,) or not np.isfinite(values).all() or
                np.any(sign * values < 0)):
            raise ValueError('invalid deep convection budget ' + name)
    if not np.isfinite([budget['gravity_work_integral'],
                        budget['gravity_force_integral']]).all():
        raise ValueError('invalid deep convection gravity budget')

def assemble(manifest):
    p=pathlib.Path(manifest);m=json.loads(p.read_text());c=m['config'];d=c['ndim'];v=c['ncomp']
    if (d,v) not in [(1,1),(1,2),(1,3),(2,2),(2,3),(3,3)]:raise ValueError('illegal D/V')
    if m['schema_version']==3 and c.get('eos','ideal_gas')!='ideal_gas':raise ValueError('schema3 is legacy ideal_gas only')
    if m['schema_version'] in (4,5,6):
        for key in EOS_DEFAULTS:
            if key not in c:raise ValueError('schema4 EOS identity missing '+key)
    for key in ['unit_density','unit_length','unit_velocity']:
        if not np.isfinite(c.get(key,1)) or c.get(key,1)<=0:raise ValueError('invalid EOS unit '+key)
    mag=c['physics']=='ideal_mhd';nv=2+v+(v-d if mag else 0)
    nx,ny,nz=c['global_shape'];bx,by,bz=c['block_shape'];nbx,nby,nbz=nx//bx,ny//by,nz//bz
    expected=[dict(name='rho',index=0,centering='Cell')]+[dict(name='m'+'xyz'[a],index=1+a,centering='Cell') for a in range(v)]+[dict(name='E',index=1+v,centering='Cell')]
    if mag:expected += [dict(name='B'+'xyz'[a],index=2+v+a-d,centering='Cell') for a in range(d,v)]+[dict(name='B'+'xyz'[a]+'Face',centering='Face'+'XYZ'[a]) for a in range(d)]
    if m['schema_version'] not in (3,4,5,6) or m['fields']!=expected:raise ValueError('field schema mismatch')
    if m['schema_version'] == 6:
        validate_deep_metadata(m)
    elif 'deep_convection' in c or c['problem'] == 'deep_convection':
        raise ValueError('deep convection requires schema6 physical identity')
    arrays={'U':np.full((nv,nz,ny,nx),np.nan)}
    if m['schema_version']==5:
        if 'radiation' not in c or m.get('radiation_diagnostic_state_version')!=m['clock']['nstep']:
            raise ValueError('missing/stale radiation identity/diagnostic state')
        encoded=json.dumps(c['radiation'],sort_keys=True,separators=(',',':')).encode()
        if hashlib.sha256(encoded).hexdigest()!=m.get('radiation_identity_sha256'):
            raise ValueError('radiation physical identity hash mismatch')
        if c['radiation']['tau_switch']!=.1:raise ValueError('unapproved radiation mixing switch')
        arrays['radiation_diagnostics']=np.full((10,nz,ny,nx),np.nan)
    elif 'radiation' in c:raise ValueError('non-radiating schemas must have radiation-off semantics')
    if mag:
        for a in range(d):
            n=[nx,ny,nz];n[a]+=1;arrays['B'+'xyz'[a]+'Face']=np.full((1,n[2],n[1],n[0]),np.nan)
    metadata=dict(m);metadata.pop('shards');seen=set()
    for sh in m['shards']:
        rel=pathlib.Path(sh['file'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('unsafe shard path')
        file=p.parent/rel
        if sha(file)!=sh['sha256']:raise ValueError('shard SHA256 mismatch')
        with h5py.File(file,'r') as f:
            if json.loads(bytes(f['metadata'][:]))!=metadata:raise ValueError('embedded metadata mismatch')
            ids=sh['block_ids']
            if f['block_ids'].shape!=(len(ids),) or f['block_ids'][:].tolist()!=ids:raise ValueError('block IDs mismatch')
            for ident in ids:
                if ident in seen or not 0<=ident<nbx*nby*nbz:raise ValueError('duplicate/invalid block')
                seen.add(ident)
            for name,glob in arrays.items():
                a=next((i for i in range(d) if name=='B'+'xyz'[i]+'Face'),-1)
                n=[bx,by,bz]
                if a>=0:n[a]+=1
                shape=(len(ids),glob.shape[0],n[2],n[1],n[0])
                if f[name].shape!=shape:raise ValueError('raw field shape mismatch '+name)
                raw=f[name][:]
                if not np.isfinite(raw).all():raise ValueError('nonfinite raw field')
                for b,ident in enumerate(ids):
                    x=ident%nbx*bx;y=ident//nbx%nby*by;z=ident//(nbx*nby)*bz
                    dest=glob[:,z:z+n[2],y:y+n[1],x:x+n[0]];mask=np.isfinite(dest)
                    if not np.array_equal(dest[mask],raw[b][mask]):raise ValueError('conflicting shared face')
                    dest[:]=raw[b]
    if len(seen)!=nbx*nby*nbz or any(not np.isfinite(a).all() for a in arrays.values()):raise ValueError('block/field coverage incomplete')
    u=arrays['U'];rho=u[0];vel=u[1:1+v]/rho;B=np.zeros((v,nz,ny,nx));div=np.zeros_like(rho);dx=[(c['bounds'][2*a+1]-c['bounds'][2*a])/c['global_shape'][a] for a in range(3)]
    if mag:
        for a in range(d):
            face=arrays['B'+'xyz'[a]+'Face'][0];axis=2-a
            B[a]=.5*(np.take(face,range(face.shape[axis]-1),axis)+np.take(face,range(1,face.shape[axis]),axis));div+=np.diff(face,axis=axis)/dx[a]
            if c['boundary'][a]=='periodic' and not np.array_equal(np.take(face,0,axis),np.take(face,-1,axis)):raise ValueError('periodic shared face mismatch')
        for a in range(d,v):B[a]=u[2+v+a-d]
    thermal=u[1+v]-.5*rho*np.sum(vel*vel,axis=0)-.5*np.sum(B*B,axis=0)
    if c.get('eos','ideal_gas')=='ideal_gas': pressure=(c['gamma']-1)*thermal
    elif c['eos']=='hydrogen_saha':
        # Independent vectorized bisection; no production inversion or T cache.
        kb=1.380649e-16;h=6.62607015e-27;me=9.1093837139e-28;mh=1.6735575e-24;chi=13.598434599702*1.602176634e-12
        rc=rho*c['unit_density']; ec=thermal/rho*c['unit_velocity']**2
        def direct(T):
            s=(2*np.pi*me*kb*T/h**2)**1.5*np.exp(-chi/(kb*T)); q=s/(rc/mh)
            x=np.where(q>1,2/(1+np.sqrt(1+4/np.maximum(q,1e-300))),2*np.sqrt(q)/(np.sqrt(q)+np.sqrt(q+4)))
            return kb/mh*(1.5*T*(1+x)+chi/kb*x),rc*kb/mh*T*(1+x)
        lo=np.full_like(rc,1.);hi=np.full_like(rc,1e9)
        if np.any(ec<direct(lo)[0]) or np.any(ec>direct(hi)[0]):raise ValueError('raw EOS energy range failure')
        for iteration in range(96):
            mid=(lo+hi)/2; energy,_=direct(mid);lo=np.where(energy<ec,mid,lo);hi=np.where(energy>=ec,mid,hi)
        energy,pressure=direct((lo+hi)/2);pressure/=c['unit_density']*c['unit_velocity']**2
        if np.max(np.abs(energy/ec-1))>1e-10:raise ValueError('independent EOS inversion residual')
    elif c['eos'] in ['solar_lte_table','solar_free_energy_table']:
        if c['eos']=='solar_lte_table':
            from solar_eos_reference import get_reference
        else:
            from free_energy_reference import get_reference
        locator=EOS_TABLE_OVERRIDE or m.get('eos_table_locator')
        if not locator:raise ValueError('solar table locator missing; provide --eos-table')
        reference=get_reference(locator,c['eos_table_sha256']);identity=reference.meta['identity']
        if identity['atomic_sha256']!=c['eos_atomic_sha256'] or identity['abundance_sha256']!=c['eos_abundance_sha256'] or identity['energy_zero']!=c['eos_energy_zero']:raise ValueError('independent EOS physical identity mismatch')
        thermo=reference.rho_e(rho*c['unit_density'],thermal/rho*c['unit_velocity']**2)
        pressure=thermo['p']/(c['unit_density']*c['unit_velocity']**2)
    else:raise ValueError('unsupported independent EOS validator')
    if rho.min()<=(1e-12 if c.get('eos','ideal_gas')=='ideal_gas' else 0) or pressure.min()<=(1e-12 if c.get('eos','ideal_gas')=='ideal_gas' else 0):raise ValueError('raw positivity failure')
    bscale=float(np.max(np.abs(B)));divmax=float(np.max(np.abs(div)))
    if c.get('eos','ideal_gas')=='ideal_gas':norm=divmax*min(dx[:d])/max(1.,bscale)
    else:norm=divmax*min(dx[:d])/bscale if bscale else (0. if divmax==0 else float('inf'))
    if norm>=1e-12:raise ValueError('raw face divB failure')
    if m['schema_version']==5:
        r=arrays['radiation_diagnostics'];config=c['radiation'];T,chi,J,Qabs,Qface,w,Qrad=r[:7]
        if np.any(T<=0) or np.any(chi<0) or np.any(r[8]<=0):raise ValueError('illegal radiation diagnostic material')
        Bsource=5.670374419e-5/np.pi*T**4
        rule=config.get('heating_depth_rule','local_cell')
        if rule=='top_column_bounded_local_cell_periodic_v1' and c['boundary'][d-1]!='periodic':
            dt=np.moveaxis(chi,3-d,0)*dx[d-1]*c['unit_length']
            above=np.zeros_like(dt)
            above[:-1]=np.cumsum(dt[:0:-1],axis=0)[::-1]
            depth=np.moveaxis(above+.5*dt,0,3-d)
        elif rule in ('local_cell','top_column_bounded_local_cell_periodic_v1'):
            depth=chi*max(dx[:d])*c['unit_length']
        else:
            raise ValueError('unknown radiation heating depth rule')
        x=(depth/.1)**2
        qscale=max(float(np.max(abs(Qabs))),float(np.max(abs(Qface))),1e-300)
        if not qabs_identity_consistent(Qabs,chi,J,Bsource,qscale):raise ValueError('radiation Qabs diagnostic mismatch')
        hybrid = config.get('hybrid')
        expected_w = np.exp(-x)
        if hybrid is None:
            expected = expected_w*Qabs+(-np.expm1(-x))*Qface
            expected[chi==0] = 0
            if not np.allclose(Qrad,expected,rtol=1e-12,atol=qscale*1e-12):
                raise ValueError('radiation mixed diagnostic mismatch')
        else:
            vertical = c['ndim'] - 1
            layers = c['global_shape'][vertical]
            cut, overlap = hybrid['cut_cells'], hybrid['overlap_cells']
            if not 0 < cut < cut+overlap <= layers:
                raise ValueError('invalid hybrid SC geometry')
            shape = [1,1,1]
            shape[2-vertical] = layers
            level = np.arange(layers).reshape(shape)
            active = np.broadcast_to(level >= cut, chi.shape)
            if np.any(chi[active]<=0) or np.any(chi[~active]!=0) or np.any(J[~active]!=0):
                raise ValueError('hybrid true-absorption coverage mismatch')
            blend = np.clip((level+.5-cut)/overlap,0.,1.)
            expected_w *= blend*blend*(3-2*blend)
            if not np.allclose(Qrad[~active],Qface[~active],rtol=1e-12,atol=qscale*1e-12):
                raise ValueError('hybrid deep diffusion heating mismatch')
        if not np.allclose(w,expected_w,rtol=1e-12,atol=1e-300):
            raise ValueError('radiation mixing diagnostic mismatch')
        if c['eos']=='ideal_gas':
            cv=1.380649e-16/(config['ideal_mu']*1.6735575e-24*(c['gamma']-1))
            actualT=thermal/rho*c['unit_velocity']**2/cv
            if not np.allclose(T,actualT,rtol=1e-12,atol=1e-10):raise ValueError('radiation T does not match accepted energy')
        elif c['eos']=='solar_free_energy_table':
            # Forward-check the stored accepted-state T against actual raw
            # internal energy with the existing public EOS inverse budget.
            # This also covers its documented endpoint snapping allowance.
            at_stored_T=reference._evaluate((rho*c['unit_density']).ravel(),np.log(T).ravel())
            target_energy=thermal/rho*c['unit_velocity']**2
            if np.max(abs(at_stored_T['e']/target_energy.ravel()-1))>1e-10:
                raise ValueError('radiation T does not match accepted energy')
    result=dict(U=u,B=B,p=pressure,div=div,metadata=m,divB_normalized=norm,dx=dx)
    if 'radiation_diagnostics' in arrays:result['radiation_diagnostics']=arrays['radiation_diagnostics']
    if c['eos'] == 'solar_free_energy_table' and 'solar_column' in c:
        result['temperature_K'] = thermo['T']
    if mag and ('solar_column' in c or 'deep_convection' in c):
        result['B_faces'] = [arrays['B'+'xyz'[axis]+'Face'][0] for axis in range(d)]
    return result

def deep_vertical_momentum(run, initial, final, summary, raw_final, initial_manifest):
    if summary.get('restart_parent'):
        initial = assemble(initial_manifest or summary['restart_parent']['manifest'])
    start_clock = initial['metadata']['clock']
    end_clock = final['metadata']['clock']
    if not summary.get('restart_parent') and (start_clock['time'] != 0 or start_clock['nstep'] != 0):
        raise ValueError('initial raw fields required for independent deep momentum budget')
    elapsed = end_clock['time'] - start_clock['time']
    if elapsed < 0:
        raise ValueError('negative deep momentum budget interval')

    identity = summary['config']['deep_convection']
    vertical = 1 + identity['vertical_axis']
    raw_initial = initial['U'][[0, vertical]].sum(axis=(1, 2, 3)) * np.prod(initial['dx'])
    mass_start, p_start = raw_initial
    mass_end, p_end = raw_final[[0, vertical]]
    inventory_scale = max(abs(mass_start), abs(mass_end))
    if abs(mass_end - mass_start) > CONSERVATION_TOL * inventory_scale:
        raise ValueError('closed deep raw fields disagree on total mass')

    key = 'gravity_force_integral'
    start_gravity = start_clock['deep_budget'][key]
    end_gravity = end_clock['deep_budget'][key]
    gravity = end_gravity - start_gravity
    budget = json.loads((pathlib.Path(run) / 'deep_budget.json').read_text())
    if budget['cumulative'][key] != end_gravity or budget['segment'][key] != gravity:
        raise ValueError('deep gravity impulse disagrees with raw-field clocks')
    # The RK mass is conserved at each RHS evaluation with closed normal walls.
    expected_gravity = identity['gravity_solver'] * elapsed * mass_start
    gravity_scale = max(abs(expected_gravity), abs(gravity))
    if not np.isfinite(gravity) or abs(gravity - expected_gravity) > CONSERVATION_TOL * gravity_scale:
        raise ValueError('deep gravity impulse disagrees with closed-box mass and elapsed time')

    wall = summary['boundary_flux_budget'][vertical]
    reported = summary['conservation_residual'][vertical]
    momentum_delta = p_end - p_start
    closure = momentum_delta + wall - gravity
    scale = max(abs(p_start), abs(p_end), abs(wall), abs(gravity)) or 1.
    if not np.isfinite([wall, closure, reported]).all() or (
            abs(closure - reported) > CONSERVATION_TOL * scale):
        raise ValueError('deep raw and reported vertical momentum residuals disagree')
    if abs(closure) > CONSERVATION_TOL * scale:
        raise ValueError('deep vertical momentum conservation residual')
    return {'raw_momentum_change': float(momentum_delta),
            'wall_momentum_flux_integral': wall, 'gravity_force_integral': gravity,
            'expected_gravity_force_integral': float(expected_gravity),
            'raw_residual': float(closure), 'reported_residual': reported, 'scale': float(scale),
            'relative_residual': float(abs(closure) / scale)}

def _audit_raw(run,initial_manifest=None):
    ev = events(run)
    s = json.loads((pathlib.Path(run) / 'run_summary.json').read_text())
    c = s['config']
    deep = 'deep_convection' in c
    if deep:
        first = last = assemble(ev[0])
        for path in ev[1:]:
            last = assemble(path)
        data = [first, last]
    else:
        data = [assemble(path) for path in ev]
        last = data[-1]
    raw = last['U']
    rho = raw[0]
    if not np.isclose(last['metadata']['clock']['time'],s['time'],rtol=0,atol=2e-14):raise ValueError('endpoint time mismatch')
    if not np.isclose(rho.min(),s['min_rho'],rtol=3e-13,atol=1e-14 if c.get('eos','ideal_gas')=='ideal_gas' else 0):raise ValueError('online/raw rho mismatch')
    if not np.isclose(last['p'].min(),s['min_p'],rtol=3e-12,atol=1e-14 if c.get('eos','ideal_gas')=='ideal_gas' else 0):raise ValueError('online/raw pressure mismatch')
    if not np.isclose(np.max(np.abs(last['div'])),s['final_divB_Linf'],rtol=1e-10,atol=1e-13):raise ValueError('online/raw divergence mismatch')
    volume=np.prod(last['dx'][:c['ndim']]);sums=raw.reshape(raw.shape[0],-1).sum(axis=1)*volume
    if not np.allclose(sums,np.array(s['final_integrals'])[:len(sums)],rtol=2e-12,atol=2e-13):raise ValueError('online/raw integrals mismatch')
    residual=np.array(s['conservation_residual']);scale=np.maximum(1,np.abs(s['initial_integrals'][:len(residual)]))
    if deep:
        momentum = deep_vertical_momentum(run, data[0], last, s, sums, initial_manifest)
        scale[1 + c['deep_convection']['vertical_axis']] = momentum['scale']
    if np.max(np.abs(residual)/scale)>CONSERVATION_TOL:raise ValueError('conservation budget residual')
    physical=c.get('eos','ideal_gas')!='ideal_gas'
    relative_mass_energy=None
    solar_budget = None
    if physical:
        indices=[0,1+c['ncomp']]
        initial=np.asarray(s['initial_integrals']);boundary=np.asarray(s['boundary_flux_budget'])
        physical_scale=np.abs(initial[indices])+np.abs(boundary[indices])
        if np.any(physical_scale<=0):raise ValueError('nonpositive physical mass/energy budget scale')
        initial_data=data[0]
        if initial_data['metadata']['clock']['time']==0:
            raw_initial=initial_data['U'].reshape(raw.shape[0],-1).sum(axis=1)*volume
        elif s.get('restart_parent'):
            parent=s['restart_parent'];checkpoint=pathlib.Path(initial_manifest or parent['manifest']) if isinstance(parent,dict) and 'manifest' in parent else None
            if checkpoint is None or not checkpoint.exists():raise ValueError('independent restart source checkpoint required')
            initial_data=assemble(checkpoint)
            raw_initial=initial_data['U'].reshape(raw.shape[0],-1).sum(axis=1)*volume
        else:raise ValueError('initial raw fields required for independent physical budget')
        raw_residual=sums-raw_initial+boundary[:len(sums)]
        if 'radiation' in c:raw_residual[1+c['ncomp']]-=s['radiation_source_budget_solver']
        if 'solar_column' in c:
            from solar_metrics import solar_endpoint_budget
            solar_budget = solar_endpoint_budget(run, initial_data, last, s)
            if c['physics'] == 'ideal_mhd':
                from solar_metrics import verify_vertical_magnetic_flux
                solar_budget['vertical_magnetic_flux'] = verify_vertical_magnetic_flux(initial_data, data, c)
            raw_residual[indices] = [solar_budget['mass'], solar_budget['gas']]
        relative_mass_energy=float(np.max(np.abs(raw_residual[indices])/physical_scale))
        if np.max(np.abs(raw_initial[indices]-initial[indices])/physical_scale)>1e-12:raise ValueError('initial raw/online physical integral mismatch')
        if np.max(np.abs(sums[indices]-np.asarray(s['final_integrals'])[indices])/physical_scale)>1e-12:raise ValueError('final raw/online physical integral mismatch')
        if relative_mass_energy>1e-10:raise ValueError('physical relative mass/energy conservation failure')
    result = dict(physical_mass_energy_relative=relative_mass_energy,status='pass',checks=['raw_schema_hashes_coverage','shared_periodic_faces','raw_positivity','raw_face_divergence','online_raw_integrals','conservation_budget'],ndim=c['ndim'],ncomp=c['ncomp'],events=len(ev),divB_normalized=last['divB_normalized'],conservation_relative=float(np.max(np.abs(residual)/scale)))
    if solar_budget is not None:
        result['solar_budget'] = solar_budget
    if deep:
        result['deep_vertical_momentum_budget'] = momentum
    return result

def entropy_error(run):
    a=assemble(events(run)[-1]);m=a['metadata'];c=m['config'];d=c['ndim'];nx,ny,nz=c['global_shape'];coords=[]
    for axis,n in enumerate([nx,ny,nz]):coords.append(c['bounds'][2*axis]+(np.arange(n)+.5)*a['dx'][axis])
    z,y,x=np.meshgrid(coords[2],coords[1],coords[0],indexing='ij');positions=[x,y,z];velocity=c['velocity'];amplitude=.01
    if c['problem']=='smooth_advection':velocity=[.7,.3,.2];amplitude=.2
    elif c['problem']!='mhd_entropy':raise ValueError('not an entropy problem')
    phase=0;sinc=1
    for axis in range(d):
        length=c['bounds'][2*axis+1]-c['bounds'][2*axis];phase+=(positions[axis]-c['bounds'][2*axis]-velocity[axis]*m['clock']['time'])/length;sinc*=np.sinc(a['dx'][axis]/length)
    exact=1+amplitude*sinc*np.sin(2*np.pi*phase)
    return dict(status='metrics_only',n=nx,rho_L1=float(np.mean(np.abs(a['U'][0]-exact))),rho_Linf=float(np.max(np.abs(a['U'][0]-exact))))

def _compare_fields(run,reference,kind='compare'):
    a=assemble(events(run)[-1]);b=assemble(events(reference)[-1]);ca=canonical_eos_config(a['metadata']['config']);cb=canonical_eos_config(b['metadata']['config'])
    for k in ['ndim','ncomp','global_shape','bounds','physics','ct','gamma','problem','eos','unit_density','unit_length','unit_velocity','eos_table_sha256','eos_atomic_sha256','eos_abundance_sha256','eos_energy_zero']:
        default=EOS_DEFAULTS.get(k,'none')
        if ca.get(k,default)!=cb.get(k,default):raise ValueError('comparison config mismatch '+k)
    if ca.get('radiation')!=cb.get('radiation'):raise ValueError('comparison radiation config mismatch')
    if ca.get('solar_column')!=cb.get('solar_column'):raise ValueError('comparison solar config mismatch')
    if ca.get('deep_convection')!=cb.get('deep_convection'):raise ValueError('comparison deep config mismatch')
    if abs(a['metadata']['clock']['time']-b['metadata']['clock']['time'])>1e-13:raise ValueError('comparison time mismatch')
    if kind=='backend':
        sa=json.loads((pathlib.Path(run)/'run_summary.json').read_text());sb=json.loads((pathlib.Path(reference)/'run_summary.json').read_text())
        if {sa['backend'],sb['backend']}!={'Serial','Cuda'}:raise ValueError('backend requires actual Serial/Cuda pair')
    if ca.get('eos','ideal_gas')=='ideal_gas':
        error=max(float(np.max(np.abs(a[k]-b[k])/np.maximum(1,np.abs(b[k])))) for k in ['U','B'])
    else:
        rho_scale=float(np.max(b['U'][0]));v=ca['ncomp']
        vchar=max(float(np.max(np.sqrt(np.sum((b['U'][1:1+v]/b['U'][0])**2,axis=0)))),float(np.sqrt(np.max(b['p'])/np.min(b['U'][0]))))
        bchar=float(np.max(np.abs(b['B'])))
        scales=[rho_scale]+[rho_scale*vchar]*v+[float(np.max(np.abs(b['U'][1+v])))]+[bchar]*(b['U'].shape[0]-2-v)
        errors=[]
        for i,scale in enumerate(scales):
            diff=float(np.max(np.abs(a['U'][i]-b['U'][i])))
            errors.append(diff/scale if scale else (0. if diff==0 else float('inf')))
        diff=float(np.max(np.abs(a['B']-b['B'])))
        errors.append(diff/bchar if bchar else (0. if diff==0 else float('inf')))
        error=max(errors)
    return dict(status='pass' if error<3e-11 else 'fail',kind=kind,max_relative=error)

# Restart provenance is checked against the actual referenced checkpoint, not
# inferred from equality of two endpoints. This also supports relocated copies.
def restart_initial_check(run, initial_manifest=None):
    run=pathlib.Path(run);s=json.loads((run/'run_summary.json').read_text())
    parent=s.get('restart_parent')
    if not isinstance(parent,dict) or not isinstance(s.get('origin'),dict):
        raise ValueError('restart validation requires an actual restart parent/origin')
    checkpoint=pathlib.Path(initial_manifest or parent['manifest'])
    if not checkpoint.is_file():raise ValueError('referenced checkpoint missing; supply --initial-manifest for a relocated copy')
    if sha(checkpoint)!=parent['manifest_sha256']:raise ValueError('restart parent manifest hash mismatch')
    initial=assemble(checkpoint);m=initial['metadata'];c=m['config'];clock=m['clock']
    if m['kind']!='checkpoint':raise ValueError('restart parent is not a checkpoint')
    if parent['source_sha256']!=m['source_sha256'] or parent['dependency_sha256']!=m['dependency_sha256']:raise ValueError('restart parent provenance mismatch')
    if parent['time']!=clock['time'] or parent['nstep']!=clock['nstep']:raise ValueError('restart parent clock mismatch')
    if s['nstep']-clock['nstep']!=s['new_accepted_steps'] or s['time']<clock['time']:raise ValueError('restart accepted-step/time history inconsistent')
    command=s.get('command',[])
    if '--restart' not in command:raise ValueError('restart command proof missing')
    origin=s['origin'];chain=origin.get('restart_chain',[])
    if not chain or chain[-1]!=parent:raise ValueError('restart origin chain does not end at actual parent')
    for key in ['ndim','ncomp','global_shape','bounds','physics','ct','gamma','cfl','problem',*EOS_DEFAULTS]:
        if canonical_eos_config(s['config'])[key]!=canonical_eos_config(c)[key]:raise ValueError('restart initial configuration mismatch '+key)
    if s['config'].get('solar_column') != c.get('solar_column'):
        raise ValueError('restart initial solar configuration mismatch')
    if s['config'].get('deep_convection') != c.get('deep_convection'):
        raise ValueError('restart initial deep configuration mismatch')
    volume = np.prod(initial['dx'][:c['ndim']])
    u = initial['U'].reshape(initial['U'].shape[0], -1)
    values = list(u.sum(axis=1) * volume)
    absolute_totals = list(np.abs(u).sum(axis=1) * volume)
    if c['physics'] == 'ideal_mhd':
        b = initial['B'].reshape(c['ncomp'], -1)
        magnetic_energy = float(.5 * np.sum(b**2) * volume)
        values.extend([*(b.sum(axis=1) * volume), magnetic_energy])
        absolute_totals.extend([*(np.abs(b).sum(axis=1) * volume), magnetic_energy])
    # Raw and repartitioned arrays have different summation orders. For signed
    # integrals, cancellation can make the net result much smaller than the
    # absolute field integral that sets floating-point roundoff.
    roundoff = 16 * np.finfo(np.float64).eps * np.asarray(absolute_totals)
    if c.get('eos', 'ideal_gas') == 'ideal_gas':
        roundoff += 3e-13
    if not np.allclose(values, s['initial_integrals'], rtol=3e-12, atol=roundoff):
        raise ValueError('restart initial integrals disagree with referenced checkpoint')
    return dict(manifest_sha256=sha(checkpoint),initial_time=clock['time'],initial_nstep=clock['nstep'],initial_integrals='pass')


def audit(run,initial_manifest=None,*,performance=False):
    result=_audit_raw(run,initial_manifest);s=json.loads((pathlib.Path(run)/'run_summary.json').read_text())
    for p in events(run):
        m=json.loads(pathlib.Path(p).read_text())
        for k in ['source_sha256','dependency_sha256','binary_sha256','input_sha256']:
            if m.get(k)!=s.get(k):raise ValueError('event/run execution identity mismatch '+k)
        if m.get('build',{}).get('backend')!=s['backend'] or m.get('build',{}).get('ndim')!=s['ndim'] or m.get('build',{}).get('ncomp')!=s['ncomp']:raise ValueError('compiled runtime identity mismatch')
    if performance:
        from radiation_metrics import audit_quiet_endpoint
        result['radiation'] = audit_quiet_endpoint(pathlib.Path(run), s, events(run)[-1])
    elif 'radiation' in s['config']:
        from radiation_metrics import audit_radiation
        result['radiation']=audit_radiation(run)
    if initial_manifest is not None or s.get('restart_parent') is not None:
        result['restart_initial']=restart_initial_check(run,initial_manifest)
    return result

def compare(run,reference,kind='compare',initial_manifest=None):
    audit(run,initial_manifest)
    audit(reference)
    sa=json.loads((pathlib.Path(run)/'run_summary.json').read_text());sb=json.loads((pathlib.Path(reference)/'run_summary.json').read_text())
    ignore={'block_shape','packs_per_rank','output_times','checkpoint_times'}
    ca={k:v for k,v in canonical_eos_config(sa['config']).items() if k not in ignore};cb={k:v for k,v in canonical_eos_config(sb['config']).items() if k not in ignore}
    if ca!=cb:raise ValueError('comparison physical/numerical/termination configuration mismatch')
    for s in [sa,sb]:
        if s.get('build',{}).get('backend')!=s['backend'] or len(s.get('binary_sha256',''))!=64:raise ValueError('actual build/runtime identity missing')
    proof=None
    if kind=='restart':proof=restart_initial_check(run,initial_manifest)
    if kind=='backend':
        for k in ['source_sha256','dependency_sha256']:
            if sa[k]!=sb[k]:raise ValueError('backend build identity mismatch '+k)
        if sa['binary_sha256']==sb['binary_sha256']:raise ValueError('backend requires distinct actual CPU/CUDA executables')
    result=_compare_fields(run,reference,kind)
    if proof:result['restart_initial']=proof
    return result
