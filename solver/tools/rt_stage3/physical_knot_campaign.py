#!/usr/bin/env python3
"""Select physical C1 controls and audit actual same-node knot trajectories.

No equilibrium/microphysical states are generated. Preparation reads pinned
opacity jets/masks and an independent EOS. Candidate and synthetic tables may
only be inspected with --development; they cannot produce executable bindings.
This gate covers crossings/material queries/normal energy validation only.
Temporal order, MPI layouts, rollback and restart belong to independent gates.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
from wave_flow_campaign import read, write, sha, pin, driver, invoke, finite, launch_contract


def libraries():
    sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
    sys.path.insert(0,str(ROOT/'scripts'))
    import numpy as np
    from opacity_reference import OpacityReference, BICUBIC, SCHEMA_SHA
    from free_energy_reference import get_reference
    return np, OpacityReference, BICUBIC, SCHEMA_SHA, get_reference


def checked(p):
    if sha(p['path']) != p['sha256']: raise ValueError('pinned file changed: '+p['path'])
    return Path(p['path'])


def data_read(path, development=False):
    np, OpacityReference, BICUBIC, SCHEMA_SHA, get_reference = libraries()
    raw=read(path); data=raw.get('physical_data',raw)
    data={k:dict(path=str((Path(path).parent/Path(v['path'])).resolve()),sha256=v['sha256']) for k,v in data.items()}
    required={'eos_table','opacity_table','model_manifest','numerical_schema','mixed_protocol'}
    if not required <= set(data): raise ValueError('missing physical data pins')
    for p in data.values(): checked(p)
    ref=OpacityReference(**dict(path=data['opacity_table']['path'],sha256=data['opacity_table']['sha256']))
    eos=get_reference(data['eos_table']['path'],data['eos_table']['sha256'])
    ref.expected_data=data
    from final_qualification import canonical
    model=read(data['model_manifest']['path']); meta=ref.metadata
    if (ref.format!=BICUBIC or meta['identity']['eos_table_sha256']!=data['eos_table']['sha256'] or
        meta['identity']['continuum_model_sha256']!=canonical(model) or
        data['numerical_schema']['sha256']!=SCHEMA_SHA or meta['numerical_schema_sha256']!=SCHEMA_SHA or
        meta['mixed_jet_protocol_sha256']!=data['mixed_protocol']['sha256'] or
        model.get('numerical_schema_sha256')!=SCHEMA_SHA or model.get('mixed_jet_protocol_sha256')!=data['mixed_protocol']['sha256']):
        raise ValueError('C1/EOS/model/schema/protocol mismatch')
    if not development:
        if set(data)!=required|{'ledger','independent_report'}: raise ValueError('accepted physical ledger/report required')
        ledger=read(data['ledger']['path']); report=read(data['independent_report']['path'])
        if (ledger.get('status')!='accepted' or ledger.get('table_sha256')!=data['opacity_table']['sha256'] or
            ledger.get('identity')!=meta['identity'] or ledger['independent_report']['sha256']!=data['independent_report']['sha256']):
            raise ValueError('physical accepted-SHA ledger mismatch')
        if (report.get('format')!='map.opacity.offline_evidence_manifest.v1' or report.get('all_bound_gates_pass') is not True):
            raise ValueError('complete physical offline evidence required; synthetic ledger is insufficient')
        from offline_evidence import GATES, validate
        if set(report['gates'])!=GATES: raise ValueError('physical offline gate coverage missing')
        for gate, entry in report['gates'].items():
            if entry.get('status')!='pass' or entry.get('passed') is not True: raise ValueError('physical data gate not accepted')
            envelope=Path(entry['envelope'])
            if not envelope.is_absolute(): envelope=Path(data['independent_report']['path']).parent/envelope
            checked(dict(path=str(envelope),sha256=entry['envelope_sha256']))
            validate(envelope,ROOT,data,gate)
    return data,ref,eos


def thermo(eos,rho,T):
    np,*_=libraries()
    q=eos._evaluate(np.array([rho]),np.array([math.log(T)]))
    return {k:float(v[0]) for k,v in q.items()}


def node_select(ref,eos):
    """Interior joint knot with four valid incident cells; never widen masks."""
    np,*_=libraries(); candidates=[]
    for i in range(1,len(ref.x)-1):
        for j in range(1,len(ref.y)-1):
            if not np.all(ref.valid[i-1:i+1,j-1:j+1]): continue
            rho,T=math.exp(ref.x[i]),math.exp(ref.y[j])
            amp=min(.001,.05*min(ref.x[i]-ref.x[i-1],ref.x[i+1]-ref.x[i],ref.y[j]-ref.y[j-1],ref.y[j+1]-ref.y[j]))
            if amp<=1e-7: continue
            try:
                q=thermo(eos,rho,T)
                # Independent EOS and opacity validity over the control envelope.
                bath=math.exp(ref.y[j]-.1*(ref.y[j]-ref.y[j-1]))
                for r in [rho*(1-2*amp),rho*(1+2*amp)]:
                    for t in [bath,T*(1+2*amp)]: thermo(eos,r,t);ref.evaluate(r,t)
                kappas=[float(ref.evaluate(rho,T,m)['kappa']) for m in ['planck','rosseland']]
            except ValueError: continue
            lengths=[8/(rho*k) for k in kappas] # N16 gives tau_cell=.5.
            if not all(1e3<=L<=1e11 for L in lengths): continue
            score=abs(math.log(rho/1e-7))+3*abs(math.log(T/6000))
            candidates.append(dict(i=i,j=j,rho=rho,T=T,amplitude=amp,bath_K=bath,
                score=score,incident_valid_cell_count=4,EOS=q,kappa=kappas,tau_cell=.5))
    if not candidates: return None
    return min(candidates,key=lambda q:q['score'])


def extremum_select(ref,eos,mean):
    """Find genuine sign-changing Fy roots using only existing C1 polynomials."""
    np,*_=libraries(); candidates=[]
    for i in range(1,len(ref.x)-1):
        rho=math.exp(ref.x[i])
        for j in range(len(ref.y)-1):
            if not ref.valid[i-1,j] or not ref.valid[i,j]: continue
            ys=np.linspace(ref.y[j],ref.y[j+1],9)
            dys=ref.evaluate(np.full(9,rho),np.exp(ys),mean)['dlogk_dlogT']
            brackets=[]
            for a,b,fa,fb in zip(ys[:-1],ys[1:],dys[:-1],dys[1:]):
                if fa*fb<0: brackets.append((a,b))
            for y,dy in zip(ys,dys):
                if dy==0:
                    delta=(ref.y[j+1]-ref.y[j])*1e-5
                    a,b=y-delta,y+delta
                    try:
                        f=ref.evaluate([rho,rho],np.exp([a,b]),mean)['dlogk_dlogT']
                        if f[0]*f[1]<0:brackets.append((a,b))
                    except ValueError: pass
            for a,b in brackets:
                fa=float(ref.evaluate(rho,math.exp(a),mean)['dlogk_dlogT'])
                for _ in range(50):
                    mid=(a+b)/2; fm=float(ref.evaluate(rho,math.exp(mid),mean)['dlogk_dlogT'])
                    if fm==0:a=b=mid;break
                    if fm*fa>0:a=mid;fa=fm
                    else:b=mid
                y=(a+b)/2;T=math.exp(y)
                margin=min(y-ref.y[0],ref.y[-1]-y)
                delta=min(.001,.05*margin)
                if delta<=1e-7:continue
                bath=T*math.exp(-delta)
                try:
                    q=thermo(eos,rho,T)
                    for t in [bath,T*math.exp(delta)]:thermo(eos,rho,t);ref.evaluate(rho,t,mean)
                except ValueError:continue
                k=float(ref.evaluate(rho,T,mean)['kappa']);L=8/(rho*k)
                if not 1e3<=L<=1e11:continue
                candidates.append(dict(rho=rho,T=T,mean=mean,root_bracket_logT=[float(a),float(b)],
                    amplitude=delta/4,bath_K=bath,EOS=q,kappa=k,tau_cell=.5,
                    score=abs(math.log(rho/1e-7))+3*abs(math.log(T/6000))))
    return min(candidates,key=lambda q:q['score']) if candidates else None


def configs(data,node,extrema):
    """Native initializers own conserved/face projections, including MHD."""
    from final_qualification import canonical
    rows=[]
    targets=[(kind,mean,node) for mean in ['planck','rosseland'] for kind in ['thermal','flow','euler_wave','mhd_uct_hll','mhd_uct_contact']] if node else []
    targets += [('near_extremum',mean,q) for mean,q in extrema.items() if q]
    for kind,mean,target in targets:
        wave='wave' in kind or kind.startswith('mhd_');mhd=kind.startswith('mhd_')
        rho,T=target['rho'],target['T'];amp=target['amplitude'];q=target['EOS']
        k=target['kappa'] if kind=='near_extremum' else target['kappa'][0 if mean=='planck' else 1]
        L=8/(rho*k);unitv=1e6;acoustic=L/math.sqrt(q['cs2']);relax=q['cv']/(16*5.670374419e-5*k*T**3)
        end=min(.01*acoustic,.02*relax);dt=end/64
        if not math.isfinite(dt) or dt<=0:raise ValueError('unusable response time')
        c=dict(ndim=2 if mhd else 1,ncomp=2 if mhd else 1,nx=16,block_nx=8,packs_per_rank=2,
            physics='ideal_mhd' if mhd else 'euler',problem='radiation_wave' if wave else 'radiation_flow' if kind=='flow' else 'radiation_thermal',
            eos='solar_free_energy_table',eos_table=data['eos_table']['path'],eos_table_sha256=data['eos_table']['sha256'],
            gamma=5/3,riemann='hlld_general' if mhd else 'hllc_general',unit_density=rho,unit_length=L,unit_velocity=unitv,
            velocity_x=.1 if kind=='flow' else 0,magnetic_x=0,
            radiation='gray_lte',radiation_mode='thermal_only' if kind in ['thermal','near_extremum'] else 'coupled',
            radiation_density=1 if wave else 1+1e-12,radiation_temperature=T if wave or kind=='flow' else T*(1+min(1e-6,amp/10)),
            radiation_mu=.6,radiation_wave_mode=1 if wave or kind=='flow' else 0,
            perturb_amplitude=amp if wave or kind=='flow' else 0,
            radiation_phase=math.pi/2-math.pi/16+(1e-5 if wave else -1e-5),
            radiation_wave_velocity_real=1,radiation_wave_velocity_imag=0,
            radiation_wave_temperature_real=2/3,radiation_wave_temperature_imag=0,
            radiation_boundary='material' if wave else 'fixed_blackbody',radiation_boundary_temperature=target['bath_K'],
            radiation_quadrature='LSE_S4',radiation_batch=3,radiation_safety=.1,radiation_fixed_dt=dt/(L/unitv),radiation_audit='stages',
            boundary_x='periodic' if wave else 'outflow',xmin=0,xmax=1,
            opacity_model='continuum_table',opacity_mean=mean,opacity_table=data['opacity_table']['path'],opacity_table_sha256=data['opacity_table']['sha256'],
            opacity_model_sha256=canonical(read(data['model_manifest']['path'])),opacity_qualification=0,
            opacity_acceptance=data.get('ledger',{}).get('path','UNAVAILABLE_NOT_EXECUTABLE'),
            opacity_acceptance_sha256=data.get('ledger',{}).get('sha256','UNAVAILABLE_NOT_EXECUTABLE'),
            t_end=end/(L/unitv),output_times=f'0,{end/(L/unitv):.17g}',checkpoint_times=f'{end/(L/unitv):.17g}')
        if mhd:c.update(magnetic_y=.3,ct=kind[4:],ny=4,block_ny=2,ymin=0,ymax=.25,boundary_y='periodic',velocity_y=0)
        rows.append(dict(id=kind+'-'+mean,kind=kind,mean=mean,config=c,target=target,physical_dt_seconds=dt,endpoint_seconds=end,
            expected_steps=64,required_crossings=['T'] if kind=='thermal' else ['extremum'] if kind=='near_extremum' else ['rho','T','joint'],
            initialization='native conserved Gauss/face projection' if mhd else 'native initializer'))
    return rows


def prepare(data_bindings,out,development=False):
    if out.exists():raise FileExistsError('choose absent preparation directory')
    data,ref,eos=data_read(data_bindings,development)
    node=node_select(ref,eos);extrema={m:extremum_select(ref,eos,m) for m in ['planck','rosseland']}
    out.mkdir(parents=True);rows=configs(data,node,extrema)
    for row in rows:
        p=out/(row['id']+'.ini');c=row.pop('config')
        p.write_text('# Candidate physical C1 continuity control; parent input freeze required\n'+''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in c.items()))
        row['input']=pin(p);row['ndim']=c['ndim'];row['ncomp']=c['ncomp']
    unresolved=(['joint_node_no_four_valid_incident_cells_or_EOS_envelope'] if node is None else [])
    unresolved += ['near_extremum_'+m for m,q in extrema.items() if q is None]
    recipe=dict(format='map.rt.physical_knot.recipe.v1',status='candidate_inputs_parent_freeze_required',qualification=not development,
        source_root=str(ROOT),generator=pin(__file__),data_bindings=pin(data_bindings),physical_data=data,
        node=node,extrema=extrema,unresolved=unresolved,cases=rows,generated_microstates=0,native_runs_executed=0,
        scope='actual crossings, independent material/chi checks and normal energy only; other gates qualify time/MPI/restart')
    finite(recipe);write(out/'recipe.json',recipe)
    return dict(status='prepared',qualification=not development,unresolved=unresolved,cases=len(rows),recipe=pin(out/'recipe.json'),native_runs_executed=0)


def recipe_read(path,approval=None):
    r=read(path);checked(r['generator']);checked(r['data_bindings'])
    if r['format']!='map.rt.physical_knot.recipe.v1' or not r['qualification']:
        raise ValueError('development/synthetic/candidate data cannot execute physical qualification')
    data,_,_=data_read(r['data_bindings']['path'])
    if data!=r['physical_data']:raise ValueError('recipe physical data changed')
    if r['unresolved'] or len(r['cases'])!=12:raise ValueError('physical selector unresolved; not complete acceptance coverage')
    ids={row['id'] for row in r['cases']}
    expected={k+'-'+m for k in ['thermal','flow','euler_wave','mhd_uct_hll','mhd_uct_contact','near_extremum'] for m in ['planck','rosseland']}
    if ids!=expected:raise ValueError('physical input coverage mismatch')
    for row in r['cases']:checked(row['input'])
    if approval:
        a=read(approval)
        if a.get('status') not in ['approved','frozen'] or a.get('recipe_sha256')!=sha(path):raise ValueError('parent candidate input freeze mismatch')
    return r


def commands(recipe,approval,bundle,final_bundle,run_root,output):
    r=recipe_read(recipe,approval);b=driver(ROOT).verify_bundle(bundle)
    if b['physical_data']!=r['physical_data']:raise ValueError('bundle physical data differs from selector')
    target=Path(final_bundle or bundle).resolve();run_root=run_root.resolve();argvs=[];raw=[]
    for row in r['cases']:
        run=run_root/row['id'];raw.append(str(run))
        argvs += [dict(argv=[str(ROOT/'scripts/run'),'--preset','cpu-serial-release','--ndim',str(row['ndim']),'--ncomp',str(row['ncomp']),
            '--ranks','2','--input',row['input']['path'],'--run-dir',str(run),'--no-vtk'],expect=0,role='launch',timeout_seconds=7200),
            dict(argv=[str(ROOT/'scripts/validate'),'--run-dir',str(run)],expect=0,role='validate',timeout_seconds=3600)]
    out=run_root/'audit'
    argvs.append(dict(argv=[sys.executable,str(Path(__file__).resolve()),'audit','--recipe',str(recipe.resolve()),'--approval',str(approval.resolve()),
        '--bundle',str(target),'--run-root',str(run_root),'--out',str(out)],expect=0,role='validate',timeout_seconds=14400))
    binding=dict(commands=argvs,gate_report=str(out/'report.json'),artifacts=[str(out/'report.json')],
        raw_receipts=[pin(recipe),pin(approval),r['generator'],r['data_bindings'],*r['physical_data'].values(),*[q['input'] for q in r['cases']]],
        raw_receipt_paths=raw+[str(out)])
    write(output,dict(tasks={'gate:C1_actual_knot_crossings':binding}))
    return dict(status='pass',preparation_only=True,native_runs_executed=0,cases=12,commands=len(argvs),output=str(output))


def trajectory(history,rho,T):
    counts=dict(rho=0,T=0,joint=0,extremum=0);witnesses={k:[] for k in counts}
    for gid,q in history.items():
        hit=dict(rho=q['rho'][0]<rho<q['rho'][1],T=q['T'][0]<T<q['T'][1],extremum=q['Fy'][0]<0<q['Fy'][1] and q['T'][0]<T<q['T'][1])
        hit['joint']=hit['rho'] and hit['T']
        for k,v in hit.items():
            if v:counts[k]+=1;witnesses[k].append(dict(global_node_id=gid,**q))
    return counts,witnesses


def raw_audit(run,row,ref,eos,source,summary=None):
    np,*_=libraries()
    from radiation_metrics import stage_fields
    stages=sorted(run.glob('radiation_audit/step_*/stage_*/manifest.json'))
    accepted=sorted(run.glob('radiation_accepted/state_*/manifest.json'))
    if not stages or not accepted:raise ValueError('missing actual RHS or accepted raw audits')
    histories={};maximum=0.;energy_error=0.;stage_rows=[]
    # Record actual accepted-step material, not rejected attempts, as trajectories.
    books=[json.loads(line) for line in (run/'radiation_steps.jsonl').read_text().splitlines()]
    expected={(s['state_version'],s['attempt'],s['stage']) for book in books for s in book['stages']}
    seen=set();accepted_seen=set()
    from nd_metrics import events
    output_context={read(p)['clock']['nstep']:p for p in events(run)}
    for manifest in stages+accepted:
        context=output_context.get(read(manifest)['state_version']) if manifest in accepted else None
        _,fields,meta=stage_fields(manifest.parent,True,accepted_context=context)
        if meta['build']['source_sha256']!=source:raise ValueError('raw stage source mismatch')
        if summary is not None and meta['config']!=summary['config']:raise ValueError('raw stage config differs from actual run summary')
        rad=meta['config']['radiation']
        data=ref.expected_data
        from final_qualification import canonical
        expected_rad=dict(opacity_table_sha256=data['opacity_table']['sha256'],
            opacity_model_sha256=canonical(read(data['model_manifest']['path'])),
            opacity_acceptance_sha256=data['ledger']['sha256'],
            opacity_acceptance_report_sha256=data['independent_report']['sha256'],opacity_mean=row['mean'],opacity_qualification=False)
        if any(rad.get(k)!=v for k,v in expected_rad.items()) or meta['config']['eos_table_sha256']!=data['eos_table']['sha256']:
            raise ValueError('raw physical table/EOS/mean/accepted-ledger identity mismatch')
        rho,T,chi=fields['rho'],fields['T'],fields['chi']
        if (rho.ndim!=1 or not rho.size or T.shape!=rho.shape or chi.shape!=rho.shape or
            any(not np.isfinite(v).all() or np.any(v<=0) for v in [rho,T,chi])):
            raise ValueError('raw rho/T/chi shape/nonfinite/nonpositive material')
        if fields['material_center_valid'].shape!=rho.shape or not np.isin(fields['material_center_valid'],[0,1]).all():
            raise ValueError('raw material ownership mask invalid')
        query=ref.evaluate(rho,T,row['mean'])
        error=float(np.max(abs(query['chi']/chi-1)));maximum=max(maximum,error)
        if error>1e-12:raise ValueError('actual rho/T opacity chi query differs from independent C1 reference')
        material=fields['material_center_valid'].astype(bool)
        if not material.any():raise ValueError('empty material-center set cannot prove trajectories')
        if fields['internal_energy_cgs'].shape!=rho.shape or not np.isfinite(fields['internal_energy_cgs'][material]).all() or np.any(fields['internal_energy_cgs'][material]<=0):
            raise ValueError('raw material internal energy invalid')
        eq=eos._evaluate(rho[material],np.log(T[material]))
        eerror=float(np.max(abs(eq['e']*rho[material]/fields['internal_energy_cgs'][material]-1)))
        energy_error=max(energy_error,eerror)
        if eerror>1e-10:raise ValueError('raw EOS material T/energy disagreement')
        isrhs=manifest in stages
        key=(meta['state_version'],meta['attempt'],meta['stage'])
        if isrhs:
            if key in seen:raise ValueError('duplicate raw RHS stage key')
            seen.add(key)
        else:
            if key in accepted_seen:raise ValueError('duplicate raw accepted stage key')
            accepted_seen.add(key)
        eligible=not isrhs or key in expected
        if eligible:
            for gid in np.flatnonzero(material):
                current=[float(rho[gid]),float(T[gid]),float(query['dlogk_dlogT'][gid])]
                h=histories.setdefault(int(gid),{k:[v,v] for k,v in zip(['rho','T','Fy'],current)})
                for k,v in zip(['rho','T','Fy'],current):h[k]=[min(h[k][0],v),max(h[k][1],v)]
        stage_rows.append(dict(manifest=pin(manifest),accepted_trajectory_sample=eligible,chi_relative_max=error,EOS_energy_relative_max=eerror))
    if not expected or not expected<=seen:raise ValueError('accepted RK stages missing from raw trajectories')
    counts,witnesses=trajectory(histories,row['target']['rho'],row['target']['T'])
    passed=all(counts[k]>0 for k in row['required_crossings'])
    return dict(status='pass' if passed else 'unresolved',id=row['id'],required_crossings=row['required_crossings'],counts=counts,witnesses=witnesses,
        chi_relative_max=maximum,kappa_relative_max=maximum,actual_kappa_policy='raw chi / raw rho compared with independent kappa',
        EOS_energy_relative_max=energy_error,stages=stage_rows,
        trajectory_policy='same global material-center ID across accepted RK stages and actual accepted endpoints; rejected states excluded')


def audit(recipe,approval,bundle,run_root,out):
    if out.exists():raise FileExistsError('retain previous physical knot report; use absent output')
    r=recipe_read(recipe,approval);d=driver(ROOT);b=d.verify_bundle(bundle,require_bound=True)
    if b['physical_data']!=r['physical_data']:raise ValueError('actual final bundle physical data mismatch')
    _,ref,eos=data_read(r['data_bindings']['path']);out.mkdir(parents=True)
    gate=next(t for t in b['tasks'] if t['id']=='gate:C1_actual_knot_crossings')
    pins=[pin(recipe),pin(approval),pin(bundle),r['generator'],r['data_bindings'],*r['physical_data'].values()];rows=[]
    report=dict(format='map.rt.physical_knot.final_source.v1',status='fail',source_sha256=b['source_sha256'],scope=r['scope'])
    try:
        for t in b['tasks']:
            if t['kind']=='build':pins+=d.native_checks(t,b)
        for index,row in enumerate(r['cases']):
            run=run_root/row['id']
            native_commands=[c for c in gate['commands'] if '--run-dir' in c['argv'] and
                c['argv'][c['argv'].index('--run-dir')+1:c['argv'].index('--run-dir')+2]==[str(run)]]
            task=dict(id=row['id'],kind='run',input=row['input'],run_summary=str(run/'run_summary.json'),commands=native_commands)
            launch_contract(task,ROOT)
            pins+=d.native_checks(task,b)
            invoke([ROOT/'scripts/validate','--run-dir',run],out,f'normal-{index:02d}')
            summary=read(run/'run_summary.json');cfg=summary['config'];given=d.input_config(row['input']['path'])
            if (any(cfg[k]!=given[k] for k in ['problem','physics','eos','riemann']) or
                cfg['ndim']!=row['ndim'] or cfg['ncomp']!=row['ncomp'] or
                cfg['radiation']['opacity_mean']!=row['mean'] or cfg['radiation']['mode']!=given['radiation_mode'] or
                (row['kind'].startswith('mhd_') and cfg['ct']!=given['ct'])):
                raise ValueError('native physical family/dimension/EOS/mean/CT mismatch')
            if abs(summary['time']*cfg['unit_length']/cfg['unit_velocity']/row['endpoint_seconds']-1)>1e-12:raise ValueError('actual crossing endpoint changed')
            book=[json.loads(x) for x in (run/'radiation_steps.jsonl').read_text().splitlines()]
            if len(book)!=row['expected_steps'] or any(abs(q['dt_seconds']/row['physical_dt_seconds']-1)>1e-12 for q in book):raise ValueError('crossing control fixed steps changed')
            result=raw_audit(run,row,ref,eos,b['source_sha256'],summary);rows.append(result)
        for p in pins:checked(p)
        if d.source_sha(ROOT)!=b['source_sha256']:raise ValueError('source changed during physical audit')
        unresolved=[q['id'] for q in rows if q['status']!='pass']
        report.update(status='unresolved' if unresolved else 'pass',unresolved=unresolved,cases=rows,raw_receipts=pins,generated_microstates=0,
            qualification=True,input_parent_freeze=pin(approval),independent_data=r['physical_data'])
        finite(report);write(out/'report.json',report)
        if unresolved:raise ValueError('actual same-node crossings unresolved: '+str(unresolved))
    except Exception as e:
        if not (out/'report.json').exists():report['error']=str(e);report['cases']=rows;write(out/'report.json',report)
        raise
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--data-bindings',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--development',action='store_true')
    q=sub.add_parser('commands');q.add_argument('--recipe',type=Path,required=True);q.add_argument('--approval',type=Path,required=True);q.add_argument('--bundle',type=Path,required=True);q.add_argument('--final-bundle',type=Path);q.add_argument('--run-root',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('audit');q.add_argument('--recipe',type=Path,required=True);q.add_argument('--approval',type=Path,required=True);q.add_argument('--bundle',type=Path,required=True);q.add_argument('--run-root',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    a=p.parse_args();args=vars(a);action=args.pop('action')
    try:result=globals()[action](**args)
    except Exception as e:print(json.dumps(dict(status='fail',error=str(e))));raise SystemExit(2)
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':main()
