#!/usr/bin/env python3
"""Concrete legal partition inputs and actual-field comparison for all D/V.

D1V1 uses longitudinal constant-Bnormal MHD only. It is never described as
transverse fast-wave/CT physics. Higher-component cases exercise both CT paths.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import math
from final_qualification import ROOT, read, write, sha, source_sha, execute_command, partition_families, input_config
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from nd_metrics import assemble,events
from radiation_metrics import stage_fields
from radiation_fluid_metrics import checked_output_shards,block_slice


def scaled_difference(actual,reference,label):
    actual=np.asarray(actual);reference=np.asarray(reference)
    if actual.shape!=reference.shape or not actual.size or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError('field shape/finite/coverage mismatch: '+label)
    error=float(np.max(abs(actual-reference)))/max(1.,float(np.max(abs(reference))))
    if not math.isfinite(error):raise ValueError('nonfinite scaled comparison: '+label)
    return error


def magnetic_faces(run):
    path=max(events(run),key=lambda p:read(p)['clock']['time']);meta=read(path);c=meta['config']
    if c['physics']!='ideal_mhd':return {}
    import h5py
    shape=np.array(c['global_shape']);block=np.array(c['block_shape']);result={}
    for axis in range(c['ndim']):
        full=shape.copy();full[axis]+=1;result['B'+'xyz'[axis]+'Face']=np.full(tuple(full[::-1]),np.nan)
    for file in checked_output_shards(path.parent,meta):
        with h5py.File(file) as f:
            for i,bid in enumerate(f['block_ids'][:]):
                for axis,name in enumerate(result):
                    size=block.copy();size[axis]+=1;sl=block_slice(bid,shape,block,size);value=f[name][i,0]
                    old=result[name][sl];common=np.isfinite(old)
                    if not np.isfinite(value).all() or not np.allclose(old[common],value[common],rtol=1e-12,atol=1e-14):raise ValueError('nonfinite/inconsistent magnetic owner face')
                    result[name][sl]=value
    if any(not np.isfinite(v).all() for v in result.values()):raise ValueError('missing magnetic face coverage')
    return result


def configs(D,V,ranks,packs,batch,plan,template=True,shape=None,block=None):
    groups={g['id']:g for g in plan['groups']};families=partition_families(groups['partition_restart_failure'],D,V)
    shape=shape or [4]+[2]*(D-1);block=block or [2]*D
    common=dict(ndim=D,ncomp=V,packs_per_rank=packs,gamma=5/3,cfl=.3,unit_density=1e-10,unit_length=1e8,
        unit_velocity=1e6,velocity_x=0,radiation='gray_lte',radiation_density=1.,radiation_temperature=6000.,
        radiation_mu=.6,radiation_safety=.1,radiation_fixed_dt=1e-5,radiation_audit='stages',
        radiation_quadrature='LSE_S4',radiation_batch=batch,t_end=.0002,output_times='0,.0001,.0002',checkpoint_times='.0001,.0002',
        opacity_model='constant',opacity_kappa=1.,opacity_mean='planck',radiation_wave_mode=0,perturb_amplitude=0,
        radiation_phase=.17,eos='ideal_gas',physics='euler',riemann='hllc_ideal',radiation_mode='thermal_only',
        problem='radiation_thermal',radiation_boundary='fixed_blackbody',radiation_boundary_temperature=5000.)
    for d,axis in enumerate('xyz'):
        if d<D:common.update({'n'+axis:shape[d],'block_n'+axis:block[d],axis+'min':0,axis+'max':shape[d]/shape[0],'boundary_'+axis:'outflow'})
        if d<V:common.update({'velocity_'+axis:0,'magnetic_'+axis:0})
    rows=[]
    def add(id,family,c):rows.append(dict(id=id,family=family,config=c,ranks=ranks,CT_scope='longitudinal interface only' if (D,V)==(1,1) else 'transverse where present'))
    add('thin_A',families[0],dict(common))
    periodic={**common,**{'boundary_'+axis:'periodic' for axis in 'xyz'[:D]},'radiation_boundary':'material'}
    add('periodic_C',families[1],dict(periodic,opacity_kappa=800.,radiation_wave_mode=1,perturb_amplitude=.01,radiation_fixed_dt=1e-6))
    for physics in ['euler','ideal_mhd']:
        c=dict(periodic,problem='radiation_wave',physics=physics,radiation_mode='coupled',radiation_wave_mode=1,
            perturb_amplitude=1e-5,radiation_fixed_dt=1e-6,radiation_wave_velocity_real=1.,radiation_wave_velocity_imag=0.,
            radiation_wave_temperature_real=2/3,radiation_wave_temperature_imag=0.,
            riemann='hllc_ideal' if physics=='euler' else 'hlle_mhd')
        if physics=='euler':add('euler_wave',families[2],c)
        elif (D,V)==(1,1):
            # radiation_wave's transverse initializer would erase Bnormal.
            # The thermal-profile flow initializer preserves constant Bnormal.
            add('mhd_longitudinal',families[3],dict(c,problem='radiation_flow',magnetic_x=.3,opacity_kappa=100.,perturb_amplitude=.01,ct='uct_hll'))
        else:
            for ct in ['uct_hll','uct_contact']:add('mhd_fast_'+ct,families[3],dict(c,magnetic_y=.5,ct=ct))
    solar=dict(common,eos='solar_free_energy_table',unit_density=1e-7,eos_table='__EOS_TABLE__',eos_table_sha256='__EOS_TABLE_SHA256__',
        opacity_model='continuum_table',opacity_table='__OPACITY_TABLE__',opacity_table_sha256='__OPACITY_TABLE_SHA256__',
        opacity_model_sha256='__OPACITY_MODEL_IDENTITY__',opacity_qualification=0,opacity_acceptance='__ACCEPTANCE_LEDGER__',
        opacity_acceptance_sha256='__ACCEPTANCE_LEDGER_SHA256__',riemann='hllc_general')
    add('solar_relaxation',families[4],solar)
    return rows


def prepare_rows(out,rows):
    if out.exists():raise ValueError('preserve existing partition inputs')
    out.mkdir(parents=True);receipt=dict(format='map.rt.partition.inputs.v1',files=[])
    for row in rows:
        path=out/(row['id']+'.ini');c=row['config']
        path.write_text('# Frozen partition template; data tokens must be resolved\n'+''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in c.items()))
        receipt['files'].append({**{k:v for k,v in row.items() if k!='config'},'path':path.name,'sha256':sha(path)})
    write(out/'input-receipt.json',receipt);return receipt


def compare(actual,reference):
    summaries=[read(path/'run_summary.json') for path in [actual,reference]]
    if (summaries[0]['source_sha256']!=summaries[1]['source_sha256'] or
        summaries[0]['binary_sha256']!=summaries[1]['binary_sha256']):
        raise ValueError('comparison source/binary identity mismatch')
    physics=[]
    for summary in summaries:
        command=summary['command'];path=Path(command[command.index('--input')+1])
        if not path.is_absolute() or sha(path)!=summary['input_sha256'] or sha(command[0])!=summary['binary_sha256']:
            raise ValueError('comparison actual input/binary bytes changed')
        c=input_config(path)
        for key in ['packs_per_rank','radiation_batch','block_nx','block_ny','block_nz','eos_table','opacity_table','opacity_acceptance','max_steps']:
            c.pop(key,None)
        physics.append(c)
    if physics[0]!=physics[1]:raise ValueError('comparison physical inputs differ beyond allowed layout/locator changes')
    af=assemble(max(events(actual),key=lambda p:read(p)['clock']['time']))
    rf=assemble(max(events(reference),key=lambda p:read(p)['clock']['time']))
    worst=0.;fields={}
    for name in ['U','B']:
        if name not in af or name not in rf or af[name] is None or rf[name] is None:
            raise ValueError('partition/restart state field missing: '+name)
        if af[name].shape!=rf[name].shape or not np.isfinite(af[name]).all() or not np.isfinite(rf[name]).all():
            raise ValueError('partition/restart field shape/nonfinite mismatch: '+name)
        for k,(a,r) in enumerate(zip(af[name],rf[name])):
            error=scaled_difference(a,r,f'{name}{k}')
            fields[f'{name}{k}']=error;worst=max(worst,error)
    ab,rb=magnetic_faces(actual),magnetic_faces(reference)
    if set(ab)!=set(rb):raise ValueError('magnetic face field-set mismatch')
    for name in ab:
        if ab[name].shape!=rb[name].shape:raise ValueError('magnetic face shape mismatch')
        error=scaled_difference(ab[name],rb[name],name)
        fields[name]=error;worst=max(worst,error)
    # Actual accepted radiation output, reconstructed with global owner IDs.
    ap=max(events(actual),key=lambda p:read(p)['clock']['time'])
    rp=max(events(reference),key=lambda p:read(p)['clock']['time'])
    aa=actual/'radiation_accepted'/f"state_{summaries[0]['nstep']}"
    rr=reference/'radiation_accepted'/f"state_{summaries[1]['nstep']}"
    _,av,_=stage_fields(aa,True,accepted_context=ap)
    _,rv,_=stage_fields(rr,True,accepted_context=rp)
    for name in ['rho','internal_energy_cgs','T','chi','B','J','Qabs','Qface','mixing_w','Qrad','Qdiv','F']:
        if av[name].shape!=rv[name].shape or not np.isfinite(av[name]).all() or not np.isfinite(rv[name]).all():
            raise ValueError('partition/restart RT field shape/nonfinite mismatch')
        error=scaled_difference(av[name],rv[name],'RT_'+name)
        fields['RT_'+name]=error;worst=max(worst,error)
    if ('I' in av)!=('I' in rv):raise ValueError('partition angular field-set mismatch')
    if 'I' in av:
        error=scaled_difference(av['I'],rv['I'],'RT_I');fields['RT_I']=error;worst=max(worst,error)
    for f in [av,rv]:
        if len(np.unique(f['faces']['face_id']))!=len(f['faces']['face_id']):raise ValueError('duplicate owner-face IDs')
    ai=np.argsort(av['faces']['face_id']);ri=np.argsort(rv['faces']['face_id'])
    if not np.array_equal(av['faces']['face_id'][ai],rv['faces']['face_id'][ri]):raise ValueError('partition owner-face IDs differ')
    error=scaled_difference(av['faces']['Fface'][ai],rv['faces']['Fface'][ri],'RT_Fface')
    fields['RT_Fface']=error;worst=max(worst,error)
    if ('Iface' in av['faces'])!=('Iface' in rv['faces']):raise ValueError('partition angular face field-set mismatch')
    if 'Iface' in av['faces']:
        error=scaled_difference(av['faces']['Iface'][:,ai],rv['faces']['Iface'][:,ri],'RT_Iface');fields['RT_Iface']=error;worst=max(worst,error)
    ab=summaries[0]['radiation_cumulative_budget'];rb=summaries[1]['radiation_cumulative_budget']
    if set(ab)!=set(rb):raise ValueError('comparison cumulative budget key sets differ')
    scale=max(1.,rb['absolute_source_cgs']+rb['absolute_boundary_cgs'])
    for key in ab:
        if not math.isfinite(ab[key]) or not math.isfinite(rb[key]):raise ValueError('comparison nonfinite cumulative budget')
        error=abs(ab[key]-rb[key])/scale;fields['budget_'+key]=error;worst=max(worst,error)
    return worst,fields


def run(a):
    if a.out.exists():raise ValueError('fresh native suite output required')
    a.out.mkdir(parents=True);source=source_sha(ROOT);rows=[];maximum=0.;empty=False
    receipt=read(a.inputs/'input-receipt.json')
    expected_ids={r['id'] for r in configs(a.ndim,a.ncomp,a.ranks,a.packs,a.batch,
        read(ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json'))}
    actual_ids=[r['id'] for r in receipt['files']]
    if len(actual_ids)!=len(set(actual_ids)) or set(actual_ids)!=expected_ids:
        raise ValueError('partition exact native case/CT coverage mismatch')
    # Locate by ID, independent of group ordering in the stored plan.
    plan=read(ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json')
    group=next(g for g in plan['groups'] if g['id']=='partition_restart_failure')
    expected_families=partition_families(group,a.ndim,a.ncomp)
    for row in receipt['files']:
        inp=a.inputs/row['path']
        if sha(inp)!=row['sha256']:raise ValueError('partition input changed')
        out=a.out/row['id'];cmd=[str(ROOT/'scripts/run'),'--preset','cpu-serial-release','--ndim',str(a.ndim),'--ncomp',str(a.ncomp),
            '--ranks',str(a.ranks),'--input',str(inp),'--run-dir',str(out),'--no-vtk']
        launch=execute_command(cmd,str(ROOT),dict(os.environ),a.out/(row['id']+'-launch.log'),600)
        if launch['timed_out'] or launch['returncode']:raise ValueError('partition native run failed/timeout')
        validate=execute_command([str(ROOT/'scripts/validate'),'--run-dir',str(out)],str(ROOT),dict(os.environ),a.out/(row['id']+'-validate.log'),600)
        if validate['timed_out'] or validate['returncode'] or read(a.out/(row['id']+'-validate.log'))['status']!='pass':raise ValueError('partition normal validator failed')
        summary=read(out/'run_summary.json')
        actual=summary['config'];given=input_config(inp)
        if (summary['source_sha256']!=source or summary['input_sha256']!=sha(inp) or summary['rejected_attempts']!=0 or actual['ndim']!=a.ndim or
            actual['ncomp']!=a.ncomp or actual['packs_per_rank']!=a.packs or len(summary['peak_process_memory_by_rank'])!=a.ranks or
            int(given['radiation_batch'])!=a.batch or int(given['packs_per_rank'])!=a.packs or
            int(given['ndim'])!=a.ndim or int(given['ncomp'])!=a.ncomp):
            raise ValueError('partition actual source/layout/rejection contract changed')
        if actual['physics']=='ideal_mhd' and actual['ct']!=given['ct']:raise ValueError('partition actual CT mismatch')
        steps=[json.loads(line) for line in (out/'radiation_steps.jsonl').read_text().splitlines()]
        c=input_config(inp);expected_dt=float(c['radiation_fixed_dt'])*float(c['unit_length'])/float(c['unit_velocity']);expected_steps=round(float(c['t_end'])/float(c['radiation_fixed_dt']))
        if (not math.isfinite(expected_dt) or expected_dt<=0 or not steps or len(steps)!=expected_steps or
            any(not math.isfinite(s['dt_seconds']) or abs(s['dt_seconds']/expected_dt-1)>1e-10 for s in steps)):
            raise ValueError('partition did not use the prescribed fixed physical dt')
        physical_time=summary['time']*actual['unit_length']/actual['unit_velocity']
        if not math.isfinite(physical_time) or abs(physical_time-.02)>1e-12:raise ValueError('partition frozen physical endpoint changed')
        error,fields=compare(out,a.reference/row['id']);maximum=max(maximum,error)
        # The two-block strip deliberately permits empty ranks for MPI4.
        first=read(events(out)[0]);empty |= any(len(x['block_ids'])==0 for x in first['shards'])
        rows.append(dict(case=row['id'],family=row['family'],run=str(out),input_sha256=sha(inp),
            source_sha256=source,binary_sha256=summary['binary_sha256'],fixed_dt_seconds=expected_dt,comparison=fields,scaled_max=error))
    if set(r['family'] for r in rows)!=set(expected_families) or maximum>1e-9:raise ValueError('partition family/numerical gate failed')
    if a.ranks==4 and not empty:raise ValueError('small-grid MPI4 suite did not retain empty ranks')
    report=dict(status='pass',source_sha256=source,ndim=a.ndim,ncomp=a.ncomp,ranks=a.ranks,packs=a.packs,batch=a.batch,
        case_families=expected_families,CT_methods=[] if (a.ndim,a.ncomp)==(1,1) else ['uct_hll','uct_contact'],
        partition_scaled_max=maximum,fixed_dt_verified=True,empty_rank_verified=empty,batch_evidence='native input_sha256 pins radiation_batch; audit metadata has no separate batch field',cases=rows,
        scope='D1V1 longitudinal MHD only; transverse CT covered in higher components' if (a.ndim,a.ncomp)==(1,1) else 'transverse fast-wave both CT')
    write(a.out/'FINAL_SUITE_REPORT.json',report);print(json.dumps(report))


def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run']);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    for name in ['ndim','ncomp','ranks','packs','batch']:p.add_argument('--'+name,type=int,required=True)
    p.add_argument('--source-root',type=Path)
    a=p.parse_args()
    a.inputs=a.inputs.resolve();a.out=a.out.resolve();a.reference=a.reference.resolve()
    if a.source_root:ROOT=a.source_root.resolve()
    globals()[a.action](a)


if __name__=='__main__':main()
