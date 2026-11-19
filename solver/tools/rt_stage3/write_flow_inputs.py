#!/usr/bin/env python3
"""Expand the frozen flow/shock contracts; references remain numerical refinements."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from write_wave_inputs import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','out','eos-table','opacity-table']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--opacity-model-sha256',required=True)
    p.add_argument('--development-candidate',action='store_true')
    p.add_argument('--template-data',action='store_true',help='nonexecutable data placeholders only')
    p.add_argument('--acceptance-ledger',type=Path);p.add_argument('--acceptance-report',type=Path)
    p.add_argument('--include-reference',action='store_true')
    p.add_argument('--reference-dt-cap-json',type=Path,help='map basecase-rad/off to physical maxdt seconds')
    a=p.parse_args()
    if a.template_data and a.development_candidate:p.error('template and candidate modes differ')
    if not a.template_data and not a.development_candidate and not (a.acceptance_ledger and a.acceptance_report):
        p.error('production inputs require accepted ledger and independent report')
    if a.out.exists() and any(a.out.iterdir()):p.error('choose absent or empty output; preserve existing evidence')
    g=next(g for g in json.loads(a.plan.read_text())['groups'] if g['id']=='coupled_euler_mhd')
    common=g['common_numerics'];a.out.mkdir(parents=True,exist_ok=True)
    def locator(path,role):return '__'+role+'__' if a.template_data else str(path.resolve())
    def data_sha(path,role):return '__'+role+'_SHA256__' if a.template_data else sha(path)
    caps=json.loads(a.reference_dt_cap_json.read_text()) if a.reference_dt_cap_json else {}
    for cap in caps.values():
        if a.template_data and isinstance(cap,str):continue
        if not isinstance(cap,(int,float)) or not math.isfinite(cap) or cap<=0:
            p.error('reference timestep caps must be finite positive physical seconds')
    receipt=dict(format='map.flow.inputs.v1',group_sha256=hashlib.sha256(json.dumps(g,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                 plan_sha256=sha(a.plan),development_candidate=a.development_candidate,
                 acceptance_report_sha256=sha(a.acceptance_report) if a.acceptance_report else None,files=[])
    receipt['template_only']=a.template_data
    for c in g['cases']:
        shock=c['family']=='controlled_shock';reference_N=256 if shock else 128
        resolutions=[16,32,64]+([reference_N] if a.include_reference else [])
        for N in resolutions:
            for radiation in [True,False]:
                mode='rad' if radiation else 'off';base=c['id']+'-'+mode
                name=f"{c['id']}-N{N}-{mode}"+('-timehalf' if base in caps and N==reference_N else '')
                timeunit=c['unit_length']/c['unit_velocity'];end=c['physical_endpoint_seconds']/timeunit
                initial=c['left_state'] if shock else dict(rho_solver=1.,T_K=c['T_uniform_K'],vx_solver=c['velocity_x'])
                solar=c['EOS']!='ideal_gas';magnetic=c['physics']=='ideal_mhd'
                v=dict(ndim=c['ndim'],ncomp=c['ncomp'],nx=N,block_nx=8,packs_per_rank=common['packs'],
                       physics=c['physics'],problem=c['initialization'],eos=c['EOS'],gamma=common['gamma'],cfl=common['cfl'],
                       unit_density=c['unit_density'],unit_length=c['unit_length'],unit_velocity=c['unit_velocity'],
                       riemann=common['riemann'][('solar' if solar else 'ideal')+('_mhd' if magnetic else '_euler')],
                       xmin=0,xmax=1,velocity_x=initial['vx_solver'],radiation_density=initial['rho_solver'],
                       radiation_temperature=initial['T_K'],radiation_mu=common['mu_ideal'],perturb_amplitude=c['amplitude'],
                       radiation_wave_mode=c['radiation_wave_mode'],radiation_phase=c['phase'],radiation='gray_lte' if radiation else 'off',
                       radiation_mode='coupled',radiation_boundary=c['radiation_boundary'],radiation_boundary_temperature=c['bath_K'],
                       radiation_quadrature=common['quadrature'],radiation_batch=common['angle_batch'],radiation_safety=.1,
                       radiation_fixed_dt=((caps[base]/timeunit if isinstance(caps[base],(int,float)) else caps[base]) if base in caps and N==reference_N else 0.),
                       radiation_audit='stages' if N==16 else 'moments',boundary_x=c['boundary'],
                       t_end=end,output_times=f'0,{end:.17g}',checkpoint_times=f'{end:.17g}')
                if c['ndim']==2:v.update(ny=4,block_ny=2,ymin=0,ymax=4/N,boundary_y='periodic')
                if magnetic:v['ct']=c['ct']
                for d,axis in enumerate('xyz'):
                    if d>=c['ncomp']:continue
                    if d:v['velocity_'+axis]=0
                    v['magnetic_'+axis]=c['magnetic_y'] if axis=='y' else 0
                if shock:
                    v.update(radiation_right_density=c['right_state']['rho_solver'],radiation_right_temperature=c['right_state']['T_K'],radiation_right_velocity_x=c['right_state']['vx_solver'])
                if solar:v.update(eos_table=locator(a.eos_table,'EOS_TABLE'),eos_table_sha256=data_sha(a.eos_table,'EOS_TABLE'))
                model=c['opacity'];par=c['opacity_parameters']
                v['opacity_model']=model if model in ['constant','power_law'] else 'continuum_table'
                for key,source in [('kappa','kappa_ref'),('rho_ref','rho_ref_cgs'),('T_ref','T_ref_K'),('rho_power','rho_power'),('T_power','T_power')]:v['opacity_'+key]=par[source]
                if model.startswith('continuum_table'):
                    v.update(opacity_table=locator(a.opacity_table,'OPACITY_TABLE'),opacity_table_sha256=data_sha(a.opacity_table,'OPACITY_TABLE'),opacity_model_sha256='__OPACITY_MODEL_IDENTITY__' if a.template_data else a.opacity_model_sha256,opacity_mean=model.rsplit('_',1)[1],opacity_qualification=int(a.development_candidate))
                    if not a.development_candidate:v.update(opacity_acceptance=locator(a.acceptance_ledger,'ACCEPTANCE_LEDGER'),opacity_acceptance_sha256=data_sha(a.acceptance_ledger,'ACCEPTANCE_LEDGER'))
                path=a.out/(name+'.ini')
                path.write_text('# Frozen flow/shock expansion; '+('unbound data template\n' if a.template_data else 'development candidate\n' if a.development_candidate else 'accepted data\n')+''.join(f'{k}={value:.17g}\n' if isinstance(value,float) else f'{k}={value}\n' for k,value in v.items()))
                receipt['files'].append(dict(id=name,base_case=c['id'],family=c['family'],N=N,radiation=radiation,reference=N==reference_N,time_refinement=base in caps and N==reference_N,path=path.name,sha256=sha(path),ndim=c['ndim'],ncomp=c['ncomp'],opacity=model,ranks=common['ranks']))
    (a.out/'input-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(dict(cases=len(receipt['files']),group_sha256=receipt['group_sha256'])))


if __name__=='__main__':main()
