#!/usr/bin/env python3
"""Expand the frozen 72-row wave matrix into reproducible normal inputs.

This writes inputs only. Candidate data require an explicit development switch;
production inputs pin the accepted ledger and independent report identities.
"""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--group', default='coupled_plane_waves')
    p.add_argument('--eos-table', type=Path, required=True)
    p.add_argument('--opacity-table', type=Path, required=True)
    p.add_argument('--opacity-model-sha256', required=True)
    p.add_argument('--development-candidate', action='store_true')
    p.add_argument('--template-data', action='store_true',help='nonexecutable data placeholders; never a qualification input')
    p.add_argument('--acceptance-ledger', type=Path)
    p.add_argument('--acceptance-report', type=Path)
    a = p.parse_args()
    if a.template_data and a.development_candidate:p.error('template and candidate modes differ')
    if not a.template_data and not a.development_candidate and not (a.acceptance_ledger and a.acceptance_report):
        p.error('production inputs require accepted ledger and report')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output must be absent or empty; existing evidence is preserved')
    group = next(g for g in json.loads(a.plan.read_text())['groups']
                 if g['id'] == a.group)
    subgroup_sha = hashlib.sha256(json.dumps(group, sort_keys=True,
                              separators=(',', ':')).encode()).hexdigest()
    a.out.mkdir(parents=True, exist_ok=True)
    def locator(path,role):return '__'+role+'__' if a.template_data else str(path.resolve())
    def data_sha(path,role):return '__'+role+'_SHA256__' if a.template_data else sha(path)
    receipt = {'format': 'map.wave.inputs.v1', 'subgroup_sha256': subgroup_sha,
               'plan_sha256': sha(a.plan), 'development_candidate': a.development_candidate,
               'files': [], 'acceptance_report_sha256': sha(a.acceptance_report) if a.acceptance_report else None}
    receipt['template_only']=a.template_data
    for c in group['cases']:
        D, V = c['ndim'], c['ncomp']
        end = c['physical_endpoint_seconds'] / (c['unit_length']/c['unit_velocity'])
        values = dict(ndim=D, ncomp=V, physics=c['physics'], problem='radiation_wave',
                      eos=c['EOS'], gamma=5/3, cfl=.3, packs_per_rank=c['packs'],
                      unit_density=c['unit_density'], unit_length=c['unit_length'],
                      unit_velocity=c['unit_velocity'], wave_direction=c.get('wave_direction','x'),
                      perturb_amplitude=c['density_amplitude'],
                      radiation='gray_lte' if c['radiation'] else 'off',
                      radiation_mode='coupled', radiation_density=c['rho_solver'],
                      radiation_temperature=c['T_K'], radiation_mu=.6,
                      radiation_phase=c['phase'], radiation_wave_mode=1,
                      radiation_quadrature=c['quadrature'], radiation_batch=c['batch'],
                      radiation_boundary='material', radiation_safety=.1,
                      radiation_fixed_dt=c['fixed_dt_seconds']/(c['unit_length']/c['unit_velocity']),
                      radiation_audit='stages' if c['audit']=='full_intensity' else 'moments',
                      riemann=('hlle_mhd' if c['EOS']=='ideal_gas' else 'hlld_general')
                              if c['physics']=='ideal_mhd' else
                              ('hllc_ideal' if c['EOS']=='ideal_gas' else 'hllc_general'),
                      t_end=end, output_times=f'0,{end:.17g}', checkpoint_times=f'{end:.17g}')
        if c['ct']:
            values['ct'] = c['ct']
        for d, axis in enumerate('xyz'):
            if d < V:
                values['velocity_'+axis] = c['background_velocity'][d] if d < len(c['background_velocity']) else 0
                values['magnetic_'+axis] = c['background_B_solver'][d] if d < len(c['background_B_solver']) else 0
            if d < D:
                values['n'+axis] = c['shape'][d]
                values['block_n'+axis] = c['block_shape'][d]
                values[axis+'min'] = 0
                values[axis+'max'] = c['domain_cm'][d]/c['unit_length']
                values['boundary_'+axis] = 'periodic'
        for name, key in [('velocity','initial_velocity_coefficient'),
                          ('temperature','initial_temperature_coefficient')]:
            values['radiation_wave_'+name+'_real'] = c[key][0]
            values['radiation_wave_'+name+'_imag'] = c[key][1]
        opacity = c['opacity']
        values['opacity_model'] = opacity if opacity in ('constant','power_law') else 'continuum_table'
        par = c['opacity_parameters']
        for key, source in [('kappa','kappa_ref'),('rho_ref','rho_ref_cgs'),
                            ('T_ref','T_ref_K'),('rho_power','rho_power'),('T_power','T_power')]:
            values['opacity_'+key] = par[source]
        if c['EOS'] != 'ideal_gas':
            values['eos_table'] = locator(a.eos_table,'EOS_TABLE')
            values['eos_table_sha256'] = data_sha(a.eos_table,'EOS_TABLE')
        if opacity.startswith('continuum_table'):
            values.update(opacity_table=locator(a.opacity_table,'OPACITY_TABLE'),
                          opacity_table_sha256=data_sha(a.opacity_table,'OPACITY_TABLE'),
                          opacity_model_sha256='__OPACITY_MODEL_IDENTITY__' if a.template_data else a.opacity_model_sha256,
                          opacity_mean=opacity.rsplit('_',1)[1],
                          opacity_qualification=int(a.development_candidate))
            if not a.development_candidate:
                values.update(opacity_acceptance=locator(a.acceptance_ledger,'ACCEPTANCE_LEDGER'),
                              opacity_acceptance_sha256=data_sha(a.acceptance_ledger,'ACCEPTANCE_LEDGER'))
        path = a.out/(c['id']+'.ini')
        path.write_text('# Expanded frozen wave case; '+
                        ('unbound data template\n' if a.template_data else 'development candidate data\n' if a.development_candidate else 'accepted data\n')+
                        ''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n'
                                for k,v in values.items()))
        receipt['files'].append(dict(id=c['id'], path=path.name, sha256=sha(path), ranks=c['ranks']))
    (a.out/'input-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'cases': len(receipt['files']), 'subgroup_sha256': subgroup_sha}))


if __name__ == '__main__':
    main()
