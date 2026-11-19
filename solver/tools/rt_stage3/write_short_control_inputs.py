#!/usr/bin/env python3
"""Write the approved 32 short-control supplements with full RHS audits.

No native solver is run. Original automatic-step inputs/failures are retained.
The new receipt is a freeze candidate, not qualification evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path

CASES = [f'flow-euler-none-{model}-{family}_flow'
         for model in ['constant', 'power_law'] for family in ['heated', 'cooled']]
DT = {'resolved': 5e-5, 'refined': 2.5e-5}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate(plan, output):
    group = next(g for g in json.loads(plan.read_text())['groups'] if g['id'] == 'coupled_euler_mhd')
    cases = {c['id']: c for c in group['cases']}
    common = group['common_numerics']
    if output.exists() and any(output.iterdir()):
        raise ValueError('choose absent/empty output; preserve previous inputs')
    output.mkdir(parents=True, exist_ok=True)
    receipt = dict(format='map.rt.short_control.inputs.v1', status='candidate_input_freeze_not_run',
                   plan_sha256=digest(plan), group_sha256=hashlib.sha256(json.dumps(group, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                   audit='stages', physical_dt_seconds=DT, original_failures_retained=True, files=[])
    for case_id in CASES:
        c = cases[case_id]
        if c['EOS'] != 'ideal_gas' or c['physics'] != 'euler' or c['ndim'] != 1 or c['ncomp'] != 1:
            raise ValueError('short-control supplement changed physical family')
        for N in [16, 32, 64, 128]:
            for level, dt in DT.items():
                timeunit = c['unit_length']/c['unit_velocity']
                end = c['physical_endpoint_seconds']/timeunit
                values = dict(ndim=1, ncomp=1, nx=N, block_nx=8, packs_per_rank=common['packs'],
                    physics=c['physics'], problem=c['initialization'], eos=c['EOS'], gamma=common['gamma'], cfl=common['cfl'],
                    unit_density=c['unit_density'], unit_length=c['unit_length'], unit_velocity=c['unit_velocity'],
                    riemann=common['riemann']['ideal_euler'], xmin=0, xmax=1, velocity_x=c['velocity_x'],
                    radiation_density=1., radiation_temperature=c['T_uniform_K'], radiation_mu=common['mu_ideal'],
                    perturb_amplitude=c['amplitude'], radiation_wave_mode=c['radiation_wave_mode'], radiation_phase=c['phase'],
                    radiation='gray_lte', radiation_mode='coupled', radiation_boundary=c['radiation_boundary'],
                    radiation_boundary_temperature=c['bath_K'], radiation_quadrature=common['quadrature'],
                    radiation_batch=common['angle_batch'], radiation_safety=.1, radiation_fixed_dt=dt/timeunit,
                    radiation_audit='stages', boundary_x=c['boundary'], t_end=end,
                    output_times=f'0,{end:.17g}', checkpoint_times=f'{end:.17g}', magnetic_x=0,
                    opacity_model=c['opacity'])
                for key, source in [('kappa', 'kappa_ref'), ('rho_ref', 'rho_ref_cgs'), ('T_ref', 'T_ref_K'),
                                    ('rho_power', 'rho_power'), ('T_power', 'T_power')]:
                    values['opacity_'+key] = c['opacity_parameters'][source]
                name = f'{case_id}-N{N}-{level}-fullrhs'
                path = output/(name+'.ini')
                path.write_text('# Approved explicit-dt short control; full RHS audit; original failures retained\n'+
                    ''.join(f'{k}={v:.17g}\n' if isinstance(v, float) else f'{k}={v}\n' for k, v in values.items()))
                receipt['files'].append(dict(id=name, base_case=case_id, N=N, level=level,
                    physical_dt_seconds=dt, radiation=True, reference=N == 128, ranks=common['ranks'],
                    path=path.name, sha256=digest(path)))
    if len(receipt['files']) != 32:
        raise ValueError('short-control expansion incomplete')
    (output/'input-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    receipt = generate(a.plan, a.out)
    print(json.dumps(dict(files=len(receipt['files']), receipt_sha256=digest(a.out/'input-receipt.json'))))


if __name__ == '__main__':
    main()
