#!/usr/bin/env python3
"""Freeze explicit RT cases, then run immutable case plan with retained failures.

Examples:
  python3 qualify.py --plan /absolute/plan.json
  python3 qualify.py --run /absolute/plan.json --evidence /absolute/evidence
"""
import argparse
import decimal
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time
ROOT = pathlib.Path(__file__).resolve().parents[3]
DEPS = pathlib.Path(os.environ.get('MAP_DEPENDENCY_ROOT', ROOT / 'build' / 'step2'))
sys.path.insert(0, str(DEPS / 'validation-python'))
from reference import canonical_rule, np, h5py, angles, BSTAR, L, PI, write_fixture, norms
PAIRS = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]

def make_plan():
    cases = []

    def add(id, D, N, fixture, **kw):
        shape = [N] * D if isinstance(N, int) else N
        cases.append(dict(
            id=id,
            ndim=D,
            shape=shape,
            fixture=fixture,
            rule='LSE_S4',
            **kw,
        ))
    for rule, N in [('LSE_S4', 4), ('Carlson_A4', 4), ('A4', 4), ('GL', 4), ('GL', 8), ('GL', 16), ('GL', 32)]:
        add(
            f'angles-{rule}{N}',
            1,
            1,
            'equilibrium',
            tau=1,
            polar=N,
        )
        cases[-1]['rule'] = rule
    for D in [1, 2, 3]:
        add(
            f'equilibrium-D{D}',
            D,
            4,
            'equilibrium',
            tau=1000000.0,
        )
        add(f'vacuum-constant-D{D}', D, 8, 'vacuum_constant')
    for D in [2, 3]:
        v = np.array([1.0, 0.7, 0.3])
        v /= np.linalg.norm(v)
        add(
            f'vacuum-linear-D{D}',
            D,
            12,
            'vacuum_linear',
            directions=[v.tolist()],
        )
    for tau in [1e-12, 1, 1000000.0]:
        for name, n in [('axis', [1.0, 0, 0]), ('oblique', [0.2, math.sqrt(0.96), 0]), ('negative', [-0.2, math.sqrt(0.96), 0])]:
            add(
                f'exact-slab-{name}-tau{tau}',
                1,
                32,
                'slab',
                tau=tau,
                directions=[n],
            )
    for D in [2, 3]:
        add(
            f'exact-axis-slab-D{D}',
            D,
            12,
            'slab',
            tau=1,
            directions=[[1.0, 0, 0], [-1.0, 0, 0]],
        )
    for D in [1, 2, 3]:
        for N in [16, 32, 64]:
            add(f'manufactured-D{D}-N{N}', D, N, 'manufactured')
    add('manufactured-D3-N128', 3, 128, 'manufactured')
    for tau in [0.01, 1.0, 100.0]:
        for N in [128, 256, 512]:
            add(
                f'layered-tau{tau}-N{N}',
                1,
                N,
                'layered',
                tau=tau,
            )
        for D in [2, 3]:
            add(
                f'layered-embedding-D{D}-tau{tau}',
                D,
                [512] + [4] * (D - 1),
                'layered',
                tau=tau,
            )
    for polar in [4, 8, 16, 32]:
        add(
            f'angular-GL{polar}',
            1,
            512,
            'angular',
            tau=1.0,
            polar=polar,
        )
        cases[-1]['rule'] = 'GL'
    for rule in ['LSE_S4', 'Carlson_A4']:
        add(f'angular-{rule}', 1, 512, 'angular', tau=1.0)
        cases[-1]['rule'] = rule
    for D in [2, 3]:
        for N in [16, 32, 64]:
            add(
                f'oblique-slab-D{D}-N{N}',
                D,
                N,
                'oblique_slab',
                tau=1.0,
            )
    for D in [1, 2, 3]:
        for count in [1, 2]:
            vectors = [[1.0, 1.0, 1.0], [1.0, 1.0, np.nextafter(1.0, 2.0)], [1.0, np.nextafter(1.0, 0.0), 1.0], [-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [1e-12, 1.0, 0.0]]
            vectors = [(np.array(v) / np.linalg.norm(v)).tolist() for v in vectors]
            add(
                f'geometry-D{D}-N{count}',
                D,
                [count + d for d in range(D)],
                'equilibrium',
                tau=1.0,
                directions=vectors,
                lower_cm=[-L * (d + 1) for d in range(D)],
                upper_cm=[L * (d + 2) for d in range(D)],
            )
    for N in [32, 64, 128]:
        v = np.array([1.0, 0.2, 0])
        v /= np.linalg.norm(v)
        add(
            f'beam-N{N}',
            2,
            N,
            'beam',
            directions=[v.tolist()],
        )
    for repeat in range(5):
        add(f'performance-{repeat}', 3, 32, 'manufactured')
    return dict(
        schema='map.rt.qualification.v2',
        acceptance_revision='User approved retained linear baseline: D1>=1.8, D2/D3>=0.9; higher-order upstream interpolation remains Stage4',
        status='frozen before formal runs',
        sigmaSB=5.670374419e-05,
        L_cm=L,
        Bstar=BSTAR,
        GL_polar_axis='x',
        angular_reference_positions=[0.25, 0.5, 0.75],
        layered_boundary='left B(0), right zero, lateral exact same 1D solution',
        coefficient_log10_grid={
            'lower': -14,
            'upper': 6,
            'step': 0.05,
            'switch': 0.01,
            'neighbors': 'nextafter toward zero and infinity',
        },
        cases=cases,
        build_pairs=PAIRS,
        presets=['cpu-serial-debug', 'cpu-serial-release'],
        old_tests=['sha256_test', 'nd_numerics_test', 'general_eos_test', 'table_interpolation_test', 'nd_eos_flux_test', 'nd_physical_edges_test'],
        new_tests=['rt_test'],
        thresholds={
            'coefficient_relative': 5e-13,
            'angular_moments': 5e-14,
            'exact_max': 1e-10,
            'manufactured_min_order_by_ndim': {
                '1': 1.8,
                '2': 0.9,
                '3': 0.9,
            },
            'floating_error_floor': 1e-13,
            'beam_centroid_max': 0.02,
            'fine_I_J_F_Q': 0.001,
            'energy_fine_relative': 0.01,
        },
        failure_cases=['negative_chi', 'zero_T', 'NaN', 'geometry', 'shape', 'corrupt', 'wrong_D', 'existing_directory', 'multi_rank', 'periodic', 'degenerate_ray', 'wrong_V'],
    )

def build_path(D, V, preset='cpu-serial-release'):
    name = preset + (f'-{D}d{V}v' if (D, V) != (2, 3) else '')
    return ROOT / 'build' / 'step2' / name

def command(cmd, log, stdin=None, expected=0):
    start = time.monotonic()
    proc = subprocess.run([str(x) for x in cmd], input=stdin, text=True, capture_output=True)
    receipt = {
        'command': [str(x) for x in cmd],
        'returncode': proc.returncode,
        'seconds': time.monotonic() - start,
        'stdout': proc.stdout,
        'stderr': proc.stderr,
    }
    pathlib.Path(log).write_text(json.dumps(receipt, indent=2) + '\n')
    if expected == 0 and proc.returncode != 0 or (expected != 0 and proc.returncode == 0):
        raise RuntimeError(f'unexpected command result, see {log}')
    return proc

def coefficient_test(evidence, tolerance):
    grid = [0.0] + [10.0 ** (x / 20) for x in range(-280, 121)]
    grid += [np.nextafter(0.01, 0), 0.01, np.nextafter(0.01, np.inf)]
    p = command([build_path(1, 1) / 'map_rt', '--coefficients'], evidence / 'coefficients-command.json', ''.join((f'{x:.17g}\n' for x in grid)))
    ctx = decimal.Context(prec=90)
    decimal.setcontext(ctx)
    D = decimal.Decimal
    rows = []
    maximum = 0.0
    for line in p.stdout.splitlines():
        t, e, u, d = map(float, line.split())
        dt = D.from_float(t)
        if not t:
            ref = [D(1), D(0), D(0)]
        else:
            ex = (-dt).exp()
            f = (1 - ex) / dt
            ref = [ex, f - ex, 1 - f]
        errors = []
        for value, reference in zip([e, u, d], ref):
            floating = float(reference)
            if floating == 0:
                err = 0.0 if value == 0 else math.inf
            else:
                err = float(abs(D.from_float(value) - reference) / reference)
            errors.append(err)
        maximum = max(maximum, *errors)
        rows.append({
            'tau': t,
            'actual': [e, u, d],
            'decimal_reference': [str(v) for v in ref],
            'relative_errors': errors,
        })
        if min(e, u, d) < 0:
            raise RuntimeError('negative coefficient')
    (evidence / 'coefficients.json').write_text(json.dumps({'maximum_relative_error': maximum, 'rows': rows}, indent=2) + '\n')
    if maximum > tolerance:
        raise RuntimeError(f'coefficient error {maximum}')
    return maximum

def angular_moments(path, rule, tolerance):
    with h5py.File(path, 'r') as f:
        n = f['angles'][:]
        w = f['weights'][:] / (4 * PI)
    zeroth = abs(np.sum(w) - 1)
    first = np.einsum('a,ad->d', w, n)
    second = np.einsum('a,ai,aj->ij', w, n, n)
    errors = {
        'unit': float(np.max(abs(np.linalg.norm(n, axis=1) - 1))),
        'zeroth': float(zeroth),
        'first': float(np.max(abs(first))),
        'second': float(np.max(abs(second - np.eye(3) / 3))),
    }
    rule = canonical_rule(rule)
    if rule in ('LSE_S4', 'Carlson_A4'):
        diagonal = 17 / 81 if rule == 'Carlson_A4' else 1 / 5
        mixed = 5 / 81 if rule == 'Carlson_A4' else 1 / 15
        errors['fourth_diagonal'] = float(max((abs(np.sum(w * n[:, d] ** 4) - diagonal) for d in range(3))))
        errors['fourth_mixed'] = float(max((abs(np.sum(w * n[:, i] ** 2 * n[:, j] ** 2) - mixed) for i, j in [(0, 1), (0, 2), (1, 2)])))
    if not np.all(w > 0) or max(errors.values()) > tolerance:
        raise RuntimeError(f'angle moment failure: {errors}')
    return errors

def angular_continuous_reference(mu):
    s = np.array([0.25, 0.5, 0.75])
    I = np.where(mu[:, None] > 0, -np.expm1(-s / abs(mu[:, None])), -np.expm1(-(1 - s) / abs(mu[:, None])))
    return (s, I)

def assess(plan, records, evidence):
    thresholds = plan['thresholds']
    order_limits = thresholds['manufactured_min_order_by_ndim']
    exact_max = thresholds['exact_max']
    fine_max = thresholds['fine_I_J_F_Q']
    energy_max = thresholds['energy_fine_relative']
    error_floor = thresholds['floating_error_floor']
    checks = []
    lookup = {r['id']: r for r in records}

    def check(name, passed, **details):
        checks.append({
            'name': name,
            'passed': bool(passed),
            **details,
        })
    for r in records:
        case = r['case']
        err = r['errors']
        kind = case['fixture']
        if kind in ['equilibrium', 'slab', 'vacuum_constant', 'vacuum_linear']:
            check(r['id'] + '-exact', err['I_max'] <= exact_max, I_max=err['I_max'])
        if kind.startswith('vacuum'):
            check(r['id'] + '-vacuum-Qabs', r['Qabs_max'] == 0, Qabs_max=r['Qabs_max'])
        if kind == 'layered':
            if case['shape'][0] == 512:
                check(r['id'] + '-fine', max([err[k] for k in ['I', 'J', 'F']] + err['per_direction_I']) <= fine_max, errors=err)
    for D in [1, 2, 3]:
        series = [lookup[f'manufactured-D{D}-N{n}'] for n in [16, 32, 64]]
        for field in ['I', 'J', 'F', 'Qabs']:
            values = [r['errors'][field] for r in series]
            orders = [math.log(a / b, 2) if b > error_floor and a > error_floor else None for a, b in zip(values, values[1:])]
            check(
                f'manufactured-D{D}-{field}',
                all((o is None or o >= order_limits[str(D)] for o in orders)) and values[-1] <= fine_max,
                errors=values,
                orders=orders,
                floor=error_floor,
                required_min_order=order_limits[str(D)],
                required_finest_max=fine_max,
            )
        energy_series = series + ([lookup['manufactured-D3-N128']] if D == 3 else [])
        residuals = [r['energy_residual'] for r in energy_series]
        check(f'manufactured-D{D}-energy', residuals[-1] <= energy_max and residuals[-1] < residuals[0], residuals=residuals)
    for tau in [0.01, 1.0, 100.0]:
        residuals = [lookup[f'layered-tau{tau}-N{N}']['energy_residual'] for N in [128, 256, 512]]
        check(f'layered-tau{tau}-energy', residuals[-1] <= energy_max and residuals[-1] < residuals[0], residuals=residuals)
    mu, weight = np.polynomial.legendre.leggauss(1024)
    s, ref = angular_continuous_reference(mu)
    Jref = np.sum(weight[:, None] * ref, axis=0) / 2
    Fref = np.sum(weight[:, None] * mu[:, None] * ref, axis=0) / 2
    angular = []
    for case in [r['case'] for r in records if r['case']['fixture'] == 'angular']:
        rule, N, id = canonical_rule(case['rule']), case.get('polar', 4), case['id']
        path = evidence / 'runs' / id / 'rt.h5'
        with h5py.File(path, 'r') as f:
            n = f['angles'][:]
            w = f['weights'][:] / (4 * PI)
            x = f['coordinate_0'][:] / L
            J = f['J'][0, 0, 0] / BSTAR
            F = f['F'][0, 0, 0, :, 0] / (4 * PI * BSTAR)
        _, Ii = angular_continuous_reference(n[:, 0])
        ja = np.sum(w[:, None] * Ii, axis=0)
        fa = np.sum(w[:, None] * n[:, 0, None] * Ii, axis=0)
        row = {
            'rule': rule,
            'polar': N,
            'analytic_discrete_J_error': float(np.max(abs(ja - Jref))),
            'analytic_discrete_F_error': float(np.max(abs(fa - Fref))),
            'actual_map_rt_J_error': float(np.max(abs(np.interp(s, x, J) - Jref))),
            'actual_map_rt_F_error': float(np.max(abs(np.interp(s, x, F) - Fref))),
            'spatial_J_error': float(np.max(abs(np.interp(s, x, J) - ja))),
            'spatial_F_error': float(np.max(abs(np.interp(s, x, F) - fa))),
        }
        angular.append(row)
    gl_coarse = next(r for r in angular if r['rule'] == 'GL' and r['polar'] == 4)
    gl_fine = next(r for r in angular if r['rule'] == 'GL' and r['polar'] == 32)
    check('angular-GL-continuous', max(gl_fine[k] for k in ['actual_map_rt_J_error', 'actual_map_rt_F_error']) <= fine_max and
          gl_fine['actual_map_rt_J_error'] < gl_coarse['actual_map_rt_J_error'] and
          gl_fine['actual_map_rt_F_error'] < gl_coarse['actual_map_rt_F_error'], rows=angular)
    beam = []
    for N in [32, 64, 128]:
        with h5py.File(evidence / 'runs' / f'beam-N{N}' / 'rt.h5', 'r') as f:
            I = f['I'][0, 0, 0, 1:-1, 1:-1] / BSTAR
            x = f['coordinate_0'][1:-1] / L
            y = f['coordinate_1'][1:-1] / L
        col = np.argmin(abs(x - 0.5))
        profile = I[:, col]
        centroid = float(np.sum(profile * y) / sum(profile))
        width = float(np.sqrt(np.sum(profile * (y - centroid) ** 2) / sum(profile)))
        beam.append({
            'N': N,
            'x': float(x[col]),
            'centroid_y': centroid,
            'expected_y': float(0.5 + 0.2 * x[col]),
            'RMS_width': width,
            'minimum_I': float(I.min()),
        })
    check('narrow-beam-direction-positivity', all((abs(r['centroid_y'] - r['expected_y']) < thresholds['beam_centroid_max'] and r['minimum_I'] >= 0 for r in beam)), rows=beam)
    check('narrow-beam-spread-convergence', beam[-1]['RMS_width'] < beam[0]['RMS_width'], rows=beam)
    performance = [lookup[f'performance-{i}'] for i in range(5)]
    medians = {k: float(np.median([r['timing_seconds'][k] for r in performance])) for k in ['initialization', 'sweep', 'moments', 'io']}
    report = {
        'status': 'pass' if all((c['passed'] for c in checks)) else 'failure',
        'checks': checks,
        'frozen_thresholds': thresholds,
        'performance_medians_seconds': medians,
        'performance_cell_directions_per_second_median': float(np.median([r['cell_directions_per_second'] for r in performance])),
        'performance_actual_view_bytes': performance[0]['actual_view_bytes'],
    }
    (evidence / 'assessment.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def failures(plan, evidence):
    source = evidence / 'inputs' / 'equilibrium-D1' / 'input.json'
    base = json.loads(source.read_text())
    rows = []
    for name in plan['failure_cases']:
        d = evidence / 'negative' / name
        d.mkdir(parents=True, exist_ok=False)
        c = json.loads(json.dumps(base))
        c['medium_h5'] = 'medium.h5'
        shutil.copy(source.parent / 'medium.h5', d / 'medium.h5')
        if name in ['negative_chi', 'zero_T', 'NaN', 'shape']:
            with h5py.File(d / 'medium.h5', 'a') as f:
                if name == 'shape':
                    del f['T']
                    f['T'] = [1.0]
                elif name == 'negative_chi':
                    v = f['chi'][:]
                    v.flat[0] = -1
                    f['chi'][:] = v
                elif name == 'zero_T':
                    v = f['T'][:]
                    v.flat[0] = 0
                    f['T'][:] = v
                else:
                    v = f['T'][:]
                    v.flat[0] = np.nan
                    f['T'][:] = v
        if name == 'geometry':
            c['upper_cm'] = [0.0]
        if name == 'corrupt':
            (d / 'medium.h5').write_text('not HDF5')
        if name == 'wrong_D':
            c['ndim'] = 2
        if name == 'wrong_V':
            c['ncomp'] = 3
        if name == 'periodic':
            c['periodic'] = True
        if name == 'degenerate_ray':
            c['quadrature'] = {'rule': 'custom', 'count': 1}
            with h5py.File(d / 'medium.h5', 'a') as f:
                f['angles'] = [[0.0, 1.0, 0.0]]
                f['weights'] = [4 * PI]
                del f['boundary']
                f['boundary'] = np.ones((1, 1, 1, 1, 6)) * BSTAR
        config = d / 'input.json'
        config.write_text(json.dumps(c, indent=2) + '\n')
        out = d / 'output'
        if name == 'existing_directory':
            out.mkdir()
            (out / 'protected.txt').write_text('protected')
        cmd = [build_path(1, 1) / 'map_rt', '--input', config, '--run-dir', out]
        if name == 'multi_rank':
            cmd = [os.environ.get('MPIEXEC', 'mpirun'), '-n', '2'] + cmd
        p = command(cmd, d / 'command.json', expected=2)
        if name == 'multi_rank' and 'RT Stage1 requires exactly one MPI rank' not in p.stderr:
            raise RuntimeError('MPI launcher failed before executable rank rejection')
        success = (out / 'summary.json').exists()
        if success:
            raise RuntimeError('failure case published success')
        if name == 'existing_directory' and (out / 'protected.txt').read_text() != 'protected':
            raise RuntimeError('existing output damaged')
        rows.append({
            'case': name,
            'exit': p.returncode,
            'published_success': success,
        })
    (evidence / 'negative-results.json').write_text(json.dumps(rows, indent=2) + '\n')

def dimension_equality(evidence):
    rows = []
    for D, components in [(1, [1, 2, 3]), (2, [2, 3])]:
        fixture = {
            'id': f'equality-D{D}',
            'ndim': D,
            'shape': [8] * D,
            'fixture': 'manufactured',
            'rule': 'LSE_S4',
        }
        config = write_fixture(fixture, evidence / 'inputs' / fixture['id'])
        arrays = []
        for V in components:
            out = evidence / 'equality' / f'{D}d{V}v'
            command([ROOT / 'scripts' / 'run-rt', '--preset', 'cpu-serial-release', '--ndim', D, '--ncomp', V, '--input', config, '--run-dir', out], evidence / f'equality-{D}d{V}v-command.json')
            with h5py.File(out / 'rt.h5', 'r') as f:
                arrays.append({k: f[k][:] for k in f})
        equal = all((all((np.array_equal(arrays[0][k], v[k]) for k in arrays[0])) for v in arrays[1:]))
        rows.append({
            'ndim': D,
            'ncomp': components,
            'all_RT_arrays_bitwise_equal': equal,
        })
        if not equal:
            raise RuntimeError('RT depends on fluid component count')
    case = {
        'id': 'mpirun-one',
        'ndim': 1,
        'shape': [4],
        'fixture': 'slab',
        'tau': 1.0,
        'rule': 'LSE_S4',
    }
    config = write_fixture(case, evidence / 'inputs' / case['id'])
    command([ROOT / 'scripts' / 'run-rt', '--preset', 'cpu-serial-release', '--ndim', 1, '--ncomp', 1, '--input', config, '--run-dir', evidence / 'mpirun-one', '--mpirun'], evidence / 'mpirun-one-command.json')
    command([ROOT / 'scripts' / 'validate-rt', evidence / 'mpirun-one'], evidence / 'mpirun-one-validation.json')
    (evidence / 'dimension-equality.json').write_text(json.dumps(rows, indent=2) + '\n')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan')
    p.add_argument('--run')
    p.add_argument('--evidence')
    p.add_argument('--skip-build', action='store_true')
    p.add_argument('--case-filter')
    args = p.parse_args()
    if args.plan:
        path = pathlib.Path(args.plan)
        with path.open('x') as f:
            json.dump(make_plan(), f, indent=2)
            f.write('\n')
        print(path)
        return
    if not args.run or not args.evidence:
        p.error('--run and --evidence required')
    planfile = pathlib.Path(args.run)
    plan = json.loads(planfile.read_text())
    thresholds = plan['thresholds']
    for key in ['coefficient_relative', 'angular_moments', 'exact_max', 'fine_I_J_F_Q', 'energy_fine_relative', 'floating_error_floor', 'beam_centroid_max']:
        if not math.isfinite(thresholds[key]) or thresholds[key] <= 0:
            raise ValueError(f'invalid frozen threshold: {key}')
    for dim in ['1', '2', '3']:
        limit = thresholds['manufactured_min_order_by_ndim'][dim]
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError(f'invalid frozen order threshold for D={dim}')
    evidence = pathlib.Path(args.evidence).resolve()
    evidence.mkdir(parents=True, exist_ok=False)
    shutil.copy(planfile, evidence / 'frozen-plan.json')
    (evidence / 'plan.sha256').write_text(hashlib.sha256(planfile.read_bytes()).hexdigest() + '\n')
    try:
        if not args.skip_build:
            for preset in plan['presets']:
                for D, V in plan['build_pairs']:
                    log = evidence / f'build-{preset}-{D}d{V}v.json'
                    print(
                        'BUILD',
                        preset,
                        D,
                        V,
                        flush=True,
                    )
                    command([ROOT / 'scripts' / 'build', '--preset', preset, '--ndim', D, '--ncomp', V], log)
                    for test in plan['old_tests'] + plan['new_tests']:
                        command([build_path(D, V, preset) / test], evidence / f'test-{preset}-{D}d{V}v-{test}.json')
        maximum = coefficient_test(evidence, plan['thresholds']['coefficient_relative'])
        print('COEFFICIENT maximum', maximum, flush=True)
        records = []
        for case in plan['cases']:
            if args.case_filter and args.case_filter not in case['id']:
                continue
            print('CASE', case['id'], flush=True)
            config = write_fixture(case, evidence / 'inputs' / case['id'])
            run = evidence / 'runs' / case['id']
            run.parent.mkdir(exist_ok=True)
            V = 1 if case['ndim'] == 1 else 3
            command([ROOT / 'scripts' / 'run-rt', '--preset', 'cpu-serial-release', '--ndim', case['ndim'], '--ncomp', V, '--input', config, '--run-dir', run], evidence / (case['id'] + '-command.json'))
            command([ROOT / 'scripts' / 'validate-rt', run], evidence / (case['id'] + '-validation.json'))
            summary = json.loads((run / 'summary.json').read_text())
            err = norms(case, run / 'rt.h5')
            with h5py.File(run / 'rt.h5', 'r') as f:
                qmax = float(np.max(abs(f['Qabs'][:])))
            record = dict(
                summary,
                id=case['id'],
                case=case,
                errors=err,
                Qabs_max=qmax,
            )
            if case['id'].startswith('angles-'):
                record['angular_moments'] = angular_moments(run / 'rt.h5', case['rule'], plan['thresholds']['angular_moments'])
            records.append(record)
            (evidence / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
        if not args.case_filter:
            failures(plan, evidence)
            dimension_equality(evidence)
            report = assess(plan, records, evidence)
            print('ASSESSMENT', report['status'], flush=True)
            if report['status'] != 'pass':
                sys.exit(1)
    except Exception as e:
        (evidence / 'qualification-failure.json').write_text(json.dumps({'status': 'failure', 'error': str(e)}, indent=2) + '\n')
        raise
if __name__ == '__main__':
    main()
