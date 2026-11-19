#!/usr/bin/env python3
"""Recompute five final-source wave/flow gates from bound native outputs.

commands only prepares bindings. audit creates fresh reports, reruns normal raw
validation, and invokes the existing scientific checks; development reports are
never consumed or renamed as final evidence. Original automatic-step tasks stay
required even where the approved explicit-step short controls replace a ladder.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
GATES = ('plane_wave_ladders', 'oblique_wave_ladders', 'flow_profiles_time',
         'short_control_profiles_time', 'shock_control_volumes')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def pin(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def driver(root):
    sys.path.insert(0, str(root/'solver/tools/rt_stage3'))
    return module('_wave_flow_final_driver', root/'solver/tools/rt_stage3/final_qualification.py')


def coverage(bundle, plan):
    """Select by immutable task IDs, never by a successful-output subset."""
    from write_short_control_inputs import CASES
    groups = {g['id']: g for g in plan['groups']}
    tasks = bundle['tasks']
    if len({t['id'] for t in tasks}) != len(tasks):
        raise ValueError('duplicate task ID')
    lookup = {t['id']: t for t in tasks}
    waves = {}
    for group, count in [('coupled_plane_waves', 72), ('oblique_medium_coupling', 12)]:
        ids = [group+':'+c['id'] for c in groups[group]['cases']]
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError('frozen wave count changed')
        waves[group] = ids
    cases = groups['coupled_euler_mhd']['cases']
    if len(cases) != 48 or len({c['id'] for c in cases}) != 48:
        raise ValueError('frozen flow case count changed')
    base, time, shocks = [], [], []
    for case in cases:
        ref = 256 if case['family'] == 'controlled_shock' else 128
        for rad in ['off', 'rad']:
            ids = [f'flow:{case["id"]}:N{n}:{rad}' for n in [16, 32, 64, ref]]
            base.extend(ids)
            time.append(f'flow_time_reference:{case["id"]}:{rad}')
            if case['family'] == 'controlled_shock' and rad == 'rad':
                shocks.extend(ids)
    short = [f'short:{case}:N{n}:{level}' for case in CASES
             for n in [16, 32, 64, 128] for level in ['resolved', 'refined']]
    if (len(base), len(time), len(shocks), len(short)) != (384, 96, 48, 32):
        raise ValueError('flow/shock/short coverage changed')
    sets = {
        'plane_wave_ladders': waves['coupled_plane_waves'],
        'oblique_wave_ladders': waves['oblique_medium_coupling'],
        'flow_profiles_time': base+time+short,
        'short_control_profiles_time': short,
        'shock_control_volumes': shocks,
    }
    expected = set(sum(sets.values(), []))
    missing = expected-set(lookup)
    if missing:
        raise ValueError('missing native tasks: '+str(sorted(missing)))
    # Reject unexpected members of these native families as well as omissions.
    prefixes = ('coupled_plane_waves:', 'oblique_medium_coupling:', 'flow:',
                'flow_time_reference:', 'short:')
    if {k for k in lookup if k.startswith(prefixes)} != expected:
        raise ValueError('unexpected native task coverage')
    for key in expected:
        if lookup[key]['kind'] != 'run':
            raise ValueError('selected task is not a native run')
    return {gate: [lookup[key] for key in ids] for gate, ids in sets.items()}


def flow_records(tasks):
    records = []
    for task in tasks:
        records.append(dict(id=task['id'], base_case=task['case'],
            radiation=task.get('radiation', True), N=task['N'],
            run=str(Path(task['run_summary']).parent),
            sha256=task['input']['sha256'], exit_code=0))
    return records


def flow_lists(tasks, short_only=False):
    """Only the four approved radiating controls receive replacements."""
    from write_short_control_inputs import CASES
    lookup = {t['id']: t for t in tasks}
    if short_only:
        base = [t for t in tasks if t['level'] == 'resolved']
        temporal = [t for t in tasks if t['level'] == 'refined' and t['N'] == 128]
    else:
        base = []
        temporal = []
        for t in tasks:
            if t['id'].startswith('flow:'):
                replacement = f'short:{t["case"]}:N{t["N"]}:resolved'
                base.append(lookup[replacement] if t['case'] in CASES and t['radiation'] else t)
            elif t['id'].startswith('flow_time_reference:'):
                replacement = f'short:{t["case"]}:N128:refined'
                temporal.append(lookup[replacement] if t['case'] in CASES and t['radiation'] else t)
    return flow_records(base), flow_records(temporal)


def launch_contract(task, root):
    run = str(Path(task['run_summary']).parent)
    launches = [c for c in task['commands'] if c.get('role') == 'launch']
    if len(launches) != 1 or launches[0].get('expect') != 0:
        raise ValueError('native case lacks one successful launch')
    argv = launches[0]['argv']
    if argv[0] != str(root/'scripts/run'):
        raise ValueError('native case bypasses normal run entrypoint')
    for flag, expected in [('--input', task['input']['path']), ('--run-dir', run)]:
        if argv.count(flag) != 1 or argv[argv.index(flag)+1:argv.index(flag)+2] != [expected]:
            raise ValueError('native launch input/run path mismatch')
    return run


def invoke(argv, folder, name, timeout=3600):
    with (folder/(name+'.stdout')).open('x') as out, (folder/(name+'.stderr')).open('x') as err:
        result = subprocess.run([str(x) for x in argv], stdout=out, stderr=err,
                                timeout=timeout, check=False)
    if result.returncode:
        raise ValueError(f'{name} failed with exit {result.returncode}; retain raw logs')


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('nonfinite numerical report')
    if isinstance(value, dict):
        for v in value.values(): finite(v)
    if isinstance(value, list):
        for v in value: finite(v)


def scientific_pass(report, ladders, rows, times=None, require_complete=True):
    finite(report)
    if report.get('numerical_gates_pass') is not True:
        raise ValueError('scientific numerical gate failed')
    if require_complete and report.get('complete_frozen_matrix') is not True:
        raise ValueError('scientific matrix incomplete')
    if len(report['ladders']) != ladders or len(report['rows']) != rows:
        raise ValueError('scientific report row/ladder coverage mismatch')
    if times is not None and len(report['time_refinement']) != times:
        raise ValueError('scientific time-reference coverage mismatch')


def run_science(bundle, gate, tasks, out):
    root = Path(bundle['source_root']); tools = root/'solver/tools/rt_stage3'
    data = bundle['physical_data']
    eos = data['eos_table']['path']; opacity = data['opacity_table']['path']
    if gate in GATES[:2]:
        group = 'coupled_plane_waves' if gate == GATES[0] else 'oblique_medium_coupling'
        records = [dict(id=t['case'], run=str(Path(t['run_summary']).parent)) for t in tasks]
        write(out/'runs.json', records)
        invoke([sys.executable, tools/'wave_qualification.py', '--plan', bundle['plan']['path'],
            '--runs', out/'runs.json', '--group', group, '--require-complete',
            '--eos-table', eos, '--opacity-table', opacity, '--output', out/'scientific.json'],
            out, 'scientific', 14400)
        report = read(out/'scientific.json')
        scientific_pass(report, 24 if gate == GATES[0] else 4, len(tasks))
        return report
    if gate in ['flow_profiles_time', 'short_control_profiles_time']:
        short = gate == 'short_control_profiles_time'
        base, temporal = flow_lists(tasks, short)
        write(out/'runs.json', base); write(out/'time-runs.json', temporal)
        argv = [sys.executable, tools/'flow_qualification.py', '--plan', bundle['plan']['path'],
            '--runs', out/'runs.json', '--time-refined-runs', out/'time-runs.json',
            '--eos-table', eos, '--require-gates', '--output', out/'scientific.json']
        if not short: argv.append('--require-complete')
        invoke(argv, out, 'scientific', 14400)
        report = read(out/'scientific.json')
        scientific_pass(report, 4 if short else 96, 12 if short else 288,
                        4 if short else 96, require_complete=not short)
        if short:
            from write_short_control_inputs import CASES
            if {(r['base_case'], r['radiation']) for r in report['ladders']} != {(c, True) for c in CASES}:
                raise ValueError('short radiating ladder coverage mismatch')
            # All refined coarse runs already received full normal raw validation.
            # Their time differences are reported without adding a new threshold.
            flow = module('_wave_flow_profiles', tools/'flow_qualification.py')
            bykey = {(t['case'], t['N'], t['level']): t for t in tasks}
            diagnostic = []
            for case in CASES:
                for n in [16, 32, 64]:
                    a, b = [bykey[case, n, level] for level in ['resolved', 'refined']]
                    names, av, _ = flow.load_profile(Path(a['run_summary']).parent, flow_records([a])[0])
                    _, bv, _ = flow.load_profile(Path(b['run_summary']).parent, flow_records([b])[0])
                    diagnostic.append(dict(base_case=case, N=n,
                        fields={name: float(abs(av[k]-bv[k]).mean()) for k, name in enumerate(names)},
                        interpretation='diagnostic absolute L1 time difference; no additional threshold'))
            report['coarse_time_diagnostics'] = diagnostic
        return report
    cv = module('_wave_flow_cv', tools/'control_volume.py')
    rows = []
    for index, task in enumerate(tasks):
        if not task.get('radiation') or task['id'].endswith(':off'):
            raise ValueError('CV cannot audit radiation-off run')
        result = cv.audit(Path(task['run_summary']).parent)
        finite(result)
        if result.get('status') != 'pass': raise ValueError('CV audit failed')
        write(out/f'cv-{index:03d}.json', result)
        rows.append(dict(id=task['id'], report=str(out/f'cv-{index:03d}.json'), result=result))
    if len(rows) != 48: raise ValueError('shock CV coverage incomplete')
    return dict(status='pass', rows=rows)


def commands(bundle_path, final_bundle, output):
    b = read(bundle_path); root = Path(b['source_root']); d = driver(root)
    structural = b.get('template_only') is True
    if structural:
        if b.get('status') != 'STRUCTURAL_TEMPLATE_SEED_NOT_EXECUTABLE' or b.get('physical_data') is not None:
            raise ValueError('ambiguous structural seed')
        expected = d.catalog(read(d.checked_pin(b['plan'])), read(d.checked_pin(b['thermal_plan'])))
        actual = {t['id']: t for t in b['tasks']}
        if len(actual) != len(b['tasks']) or set(actual) != {t['id'] for t in expected}:
            raise ValueError('structural seed catalog coverage mismatch')
        for task in expected:
            for key, value in task.items():
                if key not in ['commands', 'artifacts'] and actual[task['id']].get(key) != value:
                    raise ValueError('structural seed task contract changed')
    else:
        b = d.verify_bundle(bundle_path)
    sets = coverage(b, read(d.checked_pin(b['plan'])))
    target = Path(final_bundle or bundle_path).resolve()
    bindings = {}
    for gate, tasks in sets.items():
        # Sibling gate directories remain disjoint; no mutable shared-directory pin.
        out = target.parent/'wave-flow-gates'/gate
        for task in tasks:
            d.checked_pin(task['input'])
            launch_contract(task, root)
        helpers = ['wave_flow_campaign.py', 'wave_qualification.py', 'flow_qualification.py',
                   'control_volume.py', 'write_short_control_inputs.py']
        bindings['gate:'+gate] = dict(commands=[dict(argv=[sys.executable,
            str(root/'solver/tools/rt_stage3/wave_flow_campaign.py'), 'audit', '--bundle', str(target),
            '--gate', gate, '--out', str(out)], expect=0, role='validate', timeout_seconds=172800)],
            gate_report=str(out/'report.json'), artifacts=[str(out/'report.json')],
            raw_receipts=[b['plan'], *[pin(root/'solver/tools/rt_stage3'/h) for h in helpers],
                          *[t['input'] for t in tasks]],
            raw_receipt_paths=[str(Path(t['run_summary']).parent) for t in tasks]+[str(out)])
    write(output, dict(template_only=structural,tasks=bindings))
    return dict(status='pass', preparation_only=True, native_runs_executed=0,
                template_only=structural, final_freeze=False,
                selected_task_counts={k: len(v) for k,v in sets.items()}, output=str(output))


def audit(bundle_path, gate, out):
    if out.exists(): raise FileExistsError('retain old evidence; choose absent gate output')
    b = read(bundle_path)
    if b.get('template_only') or b.get('status') == 'STRUCTURAL_TEMPLATE_SEED_NOT_EXECUTABLE':
        raise ValueError('structural template seed is not executable final evidence')
    root = Path(b['source_root']); d = driver(root)
    b = d.verify_bundle(bundle_path, require_bound=True)
    tasks = coverage(b, read(d.checked_pin(b['plan'])))[gate]
    out.mkdir(parents=True)
    before = []
    report = dict(format='map.rt.wave_flow.final_source.v1', status='fail', gate=gate,
                  source_sha256=b['source_sha256'], bundle=pin(bundle_path))
    try:
        summaries = [str(Path(t['run_summary']).resolve()) for t in tasks]
        if len(set(summaries)) != len(tasks): raise ValueError('native outputs reused')
        before += list(b['physical_data'].values())
        # Match receipt identities to the actual native executables as well.
        for build in (t for t in b['tasks'] if t['kind'] == 'build'):
            before += d.native_checks(build, b)
        for i, task in enumerate(tasks):
            run = launch_contract(task, root)
            before += d.native_checks(task, b)
            invoke([root/'scripts/validate', '--run-dir', run], out, f'normal-{i:03d}')
        result = run_science(b, gate, tasks, out)
        finite(result)
        for p in before: d.checked_pin(p)
        if d.source_sha(root) != b['source_sha256']: raise ValueError('source changed during audit')
        d.checked_pin(report['bundle'])
        report.update(status='pass', native_task_ids=[t['id'] for t in tasks],
            native_count=len(tasks), raw_inputs_and_outputs=before,
            physical_data=b['physical_data'], scientific_recomputed=result,
            interpretation='fresh final-source recomputation; nested scientific schema labels retained')
    except Exception as error:
        report['error'] = str(error)
        write(out/'report.json', report)
        raise
    write(out/'report.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('commands'); c.add_argument('--bundle', type=Path, required=True)
    c.add_argument('--final-bundle', type=Path); c.add_argument('--output', type=Path, required=True)
    a = sub.add_parser('audit'); a.add_argument('--bundle', type=Path, required=True)
    a.add_argument('--gate', choices=GATES, required=True); a.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        result = commands(args.bundle, args.final_bundle, args.output) if args.action == 'commands' else audit(args.bundle, args.gate, args.out)
    except Exception as error:
        print(json.dumps(dict(status='fail', error=str(error))))
        raise SystemExit(2)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__': main()
