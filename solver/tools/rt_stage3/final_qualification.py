#!/usr/bin/env python3
"""Prepare, execute and audit a frozen Stage3 campaign without implicit passes.

Preparation writes unbound tasks for work needing final data/protocols. Execution
refuses unbound commands; completeness requires every mandatory task, original
artifact hashes, native build/run identities and numerical gate reports. A
prepared catalog, zero exit from a launcher, or an old pass is never completion.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import math
from pathlib import Path
import subprocess
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
DVS = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]
PRESETS = ['cpu-serial-debug', 'cpu-serial-release']
MEANS = ['planck', 'rosseland']
FAULTS = ['constant-baseline', 'constant-control-half', 'solar-table-baseline',
          'solar-table-control-half', 'solar-table-control-half-T6001'] + [
    f'{name}-stage{stage}' for stage in [0, 1] for name in [
        'RT-one-shot', 'EOS-one-shot', 'opacity-one-shot', 'EOS-range-candidate',
        'nonfinite-candidate-E', 'output-shard', 'output-manifest', 'output-fluid_manifest']
] + ['fatal-step-ledger', 'fatal-accepted-manifest', 'natural-opacity-outdomain',
     'natural-opacity-invalidcell', 'RT-persistent', 'EOS-persistent', 'opacity-persistent',
     'wrong-eos_table_sha256', 'wrong-opacity_table_sha256', 'wrong-opacity_model_sha256',
     'candidate-production-refused']
GATES = ['opacity_physical_sources', 'opacity_spectral_cutoffs', 'opacity_global_values_derivatives',
         'opacity_mixed_jets_seams', 'opacity_parent_holdout', 'space_nonQrad_original',
         'limited_MMS_Qrad_asymptotic', 'physical_energy_refinement', 'ideal_thermal_temporal',
         'real_EOS_thermal_temporal', 'plane_wave_ladders', 'oblique_wave_ladders',
         'flow_profiles_time', 'shock_control_volumes', 'short_control_profiles_time',
         'C1_actual_knot_crossings', 'partition_comparison', 'cross_layout_restart',
         'failure_rollback_endpoint', 'legacy_regressions', 'five_quiet_performance_repeats',
         'independent_parent_acceptance']
GROUP_HASHES = dict(
 space_transport='bd5fad705283d1e032e3e8641bec9d6d9c49bf72b7f7b590d739bbdd846362c6',
 physical_energy_refinement='706f0cea07ecd50fbaec5ef1d6821ace5a0e0ab9755735b973b95d49dde0dc9b',
 real_EOS_thermal='4b965600134a14636dac35b9dc03c559501cba2f7e4d7d92157eeba9356ba290',
 coupled_plane_waves='990b31687458aacfd308846e854177c273837de3609c57cad4425375e2723fce',
 coupled_euler_mhd='b456b7b028e01ed5191070f93d815de2c8524b046e22e6069d94344a26b576e8',
 oblique_medium_coupling='4bb20d99ed52ee733656f19466911e754450ea41b4ca1dd4a9816cfe26def354')


def failure_contract():
    """Representative additions and explicit mapping, not a full fault product."""
    extra=[];mapping={}
    def add(key,**fields):
        id='failure_contract:'+key
        extra.append(dict(id=id,kind='suite',commands=[],artifacts=[],group='failure_contract',contract=key,**fields))
        return id
    mapping['dimensions:D1V1']=['failure:planck:RT-one-shot-stage1']
    for D,V in DVS[1:]:
        mapping[f'dimensions:D{D}V{V}']=[add(f'D{D}V{V}-coordinated',ndim=D,ncomp=V)]
    for rank in [0,1]:
        for stage in [0,1]:
            mapping[f'rank{rank}:stage{stage}']=([add(f'rank0-stage{stage}',rank=0,stage=stage)] if rank==0 else
                [f'failure:{mean}:RT-one-shot-stage{stage}' for mean in MEANS])
    mapping['nonfinite_candidate_U']=[f'failure:{m}:nonfinite-candidate-E-stage{s}' for m in MEANS for s in [0,1]]
    mapping['nonfinite_candidate_B']=[add('MHD-B-rank0-stage0',rank=0,stage=0),add('MHD-B-rank1-stage1',rank=1,stage=1)]
    for kind,names in {
        'EOS_inverse_range':[f'EOS-range-candidate-stage{s}' for s in [0,1]],
        'EOS_iteration_exhaustion':[f'EOS-one-shot-stage{s}' for s in [0,1]],
        'opacity_domain_mask':['natural-opacity-outdomain','natural-opacity-invalidcell'],
        'opacity_both_stages':[f'opacity-one-shot-stage{s}' for s in [0,1]],
        'RT_failure_both_stages':[f'RT-one-shot-stage{s}' for s in [0,1]],
        'persistent_rollback':['RT-persistent','EOS-persistent','opacity-persistent'],
        'fatal_IO':['fatal-step-ledger','fatal-accepted-manifest'],
    }.items():mapping[kind]=[f'failure:{m}:{name}' for m in MEANS for name in names]
    for name in ['EOS','opacity_table','opacity_model','abundance','mean','boundary','switch','ledger','report']:
        mapping['identity:'+name]=[add('identity-'+name)]
    for schema in [3,4]:mapping[f'legacy_schema{schema}_radiation_off']=[add(f'schema{schema}-radiation-off',schema=schema)]
    mapping['actual_stage2_response_limit']=[add('pure-stage2-dt-retains-MC')]
    return extra,mapping


def partition_families(group,D,V):
    families=list(group['cases'])
    if (D,V)==(1,1):families=[('longitudinal MHD, constant Bnormal; interface/partition only' if x=='MHD fastwave bothCT' else x) for x in families]
    return families


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


def build_name(preset, D, V):
    return preset if (D, V) == (2, 3) else f'{preset}-{D}d{V}v'


def source_sha(root):
    return subprocess.check_output([sys.executable, str(root/'scripts/source_hash.py'), str(root/'solver')], text=True).strip()


def auxiliary_paths(root):
    return sorted(p for p in (root/'scripts').rglob('*') if p.is_file() and
                  '__pycache__' not in p.parts and p.suffix not in ['.pyc','.pyo'])


def catalog(plan, thermal):
    groups = {g['id']: g for g in plan['groups']}
    partition=groups['partition_restart_failure']
    if (partition['dimensions_components']!=[list(x) for x in DVS] or partition['ranks']!=[1,2,4] or
        partition['packs']!=[1,2,4] or partition['batches']!=[1,3,8,24] or
        partition['failure']['rank_local']!=[0,1] or partition['failure']['stages']!=[0,1]):
        raise ValueError('original partition/failure scope changed')
    for name, expected in GROUP_HASHES.items():
        if canonical(groups[name]) != expected:
            raise ValueError('frozen plan group changed: '+name)
    tasks = []
    def add(id, kind, **fields):
        tasks.append(dict(id=id, kind=kind, commands=[], artifacts=[], **fields))
    tests = groups['twelve_builds_and_legacy']['permanent_tests']+['rt_opacity_bicubic_test','rt_thermal_energy_arithmetic_test']
    for preset, (D, V) in itertools.product(PRESETS, DVS):
        build = f'build:{preset}:D{D}V{V}'
        add(build, 'build', preset=preset, ndim=D, ncomp=V)
        for name in tests:
            add(f'unit:{preset}:D{D}V{V}:{name}', 'unit', build=build, test=name)
        # Runtime-repair supplements leave the frozen original plan intact.
        for name in ['rt_coupled_energy_arithmetic_test'] + (
                ['rt_periodic_failed_medium_test'] if (D, V) == (2, 3) else []):
            add(f'unit:{preset}:D{D}V{V}:{name}', 'unit', build=build, test=name,
                group='runtime_repair_regressions')
    for name in ['solver/tests/eos/free_energy_reference_test.py', 'solver/tests/rt/opacity_reference_test.py',
                 'solver/tests/rt/final_qualification_test.py','solver/tests/rt/offline_evidence_test.py','solver/tests/rt/composite_lineage_test.py','solver/tests/rt/c1_qualification_replay_test.py','solver/tests/rt/c1_nearzero_plan_test.py','solver/tests/rt/c1_target_freeze_test.py','solver/tests/rt/c1_composed_qualification_replay_test.py','solver/tests/rt/bounded_probe_watchdog_test.py','solver/tools/opacity/tests/test_c1_flat_refinement_assembly.py',
                 'solver/tests/rt/spatial_campaign_test.py','solver/tests/rt/legacy_campaign_test.py',
                 'solver/tests/rt/formal_templates_test.py','solver/tests/rt/suite_helpers_test.py','solver/tests/rt/coupled_aggregate_test.py','solver/tests/rt/wave_flow_campaign_test.py','solver/tests/rt/physical_knot_campaign_test.py',
                 'solver/tests/rt/real_thermal_audit_test.py',
                 'solver/tests/rt/exact_storage_certificate_test.py','solver/tests/rt/thermal_energy_protocol_test.py']:
        add('python:'+Path(name).stem, 'unit', test=name)
    add('python:endpoint_energy_reader_test', 'unit',
        test='solver/tests/rt/endpoint_energy_reader_test.py',
        group='runtime_repair_regressions')
    for group in ['space_transport', 'physical_energy_refinement', 'real_EOS_thermal',
                  'coupled_plane_waves', 'oblique_medium_coupling']:
        for case in groups[group]['cases']:
            add(group+':'+case['id'], 'static' if group == 'space_transport' else 'run', group=group, case=case['id'])
    for N in [256, 512, 1024]:
        add(f'MMS_supplement:D1:N{N}', 'static', group='MMS_supplement', N=N)
    for case in thermal['cases']:
        add('ideal_thermal:'+case['id'], 'run', group='ideal_thermal', case=case['id'])
    for case in groups['coupled_euler_mhd']['cases']:
        ref = 256 if case['family'] == 'controlled_shock' else 128
        for N, rad in itertools.product([16, 32, 64, ref], [False, True]):
            add(f'flow:{case["id"]}:N{N}:{"rad" if rad else "off"}', 'run', group='flows', case=case['id'], N=N, radiation=rad)
        # Reference-time adequacy is required for every on/off ladder.
        for rad in [False, True]:
            add(f'flow_time_reference:{case["id"]}:{"rad" if rad else "off"}', 'run', group='flow_time_reference', case=case['id'], N=ref, radiation=rad)
    from write_short_control_inputs import CASES
    for case, N, level in itertools.product(CASES, [16, 32, 64, 128], ['resolved', 'refined']):
        add(f'short:{case}:N{N}:{level}', 'run', group='short_controls', case=case, N=N, level=level)
    for D, V in DVS:
        for ranks, packs, batch in itertools.product([1, 2, 4], [1, 2, 4], [1, 3, 8, 24]):
            add(f'partition:D{D}V{V}:MPI{ranks}:Pack{packs}:batch{batch}', 'suite', group='partition', ndim=D, ncomp=V,
                ranks=ranks, packs=packs, batch=batch,
                required_case_families=groups['partition_restart_failure']['cases'])
            tasks[-1]['required_case_families']=partition_families(groups['partition_restart_failure'],D,V)
            tasks[-1]['required_CT_methods']=[] if (D,V)==(1,1) else ['uct_hll','uct_contact']
            tasks[-1]['CT_physics_scope']='longitudinal interface only; no transverse field/velocity' if (D,V)==(1,1) else 'transverse fast-wave and both CT methods'
        for target in ['MPI1-Pack4-block16', 'MPI4-Pack1-block4-emptyrank']:
            add(f'restart:D{D}V{V}:{target}', 'suite', group='restart', ndim=D, ncomp=V, target=target)
    for mean, name in itertools.product(MEANS, FAULTS):
        add(f'failure:{mean}:{name}', 'fault', group='failure', mean=mean, case=name)
    tasks.extend(failure_contract()[0])
    for name in ['EOS', 'MHD', 'static_RT', 'radiation_off_legacy']:
        add('legacy:'+name, 'suite', group='legacy', suite=name)
    for case in groups['five_quiet_performance_repeats']['cases']:
        for repeat in range(1, 6):
            add(f'performance:{case["id"]}:repeat{repeat}', 'performance', group='performance',
                case=case['id'], repeat=repeat, endpoint_seconds=case['endpoint_seconds'])
    for name in GATES:
        add('gate:'+name, 'gate', gate=name)
    ids = [t['id'] for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate mandatory tasks')
    return tasks


def file_pin(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def checked_pin(pin):
    if not isinstance(pin, dict) or not pin.get('path') or sha(pin['path']) != pin.get('sha256'):
        raise ValueError('missing/changed frozen file pin')
    return Path(pin['path'])


def input_config(path):
    return dict(line.split('=',1) for line in (raw.strip() for raw in Path(path).read_text().splitlines())
                if line and not line.startswith('#'))


def prepare(a):
    root = a.source_root.resolve()
    tasks = catalog(read(a.plan), read(a.thermal_plan))
    for t in tasks:
        if t['kind'] == 'build':
            t['commands'] = [dict(argv=[str(root/'scripts/build'), '--preset', t['preset'], '--ndim', str(t['ndim']), '--ncomp', str(t['ncomp'])], expect=0,timeout_seconds=1800)]
            t['build_receipt'] = str(root/'build/step2'/build_name(t['preset'], t['ndim'], t['ncomp'])/'build_parameters.json')
        elif t['kind'] == 'unit':
            if t['id'].startswith('python:'):
                argv = [sys.executable, str(root/t['test'])]
            else:
                _, preset, dv = t['build'].split(':'); D,V = int(dv[1]),int(dv[3])
                argv = [str(root/'build/step2'/build_name(preset,D,V)/t['test'])]
            t['commands'] = [dict(argv=argv, expect=0,timeout_seconds=180)]
    bundle = dict(format='map.rt.final_campaign.v1', status='unbound_preparation_not_qualification',
        source_root=str(root), source_sha256=source_sha(root), plan=file_pin(a.plan), thermal_plan=file_pin(a.thermal_plan),
        auxiliary_files=[file_pin(p) for p in auxiliary_paths(root)],
        physical_data=None, quiet_window=None, tasks=tasks)
    bundle['failure_contract_mapping']=failure_contract()[1]
    if a.bindings:
        bindings = read(a.bindings)
        known = {t['id'] for t in tasks}
        if set(bindings.get('tasks', {}))-known:
            raise ValueError('bindings contain unknown mandatory task')
        for t in tasks:
            binding = bindings.get('tasks', {}).get(t['id'], {})
            if set(binding)-{'commands','artifacts','input','run_summary','launch_receipt','build_receipt','gate_report','raw_receipts','raw_receipt_paths','environment'}:
                raise ValueError('binding changes mandatory task definition')
            t.update(binding)
        bundle['physical_data'] = bindings.get('physical_data')
        bundle['quiet_window'] = bindings.get('quiet_window')
    if a.out.exists():
        raise ValueError('preserve previous preparation; choose a new output')
    write(a.out,bundle)
    print(json.dumps(dict(tasks=len(tasks),unbound=sum(not t['commands'] for t in tasks),path=str(a.out))))



def check_executable_binding(task):
    pattern=re.compile(r'__[A-Za-z0-9_:.\-]+__')
    if pattern.search(json.dumps(task['commands'])):raise ValueError('unresolved command template is never executable')
    if task['kind'] in ['run','static','performance']:
        if not task.get('input'):raise ValueError('native final input unbound')
        path=checked_pin(task['input'])
        if pattern.search(path.read_text()):raise ValueError('unresolved input template is never executable')


def verify_bundle(path, require_bound=False):
    b=read(path);root=Path(b['source_root'])
    if b['format']!='map.rt.final_campaign.v1' or source_sha(root)!=b['source_sha256']:
        raise ValueError('frozen source changed')
    for pin in [b['plan'],b['thermal_plan'],*b['auxiliary_files']]:checked_pin(pin)
    if {pin['path'] for pin in b['auxiliary_files']}!={str(p.resolve()) for p in auxiliary_paths(root)}:
        raise ValueError('validation/entrypoint auxiliary coverage changed')
    expected=catalog(read(checked_pin(b['plan'])),read(checked_pin(b['thermal_plan'])))
    if b.get('failure_contract_mapping')!=failure_contract()[1]:raise ValueError('original failure contract mapping changed/missing')
    actual=b['tasks']
    if len(actual)!=len(expected) or {t['id'] for t in actual}!={t['id'] for t in expected}:
        raise ValueError('mandatory final task coverage mismatch')
    byid={t['id']:t for t in actual}
    for t in expected:
        for k,v in t.items():
            if k not in ['commands','artifacts'] and byid[t['id']].get(k)!=v:
                raise ValueError('mandatory task contract changed: '+t['id'])
    if require_bound:
        if b.get('template_only'):raise ValueError('structural template seed is never executable')
        if any(not t['commands'] for t in actual):raise ValueError('unbound final tasks remain')
        for task in actual:
            check_executable_binding(task)
            for command in task['commands']:
                timeout=command.get('timeout_seconds')
                if not isinstance(timeout,(int,float)) or not math.isfinite(timeout) or timeout<=0:
                    raise ValueError('each command needs an explicit finite positive timeout')
        summaries=[str(Path(t['run_summary']).resolve()) for t in actual if t['kind'] in ['run','static','performance']]
        if len(summaries)!=len(set(summaries)):raise ValueError('distinct mandatory runs reuse the same output')
        data=b['physical_data']
        if not data:raise ValueError('accepted physical data not frozen')
        required={'eos_table','opacity_table','model_manifest','numerical_schema','mixed_protocol','ledger','independent_report'}
        if set(data)!=required:raise ValueError('physical data freeze identities incomplete')
        for pin in data.values():checked_pin(pin)
        ledger=read(data['ledger']['path'])
        if ledger['status']!='accepted' or ledger['table_sha256']!=data['opacity_table']['sha256']:
            raise ValueError('physical opacity has no accepted-table SHA ledger')
        if ledger['independent_report']['sha256']!=data['independent_report']['sha256']:
            raise ValueError('independent report identity mismatch')
        sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',root/'build/step2'))/'validation-python'))
        sys.path.insert(0,str(root/'scripts'))
        from opacity_reference import OpacityReference, BICUBIC, SCHEMA_SHA
        ref=OpacityReference(data['opacity_table']['path'],data['opacity_table']['sha256'])
        meta=ref.metadata
        # The model identity is the established canonical JSON hash, distinct
        # from the exact manifest-file SHA already checked by checked_pin.
        model=read(data['model_manifest']['path'])
        if (ref.format!=BICUBIC or data['numerical_schema']['sha256']!=SCHEMA_SHA or
            meta['numerical_schema_sha256']!=data['numerical_schema']['sha256'] or
            meta['mixed_jet_protocol_sha256']!=data['mixed_protocol']['sha256'] or
            meta['identity']['eos_table_sha256']!=data['eos_table']['sha256'] or
            meta['identity']['continuum_model_sha256']!=canonical(model) or
            model['numerical_schema_sha256']!=data['numerical_schema']['sha256'] or
            model['mixed_jet_protocol_sha256']!=data['mixed_protocol']['sha256'] or
            ledger['identity']!=meta['identity']):
            raise ValueError('C1 physical/schema/protocol/model identity mismatch')
        # Accepted-ledger consumption cannot bypass inner final scorer checks.
        from offline_evidence import GATES as DATA_GATES,validate as validate_offline_gate
        offline={t.get('gate'):t for t in actual if t.get('gate') in DATA_GATES}
        if set(offline)!=DATA_GATES:raise ValueError('accepted ledger lacks all offline final gates')
        for gate,task in offline.items():
            if not task.get('gate_report'):raise ValueError('accepted ledger offline report unbound')
            validate_offline_gate(task['gate_report'],root,data,gate,final_acceptance=True)
    return b


def result_path(out,id):
    return out/'records'/(hashlib.sha256(id.encode()).hexdigest()+'.json')


def native_checks(task,b):
    pins=[]
    if task['kind'] in ['run','static','performance']:
        validator=Path(b['source_root'])/'scripts'/('validate-rt' if task['kind']=='static' else 'validate')
        directory=str(Path(task['run_summary']).parent)
        if not any(c.get('role')=='validate' and c['expect']==0 and
                   c['argv'][:1]==[str(validator)] and '--run-dir' in c['argv'] and
                   c['argv'][c['argv'].index('--run-dir')+1:c['argv'].index('--run-dir')+2]==[directory]
                   for c in task['commands']):
            raise ValueError('native case lacks normal-entry validation command')
    if task['kind'] in ['gate','suite','fault']:
        if not any(c.get('role')=='validate' and c['expect']==0 for c in task['commands']):
            raise ValueError('numerical suite lacks an actual validator invocation')
    if task['kind']=='build':
        expected=[str(Path(b['source_root'])/'scripts/build'),'--preset',task['preset'],'--ndim',str(task['ndim']),'--ncomp',str(task['ncomp'])]
        if len(task['commands'])!=1 or task['commands'][0]['argv']!=expected or task['commands'][0]['expect']!=0:
            raise ValueError('build is not a successful normal-entry build command')
        p=Path(task['build_receipt']);r=read(p)
        if r['source_sha256']!=b['source_sha256'] or (r['ndim'],r['ncomp'],r['preset'])!=(task['ndim'],task['ncomp'],task['preset']):
            raise ValueError('build receipt source/target mismatch')
        for name,key in [('map_solver','binary_sha256'),('map_rt','map_rt_binary_sha256')]:
            if sha(p.parent/name)!=r[key]:raise ValueError('built native binary changed')
            pins.append(file_pin(p.parent/name))
        pins.append(file_pin(p))
    if task['kind']=='unit':
        if len(task['commands'])!=1 or task['commands'][0]['expect']!=0:
            raise ValueError('permanent tests must actually succeed')
        if task.get('build'):
            build=next(t for t in b['tasks'] if t['id']==task['build'])
            receipt=Path(build['build_receipt']);r=read(receipt)
            if r['source_sha256']!=b['source_sha256']:raise ValueError('unit build source mismatch')
            binary=receipt.parent/task['test']
            if task['commands'][0]['argv']!=[str(binary)]:raise ValueError('unit command is not the frozen native test')
            pins += [file_pin(binary),file_pin(receipt)]
        else:
            script=Path(b['source_root'])/task['test']
            if task['commands'][0]['argv']!=[sys.executable,str(script)]:raise ValueError('Python test command changed')
            pins.append(file_pin(script))
    if task['kind'] in ['run','performance','static']:
        if not task.get('input') or not task.get('run_summary'):raise ValueError('native run/input receipt unbound')
        input_path=checked_pin(task['input']);p=Path(task['run_summary']);r=read(p)
        if task['kind']!='static':
            config=r['config'];data=b.get('physical_data')
            if config['eos']=='solar_free_energy_table':
                if not data or config['eos_table_sha256']!=data['eos_table']['sha256']:
                    raise ValueError('native EOS table differs from final frozen data')
            radiation=config.get('radiation')
            if radiation and radiation['opacity_model']=='continuum_table':
                if (not data or radiation['opacity_table_sha256']!=data['opacity_table']['sha256'] or
                    radiation['opacity_model_sha256']!=canonical(read(data['model_manifest']['path'])) or
                    radiation['opacity_acceptance_sha256']!=data['ledger']['sha256'] or
                    radiation['opacity_acceptance_report_sha256']!=data['independent_report']['sha256'] or
                    radiation['opacity_qualification']):
                    raise ValueError('native C1 production data/ledger/model identity mismatch')
        if r.get('source_sha256',r.get('build',{}).get('source_sha256'))!=b['source_sha256']:
            raise ValueError('native run source mismatch')
        if task['kind']=='static':
            launch=read(task['launch_receipt'])
            if launch['input_sha256']!=sha(input_path) or launch['source_sha256']!=b['source_sha256'] or launch['binary_sha256']!=r.get('binary_sha256'):
                raise ValueError('static launch input/source/binary mismatch')
            pins.append(file_pin(task['launch_receipt']))
        elif r.get('input_sha256')!=sha(input_path):raise ValueError('native run input mismatch')
        if not r.get('binary_sha256'):raise ValueError('native run lacks binary identity')
        builds=[x for x in b['tasks'] if x['kind']=='build']
        allowed=[read(x['build_receipt']) for x in builds if Path(x['build_receipt']).exists()]
        if not any(r['binary_sha256'] in [x['binary_sha256'],x['map_rt_binary_sha256']] and x['source_sha256']==b['source_sha256'] for x in allowed):
            raise ValueError('native run binary not from frozen twelve builds')
        pins.append(file_pin(input_path))
        # Bind actual output content, including every accepted/RHS shard, not
        # merely the successful summary JSON that lists its former hashes.
        pins += [file_pin(raw) for raw in sorted(p.parent.rglob('*')) if raw.is_file()]
        if task.get('group')=='short_controls':
            config=input_config(input_path)
            dt=float(config['radiation_fixed_dt'])*float(config['unit_length'])/float(config['unit_velocity'])
            expected=5e-5 if task['level']=='resolved' else 2.5e-5
            if config.get('radiation_audit')!='stages' or abs(dt/expected-1)>1e-14:
                raise ValueError('short-control full-RHS/fixed-step supplement changed')
        if task['kind']=='performance':
            actual_input=input_config(input_path)
            if actual_input.get('radiation_audit')!='none' or task.get('environment',{}).get('MAP_RT_AUDIT_ROLLBACK')!='0':
                raise ValueError('quiet performance retained stage audit or rollback hashing')
            config=r['config'];timeunit=config['unit_length']/config['unit_velocity']
            if abs(r['time']*timeunit-task['endpoint_seconds'])>1e-12*max(1.,task['endpoint_seconds']):
                raise ValueError('performance physical endpoint mismatch')
            if config['radiation']['model']!='static_gray_lte_absorption_v1' or not r['radiation_performance_by_rank']:
                raise ValueError('performance radiation counters missing')
            for k in ['accepted_attempt_seconds','rejected_attempt_seconds','io_seconds','peak_process_memory_by_rank','memory']:
                if k not in r:raise ValueError('performance timing/memory missing: '+k)
            for row in r['radiation_performance_by_rank']:
                for k in ['EOS_queries','opacity_queries','rhs_calls','EOS_material_adapter_seconds','opacity_query_seconds','transport_inclusive_breakdown']:
                    if k not in row:raise ValueError('performance per-rank timer/counter missing: '+k)
    if task['kind'] in ['gate','suite','fault']:
        if not task.get('gate_report') or not (task.get('raw_receipts') or task.get('raw_receipt_paths')):
            raise ValueError('numerical gate has no report/raw receipts')
        report=read(task['gate_report'])
        from offline_evidence import GATES as DATA_GATES,validate as validate_offline_gate
        if task.get('gate') in DATA_GATES:
            if not b.get('physical_data'):raise ValueError('offline gate needs frozen physical data identities')
            pins += validate_offline_gate(task['gate_report'],Path(b['source_root']),b['physical_data'],task['gate'],final_acceptance=True)
        elif report.get('status')!='pass' or report.get('source_sha256')!=b['source_sha256']:
            raise ValueError('numerical gate failed or not final source')
        pins.append(file_pin(task['gate_report']))
        for pin in task.get('raw_receipts',[]):
            checked_pin(pin);pins.append(pin)
        for path in task.get('raw_receipt_paths',[]):
            path=Path(path)
            if path.is_dir():
                files=sorted(p for p in path.rglob('*') if p.is_file())
                if not files:raise ValueError('raw receipt directory is empty')
                pins += [file_pin(p) for p in files]
            else:pins.append(file_pin(path))
        if task.get('group')=='partition':
            for k in ['ndim','ncomp','ranks','packs','batch']:
                if report.get(k)!=task[k]:raise ValueError('partition layout mismatch')
            error=report.get('partition_scaled_max',float('inf'))
            if (set(report.get('case_families',[]))!=set(task['required_case_families']) or
                not isinstance(error,(int,float)) or not math.isfinite(error) or error>1e-9 or not report.get('fixed_dt_verified')):
                raise ValueError('partition families/fixed-step/numerical coverage incomplete')
            if set(report.get('CT_methods',[]))!=set(task['required_CT_methods']):raise ValueError('partition CT scope incomplete')
        if task.get('group')=='restart':
            if (report.get('schema')!=5 or report.get('ndim')!=task['ndim'] or report.get('ncomp')!=task['ncomp'] or
                report.get('target')!=task['target']):raise ValueError('restart target/schema incomplete')
    for path in task['artifacts']:pins.append(file_pin(path))
    return pins


def execute_command(argv,cwd,env,log,timeout):
    with Path(log).open('w') as stream:
        process=subprocess.Popen(argv,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        timed_out=False
        try:process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
    return dict(argv=argv,returncode=process.returncode,timed_out=timed_out,timeout_seconds=timeout,log=file_pin(log))


def check_validation_log(task,command,log):
    if task['kind'] in ['run','static','performance'] and command.get('role')=='validate':
        if read(log).get('status')!='pass':raise ValueError('normal validator did not report pass')


def run(a):
    b=verify_bundle(a.bundle,require_bound=True);out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    bundle_sha=sha(a.bundle)
    selected=[t for t in b['tasks'] if not a.only or t['id'] in a.only]
    if a.only and set(a.only)-{t['id'] for t in selected}:raise ValueError('unknown selected task')
    for task in selected:
        path=result_path(out,task['id'])
        if path.exists():raise ValueError('existing attempt retained; choose fresh evidence root')
        row=dict(id=task['id'],bundle_sha256=bundle_sha,task_sha256=canonical(task),started=time.time(),commands=[],status='running')
        try:
            if task['kind']=='performance':
                checked_pin(b['quiet_window'])
                snap=subprocess.check_output(['ps','-axo','pid,ppid,%cpu,rss,command'],text=True)
                process_path=out/'process_snapshots'/(hashlib.sha256(task['id'].encode()).hexdigest()+'.txt')
                process_path.parent.mkdir(parents=True,exist_ok=True);process_path.write_text(snap)
                row['process_snapshot']=file_pin(process_path)
            for n,command in enumerate(task['commands']):
                argv=command['argv']
                if not isinstance(argv,list) or not argv or not all(isinstance(v,str) for v in argv):raise ValueError('command must be argv strings, without shell')
                log=out/'logs'/(hashlib.sha256(task['id'].encode()).hexdigest()+f'-{n}.log');log.parent.mkdir(parents=True,exist_ok=True)
                result=execute_command(argv,b['source_root'],dict(os.environ,**task.get('environment',{})),log,command['timeout_seconds'])
                timed_out=result['timed_out']
                row['commands'].append(dict(result,expected=command['expect']))
                if timed_out:raise ValueError('command timed out; timeout is never an expected result')
                if result['returncode']!=command['expect']:raise ValueError('native/validator command failed')
                check_validation_log(task,command,log)
            if source_sha(Path(b['source_root']))!=b['source_sha256']:raise ValueError('source changed during campaign')
            row['artifacts']=native_checks(task,b);row['status']='pass'
        except Exception as error:
            row['status']='fail';row['error']=str(error)
        row['finished']=time.time();write(path,row)
        print(json.dumps(dict(id=task['id'],status=row['status'])),flush=True)
        if row['status']!='pass':raise SystemExit(2)


def check(a):
    b=verify_bundle(a.bundle);errors=[];records=[];missing=[];unbound=[]
    for task in b['tasks']:
        if not task['commands']:unbound.append(task['id'])
        path=result_path(a.out,task['id'])
        if not path.exists():missing.append(task['id']);continue
        try:
            row=read(path)
            if (row['id']!=task['id'] or row['bundle_sha256']!=sha(a.bundle) or
                row['task_sha256']!=canonical(task) or row['status']!='pass' or not row['commands']):
                raise ValueError('task identity/status mismatch')
            if len(row['commands'])!=len(task['commands']):raise ValueError('missing actual command record')
            for got,want in zip(row['commands'],task['commands']):
                if got['argv']!=want['argv'] or got['returncode']!=want['expect'] or got.get('timed_out') or got.get('timeout_seconds')!=want['timeout_seconds']:
                    raise ValueError('actual command/exit/timeout mismatch')
                checked_pin(got['log'])
                check_validation_log(task,want,got['log']['path'])
            for pin in row['artifacts']:checked_pin(pin)
            # Re-read native identities/gates, not only a retained pass string.
            if row['artifacts']!=native_checks(task,b):raise ValueError('native evidence changed')
            records.append((task,row))
        except Exception as e:errors.append(dict(id=task['id'],error=str(e)))
    if not missing and not unbound:
        try:verify_bundle(a.bundle,require_bound=True)
        except Exception as e:errors.append(dict(id='physical_data_freeze',error=str(e)))
    performance={}
    for task,row in records:
        if task['kind']=='performance':performance.setdefault(task['case'],[]).append((task,row))
    for case,rows in performance.items():
        if sorted(t['repeat'] for t,r in rows)!=[1,2,3,4,5]:errors.append(dict(id=case,error='requires five distinct actual repeats'))
        if len({t.get('input',{}).get('sha256') for t,r in rows})!=1:errors.append(dict(id=case,error='performance repeats changed input'))
        if len({t.get('run_summary') for t,r in rows})!=len(rows):errors.append(dict(id=case,error='performance repeat outputs are not distinct'))
        for t,r in rows:
            if not r.get('process_snapshot'):errors.append(dict(id=t['id'],error='quiet process snapshot missing'))
            else:checked_pin(r['process_snapshot'])
            if any(other['id']!=r['id'] and other['started']<r['finished'] and r['started']<other['finished'] for _,other in records):
                errors.append(dict(id=t['id'],error='performance overlapped another campaign task'))
    result=dict(status='pass' if not (missing or unbound or errors) else 'incomplete_or_failed',
        mandatory_tasks=len(b['tasks']),verified_tasks=len(records),missing=missing,unbound=unbound,errors=errors,
        builds_expected=12,performance_repeats_expected=10,source_sha256=b['source_sha256'],bundle_sha256=sha(a.bundle))
    verified={task['id'] for task,row in records}
    result['failure_contract_coverage']={name:dict(required=ids,verified=[id for id in ids if id in verified],
        pass_=all(id in verified for id in ids)) for name,ids in b['failure_contract_mapping'].items()}
    write(a.report,result);print(json.dumps({k:len(v) if isinstance(v,(list,dict)) else v for k,v in result.items()}))
    if result['status']!='pass':raise SystemExit(2)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--source-root',type=Path,required=True);q.add_argument('--plan',type=Path,required=True);q.add_argument('--thermal-plan',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--bindings',type=Path)
    q=sub.add_parser('run');q.add_argument('--bundle',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--only',nargs='+')
    q=sub.add_parser('check');q.add_argument('--bundle',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--report',type=Path,required=True)
    a=p.parse_args();globals()[a.action](a)


if __name__=='__main__':main()
