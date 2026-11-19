#!/usr/bin/env python3
"""Expand concrete input/command recipes before a physical table exists.

This tool never launches a native solver. Data and source/output locators are
explicit tokens. Materialization substitutes independently frozen data and
records new exact input hashes; unresolved scientific-suite adapters remain
visible rather than acquiring a placeholder pass command.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from final_qualification import ROOT, catalog, read, write, sha, canonical, input_config, source_sha, checked_pin
from write_short_control_inputs import generate as short_inputs

SOURCE='__SOURCE_ROOT__'
INPUT='__INPUT_ROOT__'
OUTPUT='__EVIDENCE_ROOT__'
PYTHON='__PYTHON__'


def serialize(path,config):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('# Formal template; unresolved tokens prohibit execution\n'+''.join(
        f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in config.items()))


def commands(D,V,ranks,input_path,run_path,extra=None):
    return [dict(argv=[SOURCE+'/scripts/run','--preset','cpu-serial-release','--ndim',str(D),'--ncomp',str(V),
              '--ranks',str(ranks),'--input',input_path,'--run-dir',run_path,'--no-vtk',*(extra or [])],expect=0,role='launch',timeout_seconds=3600),
            dict(argv=[SOURCE+'/scripts/validate','--run-dir',run_path],expect=0,role='validate',timeout_seconds=1800)]


def prepare(a):
    if a.out.exists():raise ValueError('fresh template root required')
    a.out.mkdir(parents=True)
    plan=read(a.plan);groups={g['id']:g for g in plan['groups']};thermal=read(a.thermal_plan)
    tasks=catalog(plan,thermal);recipes={};native={}
    data_args=['--plan',str(a.plan.resolve()),'--eos-table','__EOS_TABLE__','--opacity-table','__OPACITY_TABLE__',
               '--opacity-model-sha256','__OPACITY_MODEL_IDENTITY__','--template-data']
    for group,folder in [('coupled_plane_waves','waves'),('oblique_medium_coupling','oblique')]:
        subprocess.run([sys.executable,str(ROOT/'solver/tools/rt_stage3/write_wave_inputs.py'),*data_args,'--group',group,'--out',str(a.out/folder)],check=True)
        cases={c['id']:c for c in groups[group]['cases']}
        for row in read(a.out/folder/'input-receipt.json')['files']:
            case=cases[row['id']];native[group+':'+row['id']]=(folder+'/'+row['path'],case['ndim'],case['ncomp'],row['ranks'])
    caps={c['id']+'-'+mode:'__TIMEHALF_DT_SOLVER_'+c['id']+'_'+mode+'__' for c in groups['coupled_euler_mhd']['cases'] for mode in ['rad','off']}
    write(a.out/'timehalf-caps-template.json',caps)
    for folder,cap in [('flows',False),('flow_refs',True)]:
        args=[sys.executable,str(ROOT/'solver/tools/rt_stage3/write_flow_inputs.py'),*data_args,'--include-reference','--out',str(a.out/folder)]
        if cap:args+=['--reference-dt-cap-json',str(a.out/'timehalf-caps-template.json')]
        subprocess.run(args,check=True)
        for row in read(a.out/folder/'input-receipt.json')['files']:
            if cap and not row['reference']:continue
            key=(f'flow_time_reference:{row["base_case"]}:{"rad" if row["radiation"] else "off"}' if cap else
                 f'flow:{row["base_case"]}:N{row["N"]}:{"rad" if row["radiation"] else "off"}')
            native[key]=(folder+'/'+row['path'],row['ndim'],row['ncomp'],row['ranks'])
    receipt=short_inputs(a.plan,a.out/'short')
    for row in receipt['files']:
        native[f'short:{row["base_case"]}:N{row["N"]}:{row["level"]}']=('short/'+row['path'],1,1,row['ranks'])
    for case in thermal['cases']:
        path=a.out/'thermal'/(case['id']+'.ini');serialize(path,case['config'])
        native['ideal_thermal:'+case['id']]=('thermal/'+path.name,1,1,1)
    for case in groups['real_EOS_thermal']['cases']:
        timeunit=case['domain_cm']/1e6;end=case['physical_endpoint_seconds']/timeunit
        c=dict(ndim=1,ncomp=1,nx=4,block_nx=2,packs_per_rank=case['packs'],physics='euler',problem='radiation_thermal',
            eos='solar_free_energy_table',eos_table='__EOS_TABLE__',eos_table_sha256='__EOS_TABLE_SHA256__',
            gamma=5/3,unit_density=case['rho_cgs'],unit_length=case['domain_cm'],unit_velocity=1e6,velocity_x=0,
            radiation='gray_lte',radiation_mode='thermal_only',radiation_temperature=case['T_initial_K'],radiation_density=1.,
            radiation_mu=.6,opacity_model='continuum_table',opacity_mean=case['mean'],opacity_table='__OPACITY_TABLE__',
            opacity_table_sha256='__OPACITY_TABLE_SHA256__',opacity_model_sha256='__OPACITY_MODEL_IDENTITY__',
            opacity_qualification=0,opacity_acceptance='__ACCEPTANCE_LEDGER__',opacity_acceptance_sha256='__ACCEPTANCE_LEDGER_SHA256__',
            radiation_boundary='fixed_blackbody',radiation_boundary_temperature=case['T_bath_K'],
            radiation_quadrature=case['quadrature'],radiation_batch=case['batch'],radiation_safety=.1,
            radiation_fixed_dt=case['fixed_dt_seconds']/timeunit,radiation_audit='stages',boundary_x='outflow',
            radiation_wave_mode=0,perturb_amplitude=0,t_end=end,output_times=f'0,{end:.17g}',checkpoint_times=f'{end:.17g}')
        path=a.out/'thermal'/(case['id']+'.ini');serialize(path,c)
        native['real_EOS_thermal:'+case['id']]=('thermal/'+path.name,1,1,1)
    # Physical energy inputs have no data placeholders and retain the frozen
    # dimensional geometry exactly. Import only their pure config function.
    from energy_qualification import config as energy_config
    for case in groups['physical_energy_refinement']['cases']:
        path=a.out/'energy'/(case['id']+'.ini');serialize(path,energy_config(case))
        native['physical_energy_refinement:'+case['id']]=('energy/'+path.name,case['ndim'],case['ncomp'],case['ranks'])
    for case in groups['five_quiet_performance_repeats']['cases']:
        solar=case['opacity'].startswith('continuum_table');end=case['endpoint_seconds']/100
        c=dict(ndim=2,ncomp=3,nx=32,ny=32,block_nx=8,block_ny=8,packs_per_rank=2,physics='ideal_mhd',ct=case['ct'],
            problem='radiation_thermal',eos='solar_free_energy_table' if solar else 'ideal_gas',gamma=5/3,cfl=.3,
            unit_density=1e-7 if solar else 1e-10,unit_length=1e8,unit_velocity=1e6,velocity_x=0,velocity_y=0,velocity_z=0,
            magnetic_x=.3,magnetic_y=.1,magnetic_z=0,riemann='hlld_general' if solar else 'hlle_mhd',
            radiation='gray_lte',radiation_mode='thermal_only',radiation_density=1.,radiation_temperature=6000.,radiation_mu=.6,
            perturb_amplitude=.01,radiation_wave_mode=1,opacity_model='continuum_table' if solar else 'constant',opacity_kappa=1.,opacity_mean='planck',
            radiation_boundary='material',radiation_boundary_temperature=5000.,radiation_quadrature='LSE_S4',radiation_batch=3,
            radiation_safety=.1,radiation_fixed_dt=0,radiation_audit='none',boundary_x='periodic',boundary_y='periodic',
            t_end=end,output_times=f'0,{end:.17g}',checkpoint_times=f'{end:.17g}')
        if solar:c.update(eos_table='__EOS_TABLE__',eos_table_sha256='__EOS_TABLE_SHA256__',opacity_table='__OPACITY_TABLE__',
            opacity_table_sha256='__OPACITY_TABLE_SHA256__',opacity_model_sha256='__OPACITY_MODEL_IDENTITY__',
            opacity_qualification=0,opacity_acceptance='__ACCEPTANCE_LEDGER__',opacity_acceptance_sha256='__ACCEPTANCE_LEDGER_SHA256__')
        path=a.out/'performance'/(case['id']+'.ini');serialize(path,c)
        for repeat in range(1,6):native[f'performance:{case["id"]}:repeat{repeat}']=('performance/'+path.name,2,3,1)
    for id,(relative,D,V,ranks) in native.items():
        task=next(t for t in tasks if t['id']==id);run=OUTPUT+'/native/'+canonical(id)[:20]
        # Off time references have no radiation ledger: retain every accepted dt.
        extra=['--diagnostics','every-step'] if task.get('group')=='flow_time_reference' else None
        binding=dict(commands=commands(D,V,ranks,INPUT+'/'+relative,run,extra),input_template=relative,run_summary=run+'/run_summary.json')
        if task['kind']=='performance':
            binding['environment']={'MAP_RT_AUDIT_ROLLBACK':'0'}
            binding['commands'][0]['argv']+=['--benchmark-quiet']
        recipes[id]=binding
    for task in tasks:
        if task['kind']=='static':
            # Concrete original-grid generation/run commands; amended MMS
            # generator/gate is deliberately separate until its reviewed
            # multi-dimensional adapter is integrated into the final source.
            if task.get('group')=='MMS_supplement':continue
            root=OUTPUT+'/static';script=SOURCE+'/solver/tools/rt_stage3/spatial_qualification.py'
            common=['--root',root,'--case',task['case'],'--preset','cpu-serial-release','--approval','__QUALIFICATION_APPROVAL__']
            recipes[task['id']]=dict(commands=[dict(argv=[PYTHON,script,'generate',*common],expect=0,role='prepare',timeout_seconds=600),
                dict(argv=[PYTHON,script,'run',*common],expect=0,role='launch',timeout_seconds=7200),
                dict(argv=[SOURCE+'/scripts/validate-rt','--run-dir',root+'/runs/'+task['case']],expect=0,role='validate',timeout_seconds=3600)],
                input_generated=root+'/inputs/'+task['case']+'/input.json',run_summary=root+'/runs/'+task['case']+'/summary.json',launch_receipt=root+'/runs/'+task['case']+'.receipt.json')
        if task['kind']=='fault':
            root=OUTPUT+'/failure/'+task['mean']+'/'+task['case'];report=root+'/FINAL_CASE_REPORT.json'
            recipes[task['id']]=dict(commands=[dict(argv=[PYTHON,SOURCE+'/solver/tools/rt_stage3/failure_qualification.py',
                '--source-root',SOURCE,'--out',root,'--eos-table','__EOS_TABLE__','--opacity-table','__OPACITY_TABLE__',
                '--opacity-model-sha256','__OPACITY_MODEL_IDENTITY__','--mean',task['mean'],'--only',task['case']],expect=0,role='launch',timeout_seconds=900),
                dict(argv=[PYTHON,SOURCE+'/solver/tools/rt_stage3/formal_suite_report.py','failure','--matrix',root,'--case',task['case'],
                    '--output',report],expect=0,role='validate',timeout_seconds=180)],gate_report=report,raw_receipt_paths=[root])
        if task.get('group')=='partition':
            from partition_suite import configs,prepare_rows
            D,V=task['ndim'],task['ncomp'];layout=f'MPI{task["ranks"]}-Pack{task["packs"]}-batch{task["batch"]}'
            relative=f'partition/D{D}V{V}/'+layout
            prepare_rows(a.out/relative,configs(D,V,task['ranks'],task['packs'],task['batch'],plan))
            root=OUTPUT+'/'+relative;reference=OUTPUT+f'/partition/D{D}V{V}/MPI1-Pack1-batch1'
            recipes[task['id']]=dict(commands=[dict(argv=[PYTHON,SOURCE+'/solver/tools/rt_stage3/partition_suite.py','run',
                '--inputs',INPUT+'/'+relative,'--out',root,'--reference',reference,'--ndim',str(D),'--ncomp',str(V),
                '--ranks',str(task['ranks']),'--packs',str(task['packs']),'--batch',str(task['batch'])],expect=0,role='validate',timeout_seconds=7200)],
                input_suite_template=relative,gate_report=root+'/FINAL_SUITE_REPORT.json',raw_receipt_paths=[root])
        if task.get('group')=='restart':
            from restart_suite import prepare_rows
            D,V=task['ndim'],task['ncomp'];relative=f'restart/D{D}V{V}/'+task['target']
            prepare_rows(a.out/relative,D,V,task['target'],plan);root=OUTPUT+'/'+relative
            recipes[task['id']]=dict(commands=[dict(argv=[PYTHON,SOURCE+'/solver/tools/rt_stage3/restart_suite.py','run',
                '--inputs',INPUT+'/'+relative,'--out',root,'--ndim',str(D),'--ncomp',str(V),'--target',task['target']],
                expect=0,role='validate',timeout_seconds=14400)],input_suite_template=relative,
                gate_report=root+'/FINAL_SUITE_REPORT.json',raw_receipt_paths=[root])
        if task.get('group')=='failure_contract' and not task['contract'].startswith('schema'):
            from failure_contract_suite import prepare_rows
            relative='failure_contract/'+task['contract'];root=OUTPUT+'/'+relative
            prepare_rows(a.out/relative,task,plan,a.out/'flows/flow-euler-none-constant-controlled_shock-N64-rad.ini')
            recipes[task['id']]=dict(commands=[dict(argv=[PYTHON,SOURCE+'/solver/tools/rt_stage3/failure_contract_suite.py','run',
                '--inputs',INPUT+'/'+relative,'--out',root],expect=0,role='validate',timeout_seconds=7200)],
                input_suite_template=relative,gate_report=root+'/FINAL_SUITE_REPORT.json',raw_receipt_paths=[root])
    from offline_evidence import GATES as OFFLINE_GATES
    for gate in sorted(OFFLINE_GATES):
        report='__OFFLINE_REPORT_'+gate+'__';digest='__OFFLINE_REPORT_SHA256_'+gate+'__'
        recipes['gate:'+gate]=dict(commands=[dict(argv=[PYTHON,SOURCE+'/solver/tools/rt_stage3/offline_evidence.py',
            '--source-root',SOURCE,'--data-bindings','__PHYSICAL_DATA_BINDINGS__','--data-bindings-sha256','__PHYSICAL_DATA_BINDINGS_SHA256__',
            '--report',report,'--report-sha256',digest,'--gate',gate],expect=0,role='validate',timeout_seconds=1800)],
            gate_report=report,raw_receipts=[dict(path=report,sha256=digest),
                dict(path='__PHYSICAL_DATA_BINDINGS__',sha256='__PHYSICAL_DATA_BINDINGS_SHA256__')])
    # Retain suite structure and each required family/layout even where a
    # scientifically valid native expansion/checker still needs integration.
    unresolved=[{k:v for k,v in t.items() if k not in ['commands','artifacts']} for t in tasks if t['id'] not in recipes and t['kind'] not in ['build','unit']]
    document=dict(format='map.rt.formal_recipes.v1',status='template_only_not_executable',plan_sha256=sha(a.plan),thermal_plan_sha256=sha(a.thermal_plan),
        recipes=recipes,unresolved=unresolved,input_templates=[dict(path=str(p.relative_to(a.out)),sha256=sha(p)) for p in sorted(a.out.rglob('*.ini'))])
    write(a.out/'recipes.json',document)
    pattern=re.compile(r'__[A-Za-z0-9_:.\-]+__')
    tokens=set(pattern.findall(json.dumps(recipes)))
    for p in a.out.rglob('*.ini'):tokens.update(pattern.findall(p.read_text()))
    for token in [SOURCE,INPUT,OUTPUT,PYTHON]:tokens.discard(token)
    write(a.out/'values-template.json',dict(tokens={token:None for token in sorted(tokens)},physical_data=None,quiet_window=None))
    print(json.dumps(dict(recipes=len(recipes),native_inputs=len(native),unresolved=len(unresolved),template_files=len(document['input_templates']))))



def external_bindings(paths,known,root,resolve,pattern):
    """Merge fresh source-bound adapters while preserving their exact pins."""
    merged={};receipts=[];source=source_sha(root)
    allowed={'commands','artifacts','input','run_summary','launch_receipt','build_receipt','gate_report','raw_receipts','raw_receipt_paths','environment'}
    for path in paths:
        original=read(path)
        if original.get('template_only'):raise ValueError('external structural seed is never executable')
        document=json.loads(resolve(json.dumps(original)))
        if document.get('source_root') and Path(document['source_root']).resolve()!=root.resolve():raise ValueError('external source root differs')
        if document.get('expected_source_sha256',source)!=source:raise ValueError('external expected source is stale')
        for id,binding in document.get('tasks',{}).items():
            if id not in known:raise ValueError('external binding has unknown mandatory task: '+id)
            if id in merged:raise ValueError('duplicate external task binding: '+id)
            if set(binding)-allowed:raise ValueError('external binding changes mandatory contract: '+id)
            if pattern.findall(json.dumps(binding)):raise ValueError('external binding has unresolved tokens: '+id)
            if not binding.get('commands'):raise ValueError('external binding lacks executable commands: '+id)
            for command in binding['commands']:
                timeout=command.get('timeout_seconds');argv=command['argv']
                if not isinstance(timeout,(int,float)) or not math.isfinite(timeout) or timeout<=0:raise ValueError('external command timeout invalid')
                if '--expected-source' in argv and argv[argv.index('--expected-source')+1]!=source:raise ValueError('external command expected source is stale')
            for pin in [*binding.get('raw_receipts',[]),*([binding['input']] if binding.get('input') else [])]:checked_pin(pin)
            merged[id]=binding
        receipts.append(dict(path=str(path.resolve()),sha256=sha(path),tasks=sorted(document.get('tasks',{}))))
    return merged,receipts


def materialize(a):
    if a.out.exists():raise ValueError('fresh materialization root required')
    template=read(a.templates/'recipes.json');values=read(a.values)
    for pin in template['input_templates']:
        if sha(a.templates/pin['path'])!=pin['sha256']:raise ValueError('input template changed')
    # Explicit user-provided table/ledger paths and identities are substituted;
    # no guessed SHA or development-candidate promotion is permitted.
    tokens={k:str(v) for k,v in values['tokens'].items() if v is not None}
    tokens.update({SOURCE:str(a.source_root.resolve()),INPUT:str((a.out/'inputs').resolve()),OUTPUT:str(a.evidence_root.resolve()),PYTHON:sys.executable})
    pattern=re.compile(r'__[A-Za-z0-9_:.\-]+__')
    def resolve(text):
        for key,value in tokens.items():text=text.replace(key,value)
        return text
    a.out.mkdir(parents=True)
    known={t['id'] for t in catalog(read(a.source_root/'docs/RT_STAGE3_QUALIFICATION_PLAN.json'),read(a.source_root/'docs/RT_STAGE3_THERMAL_CASE_PLAN.json'))}
    external,external_receipts=external_bindings(getattr(a,'suite_bindings',[]) or [],known,a.source_root,resolve,pattern)
    materialized={};pending={}
    for id,binding in template['recipes'].items():
        if id in external:continue
        raw=json.dumps(binding);bound=json.loads(resolve(raw))
        if 'input_template' in bound:
            relative=bound.pop('input_template');content=resolve((a.templates/relative).read_text())
            missing=pattern.findall(content)
            if missing:pending[id]=sorted(set(missing));continue
            path=a.out/'inputs'/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content)
            bound['input']=dict(path=str(path.resolve()),sha256=sha(path))
        elif 'input_generated' in bound:
            # Static fields must be generated before the final bundle/input
            # freeze; this preparation command is not itself a frozen input.
            pending[id]=['static medium generation and exact input/medium SHA freeze'];continue
        elif 'input_suite_template' in bound:
            relative=bound.pop('input_suite_template');receipt=read(a.templates/relative/'input-receipt.json');texts=[];missing=[]
            for row in receipt['files']:
                source=a.templates/relative/row['path']
                if sha(source)!=row['sha256']:raise ValueError('suite input template changed')
                content=resolve(source.read_text());missing+=pattern.findall(content);texts.append((row,content))
            if missing:pending[id]=sorted(set(missing));continue
            pins=[]
            for row,content in texts:
                path=a.out/'inputs'/relative/row['path'];path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content)
                row['sha256']=sha(path);pins.append(dict(path=str(path.resolve()),sha256=sha(path)))
            path=a.out/'inputs'/relative/'input-receipt.json';write(path,receipt)
            bound['raw_receipts']=[dict(path=str(path.resolve()),sha256=sha(path)),*pins]
        missing=pattern.findall(json.dumps(bound))
        if missing:pending[id]=sorted(set(missing));continue
        materialized[id]=bound
    materialized.update(external)
    unresolved=[t for t in template['unresolved'] if t['id'] not in materialized]
    write(a.out/'bindings.json',dict(physical_data=values.get('physical_data'),quiet_window=values.get('quiet_window'),tasks=materialized))
    write(a.out/'EXTERNAL_BINDING_RECEIPTS.json',external_receipts)
    write(a.out/'UNRESOLVED.json',dict(status='prepared_not_executed',pending_tokens=pending,unresolved_scientific_suites=unresolved))
    print(json.dumps(dict(bound=len(materialized),pending_tokens=len(pending),scientific_suites=len(unresolved))))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--plan',type=Path,required=True);q.add_argument('--thermal-plan',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('materialize');q.add_argument('--templates',type=Path,required=True);q.add_argument('--values',type=Path,required=True);q.add_argument('--source-root',type=Path,required=True);q.add_argument('--evidence-root',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--suite-bindings',type=Path,action='append',default=[])
    a=p.parse_args();globals()[a.action](a)


if __name__=='__main__':main()
