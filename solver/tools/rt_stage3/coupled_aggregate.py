#!/usr/bin/env python3
"""Fresh final-source thermal, MPI/restart/failure and performance gates."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
from final_qualification import ROOT,read,write,sha,source_sha,checked_pin,execute_command,native_checks,verify_bundle,input_config

GATES=['ideal_thermal_temporal','real_EOS_thermal_temporal','partition_comparison','cross_layout_restart','failure_rollback_endpoint','five_quiet_performance_repeats']


def commands(a):
    b=read(a.bundle);root=Path(b['source_root']);final=a.final_bundle.resolve() if a.final_bundle else a.bundle.resolve();tasks={}
    for gate in GATES:
        out=a.run_root.resolve()/gate
        tasks['gate:'+gate]=dict(commands=[dict(argv=[sys.executable,str(root/'solver/tools/rt_stage3/coupled_aggregate.py'),'audit',
            '--bundle',str(final),'--gate',gate,'--out',str(out)],expect=0,role='validate',timeout_seconds=14400)],
            gate_report=str(out/'FINAL_GATE_REPORT.json'),raw_receipt_paths=[str(out)])
    if a.output.exists():raise ValueError('preserve previous bindings')
    write(a.output,dict(tasks=tasks));print(json.dumps(dict(gates=len(tasks),native_runs=0)))


def audited_run(task,b):
    pins=native_checks(task,b);summary=read(task['run_summary'])
    if summary['source_sha256']!=b['source_sha256']:raise ValueError('aggregate native source mismatch')
    return Path(task['run_summary']).parent,pins


def invoke(argv,log,timeout=14400):
    result=execute_command(argv,str(ROOT),dict(os.environ),log,timeout)
    if result['timed_out'] or result['returncode']:raise ValueError('scientific checker failed or unresolved; original report retained')
    return result



def finite_tree(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('nonfinite scientific report value')
    if isinstance(value,dict):
        for child in value.values():finite_tree(child)
    elif isinstance(value,list):
        for child in value:finite_tree(child)


def ideal_contract(task,case,run):
    c=input_config(Path(task['input']['path']));expected=case['config'];s=read(run/'run_summary.json')
    if set(c)!=set(expected):raise ValueError('ideal thermal input key set changed')
    for key,value in expected.items():
        if isinstance(value,(int,float)):
            if not math.isfinite(float(c[key])) or float(c[key])!=float(value):raise ValueError('ideal thermal frozen input changed: '+key)
        elif c[key]!=str(value):raise ValueError('ideal thermal frozen input changed: '+key)
    dt=case['requested_dt_seconds'];end=case['physical_endpoint_seconds']
    steps=[json.loads(line) for line in (run/'radiation_steps.jsonl').read_text().splitlines()]
    actual_end=s['time']*float(c['unit_length'])/float(c['unit_velocity'])
    if (s['rejected_attempts']!=0 or len(steps)!=round(end/dt) or s['nstep']!=len(steps) or
        not math.isfinite(actual_end) or abs(actual_end-end)>1e-12 or
        any(not math.isfinite(row['dt_seconds']) or abs(row['dt_seconds']/dt-1)>1e-10 for row in steps)):
        raise ValueError('ideal thermal actual fixed-step/clock/endpoint contract changed')



def ideal_temporal_result(detail,cases):
    """The reported status never substitutes for a resolved temporal ladder."""
    finite_tree(detail);rows=detail['cases'];lookup={row['id']:row for row in rows}
    if len(lookup)!=len(rows) or set(lookup)!=set(cases):raise ValueError('ideal thermal oracle case coverage incomplete')
    groups={};equilibrium=[]
    for id,case in cases.items():
        row=lookup[id]
        if row['algebraic_energy_scaled']>1e-10:raise ValueError('ideal thermal original energy gate failed')
        if id.startswith('equilibrium-'):
            equilibrium.append(dict(id=id,L1_T_K=row['L1_T_K'],Linf_T_K=row['Linf_T_K'],scope='temperature error informational; original normal-validator absolute radiation/energy gates remain mandatory'))
            continue
        groups.setdefault(id.rsplit('-dt',1)[0],[]).append((case['requested_dt_seconds'],row))
    result={}
    for name,items in groups.items():
        if len(items)!=3:raise ValueError('ideal thermal temporal ladder incomplete')
        items.sort(reverse=True,key=lambda item:item[0])
        errors=[row['L1_T_K'] for _,row in items]
        references=[row['reference_refinement_K'] for _,row in items if row['reference_refinement_K'] is not None]
        if not references or any(v<0 for v in references):raise ValueError('ideal thermal reference refinement absent')
        uncertainty=max(references)
        if any(e<=4*max(uncertainty,1e-12) for e in errors):raise ValueError('ideal thermal temporal errors unresolved relative to reference')
        orders=[math.log(errors[i]/errors[i+1],items[i][0]/items[i+1][0]) for i in range(2)]
        if any(not math.isfinite(o) or o<1.8 for o in orders):raise ValueError('ideal thermal measured temporal order failed')
        result[name]=dict(orders=orders,reference_refinement_K=uncertainty,resolved=True)
    result['equilibrium_temperature_errors']=equilibrium
    return result


def performance_metrics(summary):
    if summary['rejected_attempts']!=0 or summary['nstep']<=0:raise ValueError('performance retries or missing accepted steps')
    metrics={key:float(summary[key]) for key in ['compute_seconds','initialization_seconds','io_seconds','loop_seconds','accepted_attempt_seconds','rejected_attempt_seconds']}
    rows=summary['radiation_performance_by_rank']
    if not rows or any(any(not isinstance(v,int) or isinstance(v,bool) or v<=0 for v in
        [row['rhs_calls'],row['EOS_queries'],row['opacity_queries'],row['periodic_solver']['successful_operator_calls']]) for row in rows):
        raise ValueError('performance actual periodic operator/RHS/material counters missing')
    for key in ['EOS_material_adapter_seconds','opacity_query_seconds','RHS_total_seconds']:
        metrics[key]=max(float(row[key]) for row in rows)
    for key in ['center_sweep_seconds','shared_face_seconds','periodic_closure_seconds','MPI_wait_seconds','MPI_reduction_seconds','medium_exchange_seconds']:
        metrics[key]=max(float(row['transport_inclusive_breakdown'][key]) for row in rows)
    metrics['peak_process_memory_bytes']=max(float(row['peak_process_memory_bytes']) for row in summary['peak_process_memory_by_rank'])
    if any(not math.isfinite(v) or v<0 for v in metrics.values()):raise ValueError('nonfinite/negative timing/memory measurement')
    if metrics['peak_process_memory_bytes']<=0:raise ValueError('performance actual peak memory missing')
    return metrics


def audit(a):
    if a.out.exists():raise ValueError('fresh aggregate output required')
    b=verify_bundle(a.bundle,require_bound=True)
    if b.get('template_only') or source_sha(ROOT)!=b['source_sha256']:raise ValueError('aggregate requires the frozen final source')
    a.out.mkdir(parents=True);tasks=b['tasks'];pins=[];detail={}
    if a.gate=='ideal_thermal_temporal':
        rows=[t for t in tasks if t.get('group')=='ideal_thermal']
        cases={case['id']:case for case in read(b['thermal_plan']['path'])['cases']}
        if len(rows)!=12 or {t['case'] for t in rows}!=set(cases):raise ValueError('ideal thermal matrix incomplete')
        folder=a.out/'actual-runs';folder.mkdir()
        for t in rows:
            run,p=audited_run(t,b);pins+=p;ideal_contract(t,cases[t['case']],run);(folder/t['case']).symlink_to(run,target_is_directory=True)
        path=a.out/'INDEPENDENT_THERMAL_REPORT.json'
        invoke([sys.executable,str(ROOT/'solver/tools/rt_stage3/thermal_audit.py'),'--runs',str(folder),'--output',str(path)],a.out/'checker.log')
        detail=read(path)
        if detail['status']!='pass':raise ValueError('ideal thermal temporal/energy gate failed')
        detail['independently_enforced_temporal_orders']=ideal_temporal_result(detail,cases)
    elif a.gate=='real_EOS_thermal_temporal':
        rows=[t for t in tasks if t.get('group')=='real_EOS_thermal'];runs=[]
        if len(rows)!=6:raise ValueError('real thermal six-case matrix incomplete')
        for t in rows:
            run,p=audited_run(t,b);pins+=p;runs.append(dict(id=t['case'],run=str(run),input=t['input']))
        path=a.out/'actual-runs.json';write(path,runs);report=a.out/'INDEPENDENT_REAL_THERMAL_REPORT.json'
        invoke([sys.executable,str(ROOT/'solver/tools/rt_stage3/real_thermal_audit.py'),'--plan',b['plan']['path'],'--runs',str(path),
            '--eos-table',b['physical_data']['eos_table']['path'],'--opacity-table',b['physical_data']['opacity_table']['path'],'--output',str(report)],a.out/'checker.log')
        detail=read(report)
        if detail['status']!='pass':raise ValueError('real thermal reference unresolved/failed')
    elif a.gate in ['partition_comparison','cross_layout_restart','failure_rollback_endpoint']:
        group={'partition_comparison':'partition','cross_layout_restart':'restart','failure_rollback_endpoint':'failure'}[a.gate]
        selected=[t for t in tasks if t.get('group')==group]
        if a.gate=='failure_rollback_endpoint':selected += [t for t in tasks if t.get('group')=='failure_contract']
        expected={'partition_comparison':216,'cross_layout_restart':12,'failure_rollback_endpoint':85}[a.gate]
        if len(selected)!=expected:raise ValueError('original suite/contract coverage incomplete')
        cases=[]
        for t in selected:
            pins+=native_checks(t,b);r=read(t['gate_report'])
            if r['status']!='pass' or r['source_sha256']!=b['source_sha256']:raise ValueError('fresh suite gate failed')
            cases.append(dict(id=t['id'],report=t['gate_report'],report_sha256=sha(t['gate_report'])))
        detail=dict(cases=cases,actual_suites=len(cases))
        if a.gate=='failure_rollback_endpoint':detail['original_contract_mapping']=b['failure_contract_mapping']
    elif a.gate=='five_quiet_performance_repeats':
        selected=[t for t in tasks if t['kind']=='performance'];cases={}
        if len(selected)!=10:raise ValueError('two times five actual performance repeats required')
        for t in selected:
            run,p=audited_run(t,b);pins+=p;s=read(t['run_summary'])
            c=s['config'];given=input_config(Path(t['input']['path']))
            planned=next(case for group in read(b['plan']['path'])['groups'] if group['id']=='five_quiet_performance_repeats' for case in group['cases'] if case['id']==t['case'])
            solar=planned['opacity'].startswith('continuum_table')
            if (c['ndim']!=2 or c['ncomp']!=3 or c['global_shape']!=planned['shape']+[1] or c['ct']!=planned['ct'] or
                c['physics']!=planned['physics'] or c['eos']!=('solar_free_energy_table' if solar else 'ideal_gas') or
                c['radiation']['opacity_model']!=('continuum_table' if solar else 'constant') or
                any(given.get('boundary_'+axis)!='periodic' for axis in 'xy') or given.get('radiation_boundary')!='material' or
                float(given.get('perturb_amplitude','nan'))!=.01 or int(given.get('radiation_wave_mode',-1))!=1):
                raise ValueError('performance frozen physics/periodic input contract changed')
            metrics=performance_metrics(s)
            cases.setdefault(t['case'],[]).append(dict(repeat=t['repeat'],input_sha256=s['input_sha256'],metrics=metrics,
                nstep=s['nstep'],rejected_attempts=s['rejected_attempts'],radiation_counts=s['radiation_performance_by_rank'],memory=s['memory'],summary_sha256=sha(t['run_summary'])))
        medians={}
        if set(cases)!={'thermal-analytic-perf','thermal-solar-perf'}:raise ValueError('performance case coverage changed')
        for case,rows in cases.items():
            if sorted(r['repeat'] for r in rows)!=[1,2,3,4,5] or len({r['input_sha256'] for r in rows})!=1:
                raise ValueError('performance repeats not distinct or physical inputs changed')
            medians[case]={key:statistics.median(r['metrics'][key] for r in rows) for key in rows[0]['metrics']}
        detail=dict(cases=cases,medians=medians,timing_semantics='rank-max inclusive transport diagnostics overlap; never sum them; process snapshots reviewed separately',comparison_scope='distinct EOS/opacity, CT and density cases; these timings do not isolate EOS overhead')
    else:raise ValueError('unknown aggregate gate')
    finite_tree(detail)
    report=dict(status='pass',source_sha256=b['source_sha256'],gate=a.gate,bundle_sha256=sha(a.bundle),
        scope='fresh actual final-campaign evidence; preparation/old development reports do not qualify',detail=detail)
    write(a.out/'ACTUAL_EVIDENCE_PINS.json',pins);write(a.out/'FINAL_GATE_REPORT.json',report);print(json.dumps(report))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('commands');q.add_argument('--bundle',type=Path,required=True);q.add_argument('--final-bundle',type=Path);q.add_argument('--run-root',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('audit');q.add_argument('--bundle',type=Path,required=True);q.add_argument('--gate',choices=GATES,required=True);q.add_argument('--out',type=Path,required=True)
    a=p.parse_args();globals()[a.action](a)


if __name__=='__main__':main()
