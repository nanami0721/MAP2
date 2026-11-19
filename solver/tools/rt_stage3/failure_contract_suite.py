#!/usr/bin/env python3
"""Representative missing obligations from the original failure contract.

Keeps dimension, rank/stage, actual candidate-B corruption, checkpoint/data
identities and natural pure-dt retry obligations separate. It does not claim
that the earlier Euler/rank1 development matrix covered them.
"""
import argparse
import json
import os
from pathlib import Path
import re
from final_qualification import ROOT,read,write,sha,source_sha,execute_command,input_config
from partition_suite import configs,compare


def prepare_rows(out,task,plan,shock_template=None):
    if out.exists():raise ValueError('fresh failure-contract input root required')
    out.mkdir(parents=True);name=task['contract'];D,V=task.get('ndim',1),task.get('ncomp',1)
    if name.startswith('MHD-B'):D,V=1,3
    if name=='pure-stage2-dt-retains-MC':
        if shock_template is None:raise ValueError('frozen shock input template required')
        text=Path(shock_template).read_text();D,V=1,1
    else:
        rows=configs(D,V,4,2,3,plan)
        if name.startswith('MHD-B'):c=next(r['config'] for r in rows if r['id']=='mhd_fast_uct_hll')
        else:c=next(r['config'] for r in rows if r['id']=='solar_relaxation')
        c=dict(c,problem='radiation_flow' if not name.startswith('MHD-B') else c['problem'],radiation_mode='coupled',radiation_fixed_dt=1e-4)
        text='# Original failure-contract representative; strict original gates\n'+''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in c.items())
    path=out/'input.ini';path.write_text(text)
    receipt=dict(format='map.rt.failure_contract.inputs.v1',contract=name,ndim=D,ncomp=V,files=[dict(path=path.name,sha256=sha(path))])
    write(out/'input-receipt.json',receipt);return receipt


def run(a):
    if a.out.exists():raise ValueError('fresh failure-contract output required')
    a.out.mkdir(parents=True);receipt=read(a.inputs/'input-receipt.json');source=source_sha(ROOT)
    name=receipt['contract'];D,V=receipt['ndim'],receipt['ncomp'];inp=a.inputs/'input.ini'
    if sha(inp)!=receipt['files'][0]['sha256']:raise ValueError('failure-contract input changed')
    env=dict(os.environ,MAP_RT_AUDIT_ROLLBACK='1');executions=[]
    def native(id,input=inp,extra=None,environment=None,expected=0,reason=None):
        out=a.out/id;cmd=[str(ROOT/'scripts/run'),'--preset','cpu-serial-release','--ndim',str(D),'--ncomp',str(V),
            '--ranks','4','--input',str(input),'--run-dir',str(out),'--no-vtk',*(extra or [])]
        result=execute_command(cmd,str(ROOT),dict(env,**(environment or {})),a.out/(id+'-launch.log'),1200)
        if result['timed_out'] or result['returncode']!=expected:raise ValueError('failure-contract unexpected native exit')
        if reason and reason not in (out/'run.log').read_text():raise ValueError('typed expected failure was not observed')
        if expected==0:
            val=execute_command([str(ROOT/'scripts/validate'),'--run-dir',str(out)],str(ROOT),env,a.out/(id+'-validate.log'),1200)
            if val['timed_out'] or val['returncode'] or read(a.out/(id+'-validate.log'))['status']!='pass':raise ValueError('failure-contract normal validator failed')
            if read(out/'run_summary.json')['source_sha256']!=source:raise ValueError('failure-contract source mismatch')
        elif (out/'run_summary.json').exists():raise ValueError('rejected identity published successful summary')
        executions.append(dict(id=id,run=str(out),input_sha256=sha(input),actual_exit=result['returncode'],expected_exit=expected,reason=reason))
        return out
    details={}
    if name.startswith('identity-'):
        control=native('valid-source');c=input_config(inp);kind=name.removeprefix('identity-')
        checkpoints=[p for p in control.glob('event_*/manifest.json') if read(p)['kind']=='checkpoint']
        checkpoint=min(checkpoints,key=lambda p:read(p)['clock']['time'])
        if read(checkpoint)['schema_version']!=5:raise ValueError('identity control is not a schema5 checkpoint')
        if kind in ['ledger','report']:
            ledger=read(c['opacity_acceptance']);bad=a.out/'corrupt-ledger.json'
            if kind=='ledger':ledger['table_sha256']='0'*64;reason='opacity acceptance ledger identity/status mismatch'
            else:
                report=a.out/'corrupt-report.txt';report.write_text('Intentional corrupt independent report fixture\n')
                ledger['independent_report']['path']=report.name;reason='opacity independent acceptance report SHA256 mismatch'
            write(bad,ledger);c['opacity_acceptance']=str(bad);c['opacity_acceptance_sha256']=sha(bad)
            modified=a.out/'corrupt-input.ini';modified.write_text(''.join(f'{k}={v}\n' for k,v in c.items()))
            native('reject',input=modified,expected=2,reason=reason)
        else:
            manifest=read(checkpoint)
            if kind in ['EOS','abundance']:
                field='eos_table_sha256' if kind=='EOS' else 'eos_abundance_sha256';manifest['config'][field]='0'*64
                reason='checkpoint EOS identity mismatch: '+field
            else:
                field,value={'opacity_table':('opacity_table_sha256','0'*64),'opacity_model':('opacity_model_sha256','0'*64),
                    'mean':('opacity_mean','rosseland'),'boundary':('boundary','material'),'switch':('tau_switch',.2)}[kind]
                manifest['config']['radiation'][field]=value;reason='checkpoint radiation physical identity mismatch'
            modified=a.out/'corrupt-checkpoint.json';write(modified,manifest)
            native('reject',extra=['--restart',str(modified)],expected=2,reason=reason)
        details=dict(identity=kind,checkpoint=str(checkpoint),expected_typed_reason=reason)
    elif name=='pure-stage2-dt-retains-MC':
        result=native('natural-retry');summary=read(result/'run_summary.json')
        books=[json.loads(line) for line in (result/'radiation_steps.jsonl').read_text().splitlines()]
        if (summary['pure_radiation_timestep_rejections']<1 or summary['accepted_fluid_safety_steps']!=0 or
            any(row['fluid_reconstruction_mode']!='mc_plm' for row in books)):
            raise ValueError('natural pure stage2 timestep retry did not retain MC-PLM')
        details=dict(pure_dt_rejections=summary['pure_radiation_timestep_rejections'],accepted_safety_steps=summary['accepted_fluid_safety_steps'])
    else:
        control=native('matching-half-control',extra=['--control-retry'])
        if name.startswith('MHD-B'):
            rank,stage=task_rank_stage(name);extra=['--inject-rank',str(rank),'--mhd-inject-stage',str(stage+1),'--mhd-inject-field','Bx'];environment={}
        else:
            rank,stage=(task_rank_stage(name) if name.startswith('rank') else (1,1));extra=[]
            environment=dict(MAP_RADIATION_FAIL_RANK=str(rank),MAP_RADIATION_FAIL_STAGE=str(stage),MAP_RADIATION_FAIL_STEP='0',MAP_RADIATION_FAIL_ATTEMPT='0',MAP_RADIATION_FAIL_KIND='RT')
        fault=native('actual-fault',extra=extra,environment=environment);summary=read(fault/'run_summary.json')
        if summary['other_step_rejections']!=1 or summary['accepted_fluid_safety_steps']!=1:
            raise ValueError('representative fault was not actually observed once')
        proofs=[p for path in fault.glob('rollback_step_*.json') for p in read(path)]
        if len(proofs)!=4 or any(p['changed_global'] or p['before_sha256']!=p['after_sha256'] or p['accepted_step']!=0 or p['accepted_time']!=0 for p in proofs):
            raise ValueError('failure did not preserve all-rank accepted state/clock')
        error,fields=compare(fault,control)
        if error>1e-9:raise ValueError('failure/control actual accepted endpoint differs')
        details=dict(rank=rank,stage=stage,actual_rollback_rank_proofs=len(proofs),endpoint_scaled_max=error,fields=fields)
    report=dict(status='pass',source_sha256=source,contract=name,ndim=D,ncomp=V,executions=executions,details=details)
    write(a.out/'FINAL_SUITE_REPORT.json',report);print(json.dumps(report))


def task_rank_stage(name):
    match=re.search(r'rank([01])-stage([01])',name)
    if not match:raise ValueError('rank/stage contract is not explicit')
    return int(match[1]),int(match[2])


def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run']);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--source-root',type=Path)
    a=p.parse_args();a.inputs=a.inputs.resolve();a.out=a.out.resolve()
    if a.source_root:ROOT=a.source_root.resolve()
    globals()[a.action](a)


if __name__=='__main__':main()
