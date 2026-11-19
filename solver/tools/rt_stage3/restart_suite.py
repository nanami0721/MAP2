#!/usr/bin/env python3
"""Concrete schema5 cross-layout restarts with accepted raw-state comparison."""
import argparse
import json
import os
from pathlib import Path
from final_qualification import ROOT,read,write,sha,source_sha,execute_command,input_config
import math
from partition_suite import configs,compare


def prepare_rows(out,D,V,target,plan):
    if out.exists():raise ValueError('fresh restart input root required')
    out.mkdir(parents=True);receipt=dict(format='map.rt.restart.inputs.v1',ndim=D,ncomp=V,target=target,pairs=[],files=[])
    source_rows=configs(D,V,2,2,3,plan,shape=[16]*D,block=[8]*D)
    source_rows=[r for r in source_rows if r['id']=='solar_relaxation' or r['id'].startswith('mhd_')]
    for row in source_rows:
        target_config=dict(row['config'],packs_per_rank=4 if target.startswith('MPI1') else 1)
        for axis in 'xyz'[:D]:target_config['block_n'+axis]=16 if target.startswith('MPI1') else 4
        receipt['pairs'].append(dict(id=row['id'],source=row['id']+'-source.ini',target=row['id']+'-target.ini',source_ranks=2,target_ranks=1 if target.startswith('MPI1') else 4,empty_rank=False))
        for role,c in [('source',row['config']),('target',target_config)]:
            path=out/(row['id']+'-'+role+'.ini');path.write_text('# Frozen cross-layout restart template\n'+''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in c.items()))
            receipt['files'].append(dict(path=path.name,sha256=sha(path)))
    if target.startswith('MPI4'):
        small=next(r for r in configs(D,V,2,2,3,plan,shape=[4]*D,block=[2]*D) if r['id']=='solar_relaxation')['config']
        target_config=dict(small,packs_per_rank=1)
        for axis in 'xyz'[:D]:target_config['block_n'+axis]=4
        receipt['pairs'].append(dict(id='solar_emptyrank',source='solar_emptyrank-source.ini',target='solar_emptyrank-target.ini',source_ranks=2,target_ranks=4,empty_rank=True))
        for role,c in [('source',small),('target',target_config)]:
            path=out/('solar_emptyrank-'+role+'.ini');path.write_text('# Additional small-grid empty-rank restart fixture\n'+''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in c.items()))
            receipt['files'].append(dict(path=path.name,sha256=sha(path)))
    write(out/'input-receipt.json',receipt);return receipt



def check_execution(summary,config,steps,ranks,D,V,checkpoint_clock=None):
    """Check native metadata and that a restart actually advances interior state."""
    actual=summary['config']
    shape=[int(config['n'+axis]) if i<D else 1 for i,axis in enumerate('xyz')]
    block=[int(config['block_n'+axis]) if i<D else 1 for i,axis in enumerate('xyz')]
    if (actual['ndim']!=D or actual['ncomp']!=V or actual['packs_per_rank']!=int(config['packs_per_rank']) or
        actual['global_shape']!=shape or actual['block_shape']!=block or len(summary['peak_process_memory_by_rank'])!=ranks):
        raise ValueError('restart actual D/V/Pack/block/ranks mismatch')
    if int(config['radiation_batch'])!=3:raise ValueError('restart frozen batch mismatch')
    if actual['physics']!=config['physics'] or (actual['physics']=='ideal_mhd' and actual['ct']!=config['ct']):
        raise ValueError('restart actual physics/CT mismatch')
    dt=float(config['radiation_fixed_dt']);endpoint=float(config['t_end'])
    start=0. if checkpoint_clock is None else float(checkpoint_clock['time'])
    if not all(math.isfinite(v) for v in [dt,endpoint,start]) or dt<=0 or not 0<=start<endpoint:
        raise ValueError('restart checkpoint must be finite and strictly interior')
    if checkpoint_clock is not None and start<=0:raise ValueError('restart checkpoint must be strictly interior')
    expected_dt=dt*float(config['unit_length'])/float(config['unit_velocity'])
    expected_steps=round((endpoint-start)/dt)
    if (not math.isfinite(expected_dt) or expected_dt<=0 or expected_steps<1 or len(steps)!=expected_steps or
        any(not math.isfinite(row['dt_seconds']) or abs(row['dt_seconds']/expected_dt-1)>1e-10 for row in steps)):
        raise ValueError('restart fixed dt/new-step count mismatch')
    if not math.isfinite(summary['time']) or abs(summary['time']-endpoint)>1e-14:
        raise ValueError('restart actual endpoint mismatch')
    initial_step=0 if checkpoint_clock is None else checkpoint_clock['nstep']
    if summary['nstep']!=initial_step+expected_steps:raise ValueError('restart actual accepted step count mismatch')


def run(a):
    if a.out.exists():raise ValueError('fresh restart output root required')
    a.out.mkdir(parents=True);receipt=read(a.inputs/'input-receipt.json');source=source_sha(ROOT);rows=[]
    for row in receipt['files']:
        if sha(a.inputs/row['path'])!=row['sha256']:raise ValueError('restart input changed')
    if (receipt['ndim'],receipt['ncomp'],receipt['target'])!=(a.ndim,a.ncomp,a.target):raise ValueError('restart input contract mismatch')
    def native(id,input,ranks,checkpoint=None):
        out=a.out/id;cmd=[str(ROOT/'scripts/run'),'--preset','cpu-serial-release','--ndim',str(a.ndim),'--ncomp',str(a.ncomp),
            '--ranks',str(ranks),'--input',str(input),'--run-dir',str(out),'--no-vtk']
        if checkpoint:cmd+=['--restart',str(checkpoint)]
        launch=execute_command(cmd,str(ROOT),dict(os.environ),a.out/(id+'-launch.log'),1800)
        if launch['timed_out'] or launch['returncode']:raise ValueError('restart native command failed')
        val=execute_command([str(ROOT/'scripts/validate'),'--run-dir',str(out)],str(ROOT),dict(os.environ),a.out/(id+'-validate.log'),1800)
        if val['timed_out'] or val['returncode'] or read(a.out/(id+'-validate.log'))['status']!='pass':raise ValueError('restart normal validator failed')
        if read(out/'run_summary.json')['source_sha256']!=source:raise ValueError('restart source changed')
        s=read(out/'run_summary.json');c=input_config(input)
        if s['input_sha256']!=sha(input) or s['rejected_attempts']!=0 or len(s['peak_process_memory_by_rank'])!=ranks:
            raise ValueError('restart actual input/ranks/retry mismatch')
        steps=[json.loads(line) for line in (out/'radiation_steps.jsonl').read_text().splitlines()]
        check_execution(s,c,steps,ranks,a.ndim,a.ncomp,read(checkpoint)['clock'] if checkpoint else None)
        return out
    for pair in receipt['pairs']:
        full=native(pair['id']+'-full',a.inputs/pair['source'],pair['source_ranks'])
        checkpoints=[p for p in full.glob('event_*/manifest.json') if read(p)['kind']=='checkpoint']
        if not checkpoints:raise ValueError('restart interior checkpoint missing')
        checkpoint=min(checkpoints,key=lambda p:read(p)['clock']['time'])
        checkpoint_time=read(checkpoint)['clock']['time']
        if not math.isfinite(checkpoint_time) or not 0<checkpoint_time<read(full/'run_summary.json')['time']:
            raise ValueError('restart checkpoint must be strictly interior')
        if read(checkpoint)['schema_version']!=5:raise ValueError('cross-layout radiation restart is not schema5')
        target=native(pair['id']+'-restart',a.inputs/pair['target'],pair['target_ranks'],checkpoint)
        error,fields=compare(target,full)
        fs=max(full.glob('event_*/manifest.json'),key=lambda p:read(p)['clock']['time']);ts=max(target.glob('event_*/manifest.json'),key=lambda p:read(p)['clock']['time'])
        fc,tc=read(fs)['clock'],read(ts)['clock']
        for key in ['nstep','next_event','time']:
            if fc[key]!=tc[key]:raise ValueError('restart accepted clock/event differs: '+key)
        if set(fc['radiation_budget'])!=set(tc['radiation_budget']):raise ValueError('restart clock budget key sets differ')
        for key,value in fc['radiation_budget'].items():
            if not math.isfinite(value) or not math.isfinite(tc['radiation_budget'][key]):raise ValueError('restart nonfinite budget')
            e=abs(value-tc['radiation_budget'][key])/max(1.,abs(value));fields['budget_'+key]=e;error=max(error,e)
        empty=any(len(s['block_ids'])==0 for s in read(ts)['shards'])
        if pair['empty_rank'] and not empty:raise ValueError('small-grid restart did not exercise empty ranks')
        if error>1e-9:raise ValueError('actual cross-layout restart exceeds partition gate')
        rows.append(dict(id=pair['id'],source_run=str(full),restart_run=str(target),checkpoint=str(checkpoint),
            schema=read(checkpoint)['schema_version'],scaled_max=error,fields=fields,empty_rank=empty,
            batch_evidence='native input_sha256 pins radiation_batch; metadata has no separate batch field'))
    report=dict(status='pass',source_sha256=source,schema=5,ndim=a.ndim,ncomp=a.ncomp,target=a.target,cases=rows,
        CT_methods=[] if (a.ndim,a.ncomp)==(1,1) else ['uct_hll','uct_contact'],scope='real-EOS C1 thermal plus legal longitudinal/transverse MHD; separate small-grid empty-rank check')
    write(a.out/'FINAL_SUITE_REPORT.json',report);print(json.dumps(report))


def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run']);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ndim',type=int,required=True);p.add_argument('--ncomp',type=int,required=True);p.add_argument('--target',required=True);p.add_argument('--source-root',type=Path)
    a=p.parse_args();a.inputs=a.inputs.resolve();a.out=a.out.resolve()
    if a.source_root:ROOT=a.source_root.resolve()
    globals()[a.action](a)


if __name__=='__main__':main()
