#!/usr/bin/env python3
"""Bounded development failure matrix; never overwrites original evidence."""
import argparse,hashlib,json,os,signal,subprocess,time
from pathlib import Path


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--eos-table',type=Path,required=True);p.add_argument('--opacity-table',type=Path,required=True);p.add_argument('--opacity-model-sha256',required=True);p.add_argument('--only',nargs='*');p.add_argument('--mean',choices=['planck','rosseland'],default='planck');a=p.parse_args()
    if a.out.exists():p.error('choose a fresh evidence root')
    source=a.source_root.resolve();a.out.mkdir(parents=True);binary=source/'build/step2/cpu-serial-release-1d1v/map_solver';runtime_source=subprocess.check_output(['python3',str(source/'scripts/source_hash.py'),str(source/'solver')],text=True).strip()
    build=json.load(open(binary.parent/'build_parameters.json'))
    if build['source_sha256']!=runtime_source or build['binary_sha256']!=digest(binary):p.error('source/binary/build receipt mismatch')
    data_before={str(x.resolve()):digest(x) for x in [a.eos_table,a.opacity_table]}
    common=dict(ndim=1,ncomp=1,nx=4,block_nx=2,packs_per_rank=2,physics='euler',problem='radiation_flow',eos='ideal_gas',gamma=5/3,cfl=.3,unit_density=1e-10,unit_length=1e8,unit_velocity=1e6,velocity_x=0,radiation='gray_lte',radiation_mode='coupled',radiation_density=1,radiation_temperature=6000,radiation_mu=.6,radiation_wave_mode=0,perturb_amplitude=0,opacity_model='constant',opacity_kappa=1,opacity_mean=a.mean,radiation_boundary='fixed_blackbody',radiation_boundary_temperature=5000,radiation_quadrature='LSE_S4',radiation_batch=3,radiation_safety=.1,radiation_fixed_dt=.0001,radiation_audit='stages',boundary_x='outflow',t_end=.0002,output_times='0,.0002',checkpoint_times='.0002')
    cases=[]
    def add(name,model='constant',env=None,extra=None,expected='success',changes=None,reference=None,reason=None):cases.append(dict(id=name,model=model,env=env or {},extra=extra or [],expected=expected,changes=changes or {},reference=reference,reason=reason))
    add('constant-baseline');add('constant-control-half',extra=['--control-retry'])
    add('solar-table-baseline',model='solar_table');add('solar-table-control-half',model='solar_table',extra=['--control-retry']);add('solar-table-control-half-T6001',model='solar_table',extra=['--control-retry'],changes=dict(radiation_temperature=6001))
    for stage in [0,1]:
        env=dict(MAP_RADIATION_FAIL_RANK='1',MAP_RADIATION_FAIL_STAGE=str(stage),MAP_RADIATION_FAIL_STEP='0',MAP_RADIATION_FAIL_ATTEMPT='0')
        for kind,model,ref in [('RT','constant','constant-control-half'),('EOS','solar_table','solar-table-control-half-T6001'),('opacity','solar_table','solar-table-control-half')]:add(f'{kind}-one-shot-stage{stage}',model=model,env=dict(env,MAP_RADIATION_FAIL_KIND=kind),changes=dict(radiation_temperature=6001) if kind=='EOS' else {},reference=ref)
        add(f'EOS-range-candidate-stage{stage}',model='solar_table',extra=['--inject-rank','1','--mhd-inject-stage',str(stage+1),'--inject-eos-inversion'],reference='solar-table-control-half')
        add(f'nonfinite-candidate-E-stage{stage}',extra=['--inject-rank','1','--mhd-inject-stage',str(stage+1),'--mhd-inject-field','E'],reference='constant-control-half')
        for phase in ['shard','manifest','fluid_manifest']:
            add(f'output-{phase}-stage{stage}',env=dict(MAP_RADIATION_FAIL_OUTPUT_RANK='1' if phase=='shard' else '0',MAP_RADIATION_FAIL_OUTPUT_PHASE=phase,MAP_RADIATION_FAIL_OUTPUT_STEP='0',MAP_RADIATION_FAIL_OUTPUT_STAGE=str(stage),MAP_RADIATION_FAIL_OUTPUT_ATTEMPT='0'),reference='constant-control-half')
    add('fatal-step-ledger',env=dict(MAP_RADIATION_FAIL_STEP_LOG='0'),expected='fatal',reason='fatal coordinated radiation step ledger')
    add('fatal-accepted-manifest',env=dict(MAP_RADIATION_FAIL_OUTPUT_RANK='0',MAP_RADIATION_FAIL_OUTPUT_PHASE='accepted_manifest',MAP_RADIATION_FAIL_OUTPUT_STEP='0',MAP_RADIATION_FAIL_OUTPUT_STAGE='-1',MAP_RADIATION_FAIL_OUTPUT_ATTEMPT='-1'),expected='fatal',reason='injected radiation manifest publication failure')
    for name,rho,T,status in [('natural-opacity-outdomain',1e-7,12000,'out_of_domain'),('natural-opacity-invalidcell',1e-5,8000,'invalid_cell')]:
        add(name,model='solar_table',changes=dict(problem='radiation_shock',unit_density=rho,radiation_right_density=1,radiation_right_temperature=T,radiation_right_velocity_x=0),expected='initial_opacity_failure',reason=status)
    for kind,model in [('RT','constant'),('EOS','solar_table'),('opacity','solar_table')]:add(f'{kind}-persistent',model=model,env=dict(MAP_RADIATION_FAIL_RANK='1',MAP_RADIATION_FAIL_STAGE='1',MAP_RADIATION_FAIL_STEP='0',MAP_RADIATION_FAIL_ATTEMPT='-1',MAP_RADIATION_FAIL_KIND=kind),expected='persistent',reason='global retry limit exceeded')
    for key,model in [('eos_table_sha256','solar_table'),('opacity_table_sha256','solar_table'),('opacity_model_sha256','solar_table')]:add('wrong-'+key,model=model,changes={key:'0'*64},expected='identity_failure')
    add('candidate-production-refused',model='solar_table',changes=dict(opacity_qualification=0),expected='identity_failure',reason='accepted ledger')
    if a.only:
        requested=set(a.only);known={c['id'] for c in cases}
        if requested-known:p.error('unknown selected cases: '+str(sorted(requested-known)))
        requested|={c['reference'] for c in cases if c['id'] in requested and c['reference']}
        cases=[c for c in cases if c['id'] in requested]
    plan=dict(opacity_mean=a.mean,global_environment={'MAP_RT_AUDIT_ROLLBACK':'1'},EOS_exhaustion_fixture='T6001 is interior to the EOS temperature cell; T6000 can return an exact endpoint before any inverse iteration, so max_iterations0 alone is not a forced failure there.',qualifier_sha256=digest(__file__),format='map.rt.development_failure_matrix.v1',status='development_not_final_data_freeze',source_sha256=runtime_source,binary_sha256=digest(binary),ranks=4,including_empty_ranks=[2,3],physical_endpoint_seconds=.02,eos_table_sha256=data_before[str(a.eos_table.resolve())],opacity_table_sha256=data_before[str(a.opacity_table.resolve())],cases=cases)
    (a.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');records=[]
    for case in cases:
        folder=a.out/case['id'];folder.mkdir();config=dict(common)
        if case['model']=='solar_table':config.update(eos='solar_free_energy_table',unit_density=1e-7,eos_table=str(a.eos_table.resolve()),eos_table_sha256=data_before[str(a.eos_table.resolve())],opacity_model='continuum_table',opacity_table=str(a.opacity_table.resolve()),opacity_table_sha256=data_before[str(a.opacity_table.resolve())],opacity_model_sha256=a.opacity_model_sha256,opacity_qualification=1)
        config.update(case['changes']);input=folder/'input.ini';input.write_text(''.join(f'{k}={v:.17g}\n' if isinstance(v,float) else f'{k}={v}\n' for k,v in config.items()));run=folder/'run';env=dict(os.environ,MAP_RT_AUDIT_ROLLBACK='1',**case['env']);cmd=[str(source/'scripts/run'),'--preset','cpu-serial-release','--ndim','1','--ncomp','1','--ranks','4','--input',str(input.resolve()),'--run-dir',str(run.resolve()),*case['extra']];started=time.time();timeout=False
        with (folder/'launcher.log').open('w') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                timeout=True;os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                code=124
        row=dict(case=case,returncode=code,timeout=timeout,seconds=time.time()-started,input_sha256=digest(input),run=str(run),source_sha256=runtime_source,binary_sha256=digest(binary));errors=[];log=(run/'run.log').read_text() if (run/'run.log').exists() else ''
        if timeout:errors.append('timeout is never an expected failure')
        if case['expected']=='success':
            if code:errors.append('expected successful retry/endpoint')
            else:
                validation=subprocess.run([str(source/'scripts/validate'),'--run-dir',str(run.resolve())],env=env,capture_output=True,text=True)
                try:row['validation']=json.loads(validation.stdout)
                except Exception:row['validation']=dict(status='malformed_validator_output',stdout=validation.stdout,stderr=validation.stderr)
                if row['validation']['status']!='pass':errors.append('normal raw validator failed')
                if json.load(open(run/'run_summary.json'))['source_sha256']!=runtime_source or (run/'current-source.sha256').read_text().strip()!=runtime_source:errors.append('compiled/launcher source identity mismatch')
                if case['reference']:
                    actual=json.load(open(run/'run_summary.json'))
                    if actual['other_step_rejections']!=1 or actual['accepted_fluid_safety_steps']!=1 or actual['pure_radiation_timestep_rejections']!=0:errors.append('transient fault did not cause exactly one actual safety retry')
        else:
            if code!=2:errors.append('expected coordinated native exit2')
            if (run/'run_summary.json').exists():errors.append('failed run published successful summary')
            if case['reason'] and case['reason'] not in log:
                material=list(run.glob('radiation_material_failure_*.json'))
                if not any(case['reason'] in p.read_text() for p in material):errors.append('expected failure reason absent')
        proofs=[]
        for path in run.glob('rollback_step_*.json'):
            for proof in json.load(open(path)):
                proofs.append(proof)
                if proof['before_sha256']!=proof['after_sha256'] or proof['changed_global']!=0:errors.append('accepted U/B changed on rejection')
        if case['id']=='fatal-step-ledger':
            fatal=list(run.glob('fatal_ledger_rollback_step_*.json'))
            if len(fatal)!=1:errors.append('fatal ledger lacks explicit before-commit rollback proof')
            else:
                fatal_proof=json.load(open(fatal[0]));row['fatal_ledger_proof']=fatal_proof
                if len(fatal_proof)!=4 or any(x['before_sha256']!=x['after_sha256'] or x['changed_global'] or x['accepted_step']!=0 or x['accepted_time']!=0 or any(x['radiation_cumulative_budget'].values()) for x in fatal_proof):errors.append('fatal ledger altered accepted fields/clock/budgets')
        if case['id'].startswith('EOS-one-shot'):
            material=[json.load(open(x)) for x in run.glob('radiation_material_failure_*.json')]
            if len(material)!=1 or material[0]['rank']!=1 or material[0]['EOS_status_name']!='nonconverged':errors.append('EOS iteration exhaustion was not actually observed')
        row['rollback_proofs']=len(proofs)
        if case['reference'] and len(proofs)!=4:errors.append('transient retry lacks four MPI-rank rollback proofs')
        if case['expected']=='persistent' and len(proofs)!=36:errors.append('persistent rejection lacks36 MPI-rank rollback proofs')
        statuses=[json.load(open(x))['status'] for x in run.glob('radiation_audit/step_*/attempt_status.json')];row['attempt_status_counts']={s:statuses.count(s) for s in set(statuses)}
        if case['expected']=='persistent' and (statuses.count('rejected')!=9 or statuses.count('accepted')):errors.append('persistent failure did not retain nine rejected attempts')
        if case['expected']=='initial_opacity_failure':
            material=[json.load(open(x)) for x in run.glob('radiation_material_failure_*.json')]
            if len(material)!=1 or material[0]['rank']!=1 or material[0]['EOS_status_name']!='ok' or material[0]['opacity_status_name']!=case['reason']:errors.append('natural rank1 opacity failure context mismatch')
            row['actual_material_failure']=material
        if any(digest(path)!=sha for path,sha in data_before.items()):errors.append('immutable EOS/opacity bytes changed')
        row['pass']=not errors;row['errors']=errors;(folder/'receipt.json').write_text(json.dumps(row,indent=2)+'\n');records.append(row);(a.out/'results.json').write_text(json.dumps(records,indent=2)+'\n');print(case['id'],row['pass'],errors,flush=True)
    # Compare every successful injected retry with its same-layout explicit
    # control-half endpoint using actual raw conserved fields, never sources.
    import sys
    sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',source/'build/step2'))/'validation-python'))
    sys.path.insert(0,str(source/'scripts'));import nd_metrics as metrics
    import numpy as np
    lookup={r['case']['id']:r for r in records}
    comparisons=[]
    for row in records:
        ref=row['case']['reference']
        if not ref or row['returncode']:continue
        left=metrics.assemble(metrics.events(row['run'])[-1]);right=metrics.assemble(metrics.events(lookup[ref]['run'])[-1]);error=max(float(np.max(abs(left[k]-right[k])))/max(float(np.max(abs(right[k]))),1.) for k in ['U','B']);ok=error<=1e-12
        comparisons.append(dict(case=row['case']['id'],reference=ref,maximum_actual_field_error=error,pass_=ok))
    final=dict(status='pass' if all(r['pass'] for r in records) and all(r['pass_'] for r in comparisons) else 'failure',development_only=True,cases=len(records),passed=sum(r['pass'] for r in records),failed=[r['case']['id'] for r in records if not r['pass']],actual_endpoint_comparisons=comparisons,plan_sha256=digest(a.out/'plan.json'),source_sha256=runtime_source,binary_sha256=digest(binary))
    (a.out/'summary.json').write_text(json.dumps(final,indent=2)+'\n');print(json.dumps({k:v for k,v in final.items() if k!='actual_endpoint_comparisons'},indent=2))
    if final['status']!='pass':raise SystemExit(2)


if __name__=='__main__':main()
