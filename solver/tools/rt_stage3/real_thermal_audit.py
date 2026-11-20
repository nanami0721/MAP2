#!/usr/bin/env python3
"""Independent D1 variable-opacity/solar-EOS semidiscrete thermal reference.

Scalar directed streaming and explicit half-cell faces; potential coefficient
EOS and opacity coefficient readers are independent of the native kernels.
No native solver or offline spectrum/state generator is invoked.
"""
import argparse
import math
import os
from pathlib import Path
import sys
import json
from final_qualification import ROOT,read,write,sha,source_sha,input_config,canonical,GROUP_HASHES,checked_pin
from wave_flow_campaign import pin
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from free_energy_reference import get_reference
from opacity_reference import OpacityReference
from thermal_audit import quadrature,weights,SIGMA,PI


def operator(B,bath,chi,h):
    N=len(B);mu,w=quadrature();I=np.empty((len(mu),N));face=np.empty((len(mu),N+1))
    for q,m in enumerate(mu):
        direction=1 if m>0 else -1;order=range(N) if direction>0 else range(N-1,-1,-1)
        incoming=bath;upB=None;upchi=None
        for i in order:
            distance=h/(2*abs(m)) if upB is None else h/abs(m)
            b0=B[i] if upB is None else upB;c0=chi[i] if upchi is None else upchi
            a,u,d=weights(.5*(c0+chi[i])*distance);I[q,i]=a*incoming+u*b0+d*B[i]
            incoming=I[q,i];upB=B[i];upchi=chi[i]
        for f in range(N+1):
            if (direction>0 and f==0) or (direction<0 and f==N):face[q,f]=bath;continue
            i=f-1 if direction>0 else f;j=i+direction
            targetB=.5*(B[i]+B[j]) if 0<=j<N else B[i]
            targetchi=.5*(chi[i]+chi[j]) if 0<=j<N else chi[i]
            a,u,d=weights(.5*(chi[i]+targetchi)*h/(2*abs(m)))
            face[q,f]=a*I[q,i]+u*B[i]+d*targetB
    J=np.dot(w,I)/(4*PI);F=np.dot(w*mu,face)
    Qabs=4*PI*chi*(J-B);Qface=-np.diff(F)/h;mix=np.exp(-(chi*h/.1)**2)
    Q=mix*Qabs+(-np.expm1(-(chi*h/.1)**2))*Qface
    if not all(np.isfinite(a).all() for a in [I,face,Q]):raise ValueError('nonfinite independent thermal operator')
    return Q


def inverse_T(eos,rho,energy,guess):
    # NumPy longdouble is used for inverse iteration and RK4 accumulation;
    # extra precision is platform-dependent (it can equal float64). The report
    # records actual dtype bits/epsilon; coefficients and EOS energy zero stay fixed.
    rho=np.full(len(energy),rho,dtype=np.longdouble);target=np.asarray(energy,dtype=np.longdouble)/rho
    y=np.full(len(target),np.log(np.longdouble(guess)),dtype=np.longdouble)
    for _ in range(24):
        q=eos._evaluate(rho,y);residual=q['e']-target
        if np.max(abs(residual)/target)<2e-14:return np.asarray(q['T'],dtype=float)
        step=residual/(q['cv']*q['T']);y-=step
        if not np.isfinite(y).all():raise ValueError('nonfinite independent thermal inverse')
    raise ValueError('independent thermal inverse did not converge')


def reference(case,eos,opacity,steps):
    rho=case['rho_cgs'];N=case['shape'][0];h=case['domain_cm']/N;T0=case['T_initial_K'];mean=case['mean']
    energy=np.full(N,rho*eos._evaluate(np.array([rho]),np.log(np.array([T0])))['e'][0],dtype=np.longdouble)
    bath=SIGMA/PI*case['T_bath_K']**4;dt=np.longdouble(case['physical_endpoint_seconds'])/steps
    def rhs(value):
        T=inverse_T(eos,rho,value,T0);chi=opacity.evaluate(rho,T,mean)['chi'];B=SIGMA/PI*T**4
        return np.asarray(operator(B,bath,chi,h),dtype=np.longdouble)
    for _ in range(steps):
        a=rhs(energy);b=rhs(energy+.5*dt*a);c=rhs(energy+.5*dt*b);d=rhs(energy+dt*c)
        energy+=dt*(a+2*b+2*c+d)/6
    return inverse_T(eos,rho,energy,T0)


def physical_key(case,dataids):
    # dt is intentionally absent: all three time steps share the same ODE.
    return (case['rho_cgs'],tuple(case['shape']),case['domain_cm'],case['T_initial_K'],
            case['T_bath_K'],case['physical_endpoint_seconds'],case['mean'],tuple(sorted(dataids.items())))


def run_records(records,cases):
    expected={c['id'] for c in cases}
    if len(records)!=6 or len({r['id'] for r in records})!=len(records):
        raise ValueError('duplicate or incomplete six-run identities')
    result={r['id']:r for r in records}
    if set(result)!=expected:raise ValueError('complete six-case real EOS thermal matrix required')
    if len({str(Path(r['run']).resolve()) for r in records})!=6:raise ValueError('six runs reuse output directory')
    return result


def positive_array(value,N,label):
    a=np.asarray(value)
    if a.shape!=(N,) or not np.isfinite(a).all() or np.any(a<=0):
        raise ValueError('invalid finite/positive/shape '+label)
    return a


def run_identity(case,row,expected_source,eos,opacity,eos_path,opacity_path):
    inp=checked_pin(row['input']);run=Path(row['run']).resolve();summary=read(run/'run_summary.json')
    cfg=summary['config'];rad=cfg['radiation'];given=input_config(inp)
    if summary['input_sha256']!=sha(inp) or summary['source_sha256']!=expected_source or summary['build']['source_sha256']!=expected_source:
        raise ValueError('real thermal input/source identity mismatch')
    argv=summary['command'];binary=Path(argv[0])
    binary=(binary if binary.is_absolute() else ROOT/binary).resolve()
    for flag,expected in [('--input',inp.resolve()),('--run-dir',run)]:
        if argv.count(flag)!=1:raise ValueError('native command input/run identity missing')
        path=Path(argv[argv.index(flag)+1]);path=path if path.is_absolute() else ROOT/path
        if path.resolve()!=expected:raise ValueError('native command input/run location mismatch')
    receipt=binary.parent/'build_parameters.json';build=read(receipt)
    if (summary['binary_sha256']!=sha(binary) or build['binary_sha256']!=sha(binary) or
        build['source_sha256']!=expected_source or (build['ndim'],build['ncomp'])!=(1,1)):
        raise ValueError('real thermal native binary/build identity mismatch')
    identities=dict(eos_table_sha256=sha(eos_path),opacity_table_sha256=sha(opacity_path),
                    opacity_model_sha256=opacity.metadata['identity']['continuum_model_sha256'])
    if (opacity.metadata['identity']['eos_table_sha256']!=identities['eos_table_sha256'] or
        cfg['eos_table_sha256']!=identities['eos_table_sha256'] or
        given.get('eos_table_sha256')!=identities['eos_table_sha256']):raise ValueError('real thermal EOS SHA mismatch')
    for key in ['opacity_table_sha256','opacity_model_sha256']:
        if rad.get(key)!=identities[key] or given.get(key)!=identities[key]:raise ValueError('real thermal opacity/model identity mismatch')
    for key in ['atomic_sha256','abundance_sha256','energy_zero']:
        if cfg['eos_'+key]!=eos.meta['identity'][key]:raise ValueError('real thermal physical EOS identity mismatch')
    if (cfg['ndim'],cfg['ncomp'])!=(1,1) or cfg['global_shape']!=[case['shape'][0],1,1] or cfg['block_shape']!=[case['block_shape'][0],1,1]:
        raise ValueError('real thermal actual geometry mismatch')
    for key,expected in [('eos','solar_free_energy_table'),('physics','euler'),('problem','radiation_thermal')]:
        if cfg[key]!=expected or given.get(key)!=expected:raise ValueError('real thermal physical family mismatch')
    for key,expected in [('opacity_mean',case['mean']),('mode','thermal_only'),('boundary','fixed_blackbody'),('quadrature',case['quadrature'])]:
        if rad.get(key)!=expected:raise ValueError('real thermal radiation/mean identity mismatch')
    if given.get('opacity_mean')!=case['mean'] or given.get('radiation_audit')!='stages':raise ValueError('real thermal input mean/raw audit mismatch')
    def close(value,expected,label):
        if not math.isfinite(value) or abs(value/expected-1)>1e-12:raise ValueError('real thermal '+label+' mismatch')
    close(cfg['unit_density']*rad['initial_density'],case['rho_cgs'],'initial density')
    close(float(given['unit_density'])*float(given['radiation_density']),case['rho_cgs'],'input density')
    close((cfg['bounds'][1]-cfg['bounds'][0])*cfg['unit_length'],case['domain_cm'],'domain')
    if cfg['packs_per_rank']!=case['packs'] or int(given['radiation_batch'])!=case['batch']:raise ValueError('real thermal frozen packs/batch mismatch')
    close(float(given['radiation_fixed_dt'])*float(given['unit_length'])/float(given['unit_velocity']),case['fixed_dt_seconds'],'input fixed step')
    close(float(given['t_end'])*float(given['unit_length'])/float(given['unit_velocity']),case['physical_endpoint_seconds'],'input endpoint')
    close(rad['initial_temperature'],case['T_initial_K'],'initial temperature')
    close(rad['boundary_temperature'],case['T_bath_K'],'bath temperature')
    close(summary['time']*cfg['unit_length']/cfg['unit_velocity'],case['physical_endpoint_seconds'],'endpoint')
    close(rad['fixed_dt']*cfg['unit_length']/cfg['unit_velocity'],case['fixed_dt_seconds'],'fixed step')
    if rad['wave_mode']!=0 or cfg['perturb_amplitude']!=0 or any(cfg['velocity'][:cfg['ncomp']]):raise ValueError('real thermal uniform stationary initialization changed')
    steps=[json.loads(x) for x in (run/'radiation_steps.jsonl').read_text().splitlines()]
    count=round(case['physical_endpoint_seconds']/case['fixed_dt_seconds'])
    if (len(steps)!=count or summary['nstep']!=count or summary['new_accepted_steps']!=count or
        summary['retry_count']!=0 or summary['rejected_attempts']!=0):raise ValueError('real thermal actual step/retry count mismatch')
    for index,book in enumerate(steps):
        close(book['dt_seconds'],case['fixed_dt_seconds'],'actual dt')
        close(book['time_end']*cfg['unit_length']/cfg['unit_velocity'],(index+1)*case['fixed_dt_seconds'],'step endpoint')
        if (book['step']!=index+1 or book['attempt']!=0 or len(book['stages'])!=2 or
            [stage['stage'] for stage in book['stages']]!=[0,1] or
            any(stage['attempt']!=0 or stage['state_version']!=index for stage in book['stages'])):
            raise ValueError('real thermal step/stage attempt identity mismatch')
    pins=[pin(inp),pin(binary),pin(receipt),*[pin(p) for p in sorted(run.rglob('*')) if p.is_file()]]
    return summary,pins,identities


def endpoint_temperature(run,summary,eos_path,N):
    # Full raw ownership/shard checks; no uninitialized slices or broadcasting.
    from nd_metrics import assemble,events,set_table_override
    set_table_override(eos_path)
    p=max(events(run),key=lambda p:read(p)['clock']['time']);meta=read(p)
    for key in ['source_sha256','binary_sha256','input_sha256','config']:
        if meta[key]!=summary[key]:raise ValueError('thermal endpoint raw/summary identity mismatch')
    if meta['clock']['time']!=summary['time'] or meta['clock']['nstep']!=summary['nstep']:
        raise ValueError('thermal endpoint clock mismatch')
    raw=assemble(p)['radiation_diagnostics'][0]
    if raw.shape!=(1,1,N):raise ValueError('thermal endpoint actual T shape mismatch')
    return positive_array(raw[0,0],N,'actual T')


def qualify(plan,runs,eos_table,opacity_table,output,reference_steps=8192,expected_source=None):
    if output.exists():raise FileExistsError('retain previous thermal report; choose fresh output')
    expected_source=expected_source or source_sha(ROOT)
    if source_sha(ROOT)!=expected_source:raise ValueError('current source differs from expected final source')
    if reference_steps<4 or reference_steps%2:raise ValueError('paired RK4 reference refinement needs an even step count')
    group=next(g for g in read(plan)['groups'] if g['id']=='real_EOS_thermal')
    if canonical(group)!=GROUP_HASHES['real_EOS_thermal']:raise ValueError('frozen real thermal cases/three dt changed')
    records=run_records(read(runs),group['cases'])
    eos=get_reference(eos_table,sha(eos_table));opacity=OpacityReference(opacity_table,sha(opacity_table));refs={};rows=[]
    pins=[pin(plan),pin(runs),pin(eos_table),pin(opacity_table)]
    for case in group['cases']:
        row=records[case['id']];summary,rawpins,ids=run_identity(case,row,expected_source,eos,opacity,eos_table,opacity_table);pins+=rawpins
        key=physical_key(case,ids);N=case['shape'][0]
        if key not in refs:
            coarse=positive_array(reference(case,eos,opacity,reference_steps//2),N,'coarse reference T')
            fine=positive_array(reference(case,eos,opacity,reference_steps),N,'fine reference T')
            refs[key]=(fine,float(np.max(abs(fine-coarse))))
        expected,uncertainty=refs[key];T=positive_array(endpoint_temperature(Path(row['run']),summary,eos_table,N),N,'actual T')
        error=float(np.mean(abs(T-expected)))
        if not math.isfinite(error) or not math.isfinite(uncertainty):raise ValueError('nonfinite real thermal reference error')
        rows.append(dict(id=case['id'],mean=case['mean'],fixed_dt_seconds=case['fixed_dt_seconds'],error_T_L1_K=error,
            reference_refinement_K=uncertainty,reference_steps=reference_steps,physical_reference_key=list(key),
            input=row['input'],run=str(Path(row['run']).resolve()),source_sha256=expected_source,binary_sha256=summary['binary_sha256'],data_identities=ids))
    orders={};passed=True
    for mean in ['planck','rosseland']:
        selected=sorted((r for r in rows if r['mean']==mean),key=lambda r:-r['fixed_dt_seconds'])
        if [r['fixed_dt_seconds'] for r in selected]!=[.01,.005,.0025]:raise ValueError('frozen three-dt ladder changed')
        errors=[r['error_T_L1_K'] for r in selected];uncertainty=max(r['reference_refinement_K'] for r in selected)
        resolved=all(e>4*max(uncertainty,1e-12) for e in errors)
        measured=[math.log(x,2)-math.log(y,2) if x>0 and y>0 else None for x,y in zip(errors,errors[1:])]
        ok=resolved and all(o is not None and math.isfinite(o) and o>=1.8 for o in measured)
        orders[mean]=dict(orders=measured,resolved=resolved,pass_=ok);passed &=ok
    for p in pins:checked_pin(p)
    if source_sha(ROOT)!=expected_source:raise ValueError('source changed during independent thermal reference')
    report=dict(status='pass' if passed else 'unresolved_or_failed',source_sha256=expected_source,
        reference='independent variable-chi scalar SC/faces + coefficient EOS/opacity + NumPy longdouble RK4 accumulation (platform precision recorded)',
        reference_arithmetic=dict(requested_dtype='numpy.longdouble',dtype_name=np.dtype(np.longdouble).name,
            bits=int(np.finfo(np.longdouble).bits),epsilon=float(np.finfo(np.longdouble).eps),
            float64_bits=int(np.finfo(np.float64).bits),float64_epsilon=float(np.finfo(np.float64).eps),
            extra_precision_over_float64=bool(np.finfo(np.longdouble).eps<np.finfo(np.float64).eps),
            scope='inverse-iteration and RK4 accumulator dtype; transport arrays and returned temperatures use float64; no extra precision implied by the dtype name'),
        eos_sha256=sha(eos_table),opacity_sha256=sha(opacity_table),rows=rows,orders=orders,raw_receipts=pins)
    write(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--eos-table',type=Path,required=True);p.add_argument('--opacity-table',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference-steps',type=int,default=8192);p.add_argument('--expected-source');a=p.parse_args()
    try:report=qualify(**vars(a))
    except Exception as error:print(json.dumps(dict(status='fail',error=str(error))));raise SystemExit(2)
    print(json.dumps(report,allow_nan=False))
    if report['status']!='pass':raise SystemExit(2)


if __name__=='__main__':main()
