#!/usr/bin/env python3
"""Development profile restriction audit for frozen coupled flow/shock inputs."""
import argparse,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
from nd_metrics import assemble,events
from free_energy_reference import get_reference
import numpy as np


def load_profile(run,receipt=None):
    manifests=events(run);a=assemble(max(manifests,key=lambda p:json.loads(Path(p).read_text())['clock']['time']))
    if receipt is not None and json.load(open(Path(run)/'run_summary.json'))['input_sha256']!=receipt['sha256']:raise ValueError('flow case/input receipt identity mismatch')
    c=a['metadata']['config'];V=c['ncomp'];names=['rho']+['mom_'+x for x in 'xyz'[:V]]+['energy']
    values=a['U'][:2+V].mean(axis=(1,2))
    if c['physics']=='ideal_mhd':
        names+=['B_'+x for x in 'xyz'[:V]];values=np.concatenate([values,a['B'].mean(axis=(1,2))])
    return names,values,a


def scales(case,eos_table):
    left=case['left_state'] if case['family']=='controlled_shock' else dict(rho_solver=1.,T_K=case['T_uniform_K'],vx_solver=case['velocity_x'])
    rho=left['rho_solver'];T=left['T_K'];unitv=case['unit_velocity'];B=abs(case['magnetic_y']);V=case['ncomp']
    if case['EOS']=='ideal_gas':
        R=1.380649e-16/(case['mu']*1.6735575e-24);p=rho*R*T/unitv**2;thermal=p/(5/3-1);cs2=(5/3)*p/rho
    else:
        eos=get_reference(eos_table,hashlib.sha256(eos_table.read_bytes()).hexdigest());q=eos._evaluate(np.array([rho*case['unit_density']]),np.array([math.log(T)]))
        p=float(q['p'][0])/(case['unit_density']*unitv**2);thermal=rho*float(q['e'][0])/unitv**2;cs2=float(q['cs2'][0])/unitv**2
    E=thermal+.5*rho*left['vx_solver']**2+.5*B**2;speed=math.sqrt(cs2+B**2/rho)
    result=[rho]+[rho*speed]*V+[E]
    if case['physics']=='ideal_mhd':result+=[B]*V
    return np.array(result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--eos-table',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--comparison-reference-runs',type=Path);p.add_argument('--time-refined-runs',type=Path);p.add_argument('--require-gates',action='store_true');p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    group=next(g for g in json.loads(a.plan.read_text())['groups'] if g['id']=='coupled_euler_mhd');cases={c['id']:c for c in group['cases']};runs=json.loads(a.runs.read_text());rows=[];ladders=[]
    lookup={(r['base_case'],r['radiation'],r['N']):r for r in runs if r.get('exit_code',0)==0 and not r.get('time_refinement',False)}
    if len(lookup)!=sum(r.get('exit_code',0)==0 and not r.get('time_refinement',False) for r in runs):raise ValueError('duplicate successful flow case/resolution records')
    comparison={(r['base_case'],r['radiation'],r['N']):r for r in json.load(open(a.comparison_reference_runs))} if a.comparison_reference_runs else {}
    refined={(r['base_case'],r['radiation'],r['N']):r for r in json.load(open(a.time_refined_runs))} if a.time_refined_runs else {}
    temporal=[]
    for base in sorted(set(r['base_case'] for r in runs)):
      case=cases[base];Nref=256 if case['family']=='controlled_shock' else 128;scale=scales(case,a.eos_table)
      for rad in [True,False]:
        if (base,rad,Nref) not in lookup:continue
        ref_record=comparison.get((base,rad,Nref),lookup[base,rad,Nref]);names,ref,ar=load_profile(ref_record['run'],ref_record);refvar=np.mean(abs(ref-ref.mean(axis=1,keepdims=True)),axis=1);uniform=refvar<=1e-12*scale
        spatial=[]
        for N in [16,32,64]:
          if (base,rad,N) not in lookup:continue
          record=lookup[base,rad,N];_,values,av=load_profile(record['run'],record);restricted=ref.reshape(len(names),N,Nref//N).mean(axis=2)
          L1=np.mean(abs(values-restricted),axis=1);denom=np.where(uniform,scale,refvar)
          error=np.divide(L1,denom,out=np.zeros_like(L1),where=denom>0)
          fields={name:dict(absolute_L1=float(L1[k]),characteristic_scale=float(scale[k]),reference_variation=float(refvar[k]),uniform_reference=bool(uniform[k]),normalized_L1=float(error[k]),uniform_12eps_pass=bool(L1[k]<=12*np.finfo(float).eps*scale[k]) if uniform[k] else None) for k,name in enumerate(names)}
          sign_pass=None
          if rad and case['family'] in ['heated_flow','cooled_flow']:
              summary=json.load(open(Path(record['run'])/'run_summary.json'));book=[json.loads(x) for x in (Path(record['run'])/'radiation_steps.jsonl').read_text().splitlines()]
              config=summary['config'];energy_unit=config['unit_density']*config['unit_velocity']**2*config['unit_length']**config['ndim'];net=sum(r['gas_delta_cgs']+r['fluid_boundary_integral_solver']*energy_unit for r in book);source=sum(r['source_integral_cgs'] for r in book);sign=1 if case['family']=='heated_flow' else -1;sign_pass=bool(sign*net>0 and sign*source>0)
          spatial.append((N,error));rows.append(dict(id=record['id'],base_case=base,family=case['family'],N=N,radiation=rad,reference_N=Nref,fields=fields,heating_sign_pass=sign_pass,reference_kind='same production algorithm refined numerical reference',source_sha256=json.load(open(Path(record['run'])/'run_summary.json'))['source_sha256']))
        if len(spatial)==3:
          decreasing={name:bool(all(spatial[j+1][1][k]<spatial[j][1][k] for j in range(2))) if not uniform[k] else None for k,name in enumerate(names)}
          time_pass=None
          if (base,rad,Nref) in refined:
              fine_record=refined[base,rad,Nref];_,finer,at=load_profile(fine_record['run'],fine_record)
              diff=np.mean(abs((finer-ref).reshape(len(names),64,Nref//64).mean(axis=2)),axis=1)
              coarse=load_profile(lookup[base,rad,64]['run'],lookup[base,rad,64])[1]
              spatial_error=np.mean(abs(coarse-ref.reshape(len(names),64,Nref//64).mean(axis=2)),axis=1)
              fields={name:dict(restricted_time_difference_L1=float(diff[k]),N64_spatial_difference_L1=float(spatial_error[k]),budget=float(.25*spatial_error[k]),uniform_reference=bool(uniform[k]),pass_=bool(diff[k]<=.25*spatial_error[k]) if not uniform[k] else bool(diff[k]<=12*np.finfo(float).eps*scale[k])) for k,name in enumerate(names)}
              time_pass=all(v['pass_'] for v in fields.values());temporal.append(dict(base_case=base,radiation=rad,comparison_reference_run=ref_record['run'],time_refined_run=fine_record['run'],fields=fields,all_fields_pass=time_pass))
          ladders.append(dict(base_case=base,family=case['family'],radiation=rad,decreasing=decreasing,all_nonuniform_decrease=all(v is None or v for v in decreasing.values()),time_reference_budget_pass=time_pass))
    present={(r['base_case'],r['radiation']) for r in ladders};expected={(c['id'],rad) for c in group['cases'] for rad in [False,True]}
    complete=present==expected
    result=dict(status='development_profiles_and_time_budget' if refined else 'development_profiles_before_time_reference',rows=rows,ladders=ladders,time_refinement=temporal,complete_frozen_matrix=complete,missing_ladders=[list(x) for x in sorted(expected-present)],numerical_gates_pass=bool(temporal) and all(r['all_nonuniform_decrease'] and r['time_reference_budget_pass'] for r in ladders) and all(v['uniform_12eps_pass'] is not False for r in rows for v in r['fields'].values()) and all(r['heating_sign_pass'] is not False for r in rows))
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(ladders,indent=2))
    if (a.require_gates and not result['numerical_gates_pass']) or (a.require_complete and not complete):raise SystemExit(2)


if __name__=='__main__':main()
