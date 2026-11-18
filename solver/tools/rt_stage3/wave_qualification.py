#!/usr/bin/env python3
"""Compare actual endpoint Fourier coefficients with the frozen linear model.

The off control uses the same initial state. Its reference is a mode superposition,
so an instantaneous radiation-on/off density-amplitude ratio is not a damping rate.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0, str(ROOT/'scripts'))
from radiation_fluid_metrics import h5py, np, checked_shards, block_slice
from wave_estimate import symbol, SIGMA, PI, get_reference


def endpoint_density(run,initial=False):
    events = [(json.loads(p.read_text()), p.parent) for p in run.glob('event_*/manifest.json')]
    m,folder = (min if initial else max)(events, key=lambda pair:pair[0]['clock']['time'])
    c = m['config'];shape = np.array(c['global_shape']);block = np.array(c['block_shape'])
    density = np.full(tuple(shape[::-1]), np.nan);coverage = np.zeros_like(density,dtype=int)
    for path in checked_shards(folder,m):
        with h5py.File(path) as f:
            for i,bid in enumerate(f['block_ids'][:]):
                sl=block_slice(bid,shape,block);density[sl]=f['U'][i,0];coverage[sl]+=1
    if np.any(coverage!=1) or not np.isfinite(density).all():
        raise ValueError('actual wave endpoint density ownership invalid')
    return density,c,m['clock']['time']


def reference(c,case,eos_table,opacity_table=None):
    rho=case['unit_density']*case['rho_solver'];T=case['T_K'];L=case['unit_length'];N=case['shape'][0]
    if case['EOS']=='ideal_gas':
        R=1.380649e-16/(.6*1.6735575e-24);p=rho*R*T;cv=R/(2/3)
        e=dict(p=p,cv=cv,e_rho=0.,p_rho=R*T,p_T=rho*R,cs2=(5/3)*R*T)
    else:
        eos=get_reference(eos_table,hashlib.sha256(eos_table.read_bytes()).hexdigest())
        e={k:float(v[0]) for k,v in eos._evaluate(np.array([rho]),np.array([math.log(T)])).items()}
    B=SIGMA/PI*T**4;C=rho*e['cv'];A=(e['p']-rho*rho*e['e_rho'])/(C*T)
    magnetic=case['physics']=='ideal_mhd';va2=(case['background_B_solver'][1]*case['unit_velocity'])**2 if magnetic else 0.
    speed=math.sqrt(e['cs2']+va2);diagonal=case.get("wave_direction")=="diagonal";ik=2j*PI/L*(math.sqrt(2) if diagonal else 1)
    opacity=case['opacity'];kappa=case['opacity_parameters']['kappa_ref']
    if opacity.startswith('continuum_table') and case['radiation']:
        if opacity_table is None:raise ValueError('actual pinned opacity table needed for real wave reference')
        if hashlib.sha256(opacity_table.read_bytes()).hexdigest()!=c['radiation']['opacity_table_sha256']:
            raise ValueError('wave reference opacity table SHA mismatch')
        with h5py.File(opacity_table) as f:
            x,y=f['logrho'][:],f['logT'][:];X,Y=math.log(rho),math.log(T)
            i=int(np.searchsorted(x,X,side='right')-1);j=int(np.searchsorted(y,Y,side='right')-1)
            i=min(i,len(x)-2);j=min(j,len(y)-2)
            if i<0 or j<0 or X>x[-1] or Y>y[-1] or not f['valid_cell'][i,j]:
                raise ValueError('wave reference background outside valid table')
            u=(X-x[i])/(x[i+1]-x[i]);v=(Y-y[j])/(y[j+1]-y[j])
            values=f['logkappa'][0 if opacity.endswith('planck') else 1,i:i+2,j:j+2]
            kappa=math.exp((1-u)*(1-v)*values[0,0]+u*(1-v)*values[1,0]+(1-u)*v*values[0,1]+u*v*values[1,1])
    if diagonal:
        from fourier_reference import response
        lam=response(2,N,rho*kappa,[2*PI/L,2*PI/L,0]) if case['radiation'] else 0.
    else:lam=symbol(case['ndim'],N,rho*kappa) if case['radiation'] else 0.
    M=np.zeros((4 if magnetic else 3,)*2,dtype=complex)
    M[0,1]=-ik*speed;M[1,0]=-ik*e['p_rho']/speed
    M[1,2]=-ik*e['p_T']*T/(rho*speed);M[2,1]=-ik*A*speed;M[2,2]=4*B*lam/(T*C)
    if magnetic:M[1,3]=-ik*va2/speed;M[3,1]=-ik*speed
    initial=[1.,complex(*case['initial_velocity_coefficient']),complex(*case['initial_temperature_coefficient'])]
    if magnetic:initial.append(1.)
    eig,V=np.linalg.eig(M)
    return (V@(np.exp(eig*case['physical_endpoint_seconds'])*np.linalg.solve(V,np.array(initial))))[0]


def audit(case,run,eos_table,opacity_table=None):
    density,c,time=endpoint_density(run)
    expected_time=case['physical_endpoint_seconds']/(case['unit_length']/case['unit_velocity'])
    if abs(time-expected_time)>1e-12*max(expected_time,1.):raise ValueError('wave endpoint time mismatch')
    identity=c['problem_initialization']
    for key,value in [('density',case['rho_solver']),('temperature',case['T_K']),('phase',case['phase']),
                      ('wave_velocity_coefficient',case['initial_velocity_coefficient']),
                      ('wave_temperature_coefficient',case['initial_temperature_coefficient'])]:
        if identity[key]!=value:raise ValueError('wave initial identity mismatch: '+key)
    N=case['shape'][0];x=(np.arange(N)+.5)/N
    phase=x
    if case.get('wave_direction')=='diagonal':
        y=(np.arange(case['shape'][1])+.5)/case['shape'][1]
        phase=x[None,None,:]+y[None,:,None]
    measured=2*np.mean((density/case['rho_solver']-1)*np.exp(-2j*np.pi*phase))/case['density_amplitude']
    predicted_point=reference(c,case,eos_table,opacity_table)
    magnetic=case['physics']=='ideal_mhd'
    active_phase_axes=2 if case.get('wave_direction')=='diagonal' else 1
    averaging_factor=float(np.sinc(1/N)**active_phase_axes) if magnetic else 1.
    predicted=predicted_point*averaging_factor
    initial_density,initial_config,initial_time=endpoint_density(run,True)
    if initial_time!=0:raise ValueError('wave projection audit requires an actual fresh initial event')
    initial_coefficient=2*np.mean((initial_density/case['rho_solver']-1)*np.exp(-2j*np.pi*phase))/case['density_amplitude']
    gx,gw=np.polynomial.legendre.leggauss(4)
    gauss_factor=float(np.dot(.5*gw,np.cos(np.pi/N*gx))**active_phase_axes) if magnetic else 1.
    expected_initial=gauss_factor*np.exp(1j*case['phase'])
    projection_error=abs(initial_coefficient-expected_initial)
    if projection_error>1e-8:raise ValueError('actual wave initial Fourier projection does not match field representation')
    amp_error=abs(abs(measured)/abs(predicted)-1)
    phase_error=abs(float(np.angle(measured/predicted)))
    return dict(id=case['id'],N=N,opacity=case['opacity'],physics=case['physics'],ct=case['ct'],radiation=case['radiation'],
                measured_coefficient=[float(measured.real),float(measured.imag)],
                reference_coefficient=[float(predicted.real),float(predicted.imag)],
                continuous_point_reference_coefficient=[float(predicted_point.real),float(predicted_point.imag)],
                point_amplitude_relative_error=abs(abs(measured)/abs(predicted_point)-1),
                point_phase_absolute_error_rad=abs(float(np.angle(measured/predicted_point))),
                field_representation="Gauss cell averages" if magnetic else "cell-center point initialization",
                exact_cell_average_fourier_factor=averaging_factor,initial_fourier_coefficient=[float(initial_coefficient.real),float(initial_coefficient.imag)],
                initial_projection_error=projection_error,gauss_initial_fourier_factor=gauss_factor,
                face_to_cell_magnetic_projection_relative_error=(math.cos(math.pi/N)/float(np.sinc(1/N))-1) if magnetic and active_phase_axes==2 else 0.,
                amplitude_relative_error=amp_error,phase_absolute_error_rad=phase_error,
                actual_rho_min=float(np.min(density)),actual_rho_max=float(np.max(density)),
                source_sha256=json.loads((run/'run_summary.json').read_text())['source_sha256'],
                finest_gate_pass=(amp_error<=.01 and phase_error<=.01) if N==(64 if case.get('wave_direction')=='diagonal' else 128) else None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--runs',type=Path,required=True,help='JSON array with id/run records');p.add_argument('--group',default='coupled_plane_waves');p.add_argument('--require-complete',action='store_true')
    p.add_argument('--eos-table',type=Path,required=True);p.add_argument('--opacity-table',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();group=next(g for g in json.loads(a.plan.read_text())['groups'] if g['id']==a.group)
    cases={c['id']:c for c in group['cases']};rows=[audit(cases[r['id']],Path(r['run']),a.eos_table,a.opacity_table) for r in json.loads(a.runs.read_text())]
    ladders=[]
    for key in sorted(set((r['physics'],str(r['ct']),r['opacity'],r['radiation']) for r in rows)):
        subset=sorted([r for r in rows if (r['physics'],str(r['ct']),r['opacity'],r['radiation'])==key],key=lambda r:r['N'])
        complete=[r['N'] for r in subset]==([16,32,64] if a.group=='oblique_medium_coupling' else [32,64,128])
        decreasing={k:all(y[k]<x[k] for x,y in zip(subset,subset[1:])) for k in ['amplitude_relative_error','phase_absolute_error_rad']}
        ladders.append(dict(key=list(key),complete=complete,decreasing=decreasing,finest_pass=subset[-1]['finest_gate_pass']))
    present=[r['id'] for r in rows];expected=set(cases)
    complete=len(present)==len(expected) and set(present)==expected
    numerical=bool(ladders) and all(r['complete'] and all(r['decreasing'].values()) and r['finest_pass'] for r in ladders)
    result=dict(status='development_evidence_not_final_freeze',rows=rows,ladders=ladders,complete_frozen_matrix=complete,missing_cases=sorted(expected-set(present)),numerical_gates_pass=numerical,
                off_control_interpretation='same initial state evolves as a mode superposition; compare each run with its own matrix reference, not instantaneous on/off amplitude ratio')
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(ladders,indent=2))
    if a.require_complete and not (complete and numerical):raise SystemExit(2)


if __name__=='__main__':main()
