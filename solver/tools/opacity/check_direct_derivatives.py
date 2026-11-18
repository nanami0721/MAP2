#!/usr/bin/env python3
"""Validate analytic mean derivatives against the retained finite h/h2 path.

Uses fixed cases/seed; records all state/source applicability, KKT residuals,
response-step changes and spectral-order derivative changes. No table masking.
"""
import argparse,json,time,gc
from pathlib import Path
import numpy as np
from continuum import Continuum
from direct_derivatives import DerivativeSpectrum
from pilot import eos_intersection
from continuum import SOLVER
from sources import sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--cases',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise ValueError('fresh derivative validation output required')
    cases=json.loads(args.cases.read_text());m=Continuum(args.sources);rows=[];start=time.perf_counter()
    h=1e-4
    def logged_means(rho,T):
        z=m.means(rho,T,4);return np.log([z['planck'],z['rosseland']])
    for index,case in enumerate(cases['states']):
        rho,T=case['rho'],case['T'];q=m.equilibrium(rho,T)
        spectrum=DerivativeSpectrum(m,T,4);a=spectrum.means_and_derivatives(rho,q,2e-5)
        refined_response=spectrum.means_and_derivatives(rho,q,1e-5)
        value=spectrum.means(rho,q)
        density_values={}
        for offset in (-1.,1.,-.5,.5):
            rr=rho*np.exp(offset*h);qq=m.equilibrium(rr,T);z=spectrum.means(rr,qq,with_uv_envelope=False)
            density_values[offset]=np.log([z['planck'],z['rosseland']])
        dr=(density_values[1]-density_values[-1])/(2*h)
        dr2=(density_values[.5]-density_values[-.5])/h
        del spectrum;gc.collect()
        lower=DerivativeSpectrum(m,T,2);coarse=lower.means_and_derivatives(rho,q,2e-5)
        del lower;gc.collect()
        temp_values={offset:logged_means(rho,T*np.exp(offset*h)) for offset in (-1.,1.,-.5,.5)}
        dt=(temp_values[1]-temp_values[-1])/(2*h);dt2=(temp_values[.5]-temp_values[-.5])/h
        finite=np.stack((dr2,dt2),axis=-1);finite_coarse=np.stack((dr,dt),axis=-1)
        analytic=np.array(a['log_derivatives']);budget=.01*np.maximum(abs(finite),.1)
        difference=abs(analytic-finite);response_change=abs(analytic-np.array(refined_response['log_derivatives']))
        spectral_change=abs(analytic-np.array(coarse['log_derivatives']))
        finite_change=abs(finite-finite_coarse)
        # Reference certification is ten times tighter than final table budgets.
        reference_budget=np.maximum(1e-5,.001*np.abs(finite))
        okay=bool(np.all(difference<=reference_budget) and np.all(response_change<=reference_budget)
                  and np.all(spectral_change<=reference_budget) and np.all(finite_change<=reference_budget))
        row=dict(index=index,case=case,EOS_valid=eos_intersection(rho,T,SOLVER/'data/eos/generated/solar-potential-v3.h5'),
                 UV_envelope=value['UV_envelope'],analytic=a,finite_log_derivatives=finite.tolist(),
                 analytic_finite_absolute_difference=difference.tolist(),finite_h_halving_change=finite_change.tolist(),
                 response_h_halving_change=response_change.tolist(),spectral_order2_4_derivative_change=spectral_change.tolist(),
                 reference_budget=reference_budget.tolist(),frozen_table_budget=budget.tolist(),passed=okay)
        rows.append(row)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(dict(status='direct_derivative_validation_running',
            seed=cases['seed'],case_sha256=sha256(args.cases),script_sha256=sha256(__file__),
            derivative_helper_sha256=sha256(Path(__file__).with_name('direct_derivatives.py')),
            elapsed_seconds=time.perf_counter()-start,rows=rows),indent=2,allow_nan=False)+'\n')
        print(index,rho,T,'passed',okay,'maxDdiff',float(np.max(difference)),flush=True)
    result=json.loads(args.output.read_text());result['status']='direct_derivative_validation_passed' if all(r['passed'] for r in rows) else 'direct_derivative_validation_failed'
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
