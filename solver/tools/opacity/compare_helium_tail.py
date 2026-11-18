#!/usr/bin/env python3
"""Quantify HeI n6..10 shell model against the actual NORAD LS shapes.

Diagnostic uses the SAME frozen shell populations and threshold; statistical
allocation spin*(2L+1)/(4n²) sums to one. Missing NORAD L>=8 channels use the
corresponding hydrogenic nl shape and are explicitly counted. This is not a
claim of independently known nonideal fine-structure populations or of an
atomic error bound for n11..40.
"""
import argparse,json
from pathlib import Path
from continuum import Continuum


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise ValueError('choose fresh diagnostic output')
    m=Continuum(args.sources);rows=[]
    for rho in (1e-14,1e-8,1e-5):
        for T in (4000.,6000.,8000.,10080.):
            q=m.equilibrium(rho,T);a=m.means(rho,T,4,q=q);b=m.means(rho,T,4,q=q,he_tail_reference=True)
            rows.append(dict(rho=rho,T=T,base=a,LS_shape_reference=b,
                relative_mean_change={k:b[k]/a[k]-1 for k in ('planck','rosseland')},
                HeI_component_planck_change=b['component_planck']['HeI_bf']/a['component_planck']['HeI_bf']-1))
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(dict(status='pilot_shape_sensitivity_not_atomic_error_bound',
                missing_L_ge_8_statistical_fraction={str(n):max(0,1-64/n**2) for n in range(6,11)},rows=rows),indent=2)+'\n')
            print(rho,T,rows[-1]['relative_mean_change'],flush=True)


if __name__=='__main__':main()
