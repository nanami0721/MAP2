#!/usr/bin/env python3
"""Separate P/R and rho/T failures plus directional cost estimates from raw pilot.

Reads flat HDF and direct source-point receipts, without another atomic solve.
Curvature/spacing estimates are empirical and cannot replace qualification.
"""
import argparse,json,math
from pathlib import Path
import h5py
import numpy as np
from sources import sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--table',type=Path,required=True);ap.add_argument('--points',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise ValueError('fresh analysis output required')
    with h5py.File(args.table) as f:
        node_bounds=np.array(f['bounds']);leaf_index=np.array(f['leaf_index']);v=np.array(f['leaf_values']);valid=np.array(f['valid_leaf'])
        x=np.array(f['logrho']);y=np.array(f['logT']);meta=json.loads(bytes(f['metadata'][...]))
    cache={tuple(float(z).hex() for z in r['point']):r for r in map(json.loads,args.points.open())}
    points=np.array([r['point'] for r in cache.values()]);source=list(cache.values());D=np.array([r['log_derivatives'] for r in source])
    true=np.array([r['logkappa'] for r in source]);maxD=np.zeros((2,2));maxRatio=np.zeros((2,2));failure_counts=np.zeros((2,2),int)
    maxM=np.zeros(2);Mfail=np.zeros(2,int);probes=0
    for node,leaf in enumerate(leaf_index):
        if leaf<0 or not valid[leaf]:continue
        xx0,xx1,yy0,yy1=node_bounds[node]
        selected=np.flatnonzero((points[:,0]>=xx0)&(points[:,0]<=xx1)&(points[:,1]>=yy0)&(points[:,1]<=yy1))
        for index in selected:
            xx,yy=points[index];a=(xx-xx0)/(xx1-xx0);b=(yy-yy0)/(yy1-yy0);corners=v[:,leaf,:]
            fitted=corners@np.array([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
            dr=((1-b)*(corners[:,1]-corners[:,0])+b*(corners[:,3]-corners[:,2]))/(xx1-xx0)
            dt=((1-a)*(corners[:,2]-corners[:,0])+a*(corners[:,3]-corners[:,1]))/(yy1-yy0)
            error=abs(np.stack((dr,dt),axis=-1)-D[index]);ratio=error/(.01*np.maximum(abs(D[index]),.1));mean=abs(np.expm1(fitted-true[index]))
            maxD=np.maximum(maxD,error);maxRatio=np.maximum(maxRatio,ratio);failure_counts+=ratio>1;maxM=np.maximum(maxM,mean);Mfail+=mean>1e-3;probes+=1
    curvature=np.zeros((2,2));spacing=np.full((2,2),np.inf)
    rootwidth=np.array([x[-1]-x[0],y[-1]-y[0]])
    for axis in (0,1):
        groups={}
        for index,point in enumerate(points):groups.setdefault(float(point[1-axis]).hex(),[]).append(index)
        for group in groups.values():
            group=sorted(group,key=lambda index:points[index,axis])
            for left,right in zip(group[:-1],group[1:]):
                step=points[right,axis]-points[left,axis]
                if step<=1e-8*rootwidth[axis]:continue  # ignore roundoff-neighbor duplicates only for slope estimation
                dl=D[left,:,axis];dr=D[right,:,axis];slope=abs(dr-dl)/step;curvature[:,axis]=np.maximum(curvature[:,axis],slope)
                minimum=np.where(dl*dr<=0,0,np.minimum(abs(dl),abs(dr)));budget=.01*np.maximum(minimum,.1)
                required=np.divide(2*budget,slope,out=np.full(2,np.inf),where=slope>0)
                spacing[:,axis]=np.minimum(spacing[:,axis],required)
    worst=np.min(spacing,axis=0);subdiv=np.maximum(1,np.ceil(rootwidth/worst)).astype(int);levels=np.ceil(np.log2(subdiv)).astype(int)
    report=dict(status='directional_pilot_cost_estimate_not_qualification',table_sha256=sha256(args.table),raw_points_sha256=sha256(args.points),
       model_identity=meta.get('identity'),mean_order=['planck','rosseland'],axis_order=['lnrho','lnT'],
       direct_points=len(source),leaf_side_probes=probes,maximum_mean_relative_error=maxM.tolist(),mean_failed_probe_count=Mfail.tolist(),
       maximum_derivative_absolute_error=maxD.tolist(),maximum_derivative_budget_ratio=maxRatio.tolist(),derivative_failed_probe_count=failure_counts.tolist(),
       observed_axis_curvature_abs_max=curvature.tolist(),estimated_max_axis_step_for_1D_secant_budget=spacing.tolist(),
       heuristic_uniform_subdivisions_per_axis=subdiv.tolist(),heuristic_isotropic_level=int(max(levels)),
       heuristic_full_isotropic_leaf_count=int(4**int(max(levels))),heuristic_directional_tensor_leaf_count=int(np.prod(subdiv)),
       estimate_conditions='Observed diagonal curvature only; crossing zero uses absolute1e-3 budget; h<=2*budget/curvature for1Dsecant endpoints. Mixed curvature/seams still require actual tests.')
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
