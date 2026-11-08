#!/usr/bin/env python3
"""Generate masked LTE tables from approved data; retain every mask reason."""
import argparse,copy,hashlib,json,math,pathlib,time
from chemistry import Mixture
from thermodynamics import direct_thermo,nuclei_number,source_knots,relative_sensitivity,validity_reasons

p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
a=p.parse_args();start=time.monotonic()
raw=pathlib.Path(a.data).read_bytes();manifest=json.loads(pathlib.Path(a.manifest).read_text())
if manifest['data_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('data identity mismatch')
if manifest['status']!='parent_approved_for_formal_generation':raise ValueError('data review not approved')
model=Mixture(a.data);variants={}
for name,item in manifest['sensitivity_data'].items():
    path=pathlib.Path(item['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('sensitivity data identity')
    variants[name]=Mixture(path)
for label,factor in [('molecular_partition_low',.01),('molecular_partition_high',100)]:
    m=copy.deepcopy(model)
    for name in ['H2','H2plus']:
        m.data[name]['partition']['low_extension_excited_factor']=factor
        m.data[name]['partition']['high_extension_partition_factor']=factor
    variants[label]=m
nr,nt=manifest['shape'];logrho=[math.log(10)*(-18+14*i/(nr-1)) for i in range(nr)]
logT=[math.log(1500)+(math.log(1e7)-math.log(1500))*j/(nt-1) for j in range(nt)]
logT=sorted(set(logT+[math.log(T) for T in source_knots(model) if 1500<T<1e7]))
if 'logrho_axis' in manifest:logrho=manifest['logrho_axis']
if 'logT_axis' in manifest:logT=manifest['logT_axis']
nr,nt=len(logrho),len(logT);fields=[];mask=[];records=[];reasons_count={};maxit=0
for i,lr in enumerate(logrho):
    r=math.exp(lr)
    for j,lt in enumerate(logT):
        T=math.exp(lt)
        try:
            q=direct_thermo(model,r,T);reasons=validity_reasons(q,T,manifest);sens={}
            # Applicability failures cannot be repaired by small interpolation
            # errors. Still preserve their p/e/ne values, but skip costly
            # sensitivity calculations once they are already invalid.
            if not reasons:
                nuclei=nuclei_number(model,r)
                for name,other in variants.items():
                    v=direct_thermo(other,r,T);errors=relative_sensitivity(q,v,nuclei)
                    sens[name]=errors
                    if max(errors.values())>manifest['max_physical_sensitivity']:reasons.append('sensitivity_'+name)
            if min(q['p'],q['e'],q['ne'])<=0:raise ValueError('nonpositive table log field')
            fields.extend(math.log(q[k]) for k in ['p','e','ne']);mask.append(int(not reasons));maxit=max(maxit,q['iterations'])
            if reasons:records.append(dict(i=i,j=j,rho=r,T=T,reasons=reasons,sensitivity=sens))
        except (ValueError,ArithmeticError,OverflowError,ZeroDivisionError) as error:
            fields.extend([0.,0.,0.]);mask.append(0);reasons=['direct_solver_exception'];records.append(dict(i=i,j=j,rho=r,T=T,reasons=reasons,error=str(error)))
        for reason in reasons:reasons_count[reason]=reasons_count.get(reason,0)+1
    print(json.dumps(dict(row=i+1,rows=nr,seconds=time.monotonic()-start,valid_nodes=sum(mask))),flush=True)
out=dict(format='map_solar_lte_log_bilinear_v1',shape=[nr,nt],logrho=logrho,logT=logT,logfields=fields,valid=mask,identity=manifest['identity'],data_sha256=manifest['data_sha256'],generation_manifest=manifest,mask_records=records,mask_reasons=reasons_count,iteration_max=maxit,generation_seconds=time.monotonic()-start)
pathlib.Path(a.output).write_text(json.dumps(out,separators=(',',':'))+'\n')
print(json.dumps(dict(finished=True,shape=[nr,nt],seconds=time.monotonic()-start,valid_nodes=sum(mask),mask_reasons=reasons_count)),flush=True)
