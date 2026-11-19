#!/usr/bin/env python3
"""Read-only uniform-log-midpoint direction experiment; never runs physical sources."""
import argparse,hashlib,json
from pathlib import Path
import h5py
import numpy as np
from compare_interpolants import evaluate
from c1_mixed_certify import certify

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def read_pin(p):
    path=Path(p['path'])
    if sha(path)!=p['sha256']:raise ValueError('immutable evidence changed '+str(path))
    return json.loads(path.read_text())
def hermite_1d(z0,z1,f0,f1,d0,d1,z):
    h=z1-z0;t=(z-z0)/h
    value=(2*t**3-3*t*t+1)*f0+h*(t**3-2*t*t+t)*d0+(-2*t**3+3*t*t)*f1+h*(t**3-t*t)*d1
    derivative=((6*t*t-6*t)*f0+(-6*t*t+6*t)*f1)/h+(3*t*t-4*t+1)*d0+(3*t*t-2*t)*d1
    return value,derivative

def evaluate_patch(x,y,jets,point):
    i=int(np.clip(np.searchsorted(x,point[0],side='right')-1,0,len(x)-2));j=int(np.clip(np.searchsorted(y,point[1],side='right')-1,0,len(y)-2))
    if not x[0]<=point[0]<=x[-1] or not y[0]<=point[1]<=y[-1]:raise ValueError('reference outside diagnostic patch')
    z=jets[:,i:i+2,j:j+2,:]
    return evaluate(x[i:i+2],y[j:j+2],z[:,:,:,0],z[:,:,:,1:3],z[:,:,:,3],point,'bicubic_hermite_C1')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--input-sha256',required=True);ap.add_argument('--raw-directory',type=Path,required=True);ap.add_argument('--raw-index-sha256',required=True);ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);ap.add_argument('--cached-samples',type=Path,required=True);ap.add_argument('--cached-samples-sha256',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    for path,digest in ((a.input,a.input_sha256),(a.raw_directory/'index.json',a.raw_index_sha256),(a.authorization,a.authorization_sha256),(a.cached_samples,a.cached_samples_sha256)):
        if sha(path)!=digest:raise ValueError('frozen input changed '+str(path))
    if a.output.exists():raise ValueError('new immutable diagnostic output required')
    case=json.loads(a.input.read_text());idx=json.loads((a.raw_directory/'index.json').read_text());auth=json.loads(a.authorization.read_text());manifest=read_pin(case['proposal_key_manifest'])
    if idx['status'] not in ('all_raw_states_and_mixed_jets_complete_not_opacity_table','awaiting_parent_first_batch_review') or idx['identity']['input_sha256']!=a.input_sha256 or idx['identity']['authorization_sha256']!=a.authorization_sha256 or auth['input_sha256']!=a.input_sha256:raise ValueError('pilot source identity/incomplete')
    if len(idx['completed'])!=22 or sum(g['states'] for g in idx['completed'])!=68 or idx['certified_nodes']!=5:raise ValueError('pilot source coverage mismatch')
    expected={tuple(s['key']):s for s in case['states']};rows={}
    for g in idx['completed']:
        receipt=read_pin(dict(path=str(a.raw_directory/g['receipt']),sha256=g['receipt_sha256']))
        if receipt['status']!='complete' or receipt['identity']!=idx['identity']:raise ValueError('pilot shard provenance')
        for kind in ('raw','populations'):
            if sha(a.raw_directory/receipt[kind])!=receipt[kind+'_sha256']:raise ValueError('pilot shard bytes changed')
        for row in map(json.loads,(a.raw_directory/receipt['raw']).open()):
            k=tuple(row['state']['key'])
            if k in rows or row['state']!=expected[k] or not row['controls']['passed']:raise ValueError('pilot exact state/control coverage')
            rows[k]=row
    if set(rows)!=set(expected):raise ValueError('missing pilot state')
    x=np.asarray(case['logrho']);y=np.asarray(case['logT']);jets=np.full((2,3,3,4),np.nan);certs={};newnodes={(n['i'],n['j']):n for n in case['nodes']}
    for c in case['reused_corner_certificates']:
        cert=read_pin(c['certificate']);i,j=c['target']['i'],c['target']['j']
        if cert['identity']!=c['original_identity'] or [cert['i'],cert['j']]!=[c['original']['i'],c['original']['j']] or not cert['certified']:raise ValueError('old corner certificate changed')
        jets[:,i,j,:]=cert['log_jets'];certs[i,j]=cert
    for (i,j),node in newnodes.items():
        path=a.raw_directory/f'jet-{i:03d}-{j:03d}.json';cert=json.loads(path.read_text())
        if cert['identity']!=idx['identity'] or not cert['certified'] or [cert['i'],cert['j']]!=[i,j]:raise ValueError('new mixed certificate invalid')
        jets[:,i,j,:]=cert['log_jets'];certs[i,j]=cert
    if not np.all(np.isfinite(jets)):raise ValueError('missing/nonfinite patch jet')
    if sha(case['candidate_table']['path'])!=case['candidate_table']['sha256']:raise ValueError('candidate changed')
    with h5py.File(case['candidate_table']['path']) as h:
        cx=h['logrho'][...];cy=h['logT'][...];cj=h['log_jets'][...]
    for i,j in ((0,0),(0,2),(2,0),(2,2)):
        ci=next(k for k,z in enumerate(cx) if float(z).hex()==float(x[i]).hex());cc=next(k for k,z in enumerate(cy) if float(z).hex()==float(y[j]).hex())
        if not np.array_equal(jets[:,i,j,:].view('u8'),cj[:,ci,cc,:].view('u8')):raise ValueError('reused corner differs from unchanged candidate')
    references=[]
    def source_ref(row,role,owner):
        r=row['reference']['order4']['fine'];s=row['state'];return dict(point=[s['x'],s['y']],means=[r['means'][m] for m in ('planck','rosseland')],D=r['log_derivatives'],role=role,source_owner=owner,state_id=s['state_id'])
    for k,row in rows.items():
        if 'A_minimal_direction_direct_reference' in row['state']['roles']:references.append(source_ref(row,'new_A_direct_probe','pilot'))
    fs=next(p for p in manifest['source_pins'] if p['owner']=='stopped_fresh_completed');fi=read_pin(fs['index']);fd=Path(fs['index']['path']).parent;failure=manifest['failure']
    for g in fi['completed']:
        rp=fd/g['receipt'];r=read_pin(dict(path=str(rp),sha256=g['receipt_sha256']))
        if sha(fd/r['raw'])!=r['raw_sha256']:raise ValueError('reused fresh shard changed')
        for row in map(json.loads,(fd/r['raw']).open()):
            s=row['state']
            if (s['i'],s['j'])==(failure['i'],failure['j']):
                if not row['controls']['passed']:raise ValueError('reused fresh source control failed')
                references.append(source_ref(row,'stopped_fresh_validation_informed','stopped_fresh'))
    for row in map(json.loads,a.cached_samples.open()):
        if [row['i'],row['j']]==case['physical_parent_cell']:references.append(dict(point=[row['logrho'],row['logT']],means=[row['reference_means'][m] for m in ('planck','rosseland')],D=row['reference_log_derivatives'],role='original_cached_not_fresh',sample=row['sample']))
    if len(references)!=13:raise ValueError('diagnostic must contain5A+4stoppedfresh+4oldcache references')
    protocolpath=Path(__file__).resolve().parents[2]/'data/opacity/c1-mixed-protocol-v1.json'
    if sha(protocolpath)!=case['identity']['protocol_sha256']:raise ValueError('mixed protocol changed')
    protocol=json.loads(protocolpath.read_text());variants={};scores={}
    for name,ix,iy in (('unchanged',[0,2],[0,2]),('rho_only',[0,1,2],[0,2]),('T_only',[0,2],[0,1,2]),('both',[0,1,2],[0,1,2])):
        xx=x[ix];yy=y[iy];jj=jets[:,ix,:,:][:,:,iy,:];vc=dict(logrho=xx.tolist(),logT=yy.tolist(),valid_cell=np.ones((len(ix)-1,len(iy)-1),dtype=int).tolist());checks=[]
        for ai,i in enumerate(ix):
            for bj,j in enumerate(iy):
                cert=certs[i,j]
                if (i,j) in newnodes:
                    node=dict(newnodes[i,j],i=ai,j=bj);strict=certify(node,vc,rows,protocol)
                    if not np.array_equal(np.asarray(strict['log_jets']).view('u8'),jets[:,i,j,:].view('u8')):raise ValueError('variant budget unexpectedly altered common jets')
                    checks.append(dict(node=[i,j],source='new',certified_at_variant_budget=strict['certified'],hierarchy=strict['hierarchy']))
                else:
                    budgets=[]
                    for ci in (ai-1,ai):
                        for cc in (bj-1,bj):
                            if 0<=ci<len(xx)-1 and 0<=cc<len(yy)-1:
                                hx=xx[ci+1]-xx[ci];hy=yy[cc+1]-yy[cc];budgets.append(min(16*np.log1p(1e-4)/(hx*hy),4e-4/hy,4e-4/hx))
                    bud=min(budgets);okay=all(h['passed'] and np.isfinite(h['empirical_uncertainty']) and 0<=h['empirical_uncertainty']<=bud for h in cert['hierarchy']);checks.append(dict(node=[i,j],source='old_unchanged',certified_at_variant_budget=bool(okay),budget=bud))
        outputs=[]
        for r in references:
            f,d=evaluate_patch(xx,yy,jj,r['point']);means=np.asarray(r['means']);direct=np.asarray(r['D']);me=abs(np.expm1(f-np.log(means)));signed=d-direct;bud=.01*np.maximum(abs(direct),.1);rat=abs(signed)/bud;outputs.append(dict(reference=r,candidate_log_value=f.tolist(),candidate_log_derivatives=d.tolist(),mean_relative_error=me.tolist(),signed_derivative_error=signed.tolist(),derivative_budget_ratio=rat.tolist(),accuracy_passed=bool(np.all(me<=1e-3) and np.all(rat<=1))))
        variants[name]=dict(mixed_certificates_valid=all(c['certified_at_variant_budget'] for c in checks),mixed_checks=checks,failed_reference_count=sum(not r['accuracy_passed'] for r in outputs),maximum_mean_error=np.max([r['mean_relative_error'] for r in outputs],axis=0).tolist(),maximum_derivative_budget_ratio=np.max([r['derivative_budget_ratio'] for r in outputs],axis=0).tolist(),scores=outputs);scores[name]=outputs
    anchor=next(r for r in references if r.get('source_owner')=='stopped_fresh' and r['state_id']==failure['state_id']);xf,yf=anchor['point']
    def direct(k):
        r=rows[(float(k[0]).hex(),float(k[1]).hex())]['reference']['order4']['fine'];return np.log([r['means'][m] for m in ('planck','rosseland')]),np.asarray(r['log_derivatives'])
    f0,d0=direct((xf,y[0]));f1,d1=direct((xf,y[-1]));_,dy=hermite_1d(y[0],y[-1],f0,f1,d0[:,1],d1[:,1],yf);f0,d0=direct((x[0],yf));f1,d1=direct((x[-1],yf));_,dx=hermite_1d(x[0],x[-1],f0,f1,d0[:,0],d1[:,0],xf);base_d=np.asarray(next(r for r in scores['unchanged'] if r['reference']==anchor)['candidate_log_derivatives']);rd=np.asarray(anchor['D']);decomp=dict(T_intrinsic_Fy=(dy-rd[:,1]).tolist(),rho_endpoint_data_Fy=(base_d[:,1]-dy).tolist(),sum_Fy=(base_d[:,1]-rd[:,1]).tolist(),rho_intrinsic_Fx=(dx-rd[:,0]).tolist(),T_endpoint_data_Fx=(base_d[:,0]-dx).tolist(),sum_Fx=(base_d[:,0]-rd[:,0]).tolist(),scope='Exact signed1D Hermite endpoint-data decomposition; includes mixed-jet uncertainty in endpoint-data contribution, permits cancellation, not a guarantee of a global grid repair.')
    report=dict(format='map.opacity.direction_pilot_comparison.v1',status='local_diagnostic_only_not_global_acceptance',input=pin(a.input),raw_index=pin(a.raw_directory/'index.json'),authorization=pin(a.authorization),comparison_code=pin(__file__),coefficient_helper=pin(Path(__file__).with_name('compare_interpolants.py')),candidate_table=case['candidate_table'],raw_terminal_status=idx['status'],complete_pilot_coverage_verified=True,common_jets_used_for_all_variants=True,reference_count=13,variants=variants,failed_anchor_signed_decomposition=decomp,new_equilibrium_states=0,new_spectral_bases=0,qualification_status='prototype_only',scope='All comparisons validation-informed. Variant strict mixed-budget failure is reported separately and never masked. Original table/mask/certificates/IDs remain untouched; local patches are hypothetical diagnostic interpolants, not production tables.')
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('local variant failures', {k:v['failed_reference_count'] for k,v in variants.items()},flush=True)
if __name__=='__main__':main()
