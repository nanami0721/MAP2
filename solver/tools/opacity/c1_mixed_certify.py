"""Read-only shared-C1 jet certification from immutable direct-reference rows."""
import numpy as np

def required_keys(node):
    keys={tuple(node['base_state_key'])}
    for stencil in node['stencils'].values():
        for level in stencil['levels']:keys.update(tuple(k) for k in level['state_keys'])
    return keys

def certify(node,case,rows,protocol):
    x=case['logrho'];y=case['logT'];valid=case['valid_cell'];i,j=node['i'],node['j']
    def chain(axis,order,forcing):
        comp=0 if axis=='T' else 1;s=node['stencils'][axis];out=[]
        for level in s['levels']:
            total=np.zeros(2)
            for weight,key in zip(s['weights'],level['state_keys']):
                ref=rows[tuple(key)]['reference'][f'order{order}'];vals=ref['fine' if forcing=='fine' else 'coarse_forcing']['log_derivatives']
                total+=weight*np.asarray(vals)[:,comp]/level['h']
            out.append(total)
        return np.array(out).T
    budgets=[]
    for ci in (i-1,i):
        for cj in (j-1,j):
            if 0<=ci<len(x)-1 and 0<=cj<len(y)-1 and valid[ci][cj]:
                hx=x[ci+1]-x[ci];hy=y[cj+1]-y[cj];budgets.append(min(16*np.log1p(1e-4)/(hx*hy),4e-4/hy,4e-4/hx))
    if not budgets:raise ValueError('unused node passed to mixed certification')
    budget=min(budgets);A=chain('T',4,'fine');B=chain('rho',4,'fine');A2=chain('T',2,'fine');B2=chain('rho',2,'fine');Ak=chain('T',4,'coarse');Bk=chain('rho',4,'coarse');hierarchy=[];est=[]
    for m in (0,1):
        stars=[];modes=[];converged=True
        for vals in (A[m],B[m]):
            d0=vals[1]-vals[0];d1=vals[2]-vals[1];ratio=abs(d0/d1) if d1!=0 else None
            if d0*d1>0 and ratio is not None and 2<=ratio<=8:stars.append(float(vals[2]+d1/3));modes.append('second_order_Richardson')
            elif max(abs(d0),abs(d1))<=budget/8:stars.append(float(vals[2]));modes.append('stable_below_allocated_budget')
            else:stars.append(float(vals[2]));modes.append('unresolved_hierarchy');converged=False
        step=max(2*abs(A[m,2]-A[m,1]),2*abs(B[m,2]-B[m,1]));chainerr=abs(stars[0]-stars[1])/2
        spec=max(np.max(abs(A[m]-A2[m])),np.max(abs(B[m]-B2[m])));kkt=max(np.max(abs(A[m]-Ak[m])),np.max(abs(B[m]-Bk[m])))
        auxiliary={tuple(key) for s in node['stencils'].values() for level in s['levels'] for key in level['state_keys']}
        aux=max(float(np.max(np.abs(rows[key]['reference']['order4']['fine']['log_derivatives'][m]))) for key in auxiliary)
        rnd=64*np.finfo(float).eps*aux/min(protocol['mixed_steps']);uncertainty=2*(step+chainerr+spec+kkt+rnd);est.append(sum(stars)/2)
        hierarchy.append(dict(chain_selection=modes,converged=converged,E_step=float(step),E_chain=float(chainerr),E_spectral=float(spec),E_KKT=float(kkt),E_roundoff=float(rnd),empirical_uncertainty=float(uncertainty),budget=float(budget),passed=bool(converged and uncertainty<=budget)))
    base=rows[tuple(node['base_state_key'])]['reference']['order4']['fine'];jets=np.zeros((2,4));jets[:,0]=np.log([base['means'][m] for m in ('planck','rosseland')]);jets[:,1:3]=base['log_derivatives'];jets[:,3]=est
    return dict(i=i,j=j,certified=all(r['passed'] for r in hierarchy),log_jets=jets.tolist(),mixed=est,hierarchy=hierarchy,A_order4=A.tolist(),B_order4=B.tolist(),A_order2=A2.tolist(),B_order2=B2.tolist(),A_coarse_KKT=Ak.tolist(),B_coarse_KKT=Bk.tolist(),empirical_uncertainty_not_rigorous_atomic_error=True)
