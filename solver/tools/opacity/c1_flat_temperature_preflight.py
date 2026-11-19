#!/usr/bin/env python3
"""Flat third-source T refinement: geometry, certificates and keys only.

Only JSON, HDF axes/validity/jets, source header and protocol are read.
No chemistry/EOS evaluation, spectrum, KKT, source collector or native run.
Old certificates/identities are preserved without re-signing.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics
import h5py
import numpy as np
WORK=Path(__file__).resolve().parents[3]
EXPECTED=dict(geometry='2baf2275a22642f2cb9eee13b68e649b8ad2faed72aa11375c3629ae33c42a9a',lineage='bad2421986c3d11110dec0ebefa5c956d58ef7391c2cb42571fb68d163fa0b47',assembly='8284d00d75bd74be0c006fac08cfdfeb2dc756b331dcc714275ab8d4eb50b360',nodes='041ebca8458fe26cfbf29a22de9a0cf9124daa66f92709e317f99316b4e03b0e')
SPLITS=[10,27,34,37,38,44,53,54,62,64,72,89,90,91,95,96]

def read(p):return json.loads(Path(p).read_text())
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for data in iter(lambda:f.read(1048576),b''):h.update(data)
 return h.hexdigest()
def pin(p):return dict(path=str(Path(p).resolve()),sha256=digest(p))
def checked(p):
 if digest(p['path'])!=p['sha256']:raise ValueError('pinned file changed: '+p['path'])
 return Path(p['path'])
def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def key(x,y):return (float(x).hex(),float(y).hex())
def budget(x,y,mask,i,j):
 values=[]
 for a in (i-1,i):
  for b in (j-1,j):
   if 0<=a<len(x)-1 and 0<=b<len(y)-1 and mask[a,b]:
    hx=x[a+1]-x[a];hy=y[b+1]-y[b];values.append(min(16*np.log1p(1e-4)/(hx*hy),4e-4/hy,4e-4/hx))
 if not values:raise ValueError('unconsumed certificate')
 return float(min(values))

def build(work,out):
 base=work/'build/rt-stage3-opacity-c1';geompath=out/'GEOMETRY.json';linepath=base/'nested-T31-cached-v1.lineage.json';assemblypath=base/'nested-T31-cached-v1.assembly.json';nodepath=base/'nested-T31-cached-v1.node-provenance.jsonl'
 for name,path in [('geometry',geompath),('lineage',linepath),('assembly',assemblypath),('nodes',nodepath)]:
  if digest(path)!=EXPECTED[name]:raise ValueError('frozen '+name+' changed')
 for name in ['SOURCE_INPUT.json','PREFLIGHT_REPORT.json','FIRST7T_GATE.json','FIRST7T_REFERENCE_KEYS.json']:
  if (out/name).exists():raise FileExistsError('preserve previous '+name)
 geometry=read(geompath);lineage=read(linepath);assembly=read(assemblypath)
 if assembly['lineage']!=pin(linepath) or lineage['node_provenance']!=pin(nodepath):raise ValueError('prior actual assembly/lineage/provenance mismatch')
 priorpath=checked(assembly['table']);source_inputs={owner:read(checked(s['input'])) for owner,s in lineage['sources'].items()}
 source_indexes={owner:read(checked(s['index'])) for owner,s in lineage['sources'].items()}
 for owner,index in source_indexes.items():
  if index['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table':raise ValueError('prior production namespace incomplete')
  if index['identity']['input_sha256']!=lineage['sources'][owner]['input']['sha256']:raise ValueError('prior namespace input mismatch')
 with h5py.File(priorpath) as f:
  px=f['logrho'][...];py=f['logT'][...];pj=f['log_jets'][...];pm=f['valid_cell'][...];pr=f['mask_reason_flags'][...]
 x=np.asarray(geometry['logrho']);y=np.asarray(geometry['logT']);mask=np.asarray(geometry['valid_cell'],bool);reasons=np.asarray(geometry['mask_reason_flags'],dtype='<u2');mapping=np.asarray(geometry['prior_T_node_new_indices']);parentj=np.asarray(geometry['prior_cell_j'])
 if geometry['split_prior_T_intervals']!=SPLITS or tuple(mask.shape)!=(63,142) or int(mask.sum())!=8589 or int((~mask).sum())!=357:raise ValueError('final geometry contract changed')
 if not np.array_equal(x.view('u8'),px.view('u8')) or not np.array_equal(y[mapping].view('u8'),py.view('u8')):raise ValueError('prior axis bits changed')
 for j in SPLITS:
  if y[mapping[j]+1]!=(float(py[j])+float(py[j+1]))/2:raise ValueError('midpoint arithmetic changed')
 if not np.array_equal(mask,pm[:,parentj]) or not np.array_equal(reasons,pr[:,parentj]) or not np.array_equal(mask,reasons==0):raise ValueError('physical masks changed')
 priorinput=source_inputs['new'];original=source_inputs['old'];physical_parent=np.asarray(geometry['physical_parent_cell']);expected_parent=np.asarray(priorinput['physical_parent_cell'])[:,parentj]
 if not np.array_equal(physical_parent,expected_parent):raise ValueError('original64x96 physical parent map changed')
 oldstates={owner:{tuple(s['key']):s for s in value['states']} for owner,value in source_inputs.items()};production_keys=set(oldstates['old'])|set(oldstates['new'])
 if set(oldstates['old'])&set(oldstates['new']) or len(production_keys)!=100213:raise ValueError('prior production namespaces collide')
 consumed=np.zeros((len(x),len(y)),bool)
 for di,dj in ((0,0),(0,1),(1,0),(1,1)):consumed[di:di+mask.shape[0],dj:dj+mask.shape[1]]|=mask
 provenance=[json.loads(l) for l in nodepath.open()];oldnodes={tuple(p['target']['key']):p for p in provenance}
 if len(provenance)!=7771 or len(oldnodes)!=7771:raise ValueError('actual7771 node provenance coverage missing')
 reused=[];ratios=[]
 for p in provenance:
  owner=p['owner'];oi,oj=p['original']['i'],p['original']['j'];i,pjindex=p['target']['i'],p['target']['j'];j=int(mapping[pjindex]);point=tuple(p['target']['key'])
  if key(px[i],py[pjindex])!=point or not consumed[i,j] or oldstates[owner][point]['state_id']!=p['original']['state_id']:raise ValueError('prior owner/state/coordinate mapping wrong')
  cert=read(checked(p['certificate']))
  if not cert['certified'] or cert['identity']!=p['original_identity'] or cert['identity']!=source_indexes[owner]['identity'] or (cert['i'],cert['j'])!=(oi,oj):raise ValueError('immutable certificate identity changed')
  a=np.asarray(cert['log_jets'],dtype='<f8');actual=pj[:,i,pjindex,:]
  if a.shape!=(2,4) or not np.isfinite(a).all() or not np.array_equal(a.view('u8'),actual.view('u8')):raise ValueError('prior HDF/certificate jet bits differ')
  limit=budget(x,y,mask,i,j);unc=[v['empirical_uncertainty'] for v in cert['hierarchy']]
  if len(unc)!=2 or any(not math.isfinite(v) or v<0 or v>limit for v in unc):raise ValueError('prior certificate fails final incident mixed budget')
  ratios.append(max(unc)/limit);reused.append(dict(i=i,j=j,point_key=list(point),owner=owner,original_i=oi,original_j=oj,original_base_state_id=p['original']['state_id'],certificate=p['certificate'],original_identity=p['original_identity'],new_incident_mixed_budget=limit,original_empirical_uncertainty=unc,maximum_uncertainty_budget_ratio=ratios[-1]))
 eos=work/'solver/data/eos/generated/solar-potential-v3.h5';bundle=work/'solver/data/eos/solar-nonideal-microphysics-v3.json';protocol=work/'solver/data/opacity/c1-mixed-protocol-v1.json';source=work.parent/'rt-stage3-review/opacity-sources/gauntff.dat'
 expected=priorinput['identity']
 for path,field in [(eos,'EOS_table_sha256'),(bundle,'bundle_sha256'),(protocol,'protocol_sha256'),(source,'gaunt_source_sha256')]:
  if digest(path)!=expected[field]:raise ValueError('physical support dependency changed '+field)
 with h5py.File(eos) as f:ex=f['logrho'][...];ey=f['logT'][...];ev=f['valid'][...].astype(bool)
 parts={k:v['partition']['log_temperature'] for k,v in read(bundle)['molecules'].items() if k in ('H2','H2plus')};proto=read(protocol)
 header=[]
 with source.open() as f:
  for line in f:
   v=line.split('#')[0].strip()
   if v:header.append(v)
   if len(header)==5:break
 ng,nu=map(int,header[1].split());g=float(header[2])+float(header[4])*np.arange(ng)
 def branch(yv):
  T=math.exp(yv)
  return dict([(f'gauntZ{z}',int(np.clip(np.searchsorted(g,math.log10(z*z*13.605693122994*1.602176634e-12/(1.380649e-16*T)),side='right')-2,0,ng-4))) for z in (1,2)]+[(k,int(np.searchsorted(v,yv,side='right')-1)) for k,v in parts.items()])
 def support(xv,yv):
  if not x[0]<=xv<=x[-1] or not y[0]<=yv<=y[-1]:return 'target_boundary'
  ii=int(np.searchsorted(ex,xv,side='right')-1);jj=int(np.searchsorted(ey,yv,side='right')-1);iset=[min(ii,len(ex)-2)];jset=[min(jj,len(ey)-2)]
  if ii>0 and ii<len(ex) and xv==ex[ii]:iset.append(ii-1)
  if jj>0 and jj<len(ey) and yv==ey[jj]:jset.append(jj-1)
  if not any(np.all(ev[i:i+2,j:j+2]) for i in iset for j in jset):return 'EOS_physical_cell_support'
  return None
 states={};nodes=[];rejected=collections.Counter();modes=collections.Counter();unsupported=[]
 def add(xv,yv):
  point=key(xv,yv);states.setdefault(point,dict(key=list(point),x=float(xv),y=float(yv),rho=math.exp(xv),T=math.exp(yv),source_branch=branch(yv)));return list(point)
 for i,j in zip(*np.where(consumed)):
  xv,yv=float(x[i]),float(y[j])
  if key(xv,yv) in oldnodes:continue
  node=dict(i=int(i),j=int(j),base_state_key=add(xv,yv),stencils={});basebranch=branch(yv)
  for axis in ('rho','T'):
   chosen=None;attempts=[]
   for mode in ('centered','forward','backward'):
    stencil=proto[mode];levels=[];bad=set()
    for h in proto['mixed_steps']:
     points=[]
     for off in stencil['offsets']:
      xx=xv+off*h if axis=='rho' else xv;yy=yv+off*h if axis=='T' else yv;reason=support(xx,yy)
      if reason:bad.add(reason)
      for label,value in branch(yy).items():
       if value!=basebranch[label]:bad.add('branch_crossing_'+label)
      points.append((xx,yy))
     levels.append((h,points))
    if bad:
     for reason in bad:rejected[axis+':'+mode+':'+reason]+=1
     attempts.append(dict(mode=mode,reasons=sorted(bad)));continue
    chosen=dict(mode=mode,offsets=stencil['offsets'],weights=stencil['weights'],levels=[dict(h=h,state_keys=[add(xx,yy) for xx,yy in pts]) for h,pts in levels]);break
   if chosen is None:unsupported.append(dict(i=int(i),j=int(j),axis=axis,attempts=attempts))
   else:node['stencils'][axis]=chosen;modes[axis+':'+chosen['mode']]+=1
  nodes.append(node)
 states=sorted(states.values(),key=lambda s:(s['y'],s['x']))
 for sid,s in enumerate(states):s['state_id']=sid
 keys={tuple(s['key']) for s in states}
 if keys&production_keys:raise ValueError('third production source overlaps prior100213 keys')
 if unsupported:raise ValueError('unsupported new node axis: '+str(unsupported[:3]))
 groups=collections.Counter(s['key'][1] for s in states);firstT=sorted(groups,key=float.fromhex)[:7];firststates=[s for s in states if s['key'][1] in firstT];firstnodes=[n for n in nodes if n['base_state_key'][1] in firstT]
 if len(nodes)!=1024 or len(states)!=13248 or len(groups)!=112 or len(firststates)!=828 or len(firstnodes)!=64:raise ValueError('exact T16/full-column counts differ')
 identity={k:expected[k] for k in ['old_table_sha256','EOS_table_sha256','bundle_sha256','protocol_sha256','gaunt_source_sha256']};identity.update(script_sha256=digest(__file__),axes_sha256=hashlib.sha256(x.astype('<f8').tobytes()+y.astype('<f8').tobytes()).hexdigest(),physical_mask_sha256=hashlib.sha256(mask.astype('u1').tobytes()+reasons.astype('<u2').tobytes()).hexdigest())
 counts=dict(valid_cells=int(mask.sum()),invalid_cells=int((~mask).sum()),consumed_nodes=int(consumed.sum()),reused_node_certificates=len(reused),new_nodes=len(nodes),states=len(states),distinct_T=len(groups),basis_builds_2_and_4=2*len(groups),unsupported_node_axes=len(unsupported),prior_production_states=len(production_keys),combined_production_states=len(production_keys|keys))
 output=dict(format='map.opacity.flat_temperature_new_source_input.v1',status='support_preflight_only_no_physical_solves',identity=identity,shape=[len(x),len(y)],logrho=x.tolist(),logT=y.tolist(),valid_cell=mask.astype(int).tolist(),mask_reason_flags=reasons.tolist(),physical_parent_cell=geometry['physical_parent_cell'],split_prior_T_intervals=SPLITS,prior_T_node_new_indices=geometry['prior_T_node_new_indices'],prior_cell_j=geometry['prior_cell_j'],prior_lineage=pin(linepath),prior_assembly=pin(assemblypath),prior_node_provenance=pin(nodepath),geometry=pin(geompath),counts=counts,nodes=nodes,states=states,reused_nodes=reused,stencil_modes=dict(modes),rejected_attempts=dict(rejected),unsupported=unsupported,physical_mask_inherited_without_reassessment=True,source_namespace='new_refinement',state_id_scope='Only third-source new raw states, IDs0..N-1; all7771 reused owners/IDs/certificates/identities remain immutable.',source_guards='No EOS/spectrum/KKT/source/native calls. Unchanged physical/source/reference controls must run under a separate source release.')
 write(out/'SOURCE_INPUT.json',output)
 gate=dict(status='diagnostic_only_not_global_acceptance',full_input=pin(out/'SOURCE_INPUT.json'),selected_first_T_keys=firstT,states=[dict(namespace='new_refinement',state_id=s['state_id'],key=s['key']) for s in firststates],node_keys=[dict(i=n['i'],j=n['j'],key=n['base_state_key']) for n in firstnodes],counts=dict(T=7,states=828,jets=64,bases=14),full_counts=counts,scope='First new midpoint entire density column; never relabel a7/112 partial source index complete.')
 write(out/'FIRST7T_GATE.json',gate)
 refs=reference_keys(work,out,keys,firstT)
 # Historical timings only: no spectral grid preparation or execution.
 times=[]
 for owner,index in source_indexes.items():
  directory=Path(lineage['sources'][owner]['index']['path']).parent
  for item in index['completed'][-12:]:
   receipt=read(checked(dict(path=str(directory/item['receipt']),sha256=item['receipt_sha256'])))
   if receipt.get('elapsed_seconds') and receipt.get('states'):times.append(dict(owner=owner,T=receipt.get('T'),states=receipt['states'],elapsed_seconds=receipt['elapsed_seconds'],seconds_per_state=receipt['elapsed_seconds']/receipt['states']))
 report=dict(status='exact_geometry_support_and_namespace_preflight_not_executed',input=pin(out/'SOURCE_INPUT.json'),geometry=pin(geompath),prior_lineage=pin(linepath),prior_assembly=pin(assemblypath),counts=counts,first7T=pin(out/'FIRST7T_GATE.json'),references=pin(out/'FIRST7T_REFERENCE_KEYS.json'),stencil_modes=dict(modes),rejected_attempts=dict(rejected),maximum_reused_uncertainty_budget_ratio=max(ratios),reused_owner_counts=dict(collections.Counter(r['owner'] for r in reused)),overlaps=refs['overlap_counts'],historical_timing_samples=times,rough_elapsed_seconds_from_recent_per_state=[len(states)*min(t['seconds_per_state'] for t in times),len(states)*statistics.median(t['seconds_per_state'] for t in times),len(states)*max(t['seconds_per_state'] for t in times)],cost_scope='Historical per-state elapsed extrapolation includes prior group overhead, varies with T; not a measured new source cost or spectral-knot construction.',new_EOS_evaluations=0,new_equilibrium_solves=0,new_spectra=0,new_KKT_responses=0,new_source_or_native_runs=0)
 write(out/'PREFLIGHT_REPORT.json',report)
 print(json.dumps(dict(input=pin(out/'SOURCE_INPUT.json'),report=pin(out/'PREFLIGHT_REPORT.json'),counts=counts,first7T=gate['counts'],overlaps=refs['overlap_counts'])))


def reference_keys(work,out,newkeys,firstT):
 base=work/'build/rt-stage3-opacity-c1';refs=[];overlaps={}
 cache=work/'build/rt-stage3-opacity-formal/qualification-v3-coarse.samples.jsonl';cachekeys=set()
 for lineno,line in enumerate(cache.open(),1):
  row=json.loads(line);point=key(row['logrho'],row['logT']);cachekeys.add(point)
  if row['j']==7:refs.append(dict(namespace='original_cached_qualification',source_file=str(cache.resolve()),line=lineno,original_i=row['i'],original_j=row['j'],sample=row['sample'],key=list(point)))
 if sum(r['namespace']=='original_cached_qualification' for r in refs)!=252:raise ValueError('original parent7 cached reference coverage changed')
 overlaps['original_cached_points']=len(newkeys&cachekeys)
 diagnostic_inputs={
 'local68':work/'solver/data/opacity/c1-failure-cell-direction-pilot-input-v1.json',
 'fresh_planned30324':base/'final-fresh-plan-r3/fresh-source-input.json',
 'targeted675':base/'nearzero-fixedT-freeze-v2-repository/COLLECTOR_INPUT.json',
 'parent_holdout1024':work.parent/'rt-stage3-review/C1_PARENT_FRESH_HOLDOUT_POINTS.json'}
 pins={'original_cached':pin(cache)}
 for namespace,path in diagnostic_inputs.items():
  data=read(path);rows=data.get('states',data.get('points',[]));pins[namespace]=pin(path)
  if namespace=='parent_holdout1024' and not rows:raise ValueError('parent holdout schema not recognized')
  pointrows=[]
  for row in rows:
   point=tuple(row['key']) if 'key' in row else key(row.get('x',row.get('logrho')),row.get('y',row.get('logT')))
   pointrows.append((point,row))
  overlaps[namespace]=len(newkeys&{p for p,r in pointrows})
  if namespace in ['fresh_planned30324','targeted675']:
   directory=base/('final-fresh-raw-v1' if namespace=='fresh_planned30324' else 'targeted-source-raw-v1');index=read(directory/'index.json');pins[namespace+'_index']=pin(directory/'index.json');completed={v['key'] for v in index['completed']}
   selected=[(point,row) for point,row in pointrows if row['j']==10 and point[1] in completed]
   for point,row in selected:refs.append(dict(namespace='stopped_fresh_completed5040' if namespace=='fresh_planned30324' else 'targeted675',source_input=str(path.resolve()),source_index=str((directory/'index.json').resolve()),original_state_id=row['state_id'],original_i=row['i'],original_j=row['j'],key=list(point)))
   if namespace=='fresh_planned30324':overlaps['stopped_fresh_completed']=len(newkeys&{p for p,r in pointrows if p[1] in completed})
  if namespace=='local68':
   matches=[dict(original_state_id=r['state_id'],key=list(p)) for p,r in pointrows if p in newkeys]
   if len(matches)!=24:raise ValueError('local68 diagnostic overlap is not exact expected24')
   localmatches=matches
 output=dict(status='reference_key_inventory_only_no_recomputed_source',first7T_keys=firstT,references=refs,reference_counts=dict(collections.Counter(r['namespace'] for r in refs)),source_pins=pins,overlap_counts=overlaps,allowed_local68_recomputations=localmatches,local_scope='24 local pilot states may be explicitly regenerated in third production namespace; local diagnostic raw/certificates are never inherited/re-signed or added as a production source.',selection_scope='original cached parent interval7 entire63x4; completed stopped fresh prior child j10; completed targeted675 prior child j10. Original source namespaces and local IDs retained.')
 write(out/'FIRST7T_REFERENCE_KEYS.json',output);return output


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,default=WORK);p.add_argument('--out',type=Path)
 a=p.parse_args();build(a.work.resolve(),(a.out or a.work/'build/rt-stage3-opacity-c1/refinement-T16-preflight-v1').resolve())
if __name__=='__main__':main()
