#!/usr/bin/env python3
"""Composite nested jet assembly and old direct-reference replay; no physical solves."""
import argparse,hashlib,json,time
from pathlib import Path
import h5py
import numpy as np
from sources import sha256
from compare_interpolants import evaluate

ROOT=Path(__file__).resolve().parents[2]

def pin(path):
    return dict(path=str(Path(path).resolve()),sha256=sha256(path))

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def incident_budget(x,y,valid,i,j):
    budgets=[]
    for ii in (i-1,i):
        for jj in (j-1,j):
            if 0<=ii<len(x)-1 and 0<=jj<len(y)-1 and valid[ii,jj]:
                hx=x[ii+1]-x[ii];hy=y[jj+1]-y[jj]
                budgets.append(min(16*np.log1p(1e-4)/(hx*hy),4e-4/hy,4e-4/hx))
    if not budgets:raise ValueError('node has no physical incident cell')
    return float(min(budgets))

def check_collection(directory,index,case):
    if index['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table':raise ValueError('raw job incomplete')
    if len(index['completed'])!=case['counts']['distinct_T']:raise ValueError('raw T group coverage incomplete')
    seen={}
    for group in index['completed']:
        receiptpath=directory/group['receipt']
        if sha256(receiptpath)!=group['receipt_sha256']:raise ValueError('raw receipt changed')
        receipt=json.loads(receiptpath.read_text())
        if receipt['status']!='complete' or receipt['identity']!=index['identity']:raise ValueError('raw receipt incomplete/identity mismatch')
        for kind in ('raw','populations'):
            if sha256(directory/receipt[kind])!=receipt[kind+'_sha256']:raise ValueError('raw shard changed')
        count=0
        with (directory/receipt['raw']).open() as rows:
            for row in map(json.loads,rows):
                key=tuple(row['state']['key'])
                if key in seen or not row['controls']['passed']:raise ValueError('raw duplicate/control failure')
                seen[key]=row['state']['state_id'];count+=1
        if count!=receipt['states']:raise ValueError('raw shard count mismatch')
    expected={tuple(row['key']):row['state_id'] for row in case['states']}
    if seen!=expected or len(seen)!=case['counts']['states']:raise ValueError('raw exact input/state ID coverage mismatch')
    return seen

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--input-sha256',required=True)
    ap.add_argument('--raw-directory',type=Path,required=True);ap.add_argument('--index-sha256',required=True)
    ap.add_argument('--cached-samples',type=Path,required=True);ap.add_argument('--cached-samples-sha256',required=True)
    ap.add_argument('--cached-receipt',type=Path,required=True);ap.add_argument('--cached-receipt-sha256',required=True)
    ap.add_argument('--reference-acceptance',type=Path,required=True);ap.add_argument('--reference-acceptance-sha256',required=True)
    ap.add_argument('--old-input',type=Path,required=True);ap.add_argument('--old-input-sha256',required=True)
    ap.add_argument('--old-raw-directory',type=Path,required=True);ap.add_argument('--old-index-sha256',required=True)
    ap.add_argument('--old-authorization',type=Path,required=True);ap.add_argument('--new-authorization',type=Path,required=True)
    ap.add_argument('--old-continuation-release',type=Path,required=True);ap.add_argument('--old-continuation-release-sha256',required=True)
    ap.add_argument('--new-continuation-release',type=Path,required=True);ap.add_argument('--new-continuation-release-sha256',required=True)
    ap.add_argument('--old-generation-snapshot',type=Path,required=True);ap.add_argument('--old-generation-snapshot-sha256',required=True)
    ap.add_argument('--output-prefix',type=Path,required=True);args=ap.parse_args();started=time.perf_counter()
    for path,expected in ((args.old_continuation_release,args.old_continuation_release_sha256),(args.new_continuation_release,args.new_continuation_release_sha256),(args.old_input,args.old_input_sha256),(args.old_raw_directory/'index.json',args.old_index_sha256),(args.old_generation_snapshot,args.old_generation_snapshot_sha256),(args.input,args.input_sha256),(args.raw_directory/'index.json',args.index_sha256),(args.cached_samples,args.cached_samples_sha256),(args.cached_receipt,args.cached_receipt_sha256),(args.reference_acceptance,args.reference_acceptance_sha256)):
        if sha256(path)!=expected:raise ValueError('immutable input changed '+str(path))
    case=json.loads(args.input.read_text());index=json.loads((args.raw_directory/'index.json').read_text())
    oldcase=json.loads(args.old_input.read_text());oldindex=json.loads((args.old_raw_directory/'index.json').read_text())
    for authorization,idx,inp in ((args.old_authorization,oldindex,args.old_input_sha256),(args.new_authorization,index,args.input_sha256)):
        if sha256(authorization)!=idx['identity']['authorization_sha256'] or idx['identity']['input_sha256']!=inp:raise ValueError('raw authorization/input identity mismatch')
    oldauth=json.loads(args.old_authorization.read_text());newauth=json.loads(args.new_authorization.read_text())
    for release,idx in ((args.old_continuation_release,oldindex),(args.new_continuation_release,index)):
        continuation=json.loads(release.read_text())
        if continuation['status']!='parent_accepted_first_c1_batch_continue' or continuation['authorization_sha256']!=idx['identity']['authorization_sha256']:raise ValueError('continuation release is not for this source generation')
    for key in ('eos_table_sha256','source_sha256'):
        if oldauth[key]!=newauth[key]:raise ValueError('composite physical source mismatch')
    oldsnapshot=json.loads(args.old_generation_snapshot.read_text())
    for key,expected in (('raw_input_sha256',args.old_input_sha256),('raw_authorization_sha256',oldindex['identity']['authorization_sha256']),('raw_reference_acceptance_sha256',args.reference_acceptance_sha256)):
        if oldsnapshot[key]!=expected:raise ValueError('old generation snapshot identity mismatch')
    oldcomponents={str(Path('solver')/item['path']):item['sha256'] for item in oldsnapshot['components']}
    newcomponents={item['path']:item['sha256'] for item in newauth['generator_dependencies']}
    if oldcomponents!=newcomponents:raise ValueError('old/new generator physical component closure differs')
    if oldindex['identity']['reference_acceptance_sha256']!=args.reference_acceptance_sha256 or index['identity']['reference_acceptance_sha256']!=args.reference_acceptance_sha256:raise ValueError('composite reference mismatch')
    for field in ('old_table_sha256','EOS_table_sha256','bundle_sha256','protocol_sha256','gaunt_source_sha256'):
        if case['identity'][field]!=oldcase['identity'][field]:raise ValueError('old/new physical/model input identity mismatch')
    for component in oldsnapshot['components']:
        if sha256(ROOT/component['path'])!=component['sha256']:raise ValueError('old generation component changed')
    for dependency in newauth['generator_dependencies']:
        if sha256(ROOT.parent/dependency['path'])!=dependency['sha256']:raise ValueError('new generation component changed')
    cached=json.loads(args.cached_receipt.read_text());accepted=json.loads(args.reference_acceptance.read_text())
    if not cached['complete'] or cached['samples_per_cell']!=4 or cached['raw_samples_sha256']!=args.cached_samples_sha256:raise ValueError('cached reference provenance incomplete')
    if cached['derivative_reference_acceptance_sha256']!=args.reference_acceptance_sha256 or accepted['status']!='parent_accepted_direct_derivative_reference':raise ValueError('cached reference acceptance mismatch')
    for field,name in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:
        if accepted[field]!=sha256(Path(__file__).with_name(name)):raise ValueError('accepted source reference helper changed')
    oldtable=ROOT.parent/'build/rt-stage3-opacity-formal/continuum-v3-coarse.h5'
    if sha256(oldtable)!=case['identity']['old_table_sha256'] or cached['table_sha256']!=case['identity']['old_table_sha256']:raise ValueError('cached source table identity mismatch')
    with h5py.File(oldtable) as f:oldmeta=json.loads(bytes(f['metadata'][...]))
    if cached['source_model_identity']!=oldmeta['identity']:raise ValueError('cached physical source metadata mismatch')
    freeze=ROOT/'data/opacity/continuum-v3-freeze.json'
    if sha256(freeze)!=oldmeta['freeze_sha256']:raise ValueError('original physical freeze changed')
    physical=json.loads(freeze.read_text());model=json.loads((ROOT/'data/opacity/continuum-model-c1-v1.json').read_text())
    oldphysical=dict(physical['model']);newphysical=dict(model)
    for key in ('interpolation','mixed_jet_protocol_sha256','numerical_schema_sha256'):
        oldphysical.pop(key,None);newphysical.pop(key,None)
    if oldphysical!=newphysical:raise ValueError('C1 manifest physical fields differ from cached source model')
    if cached['source_model_identity']['eos_table_sha256']!=case['identity']['EOS_table_sha256']:raise ValueError('cached EOS identity mismatch')
    oldstates=check_collection(args.old_raw_directory,oldindex,oldcase)
    newstates=check_collection(args.raw_directory,index,case)
    if set(oldstates)&set(newstates):raise ValueError('old/new raw key sets overlap')
    x=np.asarray(case['logrho']);y=np.asarray(case['logT']);valid=np.asarray(case['valid_cell'],dtype='u1');reasons=np.asarray(case['mask_reason_flags'],dtype='<u2')
    ox=np.asarray(oldcase['logrho']);oy=np.asarray(oldcase['logT']);ov=np.asarray(oldcase['valid_cell'],dtype='u1');oreasons=np.asarray(oldcase['mask_reason_flags'],dtype='<u2')
    mapping=case['original_T_node_new_indices']
    if not np.array_equal(x.view('u8'),ox.view('u8')) or not np.array_equal(y[mapping].view('u8'),oy.view('u8')):raise ValueError('original axes not bitwise retained')
    parents=np.asarray(case['physical_parent_cell'])
    for i,j in np.ndindex(valid.shape):
        pi,pj=map(int,parents[i,j])
        if pi!=i or not (oy[pj]<=y[j]<y[j+1]<=oy[pj+1]) or valid[i,j]!=ov[pi,pj] or reasons[i,j]!=oreasons[pi,pj]:raise ValueError('child physical mask/reason/parent not inherited')
    jets=np.zeros((2,len(x),len(y),4));status=np.zeros((len(x),len(y)),dtype='u1');certs=[];provenance=[]
    for owner,nodes,directory,idx,states in (('old',case['reused_nodes'],args.old_raw_directory,oldindex,oldstates),('new',case['nodes'],args.raw_directory,index,newstates)):
        for node in nodes:
            i,j=node['i'],node['j'];ci=node.get('original_i',i);cj=node.get('original_j',j);key=(float(x[i]).hex(),float(y[j]).hex())
            if owner=='old' and (float(ox[ci]).hex(),float(oy[cj]).hex())!=key:raise ValueError('old node coordinate remapping mismatch')
            if owner=='new' and tuple(node['base_state_key'])!=key:raise ValueError('new node coordinate mapping mismatch')
            path=directory/f'jet-{ci:03d}-{cj:03d}.json';cert=json.loads(path.read_text())
            if owner=='old' and (sha256(path)!=node['certificate']['sha256'] or cert['identity']!=node['original_identity']):raise ValueError('old immutable certificate changed')
            if not cert['certified'] or cert['identity']!=idx['identity'] or (cert['i'],cert['j'])!=(ci,cj) or status[i,j]:raise ValueError('invalid or duplicate node owner')
            budget=incident_budget(x,y,valid,i,j)
            if len(cert['hierarchy'])!=2 or any(not h['passed'] or not np.isfinite(h['empirical_uncertainty']) or not 0<=h['empirical_uncertainty']<=budget for h in cert['hierarchy']):raise ValueError('mixed certificate exceeds refined incident-cell budget')
            data=np.asarray(cert['log_jets'])
            if data.shape!=(2,4) or not np.all(np.isfinite(data)):raise ValueError('nonfinite jet')
            jets[:,i,j,:]=data;status[i,j]=1;certs.append(dict(i=i,j=j,owner=owner,sha256=sha256(path)))
            provenance.append(dict(target=dict(i=i,j=j,key=list(key)),owner=owner,original=dict(i=ci,j=cj,state_id=states[key]),certificate=pin(path),original_identity=cert['identity'],recomputed_incident_mixed_budget=budget))
    consumed=np.zeros(status.shape,dtype=bool)
    for i,j in zip(*np.where(valid)):consumed[i:i+2,j:j+2]=True
    if not np.array_equal(status.astype(bool),consumed) or len(provenance)!=case['counts']['consumed_nodes']:raise ValueError('unique consumed-node ownership mismatch')
    if np.any(jets[:,~consumed,:]!=0):raise ValueError('unused jets must be finite zero')
    expected=4*int(ov.sum())
    if expected!=22512 or cached['sample_count']!=expected or cached['physical_eligible_cell_count']!=int(ov.sum()):raise ValueError('original cached parent coverage mismatch')
    checked=np.zeros(ov.shape,dtype=np.int64);seen=set();pointkeys=set()
    training=set(oldstates)|set(newstates);meanmax=np.zeros(2);Dmax=np.zeros((2,2));Rmax=np.zeros((2,2));failed=[];n=0
    out=args.output_prefix;out.parent.mkdir(parents=True,exist_ok=True);reportpath=out.with_suffix('.json');tablepath=out.with_suffix('.h5');samplepath=out.with_suffix('.cached-errors.jsonl')
    lineagepath=out.with_suffix('.lineage.json');nodepath=out.with_suffix('.node-provenance.jsonl');assemblypath=out.with_suffix('.assembly.json')
    if any(p.exists() for p in (reportpath,tablepath,samplepath,lineagepath,nodepath,assemblypath)):raise ValueError('new immutable output prefix required')
    with samplepath.open('x') as journal:
        for old in map(json.loads,args.cached_samples.open()):
            i,j=old['i'],old['j'];point=(old['logrho'],old['logT'])
            samplekey=(i,j,old['sample']);pointkey=tuple(float(z).hex() for z in point)
            if samplekey in seen or old['sample'] not in (0,1,2,3):raise ValueError('duplicate/out-of-range cached cell sample ID')
            if pointkey in pointkeys:raise ValueError('duplicate cached coordinate')
            seen.add(samplekey);pointkeys.add(pointkey)
            if not (0<=i<len(ox)-1 and 0<=j<len(oy)-1 and ox[i]<point[0]<ox[i+1] and oy[j]<point[1]<oy[j+1]):raise ValueError('cached sample not strictly inside declared cell')
            if tuple(float(z).hex() for z in point) in training:raise ValueError('cached reference overlaps training/auxiliary')
            if not ov[i,j]:raise ValueError('cached reference outside original physical mask')
            checked[i,j]+=1
            ni=int(np.searchsorted(x,point[0],side='right')-1);nj=int(np.searchsorted(y,point[1],side='right')-1)
            if tuple(parents[ni,nj])!=(i,j) or not valid[ni,nj]:raise ValueError('cached refined lookup parent/mask mismatch')
            f,d=evaluate(x[ni:ni+2],y[nj:nj+2],jets[:,ni:ni+2,nj:nj+2,0],jets[:,ni:ni+2,nj:nj+2,1:3],jets[:,ni:ni+2,nj:nj+2,3],point,'bicubic_hermite_C1')
            ref=np.log([old['reference_means'][m] for m in ('planck','rosseland')]);rd=np.asarray(old['reference_log_derivatives']);me=abs(np.expm1(f-ref));de=abs(d-rd);ratio=de/(.01*np.maximum(abs(rd),.1));passed=bool(np.all(me<=1e-3) and np.all(ratio<=1))
            meanmax=np.maximum(meanmax,me);Dmax=np.maximum(Dmax,de);Rmax=np.maximum(Rmax,ratio);n+=1
            if not passed:failed.append([i,j,old['sample']])
            journal.write(json.dumps(dict(i=i,j=j,sample=old['sample'],refined_cell=[ni,nj],point=point,reference_kind='cached_old_direct_not_fresh',mean_relative_error=me.tolist(),derivative_absolute_error=de.tolist(),derivative_budget_ratio=ratio.tolist(),passed=passed))+'\n')
    if n!=expected or np.any(checked[ov.astype(bool)]!=4) or np.any(checked[~ov.astype(bool)]!=0):raise ValueError('incomplete cached reference coverage; no table published')
    with nodepath.open('x') as rows:
        for row in provenance:rows.write(json.dumps(row,allow_nan=False)+'\n')
    sources={}
    for owner,inp,idxpath,authorization,idx,auth in (
        ('old',args.old_input,args.old_raw_directory/'index.json',args.old_authorization,oldindex,oldauth),
        ('new',args.input,args.raw_directory/'index.json',args.new_authorization,index,newauth)):
        descriptor=dict(identity_scope='components_only_tree_unrecorded',commit=None,source_sha256=None,identity=idx['identity'],source_sha256_pins=auth['source_sha256'],eos_table_sha256=auth['eos_table_sha256'])
        if owner=='new':descriptor['generator_dependencies']=auth['generator_dependencies']
        sources[owner]=dict(input=pin(inp),index=pin(idxpath),authorization=pin(authorization),reference_acceptance=pin(args.reference_acceptance),generation=descriptor)
    for owner,path in (('old',args.old_continuation_release),('new',args.new_continuation_release)):
        sources[owner]['continuation_authorization']=pin(path)
        sources[owner]['continuation_provenance_scope']='Supplemental true parent continuation receipt; not recorded in or added to original raw identity.'
    sources['old']['generation']['component_snapshot']=pin(args.old_generation_snapshot)
    sources['old']['generation']['physical_identity']=oldsnapshot['physical_identity']
    sources['new']['generation']['physical_identity']=oldsnapshot['physical_identity']
    lineage=dict(format='map.opacity.composite_lineage.v1',sources=sources,grid=dict(original_input=pin(args.old_input),nested_input=pin(args.input)),node_provenance=pin(nodepath),cached_references=dict(samples=pin(args.cached_samples),receipt=pin(args.cached_receipt)),union_training=dict(old_states=len(oldstates),new_states=len(newstates),union_states=len(training),old_new_overlap=0,cached_overlap=0,cached_unique_points=len(pointkeys)),consumed_nodes=len(provenance),owner_counts={owner:sum(row['owner']==owner for row in provenance) for owner in ('old','new')},physical_mask_inherited=True,original_axes_bitwise_retained=True)
    write_json(lineagepath,lineage)
    if sha256(ROOT/'data/eos/generated/solar-potential-v3.h5')!=case['identity']['EOS_table_sha256']:raise ValueError('assembly EOS table bytes changed')
    with h5py.File(ROOT/'data/eos/generated/solar-potential-v3.h5') as f:identity=dict(json.loads(bytes(f['metadata'][...]))['identity'])
    identity.update(eos_table_sha256=case['identity']['EOS_table_sha256'],continuum_model_sha256=hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':')).encode()).hexdigest())
    schema=ROOT/'data/opacity/logbicubic-schema-v1.json';protocol=ROOT/'data/opacity/c1-mixed-protocol-v1.json'
    if sha256(schema)!=model['numerical_schema_sha256'] or sha256(protocol)!=model['mixed_jet_protocol_sha256']:raise ValueError('assembly numerical schema/protocol changed')
    if sha256(protocol)!=case['identity']['protocol_sha256']:raise ValueError('mixed protocol changed')
    meta=dict(format='map_continuum_opacity_logbicubic_hermite_v1',qualification_status='prototype_only',coordinates='natural_log_rho_T',shape=[len(x),len(y)],means=['planck','rosseland'],jet_order=['F','Fx','Fy','Fxy'],numerical_schema='map.opacity.shared_log_hermite.v1',numerical_schema_sha256=sha256(schema),mixed_jet_protocol_sha256=sha256(protocol),identity=identity,units=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1'),raw_input_sha256=args.input_sha256,raw_index_sha256=args.index_sha256,old_raw_index_sha256=args.old_index_sha256,composite_lineage_sha256=sha256(lineagepath),node_provenance_manifest_sha256=sha256(nodepath),cached_screen_only=True)
    with h5py.File(tablepath,'x') as out:
        for name,data in [('logrho',x.astype('<f8')),('logT',y.astype('<f8')),('log_jets',jets.astype('<f8')),('jet_status',status),('valid_cell',valid),('mask_reason_flags',reasons)]:out.create_dataset(name,data=data)
        out.create_dataset('metadata',data=np.frombuffer(json.dumps(meta,sort_keys=True).encode(),dtype='u1'))
    report=dict(status='cached_direct_screen_passed_not_production_accepted' if not failed else 'cached_direct_screen_failed_refinement_or_representation_required',read_only_new_equilibrium_states=0,new_spectral_bases=0,input_sha256=args.input_sha256,raw_index_sha256=args.index_sha256,cached_samples_sha256=args.cached_samples_sha256,cached_receipt_sha256=args.cached_receipt_sha256,reference_acceptance_sha256=args.reference_acceptance_sha256,cached_source_identity=cached['source_model_identity'],current_C1_identity=identity,physical_fields_equal=True,old_physical_freeze_sha256=sha256(freeze),current_C1_model_manifest_sha256=sha256(ROOT/'data/opacity/continuum-model-c1-v1.json'),script_sha256=sha256(__file__),sample_count=n,expected_sample_count=expected,physical_cells=int(valid.sum()),original_physical_parent_cells=int(ov.sum()),samples_per_original_physical_parent_cell=4,unique_cell_sample_IDs=len(seen),unique_point_keys=len(pointkeys),complete_coverage=True,failed_points=len(failed),failed_sample_indices=failed,maximum_mean_relative_error=meanmax.tolist(),maximum_derivative_absolute_error=Dmax.tolist(),maximum_derivative_budget_ratio=Rmax.tolist(),certificates=certs,table=str(tablepath),table_sha256=sha256(tablepath),cached_errors_sha256=sha256(samplepath),elapsed_seconds=time.perf_counter()-started,qualification_status='prototype_only',fresh_executor_and_parent_holdouts_still_required=True)
    assembly=dict(format='map.opacity.composite_assembly.v1',lineage=pin(lineagepath),table=pin(tablepath),assembly_code=pin(__file__),assembly_source=dict(identity_scope='assembly_code_and_components',commit=None,source_sha256=None,components=[pin(Path(__file__).with_name(name)) for name in ('compare_interpolants.py','sources.py')]),qualification_status='prototype_only')
    write_json(assemblypath,assembly)
    report.update(generator_dependencies=newauth['generator_dependencies'],composite_lineage=pin(lineagepath),assembly_receipt=pin(assemblypath),node_provenance=pin(nodepath),union_training_states=len(training),cached_training_overlap=0)
    reportpath.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(report['status'],report['failed_points'],flush=True)

if __name__=='__main__':main()
