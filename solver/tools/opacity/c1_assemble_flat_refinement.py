"""Minimal flat-three/four-source array assembly; no source states or refinements created.

The existing two-source assembler remains frozen. This module prepares arrays
and lineage fields only; formal source/reference/qualification gates remain in
the strict composite validator and existing qualification replay.
"""
import copy,hashlib,json
from pathlib import Path
import h5py
import numpy as np
from c1_assemble_nested_cached import incident_budget,check_collection

OWNERS=('old','new','new_refinement')
FOURTH_OWNER='adaptive54_new_refinement'
FOUR_OWNERS=OWNERS+(FOURTH_OWNER,)
def source_order(sources):
    if set(sources)==set(OWNERS):return OWNERS
    if set(sources)==set(FOUR_OWNERS):return FOUR_OWNERS
    raise ValueError('exactly three or four named flat source namespaces required')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def read_pin(value):
    path=Path(value['path'])
    if sha(path)!=value['sha256']:raise ValueError('immutable flat source artifact changed '+str(path))
    return json.loads(path.read_text())
def flat_sources(prior,refinement):
    names=set(prior.get('sources',{}))
    if prior.get('format')!='map.opacity.composite_lineage.v1' or names not in ({'old','new'},set(OWNERS)):raise ValueError('prior must contain exactly two or three named flat sources')
    owner=FOURTH_OWNER if names==set(OWNERS) else 'new_refinement'
    result=copy.deepcopy(prior['sources']);result[owner]=copy.deepcopy(refinement)
    for owner,s in result.items():
        if not {'input','index','authorization','reference_acceptance','generation'}<=set(s):raise ValueError('flat source descriptor incomplete '+owner)
        if s['generation'].get('identity_scope')=='composite_lineage_v1' or 'sources' in s:raise ValueError('recursive source lineage is not allowed')
    claimed=read_pin(refinement['input']).get('source_namespace')
    if claimed is not None and claimed!=owner:raise ValueError('new source namespace does not match prior flat owner set')
    return result

def raw_namespaces(cases):
    owners=source_order(cases)
    result={};union=set()
    for owner in owners:
        states=cases[owner]['states'];mapping={tuple(s['key']):s['state_id'] for s in states}
        if len(mapping)!=len(states) or set(mapping.values())!=set(range(len(states))):raise ValueError('raw namespace duplicates or source IDs incomplete')
        if union&set(mapping):raise ValueError('raw source exact keys overlap')
        result[owner]=mapping;union.update(mapping)
    return result

def consumed_nodes(valid):
    result=np.zeros((valid.shape[0]+1,valid.shape[1]+1),dtype=bool)
    for di,dj in ((0,0),(1,0),(0,1),(1,1)):result[di:di+valid.shape[0],dj:dj+valid.shape[1]]|=valid.astype(bool)
    return result

def geometry_contract(original,previous,final,prior):
    x=np.asarray(final['logrho'],dtype='<f8');y=np.asarray(final['logT'],dtype='<f8');valid=np.asarray(final['valid_cell'],dtype='u1');reasons=np.asarray(final['mask_reason_flags'],dtype='<u2')
    px=np.asarray(previous['logrho'],dtype='<f8');py=np.asarray(previous['logT'],dtype='<f8')
    if not np.array_equal(prior['logrho'].view('u8'),px.view('u8')) or not np.array_equal(prior['logT'].view('u8'),py.view('u8')) or not np.array_equal(prior['valid_cell'],previous['valid_cell']) or not np.array_equal(prior['mask_reason_flags'],previous['mask_reason_flags']):raise ValueError('prior actual table geometry differs from prior source input')
    if not np.array_equal(x.view('u8'),px.view('u8')):raise ValueError('rho axis must retain original bits; rho refinement needs a separately audited extension')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x)<=0) or np.any(np.diff(y)<=0) or valid.shape!=(len(x)-1,len(y)-1) or reasons.shape!=valid.shape:raise ValueError('final geometry shape/order invalid')
    if any(float(z).hex() not in {float(q).hex() for q in x} for z in px) or any(float(z).hex() not in {float(q).hex() for q in y} for z in py):raise ValueError('prior axes are not retained bitwise')
    ox=np.asarray(original['logrho']);oy=np.asarray(original['logT']);ov=np.asarray(original['valid_cell']);oreasons=np.asarray(original['mask_reason_flags']);parents=np.asarray(final['physical_parent_cell'])
    if parents.shape!=valid.shape+(2,):raise ValueError('original physical parent map shape invalid')
    for i,j in np.ndindex(valid.shape):
        a,b=map(int,parents[i,j]);pi=int(np.searchsorted(px,(x[i]+x[i+1])/2,side='right')-1);pj=int(np.searchsorted(py,(y[j]+y[j+1])/2,side='right')-1)
        if not (0<=a<len(ox)-1 and 0<=b<len(oy)-1 and ox[a]<=x[i]<x[i+1]<=ox[a+1] and oy[b]<=y[j]<y[j+1]<=oy[b+1]):raise ValueError('final cell straddles original physical parent')
        if not (0<=pi<len(px)-1 and 0<=pj<len(py)-1 and px[pi]<=x[i]<x[i+1]<=px[pi+1] and py[pj]<=y[j]<y[j+1]<=py[pj+1]):raise ValueError('final cell straddles prior geometry')
        if valid[i,j]!=ov[a,b] or reasons[i,j]!=oreasons[a,b] or valid[i,j]!=prior['valid_cell'][pi,pj] or reasons[i,j]!=prior['mask_reason_flags'][pi,pj]:raise ValueError('original/prior physical mask inheritance changed')
    return x,y,valid,reasons

def adaptive_geometry_contract(previous,final):
    if final.get('candidate_epoch')!='adaptive54-full30324-v1' or final.get('feedback_epoch')!='full30324-complete-validation-informed-99c72f4c-v1':raise ValueError('adaptive candidate/complete-feedback epoch changed')
    py=previous['logT'];splits=final.get('split_prior_T_intervals');expected=[];mapping=[];parents=[]
    if not isinstance(splits,list) or any(type(j) is not int or not 0<=j<len(py)-1 for j in splits) or sorted(set(splits))!=splits:raise ValueError('adaptive split interval set invalid')
    for j in range(len(py)-1):
        mapping.append(len(expected));expected.append(py[j]);parents.append(j)
        if j in splits:expected.append((float(py[j])+float(py[j+1]))/2);parents.append(j)
    mapping.append(len(expected));expected.append(py[-1])
    if (not np.array_equal(np.asarray(final['logT'],dtype='<f8').view('u8'),np.asarray(expected,dtype='<f8').view('u8')) or
        final.get('prior_T_node_new_indices')!=mapping or final.get('prior_cell_j')!=parents):raise ValueError('adaptive midpoint geometry/prior mappings changed')


def assemble_flat_arrays(prior_lineage_pin,prior_assembly_pin,refinement_source,new_certificates=None):
    """Return new prototype arrays/proof, retaining old/new descriptors and IDs.

    new_certificates optionally maps exact keys to pinned paths, useful for
    synthetic fixtures; production defaults to existing collector filenames.
    No publication or formal qualification is implied by this array operation.
    """
    prior_lineage=read_pin(prior_lineage_pin);prior_assembly=read_pin(prior_assembly_pin)
    if prior_assembly['lineage']!=prior_lineage_pin:raise ValueError('prior assembly does not bind supplied lineage')
    sources=flat_sources(prior_lineage,refinement_source);owners=source_order(sources);latest=owners[-1];previous_owner=owners[-2];cases={o:read_pin(s['input']) for o,s in sources.items()};indices={o:read_pin(s['index']) for o,s in sources.items()};namespaces=raw_namespaces(cases)
    for owner,s in sources.items():
        auth=read_pin(s['authorization']);read_pin(s['reference_acceptance']);identity=s['generation']['identity']
        if indices[owner]['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table' or indices[owner]['identity']!=identity or identity['input_sha256']!=s['input']['sha256'] or identity['authorization_sha256']!=s['authorization']['sha256'] or identity['reference_acceptance_sha256']!=s['reference_acceptance']['sha256'] or auth['input_sha256']!=s['input']['sha256']:raise ValueError('source identity/completion does not match immutable descriptor')
        if len(indices[owner]['completed'])>auth['first_batch_T_groups']:
            if 'continuation_authorization' not in s:raise ValueError('source continuation receipt required')
            continuation=read_pin(s['continuation_authorization'])
            if continuation['status']!='parent_accepted_first_c1_batch_continue' or continuation['authorization_sha256']!=s['authorization']['sha256']:raise ValueError('source continuation identity mismatch')
        if auth['eos_table_sha256']!=sources['old']['generation']['eos_table_sha256'] or auth['source_sha256']!=sources['old']['generation']['source_sha256_pins']:raise ValueError('source physical input changed')
    # Bind actual completed raw keys/IDs, not only declared input state lists.
    for owner,s in sources.items():
        derived=dict(cases[owner],counts=dict(states=len(cases[owner]['states']),distinct_T=len({r['key'][1] for r in cases[owner]['states']})))
        actual=check_collection(Path(s['index']['path']).parent,indices[owner],derived)
        if actual!=namespaces[owner] or indices[owner]['certified_nodes']!=len(cases[owner]['nodes']):raise ValueError('actual raw namespace or certified-node coverage differs')
    table_path=Path(prior_assembly['table']['path'])
    if sha(table_path)!=prior_assembly['table']['sha256']:raise ValueError('prior actual HDF bytes changed')
    with h5py.File(table_path) as h:
        prior={k:h[k][...] for k in ('logrho','logT','log_jets','jet_status','valid_cell','mask_reason_flags')};metadata=json.loads(bytes(h['metadata'][...]))
    if metadata['composite_lineage_sha256']!=prior_lineage_pin['sha256'] or metadata['node_provenance_manifest_sha256']!=prior_lineage['node_provenance']['sha256']:raise ValueError('prior HDF lineage/proof binding changed')
    proof_path=Path(prior_lineage['node_provenance']['path'])
    if sha(proof_path)!=prior_lineage['node_provenance']['sha256']:raise ValueError('prior node proof changed')
    previous_rows=[json.loads(s) for s in proof_path.read_text().splitlines()];bykey={tuple(r['target']['key']):r for r in previous_rows}
    if len(bykey)!=len(previous_rows) or any(r['owner'] not in owners[:-1] for r in previous_rows):raise ValueError('prior node ownership invalid')
    if latest==FOURTH_OWNER:adaptive_geometry_contract(cases[previous_owner],cases[latest])
    x,y,valid,reasons=geometry_contract(cases['old'],cases[previous_owner],cases[latest],prior);case=cases[latest];jets=np.zeros((2,len(x),len(y),4),dtype='<f8');status=np.zeros((len(x),len(y)),dtype='u1');rows=[];reused=set()
    def consume(i,j,owner,original,certificate,prior_row=None):
        key=(float(x[i]).hex(),float(y[j]).hex());cert=read_pin(certificate)
        if status[i,j] or cert['identity']!=indices[owner]['identity'] or (cert['i'],cert['j'])!=(original['i'],original['j']) or namespaces[owner].get(key)!=original['state_id'] or not cert['certified']:raise ValueError('node source/certificate/original ID binding invalid')
        values=np.asarray(cert['log_jets'],dtype='<f8');budget=incident_budget(x,y,valid,i,j)
        if values.shape!=(2,4) or not np.all(np.isfinite(values)) or len(cert['hierarchy'])!=2 or any(not h['passed'] or not np.isfinite(h['empirical_uncertainty']) or not 0<=h['empirical_uncertainty']<=budget for h in cert['hierarchy']):raise ValueError('node mixed uncertainty exceeds final incident-cell budget')
        if prior_row is not None:
            pi,pj=prior_row['target']['i'],prior_row['target']['j']
            if not prior['jet_status'][pi,pj] or key!=(float(prior['logrho'][pi]).hex(),float(prior['logT'][pj]).hex()) or not np.array_equal(values.view('u8'),prior['log_jets'][:,pi,pj,:].view('u8')):raise ValueError('prior actual node bits/certificate mismatch')
        jets[:,i,j,:]=values;status[i,j]=1;rows.append(dict(target=dict(i=i,j=j,key=list(key)),owner=owner,original=copy.deepcopy(original),certificate=copy.deepcopy(certificate),original_identity=copy.deepcopy(cert['identity']),recomputed_incident_mixed_budget=budget))
    for node in case['reused_nodes']:
        i,j=node['i'],node['j'];key=tuple(node['point_key']);previous=bykey.get(key);owner=node['owner']
        original=dict(i=node['original_i'],j=node['original_j'],state_id=node['original_base_state_id'])
        if key in reused or previous is None or owner!=previous['owner'] or original!=previous['original'] or node['certificate']!=previous['certificate'] or node['original_identity']!=indices[owner]['identity'] or key!=(float(x[i]).hex(),float(y[j]).hex()):raise ValueError('prior immutable node was relabelled or remapped incorrectly')
        consume(i,j,owner,original,node['certificate'],previous);reused.add(key)
    if reused!=set(bykey):raise ValueError('prior consumed nodes not all retained exactly once')
    latest_raw=Path(sources[latest]['index']['path']).parent
    for node in case['nodes']:
        i,j=node['i'],node['j'];key=tuple(node['base_state_key'])
        if key in bykey or key!=(float(x[i]).hex(),float(y[j]).hex()):raise ValueError('latest source node is not a new consumed coordinate')
        certificate=new_certificates[key] if new_certificates is not None else pin(latest_raw/f'jet-{i:03d}-{j:03d}.json')
        consume(i,j,latest,dict(i=i,j=j,state_id=namespaces[latest][key]),certificate)
    used=consumed_nodes(valid)
    if not np.array_equal(status.astype(bool),used) or np.any(jets[:,~used,:]!=0):raise ValueError('consumed node ownership/unused finite-zero contract failed')
    if not np.array_equal(consumed_nodes(prior['valid_cell']),prior['jet_status'].astype(bool)) or len(bykey)!=int(prior['jet_status'].sum()):raise ValueError('prior proof/actual consumed nodes differ')
    return dict(logrho=x,logT=y,valid_cell=valid,mask_reason_flags=reasons,log_jets=jets,jet_status=status),rows,sources

def lineage_fields(prior_lineage_pin,prior_assembly_pin,sources,node_provenance_pin,rows):
    owners=source_order(sources);prior=read_pin(prior_lineage_pin)
    if set(prior['sources'])!=set(owners[:-1]) or any(sources[o]!=prior['sources'][o] for o in owners[:-1]):raise ValueError('historical source descriptors changed')
    cases={o:read_pin(sources[o]['input']) for o in owners};names=raw_namespaces(cases)
    cache=prior['cached_references']['samples'];cache_path=Path(cache['path'])
    if sha(cache_path)!=cache['sha256']:raise ValueError('original cached references changed')
    points=set();sampleids=set()
    with cache_path.open() as records:
        for r in map(json.loads,records):
            key=(float(r['logrho']).hex(),float(r['logT']).hex());sid=(r['i'],r['j'],r['sample'])
            if key in points or sid in sampleids:raise ValueError('cached reference duplicates')
            points.add(key);sampleids.add(sid)
    if points&set().union(*(set(v) for v in names.values())):raise ValueError('cached reference overlaps training namespace')
    if len(points)!=prior['union_training']['cached_unique_points']:raise ValueError('cached exact-key count changed')
    grid=copy.deepcopy(prior['grid']);grid['adaptive_input' if len(owners)==4 else 'refined_input']=copy.deepcopy(sources[owners[-1]]['input'])
    union=dict(old_states=len(names['old']),new_states=len(names['new']),new_refinement_states=len(names['new_refinement']),union_states=sum(map(len,names.values())),old_new_overlap=0,all_source_pairwise_overlap=0,cached_overlap=0,cached_unique_points=len(points))
    if len(owners)==4:union['adaptive54_new_refinement_states']=len(names[FOURTH_OWNER])
    epoch={}
    if len(owners)==4:
        adaptive_geometry_contract(cases[owners[-2]],cases[owners[-1]])
        epoch={k:cases[owners[-1]][k] for k in ('candidate_epoch','feedback_epoch')}
    return dict(format='map.opacity.composite_lineage.v1',**epoch,sources=copy.deepcopy(sources),grid=grid,prior_lineage=copy.deepcopy(prior_lineage_pin),prior_assembly=copy.deepcopy(prior_assembly_pin),node_provenance=copy.deepcopy(node_provenance_pin),cached_references=copy.deepcopy(prior['cached_references']),owner_counts={o:sum(r['owner']==o for r in rows) for o in owners},consumed_nodes=len(rows),union_training=union)

def publish_flat_prototype(prior_lineage_pin,prior_assembly_pin,refinement_source,output_prefix,new_certificates=None,metadata_template=None):
    """Publish a complete-source prototype, without claiming any accuracy gate.

    The first-column partial source can never enter here. Its diagnostic-only
    local patch is separate. Source/reference qualification and all cached/
    validation replays are still mandatory after this provenance assembly.
    """
    out=Path(output_prefix);paths={name:out.with_suffix(suffix) for name,suffix in [('table','.h5'),('proof','.node-provenance.jsonl'),('lineage','.lineage.json'),('assembly','.assembly.json'),('report','.json')]}
    if any(p.exists() for p in paths.values()):raise ValueError('new immutable prototype output prefix required')
    arrays,rows,sources=assemble_flat_arrays(prior_lineage_pin,prior_assembly_pin,refinement_source,new_certificates)
    prior_assembly=read_pin(prior_assembly_pin)
    with h5py.File(prior_assembly['table']['path']) as h:prior_metadata=json.loads(bytes(h['metadata'][...]))
    metadata=copy.deepcopy(metadata_template if metadata_template is not None else prior_metadata)
    if 'identity' not in metadata or ('identity' in prior_metadata and metadata['identity']!=prior_metadata['identity']):raise ValueError('prototype must retain actual prior physical/model identity')
    if metadata.get('format')!='map_continuum_opacity_logbicubic_hermite_v1':raise ValueError('actual producer metadata template required')
    out.parent.mkdir(parents=True,exist_ok=True)
    with paths['proof'].open('x') as journal:
        for row in rows:journal.write(json.dumps(row,allow_nan=False)+'\n')
    lineage=lineage_fields(prior_lineage_pin,prior_assembly_pin,sources,pin(paths['proof']),rows)
    paths['lineage'].write_text(json.dumps(lineage,indent=2,allow_nan=False)+'\n')
    latest=source_order(sources)[-1]
    metadata.pop('cached_screen_only',None)
    metadata.update(qualification_status='prototype_only',shape=[len(arrays['logrho']),len(arrays['logT'])],raw_input_sha256=sources[latest]['input']['sha256'],raw_index_sha256=sources[latest]['index']['sha256'],composite_lineage_sha256=sha(paths['lineage']),node_provenance_manifest_sha256=sha(paths['proof']),assembly_scope='complete_raw_provenance_only_accuracy_gates_pending')
    with h5py.File(paths['table'],'x') as h:
        for name,value in arrays.items():h[name]=value
        h['metadata']=np.frombuffer(json.dumps(metadata,sort_keys=True,allow_nan=False).encode(),dtype='u1')
    components=[pin(Path(__file__).with_name(name)) for name in ('c1_assemble_nested_cached.py','compare_interpolants.py','sources.py')]
    assembly=dict(format='map.opacity.composite_assembly.v1',lineage=pin(paths['lineage']),table=pin(paths['table']),assembly_code=pin(__file__),assembly_source=dict(identity_scope='assembly_code_and_components',commit=None,source_sha256=None,components=components),qualification_status='prototype_only')
    paths['assembly'].write_text(json.dumps(assembly,indent=2,allow_nan=False)+'\n')
    report=dict(format='map.opacity.flat_refinement_assembly.v1',status='assembled_unqualified_prototype',qualification_status='prototype_only',table=pin(paths['table']),lineage=pin(paths['lineage']),assembly=pin(paths['assembly']),node_provenance=pin(paths['proof']),prior_lineage=copy.deepcopy(prior_lineage_pin),prior_assembly=copy.deepcopy(prior_assembly_pin),owner_counts=lineage['owner_counts'],consumed_nodes=len(rows),valid_cells=int(arrays['valid_cell'].sum()),unused_nodes=int((arrays['jet_status']==0).sum()),new_equilibrium_solves=0,new_spectral_bases=0,accuracy_gates_executed=False,scope='All named flat raw source namespaces complete; historical descriptors/IDs/certificates/actual bits retained. No cached/fresh/targeted/parent/cutoff/coupled numerical gate is supplied by this assembly operation.')
    paths['report'].write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return paths
