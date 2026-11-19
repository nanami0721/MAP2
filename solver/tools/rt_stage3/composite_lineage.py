#!/usr/bin/env python3
"""Strict read-only flat two/three/four-source C1 assembly lineage; no chemistry/spectra/native.

The preassembly lineage does not include a table hash. A separate assembly
receipt binds that lineage to the resulting table, avoiding circular hashes.
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from final_qualification import read,sha,canonical


def validate(generation,root,data,pinner,expected_dependencies=None):
    root=Path(root).resolve()
    import offline_evidence as oe
    sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',root/'build/step2'))/'validation-python'))
    import numpy as np
    import h5py
    if generation.get('identity_scope')!='composite_lineage_v1' or generation.get('commit') is not None or generation.get('source_sha256') is not None:
        raise ValueError('composite lineage cannot invent a single historical whole-tree identity')
    lineage_path=pinner(generation['lineage_receipt']);lineage=read(lineage_path)
    assembly_path=pinner(generation['assembly_receipt']);assembly=read(assembly_path)
    order=('old','new','new_refinement','adaptive54_new_refinement')
    source_names=set(lineage.get('sources',{}))
    if lineage.get('format')!='map.opacity.composite_lineage.v1' or source_names not in [set(order[:n]) for n in (2,3,4)]:
        raise ValueError('composite lineage needs two, three or four named flat immutable sources')
    owners=order[:len(source_names)];refined=len(owners)>2;fourth=len(owners)==4;latest=owners[-1]
    prior_proofs={}
    if refined:
        prior=read(pinner(lineage['prior_lineage']));prior_assembly=read(pinner(lineage['prior_assembly']))
        if (prior.get('format')!='map.opacity.composite_lineage.v1' or set(prior.get('sources',{}))!=set(owners[:-1]) or
            any(lineage['sources'][owner]!=prior['sources'][owner] for owner in owners[:-1]) or
            prior_assembly.get('format')!='map.opacity.composite_assembly.v1' or prior_assembly.get('lineage')!=lineage['prior_lineage']):
            raise ValueError('prior flat source descriptors/assembly replaced or recursively composed')
        prior_table_path=pinner(prior_assembly['table'])
        historical_grid=['original_input','nested_input']+(['refined_input'] if fourth else [])
        if lineage['cached_references']!=prior['cached_references'] or any(lineage['grid'][k]!=prior['grid'][k] for k in historical_grid):raise ValueError('prior cached references or original geometry pins replaced')
        with pinner(prior['node_provenance']).open() as stream:
            inherited=[json.loads(line) for line in stream]
        prior_proofs={tuple(row['target']['key']):row for row in inherited}
        if len(prior_proofs)!=len(inherited) or len(inherited)!=prior['consumed_nodes']:raise ValueError('prior immutable node proof incomplete')
    if (assembly.get('format')!='map.opacity.composite_assembly.v1' or assembly.get('qualification_status')!='prototype_only' or
        assembly['lineage']!=generation['lineage_receipt'] or assembly['table']!=data['opacity_table']):
        raise ValueError('assembly table/lineage identity mismatch')
    pinner(assembly['lineage']);pinner(assembly['table']);pinner(assembly['assembly_code'])
    context=assembly['assembly_source']
    if context.get('identity_scope')!='assembly_code_and_components' or context.get('commit') is not None or context.get('source_sha256') is not None:
        raise ValueError('unsupported or dishonest assembly component identity')
    if not context.get('components'):raise ValueError('assembly component provenance missing')
    for entry in context['components']:pinner(entry)
    if lineage['grid']['original_input']!=lineage['sources']['old']['input'] or lineage['grid']['nested_input']!=lineage['sources']['new']['input']:
        raise ValueError('composite geometry/source input substitution')
    if refined and lineage['grid'].get('refined_input')!=lineage['sources']['new_refinement']['input']:raise ValueError('refined geometry/source input substitution')
    if fourth and lineage['grid'].get('adaptive_input')!=lineage['sources'][latest]['input']:raise ValueError('adaptive geometry/source input substitution')
    protocol=read(pinner(data['mixed_protocol']));eos_path=pinner(data['eos_table'])
    with h5py.File(eos_path) as eos_file:
        eos_meta=json.loads(bytes(eos_file['metadata'][...]))
    eos_identity=eos_meta['identity']
    for name in ['atomic_sha256','abundance_sha256','energy_zero']:
        if not eos_identity.get(name):raise ValueError('shared physical EOS identity incomplete')
    def physical_claim(claim,label):
        for key in ['atomic_sha256','abundance_sha256','energy_zero']:
            if claim.get(key)!=eos_identity[key]:raise ValueError('physical '+label+' '+key+' differs from EOS')
    schema=read(pinner(data['numerical_schema']))
    sources={};common=None
    for owner,source in lineage['sources'].items():
        paths={name:pinner(source[name]) for name in ['input','index','authorization','reference_acceptance']}
        case=read(paths['input']);index=read(paths['index']);auth=read(paths['authorization']);reference=read(paths['reference_acceptance']);history=source['generation']
        if case.get('source_namespace',owner)!=owner:raise ValueError('source namespace does not match its flat owner')
        identity=dict(input_sha256=source['input']['sha256'],runner_sha256=auth['runner_sha256'],authorization_sha256=source['authorization']['sha256'],reference_acceptance_sha256=source['reference_acceptance']['sha256'])
        if (auth.get('status')!='parent_authorized_global_c1_raw_collection' or auth['input_sha256']!=identity['input_sha256'] or
            index.get('status')!='all_raw_states_and_mixed_jets_complete_not_opacity_table' or index['identity']!=identity or
            reference.get('status')!='parent_accepted_direct_derivative_reference'):
            raise ValueError('composite source authorization/index/reference identity mismatch')
        if history.get('identity')!=identity or history.get('identity_scope')!='components_only_tree_unrecorded' or history.get('commit') is not None or history.get('source_sha256') is not None:
            raise ValueError('source component-only historical identity replaced')
        snapshot_pin=history.get('component_snapshot',history.get('snapshot_receipt'))
        snapshot=read(pinner(snapshot_pin)) if snapshot_pin else None
        physical_claim(history.get('physical_identity',{}),owner+' generation')
        if snapshot:
            physical_claim(snapshot.get('physical_identity',{}),owner+' snapshot')
            if snapshot.get('commit') is not None or snapshot.get('source_sha256') is not None:raise ValueError('historical component snapshot falsely claims whole tree')
            for key,value in [('raw_input_sha256',identity['input_sha256']),('raw_authorization_sha256',identity['authorization_sha256']),('raw_reference_acceptance_sha256',identity['reference_acceptance_sha256']),('EOS_table_sha256',data['eos_table']['sha256'])]:
                if snapshot.get(key)!=value:raise ValueError('source snapshot original receipt mismatch')
            dependencies=[dict(path=p['path'] if p['path'].startswith('solver/') else 'solver/'+p['path'],sha256=p['sha256']) for p in snapshot['components']]
        else:
            dependencies=auth.get('generator_dependencies')
            if not dependencies:raise ValueError('source lacks contemporaneous component bytes')
        # Old snapshots may be the only contemporaneous component record.
        if history.get('generator_dependencies') is not None and history['generator_dependencies']!=auth.get('generator_dependencies'):
            raise ValueError('source descriptor component receipt differs from authorization')
        bypath={entry['path']:entry['sha256'] for entry in dependencies}
        if len(bypath)!=len(dependencies) or not oe.closure(root,['solver/tools/opacity/c1_collect_states.py'])<=set(bypath):
            raise ValueError('source transitive physical component closure incomplete')
        if auth.get('generator_dependencies') and {p['path']:p['sha256'] for p in auth['generator_dependencies']}!=bypath:
            raise ValueError('authorization/source snapshot component bytes differ')
        for path,digest in bypath.items():
            current=oe.source_path(root,path)
            if sha(current)!=digest:raise ValueError('source physical component changed: '+path)
        if expected_dependencies is not None and any(bypath.get(p['path'])!=p['sha256'] for p in expected_dependencies):
            raise ValueError('offline report physical closure not attested by both sources')
        if (auth['eos_table_sha256']!=data['eos_table']['sha256'] or case['identity']['EOS_table_sha256']!=data['eos_table']['sha256'] or
            case['identity']['protocol_sha256']!=data['mixed_protocol']['sha256'] or history.get('eos_table_sha256')!=auth['eos_table_sha256'] or
            history.get('source_sha256_pins')!=auth['source_sha256']):
            raise ValueError('source shared EOS/protocol/source identity mismatch')
        for field,relative in [('derivative_helper_sha256','solver/tools/opacity/direct_derivatives.py'),('batched_helper_sha256','solver/tools/opacity/batched_derivatives.py')]:
            if reference[field]!=bypath[relative]:raise ValueError('source derivative acceptance helper mismatch')
        if case['identity']['bundle_sha256']!=bypath.get('solver/data/eos/solar-nonideal-microphysics-v3.json'):raise ValueError('source microphysics bundle identity mismatch')
        ledger={name:record['sha256'] for name,record in read(root/'solver/data/opacity/source-inventory-v1.json')['sources'].items()}
        if auth['source_sha256']!=ledger:raise ValueError('source raw ledger differs from frozen source inventory')
        if auth['runner_sha256']!=bypath['solver/tools/opacity/c1_collect_states.py'] or auth['mixed_certifier_sha256']!=bypath['solver/tools/opacity/c1_mixed_certify.py']:
            raise ValueError('source collector/certifier provenance mismatch')
        physical=dict(eos_table_sha256=auth['eos_table_sha256'],EOS_identity=eos_identity,microphysics_bundle_sha256=case['identity']['bundle_sha256'],
            old_table_sha256=case['identity']['old_table_sha256'],source_sha256=auth['source_sha256'],physical_helpers=bypath,protocol_sha256=case['identity']['protocol_sha256'])
        if common is None:common=physical
        elif physical!=common:raise ValueError('old/new common physical identities differ')
        declared=case['states'];expected={tuple(row['key']):row for row in declared}
        if len(expected)!=len(declared) or any(type(row['state_id']) is not int for row in declared) or {row['state_id'] for row in declared}!=set(range(len(declared))):raise ValueError('source input duplicate keys/local state IDs')
        groups={}
        for row in declared:
            key=tuple(row['key'])
            if key!=(float(row['x']).hex(),float(row['y']).hex()):raise ValueError('source input key/coordinate mismatch')
            groups.setdefault(key[1],set()).add(key)
        completed=index['completed']
        first=auth.get('first_batch_T_groups')
        if type(first) is not int or first<1:raise ValueError('source initial batch gate missing')
        if len(completed)>first:
            if not source.get('continuation_authorization'):raise ValueError('source continuation authorization missing')
            continuation=read(pinner(source['continuation_authorization']))
            if continuation.get('status')!='parent_accepted_first_c1_batch_continue' or continuation.get('authorization_sha256')!=source['authorization']['sha256']:
                raise ValueError('source continuation authorization belongs to different initial release')
        if len(completed)!=len(groups) or len({r['key'] for r in completed})!=len(completed):raise ValueError('source exact-T coverage incomplete')
        slim={};seen=set();stateids=set()
        for group in completed:
            receipt_path=paths['index'].parent/group['receipt'];receipt=read(pinner(dict(path=str(receipt_path),sha256=group['receipt_sha256'])))
            if receipt.get('status')!='complete' or receipt['identity']!=identity or receipt['states']!=group['states'] or group['key'] not in groups:
                raise ValueError('source completed receipt identity/count mismatch')
            raw_path=pinner(dict(path=str(paths['index'].parent/receipt['raw']),sha256=receipt['raw_sha256']))
            pop_path=pinner(dict(path=str(paths['index'].parent/receipt['populations']),sha256=receipt['populations_sha256']))
            keys=[];ids=[];rhos=[];temps=[]
            with raw_path.open() as stream:
                for line in stream:
                    row=json.loads(line);state=row['state'];key=tuple(state['key'])
                    if key in seen or key not in expected or key[1]!=group['key'] or state!=expected[key] or row['controls'].get('passed') is not True:
                        raise ValueError('source raw state missing/duplicate/replaced/control failure')
                    seen.add(key);stateids.add(state['state_id']);keys.append(key);ids.append(state['state_id']);rhos.append(state['rho']);temps.append(state['T'])
                    # Only data consumed by the read-only mixed certifier retained.
                    slim[key]=dict(reference={name:dict(fine=dict(means=value['fine']['means'],log_derivatives=value['fine']['log_derivatives']),
                        **({'coarse_forcing':dict(log_derivatives=value['coarse_forcing']['log_derivatives'])} if name=='order4' else {})) for name,value in row['reference'].items() if name in ['order2','order4']})
            if len(keys)!=receipt['states'] or set(keys)!=groups[group['key']]:raise ValueError('source group exact key coverage incomplete')
            with h5py.File(pop_path) as pop:
                meta=json.loads(bytes(pop['metadata'][...]))
                if meta['identity']!=identity or pop['state_id'].dtype.kind not in 'iu' or not np.array_equal(pop['state_id'][...],ids) or not np.array_equal(pop['rho'][...],rhos) or not np.array_equal(pop['T'][...],temps):
                    raise ValueError('source population shard identity/state ownership mismatch')
                if pop['solved'].shape!=(len(ids),) or not np.all(pop['solved'][...]==1) or pop['resolved_n'].shape[0]!=len(ids):raise ValueError('source population coverage incomplete')
                for start in range(0,len(ids),8):
                    if (not np.isfinite(pop['resolved_n'][start:start+8]).all() or np.any(pop['resolved_n'][start:start+8]<0)):raise ValueError('source populations nonfinite')
        if seen!=set(expected) or len(stateids)!=len(declared):raise ValueError('source full state-key coverage incomplete')
        nodes={tuple(row['base_state_key']):row for row in case['nodes']}
        for key,node in nodes.items():
            ni,nj=node['i'],node['j']
            if type(ni) is not int or type(nj) is not int or not 0<=ni<len(case['logrho']) or not 0<=nj<len(case['logT']):raise ValueError('source original node position invalid')
            if key!=(float(case['logrho'][ni]).hex(),float(case['logT'][nj]).hex()) or key not in expected:raise ValueError('source original node key/local position mismatch')
            if set(node['stencils'])!={'rho','T'}:raise ValueError('source mixed stencil axis coverage incomplete')
            for axis,stencil in node['stencils'].items():
                mode=protocol[stencil['mode']]
                if stencil['offsets']!=mode['offsets'] or stencil['weights']!=mode['weights'] or len(stencil['levels'])!=len(protocol['mixed_steps']):raise ValueError('source mixed stencil contract changed')
                for step,level in zip(protocol['mixed_steps'],stencil['levels']):
                    expected_keys=[]
                    for offset in stencil['offsets']:
                        xx=float.fromhex(key[0])+offset*step if axis=='rho' else float.fromhex(key[0])
                        yy=float.fromhex(key[1])+offset*step if axis=='T' else float.fromhex(key[1]);expected_keys.append([xx.hex(),yy.hex()])
                    if level['h']!=step or level['state_keys']!=expected_keys or any(tuple(k) not in expected for k in expected_keys):raise ValueError('source mixed stencil support keys incomplete/changed')
        if len(nodes)!=len(case['nodes']) or index['certified_nodes']!=len(nodes):raise ValueError('source nodal coverage incomplete')
        sources[owner]=dict(case=case,index=index,identity=identity,nodes=nodes,states=expected,rows=slim)
    training=set()
    for owner,source in sources.items():
        if training & set(source['states']):raise ValueError('new-only raw state keys overlap across sources')
        training.update(source['states'])
    old=sources['old']['case'];nested=sources[latest]['case']
    ox=np.asarray(old['logrho'],dtype='<f8');oy=np.asarray(old['logT'],dtype='<f8')
    ov=np.asarray(old['valid_cell'],dtype='u1');oreasons=np.asarray(old['mask_reason_flags'],dtype='<u2')
    if ov.shape!=(len(ox)-1,len(oy)-1) or oreasons.shape!=ov.shape or np.any(oreasons & ~np.uint16(1|8)) or not np.array_equal(ov,oreasons==0):raise ValueError('original physical mask/reasons invalid or numerical mask introduced')
    def consumed_of(mask):
        used=np.zeros((mask.shape[0]+1,mask.shape[1]+1),bool)
        for a,b in [(0,0),(1,0),(0,1),(1,1)]:used[a:a+mask.shape[0],b:b+mask.shape[1]]|=mask.astype(bool)
        return used
    def coordinates(xx,yy,used):return {(float(xx[i]).hex(),float(yy[j]).hex()) for i,j in zip(*np.where(used))}
    old_consumed=consumed_of(ov);oldkeys=coordinates(ox,oy,old_consumed)
    if set(sources['old']['nodes'])!=oldkeys:raise ValueError('old/new nodal source sets delete/overlap/miss consumed nodes')
    previouskeys=oldkeys;previous_case=old
    layer_geometry={}
    for owner in owners[1:]:
        case=sources[owner]['case'];xx=np.asarray(case['logrho'],dtype='<f8');yy=np.asarray(case['logT'],dtype='<f8')
        vv=np.asarray(case['valid_cell'],dtype='u1');rr=np.asarray(case['mask_reason_flags'],dtype='<u2');parents=np.asarray(case['physical_parent_cell'])
        pxx=np.asarray(previous_case['logrho'],dtype='<f8');pyy=np.asarray(previous_case['logT'],dtype='<f8')
        if (not np.array_equal(xx.view('u8'),ox.view('u8')) or not np.isfinite(yy).all() or np.any(np.diff(yy)<=0) or yy[0]!=oy[0] or yy[-1]!=oy[-1] or
            any(not np.any(yy.view('u8')==value.view('u8')) for value in pyy)):
            raise ValueError('original T node bits removed/modified or prior axes changed; rho refinement is unsupported')
        if vv.shape!=(len(xx)-1,len(yy)-1) or rr.shape!=vv.shape or not np.array_equal(vv,rr==0) or parents.shape!=vv.shape+(2,):raise ValueError('nested physical mask shape/reasons/parent invalid')
        for i,j in np.ndindex(vv.shape):
            physical_j=int(np.searchsorted(oy,(yy[j]+yy[j+1])/2,side='right')-1);prior_j=int(np.searchsorted(pyy,(yy[j]+yy[j+1])/2,side='right')-1)
            if (not 0<=physical_j<len(oy)-1 or tuple(parents[i,j])!=(i,physical_j) or not oy[physical_j]<=yy[j]<yy[j+1]<=oy[physical_j+1] or vv[i,j]!=ov[i,physical_j] or rr[i,j]!=oreasons[i,physical_j] or
                not 0<=prior_j<len(pyy)-1 or not pyy[prior_j]<=yy[j]<yy[j+1]<=pyy[prior_j+1] or vv[i,j]!=previous_case['valid_cell'][i][prior_j] or rr[i,j]!=previous_case['mask_reason_flags'][i][prior_j]):
                raise ValueError('original physical mask/reasons changed or prior parent changed in nested child')
        used=consumed_of(vv);currentkeys=coordinates(xx,yy,used)
        if set(sources[owner]['nodes'])!=currentkeys-previouskeys:raise ValueError('source node set overlaps/deletes/misses previous consumed nodes')
        layer_geometry[owner]=(xx,yy,vv,rr,used,currentkeys)
        if owner==latest:break
        previouskeys=currentkeys;previous_case=case
    if fourth:
        for field,value in [('candidate_epoch','adaptive54-full30324-v1'),('feedback_epoch','full30324-complete-validation-informed-99c72f4c-v1')]:
            if nested.get(field)!=value or lineage.get(field)!=value:raise ValueError('adaptive source/lineage complete-feedback epoch changed')
        py0=previous_case['logT'];splits=nested.get('split_prior_T_intervals');expected_y=[];mapping=[];parent_j=[]
        if not isinstance(splits,list) or any(type(j) is not int or not 0<=j<len(py0)-1 for j in splits) or sorted(set(splits))!=splits:raise ValueError('adaptive split interval set invalid')
        for j in range(len(py0)-1):
            mapping.append(len(expected_y));expected_y.append(py0[j]);parent_j.append(j)
            if j in splits:expected_y.append((float(py0[j])+float(py0[j+1]))/2);parent_j.append(j)
        mapping.append(len(expected_y));expected_y.append(py0[-1])
        if (not np.array_equal(np.asarray(nested['logT'],dtype='<f8').view('u8'),np.asarray(expected_y,dtype='<f8').view('u8')) or nested.get('prior_T_node_new_indices')!=mapping or nested.get('prior_cell_j')!=parent_j):raise ValueError('adaptive midpoint geometry/prior mappings changed')
    x,y,valid,reasons,consumed,targetkeys=layer_geometry[latest]
    if refined:
        px,py,pv,pr,pc,_=layer_geometry[owners[-2]]
        if set(prior_proofs)!=previouskeys:raise ValueError('prior node proof differs from prior consumed geometry')
        if any(row['owner'] not in owners[:-1] or tuple(row['target']['key']) not in sources[row['owner']]['nodes'] for row in prior_proofs.values()):raise ValueError('prior proof source owner invalid')
        with h5py.File(prior_table_path) as previous_table:
            prior_meta=json.loads(bytes(previous_table['metadata'][...]));prior_jets=previous_table['log_jets'][...];prior_status=previous_table['jet_status'][...]
            if (prior_meta.get('composite_lineage_sha256')!=lineage['prior_lineage']['sha256'] or prior_meta.get('node_provenance_manifest_sha256')!=prior['node_provenance']['sha256'] or not np.array_equal(previous_table['logrho'][...].view('u8'),px.view('u8')) or not np.array_equal(previous_table['logT'][...].view('u8'),py.view('u8')) or not np.array_equal(previous_table['valid_cell'][...],pv) or not np.array_equal(previous_table['mask_reason_flags'][...],pr) or prior_jets.shape!=(2,len(px),len(py),4) or not np.array_equal(prior_status,pc.astype(prior_status.dtype)) or not np.isfinite(prior_jets).all() or np.any(prior_jets[:,~pc,:]!=0)):
                raise ValueError('prior HDF geometry/mask/node bits coverage invalid')
        if prior['owner_counts']!={owner:sum(row['owner']==owner for row in prior_proofs.values()) for owner in owners[:-1]}:raise ValueError('prior owner counts differ from original proof')
    reused={tuple(node['point_key']):node for node in nested['reused_nodes']}
    if len(reused)!=len(nested['reused_nodes']) or set(reused)!=previouskeys:raise ValueError('nested original-certificate pin coverage incomplete')
    proof_path=pinner(lineage['node_provenance'])
    with proof_path.open() as stream:proofs=[json.loads(line) for line in stream]
    seen=set();owner_counts={owner:0 for owner in sources};maximum_mixed_ratio=0.
    helper_path=root/'solver/tools/opacity/c1_mixed_certify.py';spec=importlib.util.spec_from_file_location('composite_readonly_mixed',helper_path);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    with h5py.File(pinner(data['opacity_table'])) as table:
        if 'valid_cell' not in table:raise ValueError('composite HDF requires producer valid_cell dataset; valid alias is not accepted')
        meta=json.loads(bytes(table['metadata'][...]));jets=table['log_jets'][...];status=table['jet_status'][...]
        physical_claim(meta.get('identity',{}),'HDF')
        if (meta.get('format')!=schema['table_format'] or meta.get('coordinates')!=schema['coordinates'] or meta.get('means')!=schema['means'] or meta.get('jet_order')!=schema['jet_order'] or
            meta.get('units')!=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1')):raise ValueError('composite HDF producer format/units/jet convention mismatch')
        if (meta.get('qualification_status')!='prototype_only' or meta.get('composite_lineage_sha256')!=generation['lineage_receipt']['sha256'] or meta.get('node_provenance_manifest_sha256')!=lineage['node_provenance']['sha256'] or
            meta['identity']['eos_table_sha256']!=data['eos_table']['sha256'] or meta['identity']['continuum_model_sha256']!=canonical(read(pinner(data['model_manifest']))) or
            meta['numerical_schema_sha256']!=data['numerical_schema']['sha256'] or meta['mixed_jet_protocol_sha256']!=data['mixed_protocol']['sha256']):raise ValueError('composite table metadata/physical lineage mismatch')
        if (meta['shape']!=[len(x),len(y)] or jets.shape!=(2,len(x),len(y),4) or status.shape!=consumed.shape or
            not np.array_equal(table['logrho'][...].view('u8'),x.view('u8')) or not np.array_equal(table['logT'][...].view('u8'),y.view('u8')) or
            not np.array_equal(table['valid_cell'][...],valid) or not np.array_equal(table['mask_reason_flags'][...],reasons)):
            raise ValueError('composite HDF geometry/mask modified')
        if not np.array_equal(status,consumed.astype(status.dtype)) or not np.isfinite(jets).all() or np.any(jets[:,~consumed,:]!=0):raise ValueError('unused HDF nodes masquerade as valid or invalid values')
        for proof in proofs:
            target=proof['target'];i,j=target['i'],target['j'];key=tuple(target['key']);owner=proof['owner']
            if type(i) is not int or type(j) is not int or owner not in sources or not 0<=i<len(x) or not 0<=j<len(y) or not consumed[i,j] or key!=(float(x[i]).hex(),float(y[j]).hex()) or key in seen:
                raise ValueError('composite node ownership duplicate/invalid')
            source=sources[owner]
            if key not in source['nodes']:raise ValueError('node assigned to wrong source')
            if proof.get('original_identity',source['identity'])!=source['identity']:raise ValueError('node declared original identity differs from source')
            node=source['nodes'][key];original=proof['original']
            if any(type(original[k]) is not int for k in ['i','j','state_id']) or (original['i'],original['j'],original['state_id'])!=(node['i'],node['j'],source['states'][key]['state_id']):raise ValueError('original node/local state ID replaced')
            if owner in owners[:-1]:
                frozen=reused[key]
                if refined:
                    inherited=prior_proofs[key]
                    if frozen.get('owner')!=owner or inherited['owner']!=owner or inherited['original']!=original or inherited['certificate']!=proof['certificate']:raise ValueError('prior source owner/certificate/local state identity replaced')
                if ((frozen['i'],frozen['j'],frozen['original_i'],frozen['original_j'],frozen['original_base_state_id'])!=(i,j,node['i'],node['j'],source['states'][key]['state_id']) or
                    frozen['original_identity']!=source['identity'] or frozen['certificate']['sha256']!=proof['certificate']['sha256']):raise ValueError('old immutable certificate pin or original node provenance replaced')
                pinner(frozen['certificate'])
            certificate=read(pinner(proof['certificate']))
            if certificate['identity']!=source['identity'] or (certificate['i'],certificate['j'])!=(node['i'],node['j']) or certificate.get('certified') is not True:
                raise ValueError('source node certificate identity/position mismatch')
            if len(certificate['hierarchy'])!=2 or any(h.get('converged') is not True or h.get('passed') is not True for h in certificate['hierarchy']):raise ValueError('source mixed hierarchy coverage incomplete')
            stored=np.asarray(certificate['log_jets'],dtype='<f8')
            if stored.shape!=(2,4) or not np.array_equal(jets[:,i,j,:].view('u8'),stored.view('u8')):raise ValueError('assembled jet bytes differ from original certificate')
            if refined and owner in owners[:-1]:
                previous_target=prior_proofs[key]['target'];pi,pj=previous_target['i'],previous_target['j']
                if not 0<=pi<len(px) or not 0<=pj<len(py) or key!=(float(px[pi]).hex(),float(py[pj]).hex()) or not np.array_equal(prior_jets[:,pi,pj,:].view('u8'),stored.view('u8')):raise ValueError('prior HDF actual node bits or original target position replaced')
            moved=dict(node,i=i,j=j);rechecked=helper.certify(moved,nested,source['rows'],protocol)
            if 'recomputed_incident_mixed_budget' in proof and (not math.isfinite(proof['recomputed_incident_mixed_budget']) or not math.isclose(proof['recomputed_incident_mixed_budget'],rechecked['hierarchy'][0]['budget'],rel_tol=1e-13,abs_tol=0.)):raise ValueError('node declared incident mixed budget differs from actual geometry')
            if not rechecked['certified'] or not np.allclose(stored,np.asarray(rechecked['log_jets']),rtol=5e-13,atol=1e-13):raise ValueError('mixed certification fails actual nested incident-cell budget')
            for original_h,new_h in zip(certificate['hierarchy'],rechecked['hierarchy']):
                maximum_mixed_ratio=max(maximum_mixed_ratio,new_h['empirical_uncertainty']/new_h['budget'])
                if not math.isfinite(original_h['empirical_uncertainty']) or original_h['empirical_uncertainty']<0 or not math.isclose(original_h['empirical_uncertainty'],new_h['empirical_uncertainty'],rel_tol=5e-12,abs_tol=1e-13):raise ValueError('original mixed uncertainty differs from raw reconstruction')
            seen.add(key);owner_counts[owner]+=1
    if seen!=targetkeys or len(proofs)!=len(targetkeys) or owner_counts!=lineage['owner_counts'] or len(seen)!=lineage['consumed_nodes']:
        raise ValueError('composite consumed node union incomplete')
    cache=lineage['cached_references'];cached_path=pinner(cache['samples']);cached_receipt=read(pinner(cache['receipt']))
    expected_cache=4*int(ov.sum())
    if (cached_receipt.get('complete') is not True or cached_receipt['raw_samples_sha256']!=cache['samples']['sha256'] or cached_receipt['sample_count']!=expected_cache or
        cached_receipt['physical_eligible_cell_count']!=int(ov.sum()) or cached_receipt['samples_per_cell']!=4 or
        cached_receipt['derivative_reference_acceptance_sha256']!=lineage['sources']['old']['reference_acceptance']['sha256'] or
        cached_receipt['table_sha256']!=old['identity']['old_table_sha256']):raise ValueError('original cached reference provenance/coverage mismatch')
    cached_identity=cached_receipt['source_model_identity']
    if cached_identity.get('eos_table_sha256')!=data['eos_table']['sha256'] or any(cached_identity.get(k)!=eos_identity[k] for k in ['atomic_sha256','abundance_sha256','energy_zero']):raise ValueError('cached source physical identity mismatch')
    cachekeys=set();cellids=set()
    with cached_path.open() as stream:
        for line in stream:
            row=json.loads(line);i,j,sample=row['i'],row['j'],row['sample'];xx,yy=row['logrho'],row['logT'];key=(float(xx).hex(),float(yy).hex());id=(i,j,sample)
            if (any(type(value) is not int for value in [i,j,sample]) or not 0<=i<ov.shape[0] or not 0<=j<ov.shape[1] or not ov[i,j] or sample not in range(4) or id in cellids or key in cachekeys or key in training or
                not ox[i]<xx<ox[i+1] or not oy[j]<yy<oy[j+1]):raise ValueError('cached original point IDs/geometry/training exclusion violated')
            cachekeys.add(key);cellids.add(id)
    if len(cachekeys)!=expected_cache or any((int(i),int(j),s) not in cellids for i,j in zip(*np.where(ov)) for s in range(4)):
        raise ValueError('cached original parent-cell coverage incomplete')
    union=lineage['union_training']
    if union.get('cached_overlap')!=0 or union.get('cached_unique_points')!=len(cachekeys):raise ValueError('cached union provenance count false')
    if (union['old_states']!=len(sources['old']['states']) or union['new_states']!=len(sources['new']['states']) or union['union_states']!=len(training) or union['old_new_overlap']!=0):
        raise ValueError('composite training union receipt false')
    if refined and (union.get('new_refinement_states')!=len(sources['new_refinement']['states']) or union.get('all_source_pairwise_overlap')!=0):raise ValueError('third-source training union receipt false')
    if fourth and union.get('adaptive54_new_refinement_states')!=len(sources[latest]['states']):raise ValueError('fourth-source training union receipt false')
    pinner(dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)))
    return dict(validator_sha256=sha(__file__),maximum_mixed_uncertainty_to_nested_budget=maximum_mixed_ratio,consumed_nodes=len(seen),owner_counts=owner_counts,valid_child_cells=int(valid.sum()),unused_nodes=int((~consumed).sum()),old_training_states=len(sources['old']['states']),new_training_states=len(sources['new']['states']),**(dict(new_refinement_training_states=len(sources['new_refinement']['states'])) if refined else {}),**(dict(adaptive54_new_refinement_training_states=len(sources[latest]['states'])) if fourth else {}))
