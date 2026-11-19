#!/usr/bin/env python3
"""Synthetic two-source lineage integrity controls; no physical source solve."""
import copy
import contextlib
import io
from unittest.mock import patch
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
import numpy as np
import h5py
import offline_evidence as oe
import composite_lineage as cl
from final_qualification import read,write,sha,canonical


def pin(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def json_dataset(f,name,value):f[name]=np.frombuffer(json.dumps(value).encode(),dtype='u1')


def fixture(base,third=False,fourth=False):
    third=third or fourth
    root=base/'source';root.mkdir();raw_source=root/'curve.dat';raw_source.write_text('fixture source bytes\n')
    for rel in oe.CORE:
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic identity fixture\n')
    collect=root/'solver/tools/opacity/c1_collect_states.py';collect.write_text('from c1_mixed_certify import certify\n')
    mixed=root/'solver/tools/opacity/c1_mixed_certify.py';mixed.write_text((ROOT/'solver/tools/opacity/c1_mixed_certify.py').read_text())
    for rel in oe.BUNDLES:
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}\n' if p.suffix=='.json' else 'fixture\n')
    inv=root/'solver/data/opacity/source-inventory-v1.json';inv.parent.mkdir(parents=True,exist_ok=True);write(inv,dict(sources={'curve.dat':dict(sha256=sha(raw_source))}))
    deps=[dict(path=rel,sha256=sha(root/rel)) for rel in sorted(oe.closure(root,['solver/tools/opacity/c1_collect_states.py']))]
    bundle=root/'solver/data/eos/solar-nonideal-microphysics-v3.json';deps.append(dict(path=str(bundle.relative_to(root)),sha256=sha(bundle)))
    data={}
    for key in ['model_manifest','numerical_schema','mixed_protocol']:
        p=base/(key+'.json')
        if key in ['numerical_schema','mixed_protocol']:p.write_bytes((ROOT/'solver/data/opacity'/('logbicubic-schema-v1.json' if key=='numerical_schema' else 'c1-mixed-protocol-v1.json')).read_bytes())
        else:write(p,dict(fixture=key))
        data[key]=pin(p)
    eos=base/'EOS.h5'
    with h5py.File(eos,'w') as f:json_dataset(f,'metadata',dict(identity=dict(atomic_sha256='a'*64,abundance_sha256='b'*64,energy_zero='fixture zero')))
    data['eos_table']=pin(eos);protocol=read(data['mixed_protocol']['path'])
    helper_spec=importlib.util.spec_from_file_location('fixture_mixed',mixed);helper=importlib.util.module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
    validator=root/'solver/tools/rt_stage3/offline_evidence.py';validator.parent.mkdir(parents=True,exist_ok=True);validator.write_text((ROOT/'solver/tools/rt_stage3/offline_evidence.py').read_text())
    sources={};cases={};certs={};rowmaps={}
    specs=[('old',[1.,2.,3.],[(i,j) for i in [0,1] for j in [0,1]]),('new',[1.,1.5,2.,3.],[(i,1) for i in [0,1]])]
    if third:specs.append(('new_refinement',[1.,1.25,1.5,2.,3.],[(i,1) for i in [0,1]]))
    if fourth:specs.append(('adaptive54_new_refinement',[1.,1.125,1.25,1.5,2.,3.],[(i,1) for i in [0,1]]))
    for owner,yvals,indices in specs:
        folder=base/owner;folder.mkdir();xvals=[0.,1.];states={};nodes=[]
        def add(x,y):
            key=(float(x).hex(),float(y).hex());states.setdefault(key,dict(key=list(key),x=x,y=y,rho=math.exp(x),T=math.exp(y)));return list(key)
        for i,j in indices:
            x=xvals[i];y=yvals[j];node=dict(i=i,j=j,base_state_key=add(x,y),stencils={})
            for axis in ['rho','T']:
                mode='centered';s=protocol[mode];levels=[]
                for step in protocol['mixed_steps']:
                    keys=[add(x+o*step if axis=='rho' else x,y+o*step if axis=='T' else y) for o in s['offsets']]
                    levels.append(dict(h=step,state_keys=keys))
                node['stencils'][axis]=dict(mode=mode,offsets=s['offsets'],weights=s['weights'],levels=levels)
            nodes.append(node)
        rows=sorted(states.values(),key=lambda z:(z['y'],z['x']))
        for index,row in enumerate(rows):row['state_id']=index
        case=dict(source_namespace=owner,identity=dict(EOS_table_sha256=data['eos_table']['sha256'],bundle_sha256=sha(bundle),protocol_sha256=data['mixed_protocol']['sha256'],old_table_sha256='c'*64),
            logrho=xvals,logT=yvals,valid_cell=[[1,0]] if owner=='old' else [[1]*(len(yvals)-2)+[0]],mask_reason_flags=[[0,8]] if owner=='old' else [[0]*(len(yvals)-2)+[8]],nodes=nodes,states=rows)
        if owner!='old':
            case['physical_parent_cell']=[[[0,0]]*(len(yvals)-2)+[[0,1]]]
            case['reused_nodes']=[]
            for previous_owner in cases:
                for previous in cases[previous_owner]['nodes']:
                    key=tuple(previous['base_state_key']);oldstate=next(row for row in cases[previous_owner]['states'] if tuple(row['key'])==key)
                    case['reused_nodes'].append(dict(i=previous['i'],j=yvals.index(float.fromhex(key[1])),point_key=list(key),original_i=previous['i'],original_j=previous['j'],original_base_state_id=oldstate['state_id'],original_identity=sources[previous_owner]['generation']['identity'],certificate=pin(certs[previous_owner][key]),**({'owner':previous_owner} if owner!='new' else {})))

        if owner=='adaptive54_new_refinement':
            py=cases['new_refinement']['logT'];case.update(candidate_epoch='adaptive54-full30324-v1',feedback_epoch='full30324-complete-validation-informed-99c72f4c-v1',split_prior_T_intervals=[0],prior_T_node_new_indices=[yvals.index(z) for z in py],prior_cell_j=[0,0,1,2,3])
        inp=folder/'input.json';write(inp,case);cases[owner]=case
        accept=folder/'reference.json';write(accept,dict(status='parent_accepted_direct_derivative_reference',derivative_helper_sha256=sha(root/'solver/tools/opacity/direct_derivatives.py'),batched_helper_sha256=sha(root/'solver/tools/opacity/batched_derivatives.py')))
        auth=folder/'authorization.json';write(auth,dict(status='parent_authorized_global_c1_raw_collection',first_batch_T_groups=1,input_sha256=sha(inp),runner_sha256=sha(collect),mixed_certifier_sha256=sha(mixed),source_sha256={'curve.dat':sha(raw_source)},eos_table_sha256=data['eos_table']['sha256'],**({'generator_dependencies':deps} if owner!='old' else {})))
        identity=dict(input_sha256=sha(inp),runner_sha256=sha(collect),authorization_sha256=sha(auth),reference_acceptance_sha256=sha(accept))
        groups={};slim={}
        for row in rows:
            x,y=row['x'],row['y'];F=.2*x+.3*y+.01*x*y;means=dict(planck=math.exp(F),rosseland=math.exp(F+.1));D=[[.2+.01*y,.3+.01*x]]*2
            reference={name:dict(fine=dict(means=means,log_derivatives=D),coarse_forcing=dict(log_derivatives=D)) for name in ['order2','order4']}
            raw=dict(state=row,reference=reference,controls=dict(passed=True));groups.setdefault(row['key'][1],[]).append(raw);slim[tuple(row['key'])]=raw
        completed=[]
        for gid,(key,rawrows) in enumerate(sorted(groups.items(),key=lambda item:float.fromhex(item[0]))):
            raw=folder/f'T{gid:04d}.states.jsonl';raw.write_text(''.join(json.dumps(r)+'\n' for r in rawrows));pop=folder/f'T{gid:04d}.populations.h5'
            with h5py.File(pop,'w') as f:
                json_dataset(f,'metadata',dict(identity=identity));f['state_id']=[r['state']['state_id'] for r in rawrows];f['rho']=[r['state']['rho'] for r in rawrows];f['T']=[r['state']['T'] for r in rawrows];f['solved']=np.ones(len(rawrows),dtype='u1');f['resolved_n']=np.ones((len(rawrows),2))
            receipt=folder/f'T{gid:04d}.json';write(receipt,dict(status='complete',identity=identity,states=len(rawrows),raw=raw.name,raw_sha256=sha(raw),populations=pop.name,populations_sha256=sha(pop)))
            completed.append(dict(key=key,states=len(rawrows),receipt=receipt.name,receipt_sha256=sha(receipt)))
        index=folder/'index.json';write(index,dict(status='all_raw_states_and_mixed_jets_complete_not_opacity_table',identity=identity,completed=completed,certified_nodes=len(nodes),new_states=0))
        generation=dict(identity_scope='components_only_tree_unrecorded',commit=None,source_sha256=None,identity=identity,physical_identity=dict(atomic_sha256='a'*64,abundance_sha256='b'*64,energy_zero='fixture zero'),source_sha256_pins={'curve.dat':sha(raw_source)},eos_table_sha256=data['eos_table']['sha256'])
        if owner=='old':
            snapshot=folder/'snapshot.json';write(snapshot,dict(physical_identity=dict(atomic_sha256='a'*64,abundance_sha256='b'*64,energy_zero='fixture zero'),raw_input_sha256=sha(inp),raw_authorization_sha256=sha(auth),raw_reference_acceptance_sha256=sha(accept),EOS_table_sha256=data['eos_table']['sha256'],components=[dict(path=p['path'].removeprefix('solver/'),sha256=p['sha256']) for p in deps]));generation['component_snapshot']=pin(snapshot)
        else:generation['generator_dependencies']=deps
        continuation=folder/'continuation.json';write(continuation,dict(status='parent_accepted_first_c1_batch_continue',authorization_sha256=sha(auth)))
        sources[owner]=dict(input=pin(inp),index=pin(index),authorization=pin(auth),continuation_authorization=pin(continuation),reference_acceptance=pin(accept),generation=generation);certs[owner]={};rowmaps[owner]=slim
        for node in nodes:
            cert=helper.certify(node,case,slim,protocol);assert cert['certified'];cert['identity']=identity;p=folder/f"jet-{node['i']}-{node['j']}.json";write(p,cert);certs[owner][tuple(node['base_state_key'])]=p
    cache=base/'cached.samples.jsonl';cache.write_text(''.join(json.dumps(dict(i=0,j=0,sample=s,logrho=.2+.15*s,logT=1.3))+'\n' for s in range(4)))
    cache_receipt=base/'cached.json';write(cache_receipt,dict(complete=True,raw_samples_sha256=sha(cache),sample_count=4,physical_eligible_cell_count=1,samples_per_cell=4,derivative_reference_acceptance_sha256=sources['old']['reference_acceptance']['sha256'],table_sha256='c'*64,source_model_identity=dict(eos_table_sha256=data['eos_table']['sha256'],atomic_sha256='a'*64,abundance_sha256='b'*64,energy_zero='fixture zero')))
    assembly_code=root/'solver/tools/opacity/assembly.py';assembly_code.write_text('# synthetic assembly fixture\n')
    prior_stage=None;ordered=list(sources)
    for count in range(2,len(ordered)+1):
        active=ordered[:count];target_owner=active[-1];case=cases[target_owner];ny=len(case['logT']);final=count==len(ordered);prefix='' if final else f'prior{count}-'
        provenance=[];jets=np.zeros((2,2,ny,4));status=np.zeros((2,ny),dtype='u1')
        for owner in active:
            for node in cases[owner]['nodes']:
                key=tuple(node['base_state_key']);i=node['i'];j=case['logT'].index(float.fromhex(key[1]));certificate=certs[owner][key];state=next(r for r in cases[owner]['states'] if tuple(r['key'])==key)
                provenance.append(dict(target=dict(i=i,j=j,key=list(key)),owner=owner,original=dict(i=node['i'],j=node['j'],state_id=state['state_id']),certificate=pin(certificate)))
                jets[:,i,j,:]=read(certificate)['log_jets'];status[i,j]=1
        proof=base/(prefix+'nodes.jsonl');proof.write_text(''.join(json.dumps(p)+'\n' for p in provenance));lineage_path=base/(prefix+'lineage.json')
        grid=dict(original_input=sources['old']['input'],nested_input=sources['new']['input'])
        if count>=3:grid['refined_input']=sources['new_refinement']['input']
        if count==4:grid['adaptive_input']=sources['adaptive54_new_refinement']['input']
        union=dict(old_states=len(cases['old']['states']),new_states=len(cases['new']['states']),union_states=sum(len(cases[o]['states']) for o in active),old_new_overlap=0,cached_overlap=0,cached_unique_points=4)
        if count>=3:union.update(new_refinement_states=len(cases['new_refinement']['states']),all_source_pairwise_overlap=0)
        if count==4:union['adaptive54_new_refinement_states']=len(cases['adaptive54_new_refinement']['states'])
        lineage=dict(format='map.opacity.composite_lineage.v1',sources={o:sources[o] for o in active},grid=grid,node_provenance=pin(proof),owner_counts={o:sum(z['owner']==o for z in provenance) for o in active},consumed_nodes=len(provenance),union_training=union,cached_references=dict(samples=pin(cache),receipt=pin(cache_receipt)))
        if count==4:lineage.update(candidate_epoch=case['candidate_epoch'],feedback_epoch=case['feedback_epoch'])
        if prior_stage:lineage.update(prior_lineage=prior_stage[0],prior_assembly=prior_stage[1])
        write(lineage_path,lineage);table=base/(prefix+'table.h5')
        with h5py.File(table,'w') as f:
            f['logrho']=np.array(case['logrho']);f['logT']=np.array(case['logT']);f['log_jets']=jets;f['jet_status']=status;f['valid_cell']=np.array(case['valid_cell'],dtype='u1');f['mask_reason_flags']=np.array(case['mask_reason_flags'],dtype='<u2')
            json_dataset(f,'metadata',dict(format='map_continuum_opacity_logbicubic_hermite_v1',coordinates='natural_log_rho_T',means=['planck','rosseland'],jet_order=['F','Fx','Fy','Fxy'],numerical_schema='map.opacity.shared_log_hermite.v1',units=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1'),qualification_status='prototype_only',shape=[2,ny],composite_lineage_sha256=sha(lineage_path),node_provenance_manifest_sha256=sha(proof),identity=dict(atomic_sha256='a'*64,abundance_sha256='b'*64,energy_zero='fixture zero',eos_table_sha256=data['eos_table']['sha256'],continuum_model_sha256=canonical(read(data['model_manifest']['path']))),numerical_schema_sha256=data['numerical_schema']['sha256'],mixed_jet_protocol_sha256=data['mixed_protocol']['sha256']))
        assembly_path=base/(prefix+'assembly.json');write(assembly_path,dict(format='map.opacity.composite_assembly.v1',qualification_status='prototype_only',lineage=pin(lineage_path),table=pin(table),assembly_code=pin(assembly_code),assembly_source=dict(identity_scope='assembly_code_and_components',commit=None,source_sha256=None,components=[pin(mixed)])))
        prior_stage=(pin(lineage_path),pin(assembly_path))
    data['opacity_table']=pin(table);generation=dict(identity_scope='composite_lineage_v1',lineage_receipt=pin(lineage_path),assembly_receipt=pin(assembly_path))
    return dict(root=root,data=data,generation=generation,base=base,lineage_path=lineage_path,assembly_path=assembly_path,table=table,proof=proof,deps=deps,raw_source=raw_source)


def refresh(c):
    lineage=read(c['lineage_path']);lineage['node_provenance']=pin(c['proof']);write(c['lineage_path'],lineage)
    with h5py.File(c['table'],'r+') as f:
        meta=json.loads(bytes(f['metadata'][...]));meta['composite_lineage_sha256']=sha(c['lineage_path']);meta['node_provenance_manifest_sha256']=sha(c['proof']);del f['metadata'];json_dataset(f,'metadata',meta)
    c['data']['opacity_table']=pin(c['table']);assembly=read(c['assembly_path']);assembly['lineage']=pin(c['lineage_path']);assembly['table']=pin(c['table']);write(c['assembly_path'],assembly)
    c['generation']['lineage_receipt']=pin(c['lineage_path']);c['generation']['assembly_receipt']=pin(c['assembly_path'])



def envelope(c):
    data=c['data'];original=[]
    for name,digest in oe.required_data(c['root']).items():
        path=c['raw_source'] if name.startswith('opacity_source:') else c['root']/name
        original.append(dict(name=name,path=str(path.resolve()),sha256=digest))
    checker=c['base']/'checker.json';write(checker,dict(scope='synthetic lineage control, not physical qualification'))
    report=c['base']/'offline-envelope.json'
    write(report,dict(format='map.opacity.offline_evidence.v1',status='pass',gate='opacity_global_values_derivatives',generation=c['generation'],
        identities=dict(table_sha256=data['opacity_table']['sha256'],eos_table_sha256=data['eos_table']['sha256'],model_identity_sha256=canonical(read(data['model_manifest']['path'])),model_manifest_file_sha256=data['model_manifest']['sha256'],numerical_schema_sha256=data['numerical_schema']['sha256'],mixed_protocol_sha256=data['mixed_protocol']['sha256']),
        generator_entrypoints=['solver/tools/opacity/c1_collect_states.py'],generator_dependencies=c['deps'],original_data=original,
        validation_dependencies=[pin(checker)],raw_evidence=[pin(c['assembly_path'])]))
    return report



def rewrite_new_geometry(c,mutate,owner="new"):
    """Coherently re-pin a synthetic new collection to test deeper geometry gates."""
    lineage=read(c['lineage_path']);source=lineage['sources'][owner];path=Path(source['input']['path']);case=read(path);mutate(case);write(path,case);source['input']=pin(path);lineage['grid']['adaptive_input' if owner=='adaptive54_new_refinement' else 'refined_input' if owner=='new_refinement' else 'nested_input']=pin(path)
    auth_path=Path(source['authorization']['path']);auth=read(auth_path);auth['input_sha256']=sha(path);write(auth_path,auth);source['authorization']=pin(auth_path)
    identity=source['generation']['identity'];identity.update(input_sha256=sha(path),authorization_sha256=sha(auth_path))
    continuation=Path(source['continuation_authorization']['path']);write(continuation,dict(status='parent_accepted_first_c1_batch_continue',authorization_sha256=sha(auth_path)));source['continuation_authorization']=pin(continuation)
    index_path=Path(source['index']['path']);index=read(index_path);index['identity']=identity
    for group in index['completed']:
        receipt_path=index_path.parent/group['receipt'];receipt=read(receipt_path);receipt['identity']=identity;pop=index_path.parent/receipt['populations']
        with h5py.File(pop,'r+') as f:del f['metadata'];json_dataset(f,'metadata',dict(identity=identity))
        receipt['populations_sha256']=sha(pop);write(receipt_path,receipt);group['receipt_sha256']=sha(receipt_path)
    write(index_path,index);source['index']=pin(index_path)
    rows=[json.loads(line) for line in c['proof'].read_text().splitlines()]
    for row in rows:
        if row['owner']==owner:
            certificate=Path(row['certificate']['path']);value=read(certificate);value['identity']=identity;write(certificate,value);row['certificate']=pin(certificate)
    c['proof'].write_text(''.join(json.dumps(row)+'\n' for row in rows));write(c['lineage_path'],lineage)
    with h5py.File(c['table'],'r+') as f:f['logT'][...]=case['logT'];f['valid_cell'][...]=case['valid_cell'];f['mask_reason_flags'][...]=case['mask_reason_flags']
    refresh(c)


def check(c):
    def pinner(p):
        path=Path(p['path']);assert path.is_absolute()
        if sha(path)!=p['sha256']:raise ValueError('pinned artifact changed')
        return path
    return cl.validate(c['generation'],c['root'],c['data'],pinner,c['deps'])


class CompositeTest(unittest.TestCase):
    def test_flat_four_source_union_and_strict_prior_preservation(self):
        with tempfile.TemporaryDirectory() as folder:
            c=fixture(Path(folder),fourth=True);r=check(c)
            self.assertEqual(r['owner_counts'],dict(old=4,new=2,new_refinement=2,adaptive54_new_refinement=2));self.assertEqual(r['adaptive54_new_refinement_training_states'],26);self.assertEqual(r['consumed_nodes'],10)
        for defect in ('missing_owner','duplicate_owner_proof','identity','old_bits','prior_descriptor','geometry','epoch'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as folder:
                c=fixture(Path(folder),fourth=True);l=read(c['lineage_path'])
                if defect=='missing_owner':l['sources'].pop('new_refinement');write(c['lineage_path'],l);refresh(c)
                elif defect=='duplicate_owner_proof':
                    rows=[json.loads(z) for z in c['proof'].read_text().splitlines()];rows[-1]=copy.deepcopy(rows[0]);c['proof'].write_text(''.join(json.dumps(z)+'\n' for z in rows));refresh(c)
                elif defect=='identity':
                    l['sources']['adaptive54_new_refinement']['generation']['identity']['runner_sha256']='0'*64;write(c['lineage_path'],l);refresh(c)
                elif defect=='epoch':l['feedback_epoch']='prefix5040';write(c['lineage_path'],l);refresh(c)
                elif defect=='prior_descriptor':
                    l['sources']['new_refinement']['generation']['identity']['runner_sha256']='0'*64;write(c['lineage_path'],l);refresh(c)
                elif defect=='geometry':
                    rewrite_new_geometry(c,lambda q:q['valid_cell'][0].__setitem__(0,0),owner='adaptive54_new_refinement')
                else:
                    ap=Path(l['prior_assembly']['path']);assembly=read(ap)
                    with h5py.File(assembly['table']['path'],'r+') as h:h['log_jets'][0,0,1,0]+=1e-7
                    assembly['table']=pin(assembly['table']['path']);write(ap,assembly);l['prior_assembly']=pin(ap);write(c['lineage_path'],l);refresh(c)
                with self.assertRaises(ValueError):check(c)

    def test_complete_union_and_historical_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            c=fixture(Path(folder));before=read(c['lineage_path']);r=check(c)
            self.assertEqual(r.pop('validator_sha256'),sha(ROOT/'solver/tools/rt_stage3/composite_lineage.py'))
            self.assertLessEqual(r.pop('maximum_mixed_uncertainty_to_nested_budget'),1.)
            self.assertEqual(r,dict(consumed_nodes=6,owner_counts=dict(old=4,new=2),valid_child_cells=2,unused_nodes=2,old_training_states=len(read(before['sources']['old']['input']['path'])['states']),new_training_states=len(read(before['sources']['new']['input']['path'])['states'])))
            self.assertEqual(read(c['lineage_path']),before)

    def test_fixture_uses_actual_producer_datasets_and_independent_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            c=fixture(Path(folder));sys.path.insert(0,str(ROOT/'scripts'));from opacity_reference import OpacityReference
            schema=read(ROOT/'solver/data/opacity/logbicubic-schema-v1.json')
            with h5py.File(c['table']) as f:self.assertEqual(set(f),set(schema['datasets']))
            reference=OpacityReference(c['table'],sha(c['table']));self.assertEqual(int(reference.valid.sum()),2)
            with h5py.File(c['table'],'r+') as f:f.move('valid_cell','valid')
            refresh(c)
            with self.assertRaisesRegex(ValueError,'requires producer valid_cell'):check(c)

    def test_coherently_repinned_physical_identity_claims_must_match_EOS(self):
        for field in ['atomic_sha256','abundance_sha256','energy_zero']:
            for where in ['HDF','old generation','new generation','old snapshot']:
                with self.subTest(field=field,where=where),tempfile.TemporaryDirectory() as folder:
                    c=fixture(Path(folder));lineage=read(c['lineage_path']);value='wrong zero' if field=='energy_zero' else 'e'*64
                    if where=='HDF':
                        with h5py.File(c['table'],'r+') as f:
                            meta=json.loads(bytes(f['metadata'][...]));meta['identity'][field]=value;del f['metadata'];json_dataset(f,'metadata',meta)
                    elif where=='old snapshot':
                        path=Path(lineage['sources']['old']['generation']['component_snapshot']['path']);snapshot=read(path);snapshot['physical_identity'][field]=value;write(path,snapshot);lineage['sources']['old']['generation']['component_snapshot']=pin(path)
                    else:lineage['sources'][where.split()[0]]['generation']['physical_identity'][field]=value
                    write(c['lineage_path'],lineage);refresh(c)
                    with self.assertRaisesRegex(ValueError,'physical '+where+' '+field):check(c)

    def test_missing_duplicate_or_wrong_owner_nodes_rejected(self):
        for mode in ['missing','duplicate','owner','local_id','declared_identity','declared_budget']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                c=fixture(Path(folder));rows=[json.loads(l) for l in c['proof'].read_text().splitlines()]
                if mode=='missing':rows.pop()
                if mode=='duplicate':rows[-1]=rows[0]
                if mode=='owner':rows[0]['owner']='new'
                if mode=='local_id':rows[0]['original']['state_id']+=1
                if mode=='declared_identity':rows[0]['original_identity']={'input_sha256':'f'*64}
                if mode=='declared_budget':rows[0]['recomputed_incident_mixed_budget']=1e20
                c['proof'].write_text(''.join(json.dumps(r)+'\n' for r in rows));refresh(c)
                with self.assertRaises(ValueError):check(c)

    def test_state_overlap_single_raw_and_historical_retag_rejected(self):
        for mode in ['overlap','single','retag','physical']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                c=fixture(Path(folder));lineage=read(c['lineage_path'])
                if mode=='overlap':lineage['sources']['new']=copy.deepcopy(lineage['sources']['old']);lineage['grid']['nested_input']=lineage['sources']['old']['input']
                if mode=='single':del lineage['sources']['new']
                if mode=='retag':lineage['sources']['old']['generation']['source_sha256']='d'*64
                if mode=='physical':lineage['sources']['new']['generation']['source_sha256_pins']={'curve.dat':'d'*64}
                write(c['lineage_path'],lineage);refresh(c)
                with self.assertRaises(ValueError):check(c)

    def test_HDF_mask_axis_jet_unused_or_production_relabel_rejected(self):
        for mode in ['mask','axis','jet','unused','production']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                c=fixture(Path(folder))
                with h5py.File(c['table'],'r+') as f:
                    if mode=='mask':f['valid_cell'][0,0]=0
                    if mode=='axis':f['logT'][1]+=1e-8
                    if mode=='jet':f['log_jets'][0,0,0,0]+=1e-9
                    if mode=='unused':f['jet_status'][0,3]=1
                    if mode=='production':
                        meta=json.loads(bytes(f['metadata'][...]));meta['qualification_status']='accepted';del f['metadata'];json_dataset(f,'metadata',meta)
                refresh(c)
                with self.assertRaises(ValueError):check(c)

    def test_missing_raw_group_and_false_original_uncertainty_rejected(self):
        for mode in ['raw','uncertainty']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                c=fixture(Path(folder));lineage=read(c['lineage_path'])
                if mode=='raw':
                    path=Path(lineage['sources']['old']['index']['path']);index=read(path);index['completed'].pop();write(path,index);lineage['sources']['old']['index']=pin(path);write(c['lineage_path'],lineage)
                else:
                    rows=[json.loads(l) for l in c['proof'].read_text().splitlines()];path=Path(next(row for row in rows if row['owner']=='new')['certificate']['path']);cert=read(path);cert['hierarchy'][0]['empirical_uncertainty']=0.;write(path,cert);next(row for row in rows if row['owner']=='new')['certificate']=pin(path);c['proof'].write_text(''.join(json.dumps(r)+'\n' for r in rows))
                refresh(c)
                with self.assertRaises(ValueError):check(c)


    def test_coherently_repinned_new_grid_cannot_remove_original_knot_or_mask(self):
        for mode in ['knot','mask']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                c=fixture(Path(folder))
                def change(case):
                    if mode=='knot':case['logT'][2]=float(np.nextafter(2.,3.))
                    else:case['valid_cell'][0][0]=0;case['mask_reason_flags'][0][0]=8
                rewrite_new_geometry(c,change)
                with self.assertRaisesRegex(ValueError,'original T node bits' if mode=='knot' else 'physical mask/reasons changed'):check(c)

    def test_certified_true_and_matching_HDF_cannot_replace_raw_mixed_result(self):
        with tempfile.TemporaryDirectory() as folder:
            c=fixture(Path(folder));rows=[json.loads(line) for line in c['proof'].read_text().splitlines()];row=next(row for row in rows if row['owner']=='new');path=Path(row['certificate']['path']);cert=read(path)
            self.assertTrue(cert['certified']);cert['log_jets'][0][3]+=1e-6;write(path,cert);row['certificate']=pin(path);c['proof'].write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with h5py.File(c['table'],'r+') as f:f['log_jets'][0,row['target']['i'],row['target']['j'],3]=cert['log_jets'][0][3]
            refresh(c)
            with self.assertRaisesRegex(ValueError,'actual nested incident-cell budget'):check(c)

    def test_original_certificate_nonjet_bytes_stay_pinned_to_nested_input(self):
        with tempfile.TemporaryDirectory() as folder:
            c=fixture(Path(folder));rows=[json.loads(line) for line in c['proof'].read_text().splitlines()];row=next(row for row in rows if row['owner']=='old');path=Path(row['certificate']['path']);cert=read(path)
            cert['hierarchy'][0]['budget']*=2;write(path,cert);row['certificate']=pin(path);c['proof'].write_text(''.join(json.dumps(r)+'\n' for r in rows));refresh(c)
            with self.assertRaisesRegex(ValueError,'old immutable certificate pin'):check(c)

    def test_continuation_and_cached_provenance_cannot_be_omitted_or_retagged(self):
        for mode in ['continuation_missing','continuation_wrong_auth','cached_missing','cached_count','cached_training_overlap']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                c=fixture(Path(folder));lineage=read(c['lineage_path'])
                if mode=='continuation_missing':del lineage['sources']['new']['continuation_authorization']
                if mode=='continuation_wrong_auth':
                    path=Path(lineage['sources']['new']['continuation_authorization']['path']);write(path,dict(status='parent_accepted_first_c1_batch_continue',authorization_sha256='f'*64));lineage['sources']['new']['continuation_authorization']=pin(path)
                if mode=='cached_missing':
                    path=Path(lineage['cached_references']['samples']['path']);path.write_text('\n'.join(path.read_text().splitlines()[:-1])+'\n');lineage['cached_references']['samples']=pin(path)
                    receipt=Path(lineage['cached_references']['receipt']['path']);r=read(receipt);r['raw_samples_sha256']=sha(path);write(receipt,r);lineage['cached_references']['receipt']=pin(receipt)
                if mode=='cached_count':lineage['union_training']['cached_unique_points']=3
                if mode=='cached_training_overlap':
                    path=Path(lineage['cached_references']['samples']['path']);rows=[json.loads(line) for line in path.read_text().splitlines()];rows[0].update(logrho=0.,logT=1.);path.write_text(''.join(json.dumps(row)+'\n' for row in rows));lineage['cached_references']['samples']=pin(path)
                    receipt=Path(lineage['cached_references']['receipt']['path']);r=read(receipt);r['raw_samples_sha256']=sha(path);write(receipt,r);lineage['cached_references']['receipt']=pin(receipt)
                write(c['lineage_path'],lineage);refresh(c)
                expected='continuation' if mode.startswith('continuation') else 'cached'
                with self.assertRaisesRegex(ValueError,expected):check(c)

    def test_offline_validator_and_readonly_CLI_dispatch_composite(self):
        with tempfile.TemporaryDirectory() as folder:
            c=fixture(Path(folder));report=envelope(c);original=c['lineage_path'].read_bytes()
            self.assertTrue(oe.validate(report,c['root'],c['data'],'opacity_global_values_derivatives'))
            data_path=c['base']/'data-bindings.json';write(data_path,c['data']);stream=io.StringIO()
            with contextlib.redirect_stdout(stream):oe.main(['--source-root',str(c['root']),'--data-bindings',str(data_path),'--data-bindings-sha256',sha(data_path),'--report',str(report),'--report-sha256',sha(report),'--gate','opacity_global_values_derivatives'])
            self.assertEqual(json.loads(stream.getvalue())['status'],'pass');self.assertEqual(c['lineage_path'].read_bytes(),original)
            changed=read(report);changed['generation']=read(c['lineage_path'])['sources']['old']['generation'];write(report,changed)
            with self.assertRaisesRegex(ValueError,'single-source'):oe.validate(report,c['root'],c['data'],'opacity_global_values_derivatives')

    def test_flat_third_source_preserves_each_original_owner_and_bits(self):
        with tempfile.TemporaryDirectory() as folder:
            c=fixture(Path(folder),third=True);result=check(c)
            self.assertEqual(result['owner_counts'],dict(old=4,new=2,new_refinement=2));self.assertEqual(result['consumed_nodes'],8)
            self.assertEqual(result['new_refinement_training_states'],26)

    def test_flat_third_source_rejects_inherited_replacements_and_overlap(self):
        for defect in ['descriptor','bits','owner','overlap','prior_axis','recursive']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as folder:
                c=fixture(Path(folder),third=True);lineage=read(c['lineage_path'])
                if defect=='descriptor':lineage['sources']['old']['generation']['physical_identity']['energy_zero']='replaced'
                if defect=='bits':
                    assembly=Path(lineage['prior_assembly']['path']);a=read(assembly);table=Path(a['table']['path'])
                    with h5py.File(table,'r+') as f:f['log_jets'][0,0,0,0]+=1e-6
                    a['table']=pin(table);write(assembly,a);lineage['prior_assembly']=pin(assembly)
                if defect=='overlap':
                    lineage['sources']['new_refinement']=copy.deepcopy(lineage['sources']['new']);lineage['grid']['refined_input']=lineage['sources']['new']['input']
                if defect=='recursive':lineage['sources']['fourth']=lineage['sources']['new_refinement']
                write(c['lineage_path'],lineage);refresh(c)
                if defect=='owner':rewrite_new_geometry(c,lambda case:case['reused_nodes'][0].update(owner='new'),owner='new_refinement')
                if defect=='prior_axis':rewrite_new_geometry(c,lambda case:case['logT'].__setitem__(2,1.6),owner='new_refinement')
                with self.assertRaises(ValueError):check(c)

    def test_manifest_composite_dispatch_and_single_snapshot_rejection(self):
        sys.path.insert(0,str(ROOT/'solver/tools/opacity'))
        spec=importlib.util.spec_from_file_location('composite_manifest_tested',ROOT/'solver/tools/opacity/c1_evidence_manifest.py');manifest=importlib.util.module_from_spec(spec);spec.loader.exec_module(manifest)
        with tempfile.TemporaryDirectory() as folder:
            c=fixture(Path(folder));report=envelope(c);data_path=c['base']/'data-bindings.json';write(data_path,c['data']);output=c['base']/'manifest.json'
            args=['manifest','--source-root',str(c['root']),'--data-bindings',str(data_path),'--data-bindings-sha256',sha(data_path),'--composite-lineage',str(c['lineage_path']),'--composite-lineage-sha256',sha(c['lineage_path']),'--assembly-receipt',str(c['assembly_path']),'--assembly-receipt-sha256',sha(c['assembly_path']),'--gate','opacity_global_values_derivatives',str(report),sha(report),'--output',str(output)]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError,'missing final_scored_reports'):manifest.main()
            self.assertFalse(output.exists())
            # Structural provenance can aggregate as its own gate; the old
            # synthetic cached reference cannot stand in for final random.
            r=read(report);r['gate']='opacity_physical_sources';write(report,r)
            n=args.index('opacity_global_values_derivatives');args[n]='opacity_physical_sources';args[n+2]=sha(report)
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):manifest.main()
            result=read(output);self.assertFalse(result['all_bound_gates_pass']);self.assertNotIn('actual_raw_generation_snapshot',result);self.assertEqual(result['verified_composite_coverage']['owner_counts'],dict(old=4,new=2))
            snapshot=read(c['lineage_path'])['sources']['old']['generation']['component_snapshot'];legacy=args[:7]+['--generation-snapshot',snapshot['path'],'--generation-snapshot-sha256',snapshot['sha256'],'--output',str(c['base']/'must-not-exist.json')]
            with patch.object(sys,'argv',legacy):
                with self.assertRaisesRegex(ValueError,'both source lineages'):manifest.main()
            self.assertFalse((c['base']/'must-not-exist.json').exists())


if __name__=='__main__':unittest.main()
