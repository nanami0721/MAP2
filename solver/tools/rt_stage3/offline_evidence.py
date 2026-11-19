#!/usr/bin/env python3
"""Verify offline identity/closure without pretending old data used new code."""
import ast
from pathlib import Path
import re
from final_qualification import read,sha,canonical,checked_pin

GATES={'opacity_physical_sources','opacity_spectral_cutoffs','opacity_global_values_derivatives','opacity_mixed_jets_seams','opacity_parent_holdout'}
CORE=['solver/tools/opacity/'+name+'.py' for name in ['continuum','sources','prepared','batched_derivatives','direct_derivatives']]+[
    'solver/tools/eos/'+name+'.py' for name in ['generate_free_energy','nonideal_chemistry','nonideal_thermodynamics','chemistry']]
BUNDLES=['solver/data/eos/'+name for name in ['solar-nonideal-microphysics-v3.json','solar-nonideal-composition-v1.json','solar-mixture-0p1-v1.json','abundance.txt','abundance_normalized.json']]


def source_path(root,relative):
    path=Path(relative)
    if path.is_absolute() or '..' in path.parts:raise ValueError('generator/source path must be safe source-relative')
    return root/path


def closure(root,entrypoints):
    pending=list(entrypoints)+CORE;seen=set()
    while pending:
        relative=pending.pop()
        if relative in seen:continue
        path=source_path(root,relative)
        if not path.is_file():raise ValueError('missing generator dependency: '+relative)
        seen.add(relative)
        if path.suffix!='.py':continue
        tree=ast.parse(path.read_text(),filename=str(path))
        for node in ast.walk(tree):
            modules=[]
            if isinstance(node,ast.Import):modules=[x.name for x in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:modules=[node.module]
            for module in modules:
                for directory in [path.parent,root/'solver/tools/opacity',root/'solver/tools/eos',root/'scripts']:
                    candidate=directory/(module.replace('.','/')+'.py')
                    if candidate.is_file():pending.append(str(candidate.relative_to(root)));break
    return seen


def required_data(root):
    required={relative:sha(source_path(root,relative)) for relative in BUNDLES}
    for relative in BUNDLES:
        if not relative.endswith('.json'):continue
        for path,digest in read(root/relative).get('source_files',{}).items():
            relative='solver/'+path if not path.startswith('solver/') else path
            required[relative]=digest
    inventory='solver/data/opacity/source-inventory-v1.json'
    required[inventory]=sha(root/inventory)
    for name,record in read(root/inventory)['sources'].items():required['opacity_source:'+name]=record['sha256']
    return required


def validate(report_path,root,data,gate,locator_overrides=None):
    root=Path(root).resolve();report_path=Path(report_path);report=read(report_path);pins=[]
    if report.get('format')!='map.opacity.offline_evidence.v1' or report.get('gate')!=gate or gate not in GATES or report.get('status')!='pass':
        raise ValueError('offline physical gate absent/pending/failed')
    generation=report['generation']
    if not re.fullmatch('[0-9a-f]{40}',generation['commit']) or not re.fullmatch('[0-9a-f]{64}',generation['source_sha256']):
        raise ValueError('offline generation snapshot identity missing')
    overrides=locator_overrides or {}
    def pin_path(pin):
        key=pin.get('name',pin['path']);path=Path(overrides.get(key,pin['path']))
        if pin.get('source_relative'):path=source_path(root,str(path))
        elif not path.is_absolute():path=report_path.parent/path
        checked_pin(dict(path=str(path),sha256=pin['sha256']));pins.append(dict(path=str(path.resolve()),sha256=pin['sha256']))
        return path
    snapshot=read(pin_path(generation['snapshot_receipt']))
    if snapshot['commit']!=generation['commit'] or snapshot['source_sha256']!=generation['source_sha256']:
        raise ValueError('offline report re-signed a different generation snapshot')
    expected=dict(table_sha256=data['opacity_table']['sha256'],eos_table_sha256=data['eos_table']['sha256'],
        model_identity_sha256=canonical(read(data['model_manifest']['path'])),model_manifest_file_sha256=data['model_manifest']['sha256'],
        numerical_schema_sha256=data['numerical_schema']['sha256'],mixed_protocol_sha256=data['mixed_protocol']['sha256'])
    if report['identities']!=expected:raise ValueError('offline physical table/model/schema/protocol identity mismatch')
    entries=report['generator_dependencies'];byname={pin['path']:pin for pin in entries}
    if len(byname)!=len(entries):raise ValueError('duplicate generator dependency')
    required=closure(root,report['generator_entrypoints'])
    if not required<=set(byname):raise ValueError('transitive generator closure incomplete')
    for relative,pin in byname.items():
        path=source_path(root,relative)
        if sha(path)!=pin['sha256']:raise ValueError('generator dependency changed: '+relative)
        pins.append(dict(path=str(path.resolve()),sha256=pin['sha256']))
    # The original snapshot must attest the same dependency bytes, including
    # untracked files if the historical generation worktree was not clean.
    if snapshot['generator_dependencies']!=entries:raise ValueError('generation dependency receipt disagrees')
    originals=report['original_data'];byname={pin['name']:pin for pin in originals}
    if len(byname)!=len(originals):raise ValueError('duplicate original physical data')
    required=required_data(root)
    if not set(required)<=set(byname):raise ValueError('original EOS/partition/opacity data manifest incomplete')
    for name,digest in required.items():
        if byname[name]['sha256']!=digest:raise ValueError('original physical data identity changed: '+name)
    for pin in originals:pin_path(pin)
    for field in ['validation_dependencies','raw_evidence']:
        if not report.get(field):raise ValueError('offline physical gate lacks '+field)
        for pin in report[field]:pin_path(pin)
    pins.append(dict(path=str(report_path.resolve()),sha256=sha(report_path)))
    return pins
