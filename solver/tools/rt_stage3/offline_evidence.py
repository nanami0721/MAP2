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
            # Bundle source keys are labels relative to their documented
            # original source root, not necessarily paths under solver/.
            required['eos_source:'+path]=digest
    inventory='solver/data/opacity/source-inventory-v1.json'
    required[inventory]=sha(root/inventory)
    for name,record in read(root/inventory)['sources'].items():required['opacity_source:'+name]=record['sha256']
    return required


def validate(report_path,root,data,gate,locator_overrides=None,final_acceptance=False):
    root=Path(root).resolve();report_path=Path(report_path);report=read(report_path);pins=[]
    if report.get('format')!='map.opacity.offline_evidence.v1' or report.get('gate')!=gate or gate not in GATES or report.get('status')!='pass':
        raise ValueError('offline physical gate absent/pending/failed')
    generation=report['generation']
    scope=generation.get('identity_scope','full_tree_recorded')
    for entry in data.values():checked_pin(entry);pins.append(entry)
    with Path(data['opacity_table']['path']).open('rb') as stream:signature=stream.read(8)
    if signature==b'\x89HDF\r\n\x1a\n':
        import os,sys,json
        sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',root/'build/step2'))/'validation-python'))
        import h5py
        with h5py.File(data['opacity_table']['path']) as f:metadata=json.loads(bytes(f['metadata'][...]))
        if any(metadata.get(k) for k in ['composite_lineage_sha256','node_provenance_manifest_sha256','old_raw_index_sha256']) and scope!='composite_lineage_v1':raise ValueError('composite table cannot use single-source generation evidence')

    overrides=locator_overrides or {}
    def pin_path(pin):
        key=pin.get('name',pin['path']);path=Path(overrides.get(key,pin['path']))
        if pin.get('source_relative'):path=source_path(root,str(path))
        elif not path.is_absolute():path=report_path.parent/path
        checked_pin(dict(path=str(path),sha256=pin['sha256']));pins.append(dict(path=str(path.resolve()),sha256=pin['sha256']))
        return path
    if scope=='composite_lineage_v1':
        from composite_lineage import validate as validate_composite
        validate_composite(generation,root,data,pin_path,report['generator_dependencies'])
    else:
        if scope=='full_tree_recorded':
            if not re.fullmatch('[0-9a-f]{40}',generation['commit']) or not re.fullmatch('[0-9a-f]{64}',generation['source_sha256']):
                raise ValueError('offline generation snapshot identity missing')
        elif scope=='components_only_tree_unrecorded':
            if generation.get('source_sha256') is not None or generation.get('commit') is not None:
                raise ValueError('unrecorded historical tree cannot receive a later git/source identity')
            if not generation.get('original_receipts'):raise ValueError('component-only history lacks original authorization/component receipts')
        else:raise ValueError('unknown offline generation identity scope')
        snapshot=read(pin_path(generation['snapshot_receipt']))
        if scope=='full_tree_recorded':
            if snapshot['commit']!=generation['commit'] or snapshot['source_sha256']!=generation['source_sha256']:
                raise ValueError('offline report re-signed a different generation snapshot')
        else:
            if snapshot.get('source_sha256') is not None or snapshot.get('commit') is not None:
                raise ValueError('component-only receipt falsely claims a complete historical tree')
            for pin in generation['original_receipts']:pin_path(pin)
            originals={pin['sha256'] for pin in generation['original_receipts']}
            for key in ['raw_input_sha256','raw_authorization_sha256','raw_reference_acceptance_sha256']:
                if key in snapshot and snapshot[key] not in originals:raise ValueError('original generation receipt missing: '+key)
            if 'EOS_table_sha256' in snapshot and snapshot['EOS_table_sha256']!=data['eos_table']['sha256']:
                raise ValueError('historical generation used a different EOS table')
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
    if scope=='full_tree_recorded':
        if snapshot['generator_dependencies']!=entries:raise ValueError('generation dependency receipt disagrees')
    elif scope=='components_only_tree_unrecorded':
        historical={('solver/'+p['path'] if not p['path'].startswith('solver/') else p['path']):p['sha256'] for p in snapshot['components']}
        if any(historical.get(path)!=pin['sha256'] for path,pin in byname.items()):
            raise ValueError('historical component bytes do not cover actual generator closure')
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
    if final_acceptance:
        from offline_scored_evidence import validate_final_scored_reports
        validate_final_scored_reports(report,data,gate,pin_path)
    pins.append(dict(path=str(report_path.resolve()),sha256=sha(report_path)))
    return pins


def main(argv=None):
    """Read-only CLI: validate recorded offline evidence, never regenerate it."""
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--data-bindings',type=Path,required=True)
    parser.add_argument('--data-bindings-sha256',required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--report-sha256',required=True)
    parser.add_argument('--gate',choices=sorted(GATES),required=True)
    args=parser.parse_args(argv)
    checked_pin(dict(path=str(args.data_bindings),sha256=args.data_bindings_sha256))
    checked_pin(dict(path=str(args.report),sha256=args.report_sha256))
    data=read(args.data_bindings)
    for pin in data.values():checked_pin(pin)
    before=sha(args.report)
    pins=validate(args.report.resolve(),args.source_root.resolve(),data,args.gate)
    if sha(args.report)!=before:raise ValueError('read-only evidence report changed during validation')
    print(json.dumps(dict(status='pass',gate=args.gate,report=dict(path=str(args.report.resolve()),sha256=before),
        validated_pins=len(pins),scope='read-only artifact identity/closure validation; original historical generation retained; no physical recomputation or new table acceptance')))


if __name__=='__main__':main()
