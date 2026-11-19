#!/usr/bin/env python3
"""Read-only aggregation of five coordinated offline opacity envelopes.

Never replace historical generation evidence with a later runtime source SHA.
"""
import argparse,json,sys
from pathlib import Path
import h5py
from sources import sha256

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-root',type=Path,required=True)
    ap.add_argument('--data-bindings',type=Path,required=True);ap.add_argument('--data-bindings-sha256',required=True)
    ap.add_argument('--generation-snapshot',type=Path,required=True);ap.add_argument('--generation-snapshot-sha256',required=True)
    ap.add_argument('--gate',nargs=3,action='append',default=[],metavar=('NAME','REPORT','SHA256'))
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();root=a.source_root.resolve()
    sys.path.insert(0,str(root/'solver/tools/rt_stage3'))
    from offline_evidence import GATES,validate
    from final_qualification import canonical
    if sha256(a.data_bindings)!=a.data_bindings_sha256 or sha256(a.generation_snapshot)!=a.generation_snapshot_sha256:raise ValueError('binding/provenance receipt changed')
    if a.output.exists():raise ValueError('new immutable evidence-manifest path required')
    data=json.loads(a.data_bindings.read_text())
    for name in ('opacity_table','eos_table','model_manifest','numerical_schema','mixed_protocol'):
        path=Path(data[name]['path'])
        if not path.is_absolute():path=(a.data_bindings.parent/path).resolve();data[name]['path']=str(path)
        if sha256(path)!=data[name]['sha256']:raise ValueError('candidate data binding changed: '+name)
    identities=dict(table_sha256=data['opacity_table']['sha256'],eos_table_sha256=data['eos_table']['sha256'],model_identity_sha256=canonical(json.loads(Path(data['model_manifest']['path']).read_text())),model_manifest_file_sha256=data['model_manifest']['sha256'],numerical_schema_sha256=data['numerical_schema']['sha256'],mixed_protocol_sha256=data['mixed_protocol']['sha256'])
    snapshot=json.loads(a.generation_snapshot.read_text())
    with h5py.File(data['opacity_table']['path']) as f:meta=json.loads(bytes(f['metadata'][...]))
    if meta.get('raw_input_sha256')!=snapshot['raw_input_sha256'] or meta['identity']['eos_table_sha256']!=identities['eos_table_sha256']:raise ValueError('candidate does not bind actual raw input/EOS')
    if meta['identity']['continuum_model_sha256']!=identities['model_identity_sha256'] or meta['numerical_schema_sha256']!=identities['numerical_schema_sha256'] or meta['mixed_jet_protocol_sha256']!=identities['mixed_protocol_sha256']:raise ValueError('HDF model/schema/protocol does not match data bindings')
    if any(meta['identity'].get(k)!=v for k,v in snapshot['physical_identity'].items()):raise ValueError('actual generation physical identity mismatch')
    gates={name:dict(status='pending',passed=False,reason='No reviewed offline envelope supplied') for name in sorted(GATES)};supplied=set()
    for name,path,digest in a.gate:
        if name not in GATES or name in supplied:raise ValueError('unknown/duplicate evidence gate')
        supplied.add(name);path=Path(path)
        if sha256(path)!=digest:raise ValueError('gate envelope SHA changed')
        report=json.loads(path.read_text())
        if report.get('format')!='map.opacity.offline_evidence.v1' or report.get('gate')!=name or report.get('identities')!=identities:raise ValueError('gate envelope artifact binding mismatch')
        status=report.get('status')
        if status not in ('pass','pending','fail'):raise ValueError('gate status must be pass/pending/fail')
        pins=[]
        if status=='pass':pins=validate(path,root,data,name)
        gates[name]=dict(status=status,passed=status=='pass',envelope=str(path.resolve()),envelope_sha256=digest,generation=report.get('generation'),checked_pins=pins)
    passed=all(g['passed'] for g in gates.values())
    out=dict(format='map.opacity.offline_evidence_manifest.v1',status='all_bound_gates_pass_external_parent_ledger_still_required' if passed else 'incomplete_or_failed_no_production_acceptance',identities=identities,table_qualification_status=meta.get('qualification_status'),actual_raw_generation_snapshot=dict(path=str(a.generation_snapshot.resolve()),sha256=a.generation_snapshot_sha256),gates=gates,all_bound_gates_pass=passed,new_equilibrium_states=0,new_spectral_bases=0,aggregation_script_sha256=sha256(__file__),offline_envelope_validator_sha256=sha256(root/'solver/tools/rt_stage3/offline_evidence.py'),production_acceptance='Separate parent accepted-SHA ledger and native/coupled final-runtime qualification required; never change table metadata or relabel generation sources.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(out['status'])

if __name__=='__main__':main()
