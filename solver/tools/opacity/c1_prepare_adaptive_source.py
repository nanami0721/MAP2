"""Convert reviewed adaptive54 inventories to unreleased collector inputs.

Standard-library preparation only: no opacity/EOS/KKT or certificate generation.
Every preflight artifact is pinned by its final receipt. Old owners and certificate
budgets stay immutable. The interval93 pilot is a separate diagnostic identity.
"""
import argparse
import copy
import hashlib
import json
import struct
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):
    return dict(path=str(path), sha256=digest(path))


def load_pin(value):
    path = Path(value['path'])
    if digest(path) != value['sha256']:
        raise ValueError('Reviewed artifact changed: ' + str(path))
    return path


def required_keys(node):
    result = {tuple(node['base_state_key'])}
    for stencil in node['stencils'].values():
        for level in stencil['levels']:
            result.update(map(tuple, level['state_keys']))
    return result


def prepare(preflight, output, receipt_sha256):
    receipt_path = preflight / 'FINAL_PREFLIGHT_RECEIPT.json'
    if digest(receipt_path) != receipt_sha256:
        raise ValueError('Final preflight receipt changed')
    receipt = json.loads(receipt_path.read_text())
    paths = {name: load_pin(value) for name, value in receipt['artifacts'].items()}
    geometry = json.loads(paths['GEOMETRY.json'].read_text())
    inventory = json.loads(paths['KEY_INVENTORY.json'].read_text())
    pilot = json.loads(paths['FIRST7T_PILOT.json'].read_text())
    lineage = json.loads(paths['FLAT4_LINEAGE_PREFLIGHT.json'].read_text())
    supports = [json.loads(line) for line in paths['SUPPORT_KEY_RECORDS.jsonl'].read_text().splitlines()]
    owners = [json.loads(line) for line in paths['REUSED_OWNER_AUDIT.jsonl'].read_text().splitlines()]
    states = [dict(value, state_id=i) for i, value in enumerate(inventory['keys'])]
    if len(states) != 43697 or len({tuple(s['key']) for s in states}) != 43697:
        raise ValueError('Exact adaptive54 key coverage missing')
    keyset = {tuple(s['key']) for s in states}
    nodes = []
    for record in supports:
        node = dict(i=record['i'], j=record['j'], base_state_key=record['base_key'], stencils=copy.deepcopy(record['stencils']))
        for stencil in node['stencils'].values():
            for level in stencil['levels']:
                level['state_keys'] = level.pop('keys')
        if not required_keys(node) <= keyset:
            raise ValueError('New node support missing')
        nodes.append(node)
    if len(nodes) != 3377 or len({s['key'][1] for s in states}) != 378:
        raise ValueError('Exact node/T count changed')
    physics_input = load_pin(lineage['sources']['new_refinement']['input'])
    old_identity = json.loads(physics_input.read_text())['identity']
    identity = {k: old_identity[k] for k in ('old_table_sha256', 'EOS_table_sha256', 'bundle_sha256', 'protocol_sha256', 'gaunt_source_sha256')}
    x, y = geometry['logrho'], geometry['logT']
    flat_mask = [v for row in geometry['valid_cell'] for v in row]
    flat_reasons = [v for row in geometry['mask_reason_flags'] for v in row]
    identity.update(script_sha256=digest(__file__), axes_sha256=hashlib.sha256(struct.pack('<' + 'd' * (len(x) + len(y)), *(x + y))).hexdigest(), physical_mask_sha256=hashlib.sha256(bytes(flat_mask) + struct.pack('<' + 'H' * len(flat_reasons), *flat_reasons)).hexdigest())
    reused = []
    for owner in owners:
        previous = owner['prior_provenance']
        load_pin(previous['certificate'])
        original = previous['original']
        reused.append(dict(i=owner['target_i'], j=owner['target_j'], point_key=previous['target']['key'], owner=previous['owner'], original_i=original['i'], original_j=original['j'], original_base_state_id=original['state_id'], certificate=previous['certificate'], original_identity=previous['original_identity'], new_incident_mixed_budget=owner['new_incident_mixed_budget'], original_empirical_uncertainty=owner['original_empirical_uncertainty'], maximum_uncertainty_budget_ratio=owner['maximum_uncertainty_budget_ratio'], prior_provenance=previous))
    if len(reused) != 8795 or max(v['maximum_uncertainty_budget_ratio'] for v in reused) > 1:
        raise ValueError('Old certificate coverage/budget changed')
    data = dict(format='map.opacity.adaptive54_source_input.v1', status='PREPARED_ONLY_NOT_SOURCE_RELEASE', candidate_epoch=receipt['candidate_epoch'], feedback_epoch=receipt['feedback_epoch'], identity=identity, **{k: geometry[k] for k in ('shape', 'logrho', 'logT', 'valid_cell', 'mask_reason_flags', 'physical_parent_cell', 'split_prior_T_intervals', 'prior_T_node_new_indices', 'prior_cell_j')}, geometry=pin(paths['GEOMETRY.json']), reviewed_preflight=pin(receipt_path), prior_lineage=lineage['prior_lineage'], prior_assembly=lineage['prior_assembly'], prior_node_provenance=lineage['prior_node_provenance'], counts=receipt['counts'], nodes=nodes, states=states, reused_nodes=reused, reused_owner_audit=pin(paths['REUSED_OWNER_AUDIT.jsonl']), physical_mask_inherited_without_reassessment=True, source_namespace='adaptive54_new_refinement', state_id_scope='Fourth source local IDs0..43696 in reviewed inventory order; all prior owners/IDs/certificates/uncertainties remain exact.', source_guards='Preparation only. No EOS/spectrum/KKT/source/certificate/native/holdout calls. Exact parent source release required before generation.')
    pilot_keys = {tuple(s['key']) for s in pilot['keys']}
    pilot_states = [s for s in states if tuple(s['key']) in pilot_keys]
    pilot_nodes = [n for n in nodes if required_keys(n) <= pilot_keys]
    if len(pilot_states) != 828 or len(pilot_nodes) != 64 or len({s['key'][1] for s in pilot_states}) != 7:
        raise ValueError('Exact interval93 pilot coverage missing')
    selected_pilot = dict(data, format='map.opacity.adaptive54_diagnostic_pilot_input.v1', source_namespace='adaptive54_interval93_diagnostic_only', states=pilot_states, nodes=pilot_nodes, reused_nodes=[], counts=dict(states=828, new_nodes=64, T_groups=7, basis_builds_2_and_4=14), state_id_scope='IDs retained from prepared full inventory for exact mapping; separate diagnostic input/authorization identity, never implicitly promoted into production.', diagnostic_only=True, pilot_inventory=pin(paths['FIRST7T_PILOT.json']), production_reuse='Not authorized; different input identity. Full production recomputation or separately reviewed identity-preserving protocol required.')
    if output.exists():
        raise ValueError('Fresh immutable preparation output required')
    output.mkdir(parents=True)
    result = {}
    for name, value in [('SOURCE_INPUT.json', data), ('PILOT_SOURCE_INPUT.json', selected_pilot)]:
        p = output / name
        p.write_text(json.dumps(value, indent=2) + '\n')
        result[name] = pin(p)
    report = dict(format='map.opacity.adaptive54_collector_preparation_receipt.v1', status='source_and_separate_diagnostic_inputs_prepared_not_released', preparation_code=pin(Path(__file__).resolve()), preflight=pin(receipt_path), inputs=result, counts=dict(states=len(states), nodes=len(nodes), T_groups=378, basis_builds=756, reused_owners=len(reused)), pilot_counts=dict(states=828, nodes=64, T_groups=7, basis_builds=14), old_owner_records_and_certificate_SHA_preserved=True, new_source_calls=0, new_equilibrium_solves=0, new_KKT_responses=0, new_spectra=0, new_certificates=0, new_holdout_draws=0, diagnostic_pilot_identity='Separate input, not production promotion; source release still absent.')
    report_path = output / 'PREPARATION_REPORT.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    return pin(report_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.preflight.resolve(), args.output.resolve(), args.receipt_sha256), indent=2))
