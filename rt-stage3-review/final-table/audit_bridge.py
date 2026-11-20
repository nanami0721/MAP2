#!/usr/bin/env python3
"""Recheck a qualification-only bundle without granting production acceptance."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BUNDLE = HERE / 'adaptive54-qualification-v1'


def pin(path):
    return {'path': str(path.relative_to(REPO)),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    spec = importlib.util.spec_from_file_location('bridge_verifier', BUNDLE / 'verify_runtime_data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = BUNDLE / 'RUNTIME_DATA.json'
    report = module.verify(manifest)
    controls = []
    for field, value in [('production_accepted', True), ('opacity_qualification', 0),
                         ('accepted_ledger', {'status': 'accepted'})]:
        bad = dict(report)
        bad[field] = value
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'RUNTIME_DATA.json'
            path.write_text(json.dumps(bad))
            try:
                module.verify(path)
            except ValueError as exc:
                if 'cannot assert production acceptance' not in str(exc):
                    raise
                controls.append({'mutated_field': field, 'rejected': True, 'reason': str(exc)})
            else:
                raise AssertionError('unsafe promotion accepted: ' + field)
    evidence_paths = [
        REPO / 'rt-stage3-review/ADAPTIVE54_OFFLINE_ACCEPTANCE_20261120.md',
        REPO / 'rt-stage3-review/thermal-only-butcher-fix-r1/CUMULATIVE_CONSTRAINT_EVIDENCE.md',
        REPO / 'rt-stage3-review/thermal-only-butcher-fix-r1/FINAL_HANDOFF.md',
        REPO / 'solver/src/rt/load_opacity.hpp',
        REPO / 'solver/tools/rt_stage3/offline_evidence.py',
        REPO / 'solver/tools/opacity/c1_evidence_manifest.py',
    ]
    result = {
        'format': 'map.opacity.final_table_disposition.v1',
        'status': 'identity_bridge_verified_production_blocked',
        'production_accepted': False, 'accepted_ledger': None,
        'offline_original_sha256': report['files']['offline_original']['sha256'],
        'qualification_runtime_sha256': report['physical_data']['opacity_table']['sha256'],
        'numerical_payload_sha256': report['numerical_equality']['numerical_payload_sha256'],
        'bitwise_numerical_payload_verified': True,
        'metadata_only_change': report['numerical_equality']['changed_metadata'],
        'bundle_files': [pin(p) for p in sorted(BUNDLE.iterdir()) if p.is_file()],
        'identity_negative_controls': controls,
        'production_blockers': [
            'Three named original cumulative gates remain FAIL; no waiver or cumulative storage allowance.',
            'User skipped final matrix; there is no completed final acceptance for the corrected source/table tuple.',
            'No independently authorized accepted-SHA ledger/report names this runtime table for production.',
        ],
        'retained_cumulative_failures': [
            {'case': 'thermal-planck', 'raw_defect_cgs': 0.009603060917333454,
             'original_limit_cgs': 0.001463542458929583, 'status': 'FAIL'},
            {'case': 'thermal-rosseland', 'raw_defect_cgs': 0.0025569819700264076,
             'original_limit_cgs': 0.0019671930463825292, 'status': 'FAIL'},
            {'case': 'near_extremum-planck', 'raw_defect_cgs': 0.12182842793464903,
             'original_limit_cgs': 0.037171962127719164, 'status': 'FAIL'},
        ],
        'new_simulations': 0, 'new_source_states': 0,
        'threshold_changes': False, 'runtime_state_corrections': False,
        'evidence_and_reviewed_policy_pins': [pin(p) for p in evidence_paths],
        'audit_script': pin(Path(__file__).resolve()),
    }
    (HERE / 'BRIDGE_AUDIT.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'negative_controls_rejected': len(controls),
                      'production_accepted': False, 'retained_cumulative_failures': 3}))


if __name__ == '__main__':
    main()
