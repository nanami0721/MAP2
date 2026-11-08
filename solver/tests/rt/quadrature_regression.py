#!/usr/bin/env python3
"""Exercise normal run/validate entry points after building D1V1 CPU Serial.

python3 solver/tests/rt/quadrature_regression.py --evidence /tmp/unique-rt-angles
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
DEPS = Path(os.environ.get('MAP_DEPENDENCY_ROOT', ROOT / 'build/step2'))
sys.path[:0] = [str(DEPS / 'validation-python'), str(ROOT / 'solver/tools/rt')]
from reference import angles, h5py, np, write_fixture
from qualify import angular_moments, make_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', required=True)
    parser.add_argument('--preset', default='cpu-serial-release')
    args = parser.parse_args()
    evidence = Path(args.evidence).resolve()
    evidence.mkdir(parents=True, exist_ok=False)
    rows, arrays = [], {}
    for requested in ['default', 'LSE_S4', 'Carlson_A4', 'A4', 'GL', 'custom']:
        case = dict(ndim=1, shape=[8], fixture='manufactured')
        if requested != 'default':
            case['rule'] = requested
        if requested == 'GL':
            case['polar'] = 8
        if requested == 'custom':
            case['directions'] = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
        config = write_fixture(case, evidence / ('input-' + requested))
        if requested == 'default':
            c = json.loads(config.read_text())
            del c['quadrature']['rule']
            config.write_text(json.dumps(c, indent=2) + '\n')
        run = evidence / ('run-' + requested)
        command = [str(ROOT / 'scripts/run-rt'), '--preset', args.preset,
                   '--ndim', '1', '--ncomp', '1', '--input', str(config), '--run-dir', str(run)]
        launched = subprocess.run(command, text=True, capture_output=True, check=True)
        assert ('Deprecated quadrature' in launched.stderr) == (requested == 'A4')
        summary = json.loads((run / 'summary.json').read_text())
        canonical = 'LSE_S4' if requested in ('default', 'A4') else requested
        q = summary['quadrature']
        assert q['rule'] == canonical
        assert q['requested_rule'] == ('LSE_S4' if requested == 'default' else requested)
        assert q['polar'] == (8 if requested == 'GL' else None)
        with h5py.File(run / 'rt.h5') as f:
            arrays[requested] = {k: f[k][:] for k in f}
            n, w = angles(canonical, 8 if requested == 'GL' else 4, case.get('directions'))
            assert q['count'] == len(w)
            np.testing.assert_allclose(f['angles'][:], n, rtol=0, atol=5e-15)
            np.testing.assert_allclose(f['weights'][:], w, rtol=0, atol=5e-15)
        moments = angular_moments(run / 'rt.h5', canonical, 2e-14) if requested != 'custom' else None
        validation = subprocess.run([str(ROOT / 'scripts/validate-rt'), str(run)], text=True, capture_output=True, check=True)
        row = dict(requested=requested, quadrature=q, moments=moments,
                   validation=json.loads(validation.stdout), stderr=launched.stderr)
        rows.append(row)
        (evidence / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
    for requested in ['default', 'A4']:
        for key, values in arrays['LSE_S4'].items():
            assert np.array_equal(values, arrays[requested][key]), (requested, key)
    rules = {c['rule'] for c in make_plan()['cases'] if c['id'].startswith('angles-')}
    assert {'LSE_S4', 'Carlson_A4', 'A4', 'GL'} <= rules
    print(f'PASS: six normal run/validate paths, moments, metadata, alias/default identity: {evidence}')


if __name__ == '__main__':
    main()
