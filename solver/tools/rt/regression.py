#!/usr/bin/env python3
"""Compare retained MHD/EOS numerical HDF5 datasets against frozen mainline binaries."""
import argparse, hashlib, json, os, pathlib, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
DEPS = pathlib.Path(os.environ.get('MAP_DEPENDENCY_ROOT', ROOT / 'build' / 'step2'))
sys.path.insert(0, str(DEPS / 'validation-python'))
import h5py, numpy as np
PAIRS = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]

def build(root, D, V):
    return root / 'build' / 'step2' / ('cpu-serial-release' + (f'-{D}d{V}v' if (D, V) != (2, 3) else ''))

def invoke(cmd, receipt):
    p = subprocess.run([str(v) for v in cmd], capture_output=True, text=True)
    receipt.write_text(json.dumps({
        'command': [str(v) for v in cmd],
        'returncode': p.returncode,
        'stdout': p.stdout,
        'stderr': p.stderr,
    }, indent=2) + '\n')
    if p.returncode:
        raise RuntimeError(f'command failed: {receipt}')

def numeric(path):
    result = {}
    with h5py.File(path, 'r') as f:

        def add(k, obj):
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in 'biufc' and (k != 'metadata'):
                result[k] = obj[:]
        f.visititems(add)
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', required=True)
    p.add_argument('--evidence', required=True)
    a = p.parse_args()
    e = pathlib.Path(a.evidence).resolve()
    e.mkdir(parents=True, exist_ok=False)
    baseline = pathlib.Path(a.baseline).resolve()
    rows = []
    for D, V in PAIRS:
        for physics in ['ideal_gas', 'solar_free_energy_table']:
            label = f'{physics}-{D}d{V}v'
            input = ROOT / 'solver' / 'inputs' / 'eos' / 'solar_free_energy' / f'{physics}-entropy-{D}d{V}v.ini'
            for root, which in [(baseline, 'baseline'), (ROOT, 'candidate')]:
                binary = build(root, D, V) / 'map_solver'
                out = e / f'{label}-{which}'
                invoke([binary, '--input', input, '--run-dir', out, '--no-vtk'], e / f'{label}-{which}-command.json')
                invoke([ROOT / 'scripts' / 'validate', '--suite', 'diagnostics', '--run-dir', out], e / f'{label}-{which}-validation.json')
            left = e / f'{label}-baseline'
            right = e / f'{label}-candidate'
            files = list(left.rglob('*.h5'))
            count = 0
            for f in files:
                a1 = numeric(f)
                a2 = numeric(right / f.relative_to(left))
                if a1.keys() != a2.keys():
                    raise RuntimeError('dataset names differ')
                for k in a1:
                    if not np.array_equal(a1[k], a2[k]):
                        raise RuntimeError(f'numerical regression: {f}:{k}')
                    count += 1
            rows.append({
                'case': label,
                'hdf5_files': len(files),
                'numeric_datasets': count,
                'bitwise_equal': True,
            })
            (e / 'results.json').write_text(json.dumps({'status': 'pass', 'cases': rows}, indent=2) + '\n')
    print(json.dumps({'status': 'pass', 'cases': rows}, indent=2))
if __name__ == '__main__':
    main()
