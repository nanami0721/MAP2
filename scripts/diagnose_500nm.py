#!/usr/bin/env python3
"""Direct 500 nm continuum diagnostic from the frozen MAP six-process model."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np


ROOT = next((p for p in Path(__file__).resolve().parents
             if (p / 'solver/tools/opacity/continuum.py').is_file()), Path.cwd())
RELEASE_PATH = Path('rt-stage3-review/final-table/adaptive54-qualification-v1')
SNAPSHOT_PATH = Path('solver/data/opacity/c1-generation-source-snapshot-v1.json')
SOURCE_PATH = Path('rt-stage3-review/opacity-sources')
RELEASE = ROOT / RELEASE_PATH
SNAPSHOT = ROOT / SNAPSHOT_PATH
SOURCE_DIR = ROOT / SOURCE_PATH
QUALIFICATION_TABLE_SHA256 = '1eab184170718ad0654ae043595c5fb320be5f589c20f15dc8413dd5fef579ec'
PARTS = ('HI_bf', 'HeI_bf', 'HeII_bf', 'ion_ff', 'Hminus_bf', 'Hminus_ff')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_source(path, expected):
    received = sha256(path)
    if received != expected:
        raise ValueError(f'{path}: expected SHA256 {expected}, received {received}')
    return received


def containing_cell(x, axis):
    return min(int(np.searchsorted(axis, x, side='right')) - 1, len(axis) - 2)


def table_status(x, y, xr, yt, flags):
    if x < xr[0] or x > xr[-1] or y < yt[0] or y > yt[-1]:
        return 'out_of_domain', None
    i, j = containing_cell(x, xr), containing_cell(y, yt)
    choices_i = (i, i - 1) if i and x == xr[i] else (i,)
    choices_j = (j, j - 1) if j and y == yt[j] else (j,)
    if any(flags[a, b] == 0 for a in choices_i for b in choices_j):
        return 'valid', 0
    return 'masked', int(flags[i, j])


def column_tau(z, alpha, dz):
    """Piecewise-constant cells if dz is known, trapezoid on nodes otherwise."""
    if dz is None:
        increments = (alpha[1:] + alpha[:-1]) * np.diff(z) / 2
        return np.r_[np.cumsum(increments[::-1])[::-1], 0.0]
    dz = np.asarray(dz)
    if not np.all(np.isfinite(dz) & (dz > 0)):
        raise ValueError('all cell widths must be positive and finite')
    if not np.allclose(np.diff(z), (dz[:-1] + dz[1:]) / 2, rtol=1e-8, atol=1e-5):
        raise ValueError('cell geometry has gaps/overlap or centers disagree with widths')
    increments = alpha * dz
    return np.r_[np.cumsum(increments[:0:-1])[::-1], 0.0] + increments / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('column', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repo', default=ROOT, type=Path, help='MAP repository containing solver/')
    parser.add_argument('--sources', type=Path, help='directory of raw Stage 3 spectral sources')
    parser.add_argument('--runtime-data', type=Path, help='directory of pinned Stage 3 qualification HDF5 files')
    parser.add_argument('--z', default='z_cm', help='input height column')
    parser.add_argument('--cm-per-z', type=float, default=1.0)
    parser.add_argument('--rho', default='rho_g_cm3', help='input density column in g/cm³')
    parser.add_argument('--temperature', default='T_K', help='input temperature column in K')
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument('--dz', help='input cell width column in same length units as height')
    geometry.add_argument('--uniform-cells', action='store_true', help='input heights are centers of equal width cells')
    args = parser.parse_args()
    repo = args.repo.resolve()
    raw_sources = args.sources if args.sources is not None else repo / SOURCE_PATH
    runtime_data = args.runtime_data if args.runtime_data is not None else repo / RELEASE_PATH
    receipt = args.output.with_suffix('.json')
    if receipt == args.output or args.output.exists() or receipt.exists():
        raise ValueError('choose a new CSV output and sidecar path')
    if not math.isfinite(args.cm_per_z) or args.cm_per_z <= 0:
        raise ValueError('height scale must be positive and finite')
    if args.column.suffix.lower() == '.json':
        source_column = json.loads(args.column.read_text())
        column = [dict(zip(source_column['columns'], values, strict=True)) for values in source_column['data']]
    else:
        with args.column.open(newline='') as stream:
            column = list(csv.DictReader(stream))
    z = np.array([float(r[args.z]) * args.cm_per_z for r in column])
    if len(z) < 2 or not np.all(np.isfinite(z)):
        raise ValueError('require two or more finite heights')
    if np.all(np.diff(z) < 0):
        column.reverse()
        z = z[::-1]
    if not np.all(np.diff(z) > 0):
        raise ValueError('height must increase or decrease strictly')
    dz = None if args.dz is None else [float(r[args.dz]) * args.cm_per_z for r in column]
    if args.uniform_cells:
        dz = np.full(len(z), (z[-1] - z[0]) / (len(z) - 1))
    snapshot_path = repo / SNAPSHOT_PATH
    snapshot = json.loads(snapshot_path.read_text())
    source_hash = {name: verify_source(raw_sources / name, expected)
                   for name, expected in snapshot['physical_source_sha256'].items()}
    continuum_code = {
        record['path']: verify_source(repo / 'solver' / record['path'], record['sha256'])
        for record in snapshot['components']
        if record['path'].startswith(('tools/eos/', 'data/eos/'))
        or record['path'] in ('tools/opacity/sources.py', 'tools/opacity/continuum.py')
    }
    eos = runtime_data / 'solar-potential-v3.h5'
    eos_hash = verify_source(eos, snapshot['EOS_table_sha256'])
    gray = runtime_data / 'opacity-qualification.h5'
    gray_hash = verify_source(gray, QUALIFICATION_TABLE_SHA256)
    with h5py.File(eos) as source:
        ex, ey = np.asarray(source['logrho']), np.asarray(source['logT'])
        e_flags = np.asarray(source['mask_reason_flags'])
        eos_metadata = json.loads(bytes(source['metadata'][...]))
        if not np.array_equal(e_flags == 0, np.asarray(source['valid'], dtype=bool)):
            raise ValueError('inconsistent EOS applicability flags')
    e_cells = e_flags[:-1, :-1] | e_flags[1:, :-1] | e_flags[:-1, 1:] | e_flags[1:, 1:]
    with h5py.File(gray) as source:
        gx, gy = np.asarray(source['logrho']), np.asarray(source['logT'])
        g_cells = np.asarray(source['mask_reason_flags'])
        if not np.array_equal(g_cells == 0, np.asarray(source['valid_cell'], dtype=bool)):
            raise ValueError('inconsistent gray opacity mask')
    sys.path.insert(0, str(repo / 'solver/tools/opacity'))
    from continuum import Continuum, C, H, EV  # exact frozen physical kernels

    model = Continuum(raw_sources)
    if model.bundle['abundance_sha256'] != snapshot['physical_identity']['abundance_sha256']:
        raise ValueError('model abundance identity mismatch')
    energy = H * C / (500e-7 * EV)
    rows = []
    for r, height in zip(column, z):
        rho, temperature = float(r[args.rho]), float(r[args.temperature])
        if not (math.isfinite(rho) and rho > 0 and math.isfinite(temperature) and temperature > 0):
            raise ValueError(f'nonphysical state at z={height} cm')
        x, y = math.log(rho), math.log(temperature)
        eos_status, _ = table_status(x, y, ex, ey, e_cells)
        gray_status, gray_flags = table_status(x, y, gx, gy, g_cells)
        out = dict(z_cm=height, rho_g_cm3=rho, T_K=temperature, eos_status=eos_status,
                   gray_status=gray_status, gray_mask_flags=gray_flags,
                   kappa500_cm2_g=None, alpha500_cm_inv=None, ne_cm3=None,
                   **{f'kappa500_{name}_cm2_g': None for name in PARTS})
        if eos_status != 'valid':
            out['continuum500_status'] = f'eos_{eos_status}'
        elif not 1500 <= temperature <= 10080:
            out['continuum500_status'] = 'outside_frozen_temperature'
        else:
            q = model.equilibrium(rho, temperature)
            parts = model.components(rho, temperature, np.array([energy]), q)
            kappa = math.fsum(float(v[0]) for v in parts.values())
            if not math.isfinite(kappa) or kappa <= 0:
                raise ValueError(f'invalid continuum500 opacity at z={height} cm')
            out.update(continuum500_status='valid', kappa500_cm2_g=kappa,
                       alpha500_cm_inv=kappa * rho, ne_cm3=q['ne'],
                       **{f'kappa500_{name}_cm2_g': float(parts[name][0]) for name in PARTS})
        rows.append(out)

    alpha = np.array([float('nan') if r['alpha500_cm_inv'] is None else r['alpha500_cm_inv']
                      for r in rows])
    tau = column_tau(z, alpha, dz)
    for row, optical_depth in zip(rows, tau):
        row['tau500_from_top'] = float(optical_depth) if np.isfinite(optical_depth) else None
    if dz is None:
        tau_nodes, z_nodes = tau, z
    else:
        widths = np.asarray(dz)
        tau_nodes = np.r_[np.cumsum((alpha * widths)[::-1])[::-1], 0.0]
        z_nodes = np.r_[z - widths / 2, z[-1] + widths[-1] / 2]
    bottom_tau = float(tau_nodes[0]) if np.isfinite(tau_nodes[0]) else None
    keep = np.isfinite(tau_nodes)
    tau_nodes, z_nodes = tau_nodes[keep], z_nodes[keep]
    tau_unity = None
    if len(tau_nodes) > 1 and tau_nodes[0] >= 1:
        tau_unity = float(np.interp(1.0, tau_nodes[::-1], z_nodes[::-1]))
    with args.output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data = dict(
        scope='500 nm true absorption diagnostic from Stage 3 frozen six-component continuum',
        inapplicable='Gray UV qualification and gray interpolation are independent; only EOS/applicability and direct 500 nm source gates govern this diagnostic.',
        optical_depth_rule='midpoint cells, top face tau=0' if dz is not None else
                           'trapezoid on supplied heights, top sample tau=0',
        wavelength_nm=500.0, photon_energy_eV=energy, column_path=str(args.column.resolve()),
        column_sha256=sha256(args.column), continuum_code_sha256=continuum_code,
        source_snapshot_sha256=sha256(snapshot_path),
        source_sha256=source_hash, eos_sha256=eos_hash,
        eos_identity=eos_metadata['identity'], gray_sha256=gray_hash,
        samples=len(rows), continuum500_valid=sum(r['continuum500_status'] == 'valid' for r in rows),
        gray_valid=sum(r['gray_status'] == 'valid' for r in rows), tau_unity_z_cm=tau_unity,
        tau500_bottom=bottom_tau,
        csv_sha256=sha256(args.output),
    )
    with receipt.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
