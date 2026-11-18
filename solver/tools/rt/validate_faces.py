"""Reconstruct unique shared-face ownership and heating from output records."""
import math
from reference import np


def validate_faces(c, s, fields):
    D = c['ndim']
    n = s['augmented_shape']
    total = math.prod(n)
    periodic = c.get('periodic_axes', [False] * D)
    dx = [(c['upper_cm'][d] - c['lower_cm'][d]) / c['shape'][d] for d in range(D)]
    faces = fields['faces']
    ids, anchor, normal = (faces[k] for k in ['face_id', 'face_anchor_global_id', 'face_normal'])
    if any(x.dtype.kind not in 'iu' for x in [ids, anchor, normal, faces['face_owner_rank']]):
        raise ValueError('shared-face identity must use integer datasets')
    if len(np.unique(ids)) != len(ids) or np.any(normal < 0) or np.any(normal >= D):
        raise ValueError('duplicate/invalid shared-face identity')
    if np.any(ids != normal * total + anchor):
        raise ValueError('shared-face ID encoding mismatch')
    expected = {}
    center_valid = np.ones(total, dtype=bool)
    def coord(gid):
        return [gid % n[0], gid // n[0] % n[1], gid // (n[0]*n[1])]
    def gid(v):
        return (v[2]*n[1]+v[1])*n[0]+v[0]
    for i in range(total):
        v = coord(i)
        center_valid[i] = all(periodic[d] or 0 < v[d] < n[d]-1 for d in range(D))
        for d in range(D):
            if not all(periodic[e] or (v[e] < n[e]-1 and (v[e] > 0 or e == d)) for e in range(D)):
                continue
            x = [0., 0., 0.]
            for e in range(D):
                x[e] = c['lower_cm'][e] + (v[e]+(.5 if periodic[e] else -.5))*dx[e]
                if not periodic[e] and v[e] == 0:
                    x[e] = c['lower_cm'][e]
            x[d] += .5*dx[d]
            if not periodic[d] and v[d] == 0:
                x[d] = c['lower_cm'][d]
            if not periodic[d] and v[d] == n[d]-2:
                x[d] = c['upper_cm'][d]
            expected[d*total+i] = x
    if set(ids.tolist()) != set(expected):
        raise ValueError('missing or unexpected shared faces (including periodic seam)')
    nf = len(ids)
    if faces['face_position_cm'].shape != (nf, 3) or faces['Fface'].shape != (nf,):
        raise ValueError('shared-face shape mismatch')
    scale = max(c['upper_cm'][d]-c['lower_cm'][d] for d in range(D))
    if not np.allclose(faces['face_position_cm'], [expected[i] for i in ids], rtol=5e-15, atol=scale*5e-15):
        raise ValueError('shared-face position mismatch')
    F = dict(zip(ids.tolist(), faces['Fface'].tolist()))
    divergence = np.zeros(total)
    for i in range(total):
        if not center_valid[i]:
            continue
        v = coord(i)
        for d in range(D):
            u = v.copy()
            u[d] = (u[d]-1) % n[d]
            divergence[i] -= (F[d*total+i] - F[d*total+gid(u)])/dx[d]
    qscale = max(np.max(np.abs(faces['Fface']))/min(dx), np.max(np.abs(divergence)), 1e-300)
    checks = {'shared_face_divergence': np.allclose(fields['Qface'], divergence, rtol=1e-12, atol=qscale*1e-12),
              'material_center_valid': np.array_equal(fields['material_center_valid'], center_valid)}
    for key in ['Qface', 'Qrad', 'mixing_w']:
        checks[key+'_boundary_zero'] = np.all(fields[key][~center_valid] == 0)
    tau = fields['chi']*max(dx)/.1
    w = np.exp(-tau*tau)
    beta = -np.expm1(-tau*tau)
    q = w*fields['Qabs'] + beta*fields['Qface']
    q[fields['chi'] == 0] = 0
    checks['mixed_heating'] = np.allclose(fields['Qrad'][center_valid], q[center_valid], rtol=1e-12, atol=qscale*1e-12)
    checks['mixing_weight'] = np.allclose(fields['mixing_w'][center_valid], w[center_valid], rtol=1e-13, atol=1e-300)
    if s['output_intensity']:
        I = faces['Iface']
        if I.shape != (len(fields['weights']), nf) or np.any(I < 0):
            raise ValueError('invalid face intensity')
        reconstructed = np.einsum('a,af,af->f', fields['weights'], fields['angles'][:, normal], I)
        checks['face_flux_moment'] = np.allclose(faces['Fface'], reconstructed, rtol=1e-12, atol=np.max(fields['B'])*1e-12)
    return checks
