"""Independent host opacity interpolant for validation (coefficient/Horner form).

Physical data accuracy remains the separate direct-spectrum qualification. This
reader checks a pinned table and reconstructs its numerical representation; it
never treats a synthetic/candidate table as production accepted.
"""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np

SCHEMA_SHA = 'e6c1f1cf95a9f3320923b6f5ea48dd77894d486b5ac162f80dda993794a0c6a3'
BILINEAR = 'map_continuum_opacity_logbilinear_v1'
BICUBIC = 'map_continuum_opacity_logbicubic_hermite_v1'


class OpacityReference:
    def __init__(self, path, sha256):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise ValueError('reference opacity table SHA mismatch')
        with h5py.File(path) as f:
            self.metadata = json.loads(bytes(f['metadata'][:]))
            self.x, self.y = f['logrho'][:], f['logT'][:]
            self.valid = f['valid_cell'][:]
            reasons = f['mask_reason_flags'][:]
            self.format = self.metadata['format']
            if (self.metadata.get('coordinates') != 'natural_log_rho_T' or
                self.metadata.get('units') != dict(density='g cm^-3', temperature='K', mass_absorption='cm^2 g^-1')):
                raise ValueError('reference opacity coordinate/unit convention')
            if self.format == BILINEAR:
                self.values = f['logkappa'][:]
            elif self.format == BICUBIC:
                if self.metadata.get('jet_order') != ['F', 'Fx', 'Fy', 'Fxy']:
                    raise ValueError('reference opacity jet order')
                if self.metadata.get('numerical_schema_sha256') != SCHEMA_SHA:
                    raise ValueError('reference opacity numerical schema')
                protocol = self.metadata.get('mixed_jet_protocol_sha256', '')
                if len(protocol) != 64 or any(c not in '0123456789abcdef' for c in protocol):
                    raise ValueError('reference opacity mixed protocol')
                self.jets = f['log_jets'][:]
                status = f['jet_status'][:]
            else:
                raise ValueError('reference opacity unsupported format')
        nr, nt = len(self.x), len(self.y)
        if (nr < 2 or nt < 2 or self.x.ndim != 1 or self.y.ndim != 1 or
            not all(np.isfinite(z).all() and np.all(np.diff(z) > 0) for z in [self.x, self.y])):
            raise ValueError('reference opacity invalid axes')
        if self.metadata['shape'] != [nr, nt] or self.metadata['means'] != ['planck', 'rosseland']:
            raise ValueError('reference opacity shape/mean identity')
        if (self.valid.shape != (nr-1, nt-1) or reasons.shape != self.valid.shape or
            np.any(self.valid > 1) or not np.array_equal(self.valid != 0, reasons == 0) or not self.valid.any()):
            raise ValueError('reference opacity invalid mask')
        if self.format == BICUBIC:
            if (self.jets.shape != (2, nr, nt, 4) or status.shape != (nr, nt) or
                not np.isfinite(self.jets).all() or np.any(status > 1)):
                raise ValueError('reference opacity invalid jets')
            used = np.zeros((nr, nt), dtype=bool)
            for a in range(2):
                for b in range(2):
                    used[a:a+nr-1, b:b+nt-1] |= self.valid != 0
            if np.any(status[used] != 1):
                raise ValueError('reference opacity consumes uncertified jet')
            nodal_log = self.jets[..., 0]
        else:
            if self.values.shape != (2, nr, nt):
                raise ValueError('reference opacity invalid values')
            nodal_log = self.values
        with np.errstate(over='ignore', under='ignore'):
            nodal = np.exp(nodal_log)
        if not np.isfinite(nodal_log).all() or not np.isfinite(nodal).all() or np.any(nodal <= 0):
            raise ValueError('reference opacity nonfinite/nonpositive nodal mean')

    def polynomial(self, i, j, mean='planck'):
        """Power coefficients on one valid C1 cell in normalized u,v.

        This exposes the same offset-centered H G H^T used by evaluate();
        it does not load source spectra or perform an EOS calculation.
        """
        if self.format != BICUBIC or mean not in ['planck', 'rosseland']:
            raise ValueError('reference polynomial requires a C1 table and valid mean')
        if type(i) is not int or type(j) is not int or not 0 <= i < len(self.x)-1 or not 0 <= j < len(self.y)-1 or not self.valid[i, j]:
            raise ValueError('reference polynomial invalid cell')
        hx, hy = self.x[i+1]-self.x[i], self.y[j+1]-self.y[j]
        m = 0 if mean == 'planck' else 1
        G = np.zeros((1, 4, 4));offset = self.jets[m, i, j, 0]
        for a in range(2):
            for b in range(2):
                jet = self.jets[m, i+a, j+b]
                G[:, a, b] = jet[0]-offset
                G[:, a+2, b] = hx*jet[1]
                G[:, a, b+2] = hy*jet[2]
                G[:, a+2, b+2] = hx*hy*jet[3]
        H = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [-3, 3, -2, -1], [2, -2, 1, 1]])
        C = np.einsum('ai,nij,bj->nab', H, G, H)[0]
        C[0, 0] += offset
        return C

    def evaluate(self, rho, temperature, mean='planck'):
        if mean not in ['planck', 'rosseland']:
            raise ValueError('reference opacity unknown mean')
        rho, temperature = np.broadcast_arrays(np.asarray(rho, dtype=float), np.asarray(temperature, dtype=float))
        shape = rho.shape
        rho, temperature = rho.ravel(), temperature.ravel()
        if not np.isfinite(rho).all() or not np.isfinite(temperature).all() or np.any(rho <= 0) or np.any(temperature <= 0):
            raise ValueError('reference opacity invalid material')
        x, y = np.log(rho), np.log(temperature)
        if np.any((x < self.x[0]) | (x > self.x[-1]) | (y < self.y[0]) | (y > self.y[-1])):
            raise ValueError('reference opacity out of domain')
        i = np.minimum(np.searchsorted(self.x, x, side='right')-1, len(self.x)-2)
        j = np.minimum(np.searchsorted(self.y, y, side='right')-1, len(self.y)-2)
        ci, cj = np.full(len(x), -1), np.full(len(x), -1)
        # Exact-knot incident-cell policy, with no approximate snapping.
        for di, dj in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            eligible = ((ci < 0) & (i >= di) & (j >= dj))
            if di:
                eligible &= x == self.x[i]
            if dj:
                eligible &= y == self.y[j]
            eligible &= self.valid[np.maximum(i-di, 0), np.maximum(j-dj, 0)] != 0
            ci[eligible], cj[eligible] = i[eligible]-di, j[eligible]-dj
        if np.any(ci < 0):
            raise ValueError('reference opacity invalid cell')
        i, j = ci, cj
        hx, hy = self.x[i+1]-self.x[i], self.y[j+1]-self.y[j]
        u, v = (x-self.x[i])/hx, (y-self.y[j])/hy
        m = 0 if mean == 'planck' else 1
        if self.format == BILINEAR:
            a, b = self.values[m, i, j], self.values[m, i+1, j]
            c, d = self.values[m, i, j+1], self.values[m, i+1, j+1]
            value = (1-u)*(1-v)*a+u*(1-v)*b+(1-u)*v*c+u*v*d
            dx, dy = ((1-v)*(b-a)+v*(d-c))/hx, ((1-u)*(c-a)+u*(d-b))/hy
        else:
            # Independent power coefficients C=H G H^T, then Horner in v,u.
            # G orders endpoint values before scaled endpoint derivatives.
            G = np.zeros((len(x), 4, 4))
            offset = self.jets[m, i, j, 0]
            for a in range(2):
                for b in range(2):
                    jet = self.jets[m, i+a, j+b]
                    G[:, a, b] = jet[:, 0]-offset
                    G[:, a+2, b] = hx*jet[:, 1]
                    G[:, a, b+2] = hy*jet[:, 2]
                    G[:, a+2, b+2] = hx*hy*jet[:, 3]
            H = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [-3, 3, -2, -1], [2, -2, 1, 1]])
            C = np.einsum('ai,nij,bj->nab', H, G, H)
            row = ((C[:, :, 3]*v[:, None]+C[:, :, 2])*v[:, None]+C[:, :, 1])*v[:, None]+C[:, :, 0]
            drow = (3*C[:, :, 3]*v[:, None]+2*C[:, :, 2])*v[:, None]+C[:, :, 1]
            value = ((row[:, 3]*u+row[:, 2])*u+row[:, 1])*u+row[:, 0]+offset
            dx = ((3*row[:, 3]*u+2*row[:, 2])*u+row[:, 1])/hx
            dy = (((drow[:, 3]*u+drow[:, 2])*u+drow[:, 1])*u+drow[:, 0])/hy
        with np.errstate(over='ignore', under='ignore'):
            kappa = np.exp(value)
            chi = rho*kappa
        if (not all(np.isfinite(z).all() for z in [kappa, chi, dx, dy]) or np.any(kappa <= 0) or np.any(chi <= 0)):
            raise ValueError('reference opacity interpolant underflow/nonfinite')
        return {k: z.reshape(shape) for k, z in dict(kappa=kappa, chi=chi, dlogk_dlogrho=dx, dlogk_dlogT=dy).items()}
