"""CPU offline microstate free-energy EOS candidate, cgs. No external EOS source copied.
HM1988 Eqs2.18-2.19,3.1-3.4,4.16,4.24 motivate the explicit pair terms.
The charged B*C term is an integrable reciprocal model, not HM's unilateral
nearest-neighbour occupation recipe. FD ideal electrons use second virial,
with consistent compressibility screening; its domain is explicitly recorded.
"""

import csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eos"))
from chemistry import Mixture, partition

KB = 1.380649e-16
HP = 6.62607015e-27
ME = 9.1093837139e-28
AMU = 1.66053906892e-24
EV = 1.602176634e-12
Q = 4.803204712570263e-10
A0 = 5.29177210544e-9
EH = 27.211386245988
PI = math.pi
FD_A = 2**-2.5


def lsum(x):
    m = float(np.max(x))
    return m + math.log(float(np.exp(x - m).sum()))


def clean(s):
    s = (s or "").strip()
    return s[2:-1] if s.startswith('="') and s.endswith('"') else s


def Kquant(n):
    if n <= 3:
        return 1.0
    return 16 / (3 * n) * (n / (n + 1)) ** 2 * (n * n + 7 * n / 6) / (n * n + n + 0.5)


class Model:
    def __init__(
        self,
        tail_nmax=40,
        neutral_scale=1.0,
        charged_scale=1.0,
        coulomb_scale=1.0,
        fd=True,
        include_hminus=True,
        symbols=None,
        radius_factor=1.0,
    ):
        self.data = json.loads(
            (ROOT / "data/eos/solar-mixture-0p1-v1.json").read_text()
        )
        self.elements = self.data["elements"]
        self.opts = dict(
            tail_nmax=tail_nmax,
            neutral_scale=neutral_scale,
            charged_scale=charged_scale,
            coulomb_scale=coulomb_scale,
            fd=fd,
            include_hminus=include_hminus,
            symbols=symbols,
            radius_factor=radius_factor,
        )
        if symbols is not None:
            self.elements = [e for e in self.elements if e["symbol"] in symbols]
        total = sum(e["mass_fraction"] for e in self.elements)
        self.ab = np.array(
            [
                e["mass_fraction"] / total / (e["atomic_weight_u"] * AMU)
                for e in self.elements
            ]
        )
        self.Nperrho = float(self.ab.sum())
        self.fractions = self.ab / self.Nperrho
        self.states = []
        self.audit = []
        self.source_files = {}
        D0 = self.data["H2"]["dissociation_eV"]
        hchi = self.elements[0]["ionization_eV"][0]

        def add(elem, stage, charge, energy, g, mass, r, c, kind, exc=0.0):
            self.states.append((elem, stage, charge, energy, g, mass, r, c, kind, exc))

        for a, e in enumerate(self.elements):
            base = D0 / 2 if e["symbol"] == "H" else 0.0
            cum = 0.0
            for j in range(e["Z"]):
                chi = e["ionization_eV"][j]
                Zc = j + 1
                nmin = 2 if e["Z"] - j == 1 else 6
                Ry = (
                    chi / (Zc * Zc)
                    if e["Z"] - j == 1
                    else 13.605693122994 / (1 + ME / (e["atomic_weight_u"] * AMU))
                )
                split = chi - Ry * Zc * Zc / nmin**2
                path = ROOT / "data/eos/raw/nist/levels" / f"{e['symbol']}_{j+1}.csv"
                self.source_files[str(path.relative_to(ROOT))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                low = []
                allbound = []
                seen = set()
                rejected = 0
                for rr in csv.DictReader(path.open()):
                    r = {clean(k): clean(v) for k, v in rr.items() if k}
                    try:
                        en = float(r["Level (eV)"])
                        g = float(r["g"])
                        key = (r.get("Configuration"), r.get("Term"), r.get("J"), en)
                        if (
                            not r.get("J")
                            or not r.get("Term")
                            or "," in r["J"]
                            or "or" in r["J"]
                            or not g > 0
                            or en < 0
                            or en >= chi
                            or key in seen
                        ):
                            raise ValueError()
                        seen.add(key)
                        allbound.append((en, g))
                        if en < split:
                            low.append((en, g))
                    except (ValueError, KeyError):
                        rejected += 1
                if not low or min(en for en, g in low) > 1e-7:
                    raise ValueError(f'missing ground {e["symbol"]}{j}')
                # Core ground statistical weight from NIST stage data; bare nucleus g=1.
                core = e["stages"][j + 1]["partition"]
                gcore = None
                if j + 1 == e["Z"]:
                    gcore = 1.0
                else:
                    corepath = path.with_name(f"{e['symbol']}_{j+2}.csv")
                    gcore = 0.0
                    for rr in csv.DictReader(corepath.open()):
                        rr = {clean(k): clean(v) for k, v in rr.items() if k}
                        try:
                            if abs(float(rr["Level (eV)"])) < 1e-7:
                                gcore += float(rr["g"])
                        except (ValueError, KeyError):
                            pass
                    if gcore <= 0:
                        raise ValueError("core ground missing")

                def micro(en, g, origin):
                    bind = chi - en
                    neff = math.sqrt(Ry * Zc * Zc / bind)
                    rbar = (5 * neff * neff + 1) / (4 * Zc) * radius_factor
                    # HM Eq4.16 uniform-field NN radius: R^3/a0^3=8 Za^(3/2)/(K^(3/2)*chi_Ha^3).
                    cbar = 8 * Zc**1.5 / (Kquant(neff) ** 1.5 * (bind / EH) ** 3)
                    add(
                        a,
                        j,
                        j,
                        base + cum + en,
                        g,
                        e["atomic_weight_u"] * AMU,
                        rbar if j == 0 else 0.0,
                        cbar,
                        origin,
                        en,
                    )

                for en, g in low:
                    micro(en, g, "nist_low")
                for n in range(nmin, tail_nmax + 1):
                    micro(chi - Ry * Zc * Zc / (n * n), 2 * gcore * n * n, "rydberg")
                self.audit.append(
                    dict(
                        symbol=e["symbol"],
                        stage=j,
                        charge=j,
                        chi_eV=chi,
                        nist_bound=len(allbound),
                        low_count=len(low),
                        rejected=rejected,
                        tail_nmin=nmin,
                        tail_nmax=tail_nmax,
                        tail_ground_core_g=gcore,
                        split_eV=split,
                        Rydberg_eV=Ry,
                        low_ground_g=sum(g for en, g in low if en < 1e-7),
                        source_sha256=self.source_files[str(path.relative_to(ROOT))],
                    )
                )
                cum += chi
            add(
                a,
                e["Z"],
                e["Z"],
                base + cum,
                1.0,
                e["atomic_weight_u"] * AMU,
                0.0,
                0.0,
                "bare",
            )
        mh = self.elements[0]["atomic_weight_u"] * AMU
        if include_hminus:
            add(
                0,
                -1,
                -1,
                D0 / 2 - self.data["Hminus"]["electron_affinity_eV"],
                1.0,
                mh,
                0.0,
                0.0,
                "Hminus",
            )
        add(0, -2, 0, 0.0, 1.0, 2 * mh, 0.0, 0.0, "H2")
        add(
            0,
            -3,
            1,
            D0 + hchi - self.data["H2plus"]["dissociation_eV"],
            1.0,
            2 * mh,
            0.0,
            0.0,
            "H2plus",
        )
        a = np.array([s[:8] for s in self.states], float)
        self.el = a[:, 0].astype(int)
        self.stage = a[:, 1].astype(int)
        self.z = a[:, 2]
        self.E = a[:, 3] * EV
        self.g = a[:, 4]
        self.mass = a[:, 5]
        self.r = a[:, 6]
        self.c = a[:, 7]
        self.kind = np.array([s[8] for s in self.states])
        self.exc = np.array([s[9] for s in self.states]) * EV
        self.ion = self.z.clip(0) ** 1.5
        self.neutral = self.r > 0
        self.basis = np.array(
            [self.neutral * self.r**k for k in range(4)]
            + [self.ion, self.c, self.z * self.z]
        )
        self.groups = [np.flatnonzero(self.el == a) for a in range(len(self.elements))]
        self.H1 = np.flatnonzero((self.el == 0) & (self.stage >= -1))
        self.H2 = np.flatnonzero((self.el == 0) & (self.stage < -1))

    def prepared(self, rho, T):
        logU = np.zeros(len(self.E))
        du = np.zeros(len(self.E))
        for name, key in [("H2", "H2"), ("H2plus", "H2plus")]:
            lu, d = partition(self.data[key]["partition"], T)
            logU[self.kind == name] = lu
            du[self.kind == name] = d
        lam = HP / np.sqrt(2 * PI * self.mass * KB * T)
        N = rho * self.Nperrho
        return dict(
            rho=rho,
            T=T,
            N=N,
            logU=logU,
            du=du,
            logq=np.log(self.g) - 3 * np.log(lam) + logU - self.E / (KB * T),
            loge_lambda3=3 * math.log(HP / math.sqrt(2 * PI * ME * KB * T))
            - math.log(2),
            G=4 * PI / 3 * N * A0**3,
        )

    def evaluate(self, u, v, full=False):
        ne = v["N"] * math.exp(float(u[0]))
        mom = np.exp(u[1:])
        A = mom[:4]
        B, C, I = mom[4:]
        T = v["T"]
        N = v["N"]
        kT = KB * T
        D = math.exp(math.log(ne) + v["loge_lambda3"])
        a = FD_A if self.opts["fd"] else 0.0
        theta = 1 / (1 + 2 * a * D)
        S = N * I + ne * theta
        kap = math.sqrt(4 * PI * Q * Q * S / kT)
        delta = self.opts["coulomb_scale"] * Q * Q * kap / kT
        eta = math.log(D) + 2 * a * D
        electro_mu = eta - 0.5 * delta * theta * theta
        neutral_mu = (
            v["G"]
            * self.opts["neutral_scale"]
            * self.neutral
            * (self.r**3 * A[0] + 3 * self.r**2 * A[1] + 3 * self.r * A[2] + A[3])
        )
        charged_mu = v["G"] * self.opts["charged_scale"] * (self.ion * C + self.c * B)
        muC = -0.5 * delta * self.z * self.z
        logq = v["logq"] - self.z * electro_mu - neutral_mu - charged_mu - muC
        logn = np.empty(len(self.E))
        multipliers = []
        logQ1 = lsum(logq[self.H1])
        logQ2 = lsum(logq[self.H2])
        NH = N * self.fractions[0]
        logA = math.log(2) + logQ2 + math.log(NH) - 2 * logQ1
        logx = math.log(2) - float(
            np.logaddexp(0.0, 0.5 * np.logaddexp(0.0, math.log(4) + logA))
        )
        L = math.log(NH) - logQ1 + logx
        logn[self.H1] = L + logq[self.H1]
        logn[self.H2] = 2 * L + logq[self.H2]
        multipliers.append(L)
        for elem_index, ix in enumerate(self.groups[1:], 1):
            L = math.log(N * self.fractions[elem_index]) - lsum(logq[ix])
            logn[ix] = L + logq[ix]
            multipliers.append(L)
        n = np.exp(np.maximum(logn, -745.0))
        y = n / N
        newmom = self.basis @ y
        pos = float(np.dot(n, self.z.clip(0)))
        neg = float(np.dot(n, (-self.z).clip(0)))
        residual = np.r_[
            math.log(pos) - math.log(ne + neg),
            np.log(np.maximum(newmom, 1e-290)) - u[1:],
        ]
        if not full:
            return residual
        Fheavy = float(
            np.dot(n, kT * (logn - v["logq"] - 1) + 0.0)
        )  # logq includes -E/kT; this expression already contains E.
        Fe = ne * kT * (math.log(D) - 1 + a * D)
        Fn = (
            kT
            * N
            * v["G"]
            * self.opts["neutral_scale"]
            * (A[0] * A[3] + 3 * A[1] * A[2])
        )
        Fb = kT * N * v["G"] * self.opts["charged_scale"] * B * C
        Fc = -self.opts["coulomb_scale"] * kT * kap**3 / (12 * PI)
        Pc = -0.5 * delta * kT * (N * I + ne * theta * theta) - Fc
        p = kT * (float(n.sum()) + ne * (1 + a * D)) + Fn + Fb + Pc
        Sy = 3 * a * ne * D * theta * theta
        Ec = 1.5 * Fc * (1 - Sy / S)
        e = (
            float(np.dot(n, 1.5 * kT + self.E + kT * v["du"]))
            + 1.5 * ne * kT * (1 + a * D)
            + Ec
        ) / v["rho"]
        f = (Fheavy + Fe + Fn + Fb + Fc) / v["rho"]
        expected = np.array(multipliers)[self.el] * np.where(self.stage < -1, 2, 1)
        stationarity = (
            logn
            - v["logq"]
            + self.z * electro_mu
            + neutral_mu
            + charged_mu
            + muC
            - expected
        )
        macro_mu_res = []
        for elem_index, element_record in enumerate(self.elements):
            for stage in range(element_record["Z"] + 1):
                ix = (self.el == elem_index) & (self.stage == stage)
                macro_mu_res.append(
                    lsum(logn[ix]) - lsum(logq[ix]) - multipliers[elem_index]
                )
        for kind, stoich in [("Hminus", 1), ("H2", 2), ("H2plus", 2)]:
            ix = self.kind == kind
            if ix.any():
                macro_mu_res.append(
                    lsum(logn[ix]) - lsum(logq[ix]) - stoich * multipliers[0]
                )
        nuc = np.bincount(
            self.el,
            weights=n * np.where(self.stage < -1, 2, 1),
            minlength=len(self.elements),
        )
        element_res = float(
            np.max(abs(nuc - N * self.fractions) / (N * self.fractions))
        )
        frac = {
            e["symbol"]: [
                float(
                    n[(self.el == j) & (self.stage == k)].sum()
                    / (N * self.fractions[j])
                )
                for k in range(e["Z"] + 1)
            ]
            for j, e in enumerate(self.elements)
        }
        return dict(
            rho=v["rho"],
            T=T,
            p=p,
            e=e,
            f=f,
            s=(e - f) / T,
            ne=ne,
            electron_degeneracy=D,
            electron_eta=eta,
            electron_screen_theta=theta,
            coulomb_delta=delta,
            screen_S=S,
            element_residual=element_res,
            charge_residual=abs(pos - ne - neg) / max(pos, ne + neg),
            chemical_mu_residual=float(np.max(abs(stationarity[n / N > 1e-25]))),
            chemical_mu_residual_all_states=float(np.max(abs(stationarity))),
            active_chemical_floor=1e-25,
            chemical_macro_reaction_residual=float(np.max(np.abs(macro_mu_res))),
            moments=mom.tolist(),
            moment_residual=float(np.max(abs(residual))),
            Hminus_nuclei_fraction=float(n[self.kind == "Hminus"].sum() / NH),
            H2_nuclei_fraction=float(2 * n[self.kind == "H2"].sum() / NH),
            H2plus_nuclei_fraction=float(2 * n[self.kind == "H2plus"].sum() / NH),
            ionic_fractions=frac,
            potential_erg_cm3=dict(
                heavy=Fheavy, electron=Fe, neutral=Fn, bound_ion=Fb, Coulomb=Fc
            ),
            pressure_erg_cm3=dict(
                heavy=float(n.sum()) * kT,
                electron=ne * kT * (1 + a * D),
                neutral=Fn,
                bound_ion=Fb,
                Coulomb=Pc,
            ),
            coulomb_internal_erg_cm3=Ec,
            stationary_u=u.tolist(),
            _n=n,
            _logn=logn,
        )

    def ideal_population_seed(self, rho, T):
        """Use ideal stage abundances only to initialize the full potential solve.

        No thermodynamic output from the ideal mixture is substituted. Within
        each atomic stage, distribute its seed abundance over this model's own
        microstates, then form this model's seven population moments.
        """
        seed = Mixture(ROOT / "data/eos/solar-mixture-0p1-v1.json").solve(
            rho, T, with_populations=True
        )
        populations = np.zeros(len(self.E))
        N = rho * self.Nperrho
        for index, element in enumerate(self.elements):
            symbol = element["symbol"]
            if symbol == "H":
                hydrogen = seed["hydrogen_nuclei_fractions"]
                fractions = [hydrogen["H"], hydrogen["Hplus"]]
            else:
                fractions = seed["ionic_fractions"][symbol]
            for stage, fraction in enumerate(fractions):
                selected = (self.el == index) & (self.stage == stage)
                weights = np.log(self.g[selected]) - self.exc[selected] / (KB * T)
                populations[selected] = (
                    N
                    * self.fractions[index]
                    * fraction
                    * np.exp(weights - lsum(weights))
                )
        for kind, key, stoichiometry in [
            ("Hminus", "Hminus", 1),
            ("H2", "H2", 2),
            ("H2plus", "H2plus", 2),
        ]:
            populations[self.kind == kind] = (
                N * self.fractions[0] * hydrogen[key] / stoichiometry
            )
        return np.log(
            np.maximum(np.r_[seed["ne"] / N, self.basis @ populations / N], 1e-290)
        )

    def solve(self, rho, T, guess=None, tol=2e-11, maxiter=70):
        try:
            result = self._newton_solve(rho, T, guess, tol, maxiter)
            result["initialization"] = "default" if guess is None else "supplied"
            return result
        except ArithmeticError as first_failure:
            # The cold molecular branch can lie far from the generic hot seed.
            # Retry deterministically without changing equations or tolerances.
            seed = self.ideal_population_seed(rho, T)
            result = self._newton_solve(rho, T, seed, tol, maxiter)
            result["initialization"] = "ideal-population-retry"
            result["initial_failure"] = str(first_failure)
            result["retry_seed"] = seed.tolist()
            return result

    def _newton_solve(self, rho, T, guess, tol, maxiter):
        v = self.prepared(rho, T)
        u = (
            np.log(np.array([0.1, 0.8, 2.0, 8.0, 32.0, 0.2, 60.0, 0.2]))
            if guess is None
            else np.array(guess, float)
        )
        history = []
        for it in range(maxiter):
            r = self.evaluate(u, v)
            norm = float(np.max(abs(r)))
            history.append(norm)
            if norm < tol:
                q = self.evaluate(u, v, True)
                q.update(iterations=it + 1, residual_history=history)
                return q
            h = 1e-4
            J = np.column_stack(
                [
                    (
                        self.evaluate(u + np.eye(8)[j] * h, v)
                        - self.evaluate(u - np.eye(8)[j] * h, v)
                    )
                    / (2 * h)
                    for j in range(8)
                ]
            )
            step = np.linalg.lstsq(J, -r, rcond=1e-12)[0]
            step *= min(1.0, 5 / max(float(np.max(abs(step))), 1e-30))
            accepted = False
            for scale in 2.0 ** (-np.arange(17)):
                trial = u + scale * step
                try:
                    new = float(np.max(abs(self.evaluate(trial, v))))
                except (OverflowError, ValueError, FloatingPointError):
                    continue
                if new < norm:
                    u = trial
                    accepted = True
                    break
            if not accepted:
                raise ArithmeticError(f"Newton line search {rho} {T} {norm} {history}")
        raise ArithmeticError(f"Newton exhaustion {rho} {T}: {history}")

    def public(self, q):
        return {k: v for k, v in q.items() if not k.startswith("_")}

    def microscopic(self, yall, v):
        """Off-equilibrium potential, chemical gradient and thermodynamics.
        yall=n_i/N_nuc plus electron last; this is also the independent derivative path.
        """
        y = yall[:-1]
        ye = float(yall[-1])
        N = v["N"]
        T = v["T"]
        kT = KB * T
        ne = N * ye
        mom = self.basis @ y
        A = mom[:4]
        B, C, I = mom[4:]
        D = ne * math.exp(v["loge_lambda3"])
        a = FD_A if self.opts["fd"] else 0.0
        theta = 1 / (1 + 2 * a * D)
        Sbar = I + ye * theta
        kap = math.sqrt(4 * PI * Q * Q * N * Sbar / kT)
        delta = self.opts["coulomb_scale"] * Q * Q * kap / kT
        ideal = np.log(np.maximum(N * y, 1e-300)) - v["logq"]
        eta = math.log(D) + 2 * a * D
        mun = (
            v["G"]
            * self.opts["neutral_scale"]
            * self.neutral
            * (self.r**3 * A[0] + 3 * self.r**2 * A[1] + 3 * self.r * A[2] + A[3])
        )
        mub = v["G"] * self.opts["charged_scale"] * (self.ion * C + self.c * B)
        mu = np.r_[
            ideal + mun + mub - 0.5 * delta * self.z * self.z,
            eta - 0.5 * delta * theta * theta,
        ]
        fn = v["G"] * self.opts["neutral_scale"] * (A[0] * A[3] + 3 * A[1] * A[2])
        fb = v["G"] * self.opts["charged_scale"] * B * C
        fc = -self.opts["coulomb_scale"] * kap**3 / (12 * PI * N)
        g = float(np.dot(y, ideal - 1)) + ye * (math.log(D) - 1 + a * D) + fn + fb + fc
        pc = -0.5 * delta * (I + ye * theta * theta) - fc
        p = N * kT * (float(y.sum()) + ye * (1 + a * D) + fn + fb + pc)
        sy = 3 * a * ye * D * theta * theta
        ec = 1.5 * fc * (1 - sy / Sbar)
        e = (
            N
            * kT
            / v["rho"]
            * (
                float(np.dot(y, 1.5 + self.E / kT + v["du"]))
                + 1.5 * ye * (1 + a * D)
                + ec
            )
        )
        return dict(
            g=g,
            mu=mu,
            p=p,
            e=e,
            f=g * N * kT / v["rho"],
            mom=mom,
            D=D,
            theta=theta,
            Sbar=Sbar,
            delta=delta,
        )

    def derivative_stencil(self, T, variable, h=2e-5):
        # Derivatives at a C1 molecular partition node use a declared side.
        if variable == "rho":
            return [(-1.0, -0.5), (1.0, 0.5)]
        if T * math.exp(-h) < 1500.0 * (1 - 1e-14):
            return [(0.0, -1.5), (1.0, 2.0), (2.0, -0.5)]
        if T * math.exp(h) > 1e7 * (1 + 1e-14):
            return [(0.0, 1.5), (-1.0, -2.0), (-2.0, 0.5)]
        knots = []
        for key in ["H2", "H2plus"]:
            knots.extend(self.data[key]["partition"].get("log_temperature", []))
        if knots:
            y = math.log(T)
            nearest = min(knots, key=lambda t: abs(y - t))
            if abs(y - nearest) < 2 * h:
                if y >= nearest - 1e-12:
                    return [(0.0, -1.5), (1.0, 2.0), (2.0, -0.5)]
                return [(0.0, 1.5), (-1.0, -2.0), (-2.0, 0.5)]
        return [(-1.0, -0.5), (1.0, 0.5)]

    def constrained_response(self, q, variable, h=2e-5):
        """Constrained microstate Hessian via diagonal+low-rank Woodbury KKT.
        Returns equilibrium dy/dlnrho or dy/dlnT with element+charge preserved.
        """
        v = self.prepared(q["rho"], q["T"])
        y = np.r_[q["_n"] / v["N"], q["ne"] / v["N"]]
        base = self.microscopic(y, v)
        count = len(y)
        ye = y[-1]
        D = base["D"]
        th = base["theta"]
        delta = base["delta"]
        a = FD_A if self.opts["fd"] else 0.0
        U = np.zeros((count, 7))
        U[:-1, :6] = self.basis[:6].T
        U[:-1, 6] = self.z * self.z
        U[-1, 6] = th * th
        K = np.zeros((7, 7))
        K[0, 3] = K[3, 0] = v["G"] * self.opts["neutral_scale"]
        K[1, 2] = K[2, 1] = 3 * v["G"] * self.opts["neutral_scale"]
        K[4, 5] = K[5, 4] = v["G"] * self.opts["charged_scale"]
        K[6, 6] = -delta / (4 * base["Sbar"])
        invD = y.copy()
        invD[-1] = ye / (1 + 2 * a * D + 2 * a * delta * D * th**3)
        rank_indices = np.flatnonzero(np.any(K != 0, axis=0))
        U = U[:, rank_indices]
        K = K[np.ix_(rank_indices, rank_indices)]
        norms = np.linalg.norm(np.sqrt(invD)[:, None] * U, axis=0)
        U = U / norms
        K = norms[:, None] * K * norms[None, :]
        weighted = invD[:, None] * U
        gram = U.T @ weighted
        small = np.eye(len(rank_indices)) + K @ gram
        _, qrR = np.linalg.qr(np.sqrt(invD)[:, None] * U, mode="reduced")
        weighted_min_eigenvalue = (
            min(
                1.0,
                float(
                    np.linalg.eigvalsh(
                        np.eye(len(rank_indices)) + qrR @ K @ qrR.T
                    ).min()
                ),
            )
            if len(rank_indices)
            else 1.0
        )

        def inverse(b):
            db = invD[:, None] * b if b.ndim == 2 else invD * b
            return db - weighted @ np.linalg.solve(small, K @ (U.T @ db))

        C = np.zeros((len(self.elements) + 1, count))
        C[self.el, np.arange(count - 1)] = np.where(self.stage < -1, 2, 1)
        C[-1, :-1] = self.z
        C[-1, -1] = -1
        args = [q["rho"], q["T"]]
        j = 0 if variable == "rho" else 1
        b = np.zeros_like(y)
        stencil = self.derivative_stencil(q["T"], variable, h)
        for offset, weight in stencil:
            trial = args.copy()
            trial[j] *= math.exp(offset * h)
            b += weight * self.microscopic(y, self.prepared(*trial))["mu"] / h
        # Ignore exactly underflowed microstates when constructing derivative forcing.
        b = np.where(y > 1e-280, b, 0.0)
        hb = inverse(b)
        hc = inverse(C.T)
        lag = np.linalg.solve(C @ hc, C @ hb)
        dy = -hb + hc @ lag
        actual = dy / np.maximum(invD, 1e-300) + U @ (K @ (U.T @ dy)) + b - C.T @ lag
        active = y > 1e-25
        return dict(
            derivative_stencil=stencil,
            dy=dy,
            weighted_Hessian_min_eigenvalue=weighted_min_eigenvalue,
            relative_constraint_residual=float(np.max(abs(C @ dy))),
            KKT_active_residual=float(np.max(abs(actual[active]))),
            hessian_lowrank=len(rank_indices),
            composition_response_norm=float(np.linalg.norm(dy)),
            y=y,
            C=C,
            U=U,
            K=K,
            invD=invD,
        )
