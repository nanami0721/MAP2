"""Offline validation of all distributed shards, without importing solver code."""

import hashlib, json, pathlib
from reference import np, h5py, PI, SIGMA, BSTAR, L, angles, canonical_rule


def load(run):
    run = pathlib.Path(run)
    c = json.loads((run / "input.json").read_text())
    s = json.loads((run / "summary.json").read_text())
    if s["status"] != "success" or s["format"] != "map.rt.output.v2":
        raise ValueError("not successful v2 output")
    if (
        hashlib.sha256((run / "input.json").read_bytes()).hexdigest()
        != s["config_sha256"]
    ):
        raise ValueError("config SHA256 mismatch")
    n = s["augmented_shape"]
    count = int(np.prod(n))
    a = s["quadrature"]["count"]
    fields = {}
    seen = np.zeros(count, dtype=int)
    if len(s["shards"]) != s["ranks"]:
        raise ValueError("shard count mismatch")
    for rank, shard in enumerate(s["shards"]):
        path = run / shard["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != shard["sha256"]:
            raise ValueError("shard SHA256 mismatch")
        if shard["rank"] != rank:
            raise ValueError("shard rank mismatch")
        with h5py.File(path, "r") as f:
            ids = f["global_node_ids"][:].astype(int)
            if (
                len(ids) != shard["owned_nodes"]
                or len(np.unique(ids)) != len(ids)
                or np.any(ids < 0)
                or np.any(ids >= count)
            ):
                raise ValueError("invalid global IDs")
            seen[ids] += 1
            if np.any(f["owners"][:] != rank):
                raise ValueError("owner mismatch")
            expected = np.array(
                [ids % n[0], ids // n[0] % n[1], ids // (n[0] * n[1])]
            ).T
            if not np.array_equal(expected, f["global_indices"][:]):
                raise ValueError("global index mismatch")
            for name in f:
                if not np.isfinite(f[name][:]).all():
                    raise ValueError("nonfinite " + name)
            for name in [
                "T",
                "chi",
                "B",
                "J",
                "Qabs",
                "Qdiv",
                "F",
                "coordinates_cm",
                "boundary",
            ] + (["I"] if s["output_intensity"] else []):
                value = f[name][:]
                angular = name in ["I", "boundary"]
                expected_shape = (
                    (a, len(ids))
                    if angular
                    else (
                        (len(ids), 3)
                        if name in ["F", "coordinates_cm"]
                        else (len(ids),)
                    )
                )
                if value.shape != expected_shape:
                    raise ValueError("wrong shape " + name)
                if name not in fields:
                    fields[name] = np.empty(
                        (a, count)
                        if angular
                        else ((count, 3) if value.ndim == 2 else (count,))
                    )
                if angular:
                    fields[name][:, ids] = value
                else:
                    fields[name][ids] = value
            directions = f["angles"][:]
            weights = f["weights"][:]
            if "angles" in fields and (
                not np.array_equal(directions, fields["angles"])
                or not np.array_equal(weights, fields["weights"])
            ):
                raise ValueError("inconsistent quadrature")
            fields["angles"] = directions
            fields["weights"] = weights
    if np.any(seen != 1):
        raise ValueError("global ownership missing or duplicate")
    return c, s, fields


def validate(run):
    c, s, f = load(run)
    B = f["B"]
    scale = float(np.max(B))
    chi = f["chi"]
    I = f.get("I")
    J = f["J"]
    F = f["F"]
    Q = f["Qabs"]
    weights = f["weights"]
    directions = f["angles"]
    checks = {}
    if (
        np.any(f["T"] <= 0)
        or np.any(chi < 0)
        or np.any(f["boundary"] < 0)
        or (I is not None and np.any(I < 0))
    ):
        raise ValueError("positivity violation")
    checks["B"] = bool(np.allclose(B, SIGMA * f["T"] ** 4 / PI, rtol=5e-15, atol=0))
    checks["Qabs"] = bool(
        np.allclose(
            Q,
            4 * PI * chi * (J - B),
            rtol=1e-12,
            atol=scale * max(float(np.max(chi)), 1e-300) * 1e-12,
        )
    )
    if I is not None:
        checks["J"] = bool(
            np.allclose(
                J,
                np.einsum("a,an->n", weights, I) / (4 * PI),
                rtol=1e-12,
                atol=scale * 1e-13,
            )
        )
        checks["F"] = bool(
            np.allclose(
                F,
                np.einsum("a,ad,an->nd", weights, directions, I),
                rtol=1e-12,
                atol=scale * 1e-12,
            )
        )
    q = s["quadrature"]
    rule = canonical_rule(c["quadrature"].get("rule", "LSE_S4"))
    checks["quadrature_metadata"] = q["rule"] == rule and q["requested_rule"] == c[
        "quadrature"
    ].get("rule", "LSE_S4")
    if rule != "custom":
        en, ew = angles(rule, c["quadrature"].get("polar", 4))
        checks["quadrature_nodes"] = bool(
            np.allclose(en, directions, rtol=0, atol=5e-15)
            and np.allclose(ew, weights, rtol=0, atol=5e-15)
        )
    shape = tuple(s["augmented_shape"][::-1])
    dim = s["ndim"]
    periodic = s["periodic_axes"]
    spatial = tuple(
        slice(None) if d >= dim or periodic[d] else slice(1, -1) for d in [2, 1, 0]
    )
    flux = F.reshape(shape + (3,))
    div = np.zeros(shape)
    volume = 1.0
    boundary_flux = 0.0
    absolute_flux = 0.0
    for d in range(dim):
        dx = (s["upper_cm"][d] - s["lower_cm"][d]) / s["shape"][d]
        volume *= dx
        moved = np.moveaxis(flux[..., d], 2 - d, -1)
        if periodic[d]:
            derivative = (
                0.5 * (moved + np.roll(moved, -1, axis=-1))
                - 0.5 * (moved + np.roll(moved, 1, axis=-1))
            ) / dx
        else:
            face = np.concatenate(
                [
                    moved[..., :1],
                    0.5 * (moved[..., 1:-2] + moved[..., 2:-1]),
                    moved[..., -1:],
                ],
                axis=-1,
            )
            derivative = np.diff(face, axis=-1) / dx
        target = [slice(None)] * 3
        if not periodic[d]:
            target[2 - d] = slice(1, -1)
        div[tuple(target)] -= np.moveaxis(derivative, -1, 2 - d)
    qdiv = f["Qdiv"].reshape(shape)
    lengths = [s["upper_cm"][d] - s["lower_cm"][d] for d in range(dim)]
    qscale = 4 * PI * BSTAR / min(lengths)
    integral_scale = 4 * PI * BSTAR * np.prod(lengths) / min(lengths)
    checks["Qdiv"] = bool(
        np.allclose(qdiv[spatial], div[spatial], rtol=1e-12, atol=qscale * 1e-12)
    )
    for d in range(dim):
        if periodic[d]:
            continue
        dx = (s["upper_cm"][d] - s["lower_cm"][d]) / s["shape"][d]
        for side, sign in [(0, -1), (-1, 1)]:
            at = list(spatial)
            at[2 - d] = side
            values = flux[tuple(at) + (d,)] * sign * volume / dx
            boundary_flux += float(np.sum(values))
            absolute_flux += float(np.sum(abs(values)))
    volume_Q = float(np.sum(Q.reshape(shape)[spatial]) * volume)
    volume_Qdiv = float(np.sum(qdiv[spatial]) * volume)
    volume_absolute_Q = float(np.sum(abs(Q.reshape(shape)[spatial])) * volume)
    volume_absolute_difference = float(
        np.sum(abs(Q.reshape(shape)[spatial] - qdiv[spatial])) * volume
    )
    checks["Qdiv_flux_identity"] = abs(volume_Qdiv + boundary_flux) <= 1e-11 * max(
        absolute_flux, integral_scale
    )
    denominator = volume_absolute_Q + absolute_flux
    residual = abs(volume_Q + boundary_flux)
    zero_solution = denominator <= integral_scale * 1e-14
    checks["zero_solution_absolute_balance"] = (
        not zero_solution or residual <= integral_scale * 1e-11
    )
    relative_residual = residual / max(denominator, 1e-300)
    if "energy" in s:
        expected = {
            "volume_Qabs": volume_Q,
            "volume_Qdiv": volume_Qdiv,
            "outward_boundary_flux": boundary_flux,
            "absolute_boundary_flux": absolute_flux,
            "volume_absolute_Qabs": volume_absolute_Q,
            "volume_absolute_Qabs_minus_Qdiv": volume_absolute_difference,
            "Qdiv_flux_residual": volume_Qdiv + boundary_flux,
        }
        checks["energy_metadata"] = all(
            np.isfinite(s["energy"][key])
            and np.isclose(
                s["energy"][key], value, rtol=1e-11, atol=integral_scale * 1e-12
            )
            for key, value in expected.items()
        )
        checks["relative_energy_metadata"] = bool(
            np.isfinite(s["energy"]["relative_residual"])
            and np.isclose(
                s["energy"]["relative_residual"],
                relative_residual,
                rtol=1e-11,
                atol=1e-12,
            )
        )
    if not all(checks.values()):
        raise ValueError(str(checks))
    return {
        "status": "pass",
        "checks": checks,
        "energy": {
            "volume_Qabs": volume_Q,
            "volume_Qdiv": volume_Qdiv,
            "outward_boundary_flux": boundary_flux,
            "volume_absolute_Qabs": volume_absolute_Q,
            "absolute_boundary_flux": absolute_flux,
            "relative_residual": relative_residual,
            "zero_solution": bool(zero_solution),
        },
    }
