"""Offline validation of all distributed shards, without importing solver code."""

import hashlib, json, pathlib, math
from reference import (np, h5py, PI, SIGMA, BSTAR, L, angles, canonical_rule,
                       validate_formal_scheme, validate_upstream_scheme,
                       validate_interpolation_counts)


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
    validate_formal_scheme(c, s)
    validate_upstream_scheme(c, s)
    max_updates = c.get("periodic_max_limiter_updates", 32)
    if s.get("periodic_max_limiter_updates", 32) != max_updates:
        raise ValueError("manifest option/input mismatch: periodic_max_limiter_updates")

    def finite_metadata(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite manifest metadata")
        if isinstance(value, dict):
            for item in value.values():
                finite_metadata(item)
        elif isinstance(value, list):
            for item in value:
                finite_metadata(item)

    finite_metadata(s)
    D = c["ndim"]
    shape = c["shape"]
    block = c["block_shape"]
    periodic = c.get("periodic_axes", [False] * D)
    if D not in [1, 2, 3] or len(shape) != D or len(block) != D or len(periodic) != D:
        raise ValueError("invalid input geometry metadata")
    expected_n = [
        shape[d] + (0 if periodic[d] else 2) if d < D else 1 for d in range(3)
    ]
    if (
        s["ndim"] != D
        or s["shape"] != shape
        or s["block_shape"] != block
        or s["periodic_axes"] != periodic + [False] * (3 - D)
        or s["augmented_shape"] != expected_n
    ):
        raise ValueError("manifest geometry/input mismatch")
    if s["lower_cm"] != c["lower_cm"] + [0.0] * (3 - D) or s["upper_cm"] != c[
        "upper_cm"
    ] + [1.0] * (3 - D):
        raise ValueError("manifest bounds/input mismatch")
    if (D, s["ncomp"]) not in [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)] or (
        "ncomp" in c and s["ncomp"] != c["ncomp"]
    ):
        raise ValueError("manifest component/input mismatch")
    for key, default in [
        ("output_intensity", True),
        ("packs_per_rank", 4),
        ("angle_batch_size", 4),
    ]:
        if s[key] != c.get(key, default):
            raise ValueError("manifest option/input mismatch: " + key)
    if s["global_node_order"] != "x-fast: (z*ny+y)*nx+x":
        raise ValueError("unrecognized global node ordering")
    nb = [shape[d] // block[d] if d < D else 1 for d in range(3)]
    total_blocks = math.prod(nb)
    base = total_blocks // s["ranks"]
    extra = total_blocks % s["ranks"]
    block_owners = np.empty(total_blocks, dtype=int)
    block_starts = []
    start = 0
    for rank in range(s["ranks"]):
        block_starts.append(start)
        count = base + (rank < extra)
        block_owners[start : start + count] = rank
        start += count
    n = s["augmented_shape"]
    count = int(np.prod(n))
    a = s["quadrature"]["count"]
    fields = {}
    face_records = []
    seen = np.zeros(count, dtype=int)
    if len(s["shards"]) != s["ranks"]:
        raise ValueError("shard count mismatch")
    for rank, shard in enumerate(s["shards"]):
        path = (run / shard["file"]).resolve()
        if not path.is_relative_to(run.resolve()):
            raise ValueError("shard path escapes run directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != shard["sha256"]:
            raise ValueError("shard SHA256 mismatch")
        if shard["rank"] != rank:
            raise ValueError("shard rank mismatch")
        tolerance = c.get("periodic_relative_tolerance", 1e-10)
        for key in ["periodic_residual_I", "periodic_residual_rhs"]:
            residual = np.asarray(shard[key], dtype=float)
            if (
                residual.shape != (a,)
                or not np.isfinite(residual).all()
                or np.any(residual < 0)
                or np.any(residual > tolerance)
            ):
                raise ValueError("invalid successful periodic residual: " + key)
        calls = np.asarray(shard["periodic_matvecs"])
        if (
            calls.shape != (a,)
            or calls.dtype.kind not in "iu"
            or np.any(calls < 0)
            or np.any(calls > c.get("periodic_max_matvec", 1000))
        ):
            raise ValueError("invalid periodic operator count")
        if c.get("upstream_scheme") == "limited_quadratic":
            validate_interpolation_counts(shard, a, ["center_upstream_interpolation",
                                                     "face_upstream_interpolation"])
            limiter_columns = ["outer", "direct_over_I", "residual_over_I", "residual_over_rhs"]
            if shard.get("periodic_limiter_history_columns") != limiter_columns:
                raise ValueError("unknown periodic limiter history columns")
            history = shard["periodic_limiter_history"]
            if len(history) != a:
                raise ValueError("periodic limiter history/ray count mismatch")
            for q, entries in enumerate(history):
                if calls[q] == 0:
                    if entries:
                        raise ValueError("unexpected limiter iterations on open ray")
                    continue
                values = np.asarray(entries, dtype=float)
                if (not 1 <= len(entries) <= max_updates
                    or values.shape != (len(entries), len(limiter_columns))
                    or not np.isfinite(values).all() or np.any(values < 0)
                    or not np.array_equal(values[:, 0], np.arange(1, len(entries)+1))
                    or max(values[-1, 1:]) > tolerance
                    or max(values[-1, 1:3]) != shard["periodic_residual_I"][q]
                    or values[-1, 3] != shard["periodic_residual_rhs"][q]):
                    raise ValueError("invalid final true limiter residual")
        if any(
            not np.isfinite(value) or value < 0
            for value in shard["timing_seconds"].values()
        ):
            raise ValueError("invalid timing metadata")
        with h5py.File(path, "r") as f:
            if f["global_node_ids"].dtype.kind not in "iu":
                raise ValueError("global node IDs must be integer")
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
            block_coords = np.zeros((len(ids), 3), dtype=int)
            for d in range(D):
                block_coords[:, d] = np.clip(
                    (expected[:, d] - (0 if periodic[d] else 1)) // block[d],
                    0,
                    nb[d] - 1,
                )
            expected_blocks = (block_coords[:, 2] * nb[1] + block_coords[:, 1]) * nb[
                0
            ] + block_coords[:, 0]
            if not np.array_equal(f["global_block_ids"][:], expected_blocks):
                raise ValueError("global block ID mismatch")
            if np.any(block_owners[expected_blocks] != rank):
                raise ValueError("global block ownership mismatch")
            expected_owned_blocks = list(
                range(block_starts[rank], block_starts[rank] + base + (rank < extra))
            )
            if shard["owned_blocks"] != expected_owned_blocks:
                raise ValueError("owned block list mismatch")
            coords = np.zeros((len(ids), 3))
            starts = np.zeros((len(ids), 3), dtype=int)
            widths = np.ones((len(ids), 3), dtype=int)
            for d in range(D):
                lo = c["lower_cm"][d]
                hi = c["upper_cm"][d]
                dx = (hi - lo) / shape[d]
                index = expected[:, d]
                coords[:, d] = lo + (index + (0.5 if periodic[d] else -0.5)) * dx
                starts[:, d] = block_coords[:, d] * block[d] + (0 if periodic[d] else 1)
                widths[:, d] = block[d]
                if not periodic[d]:
                    coords[index == 0, d] = lo
                    coords[index == n[d] - 1, d] = hi
                    low = block_coords[:, d] == 0
                    high = block_coords[:, d] == nb[d] - 1
                    starts[low, d] = 0
                    widths[:, d] += low.astype(int) + high.astype(int)
            if not np.allclose(
                f["coordinates_cm"][:],
                coords,
                rtol=5e-15,
                atol=max(c["upper_cm"][d] - c["lower_cm"][d] for d in range(D)) * 5e-15,
            ):
                raise ValueError("coordinate mismatch")
            offset = expected - starts
            node = (offset[:, 2] * widths[:, 1] + offset[:, 1]) * widths[:, 0] + offset[
                :, 0
            ]
            local_block = expected_blocks - block_starts[rank]
            packs = s["packs_per_rank"]
            addresses = np.stack(
                [local_block % packs, local_block // packs, node], axis=-1
            )
            if not np.array_equal(f["pack_slot_node"][:], addresses):
                raise ValueError("Pack/slot/node address mismatch")
            if bool("I" in f) != s["output_intensity"]:
                raise ValueError("intensity dataset/output mode mismatch")
            offsets = f["periodic_seam_offsets"][:]
            seam_ids = f["periodic_seam_global_ids"][:]
            fluctuation = f["periodic_seam_fluctuation"][:]
            constants = f["periodic_seam_constant"][:]
            if (
                offsets.shape != (a + 1,)
                or offsets[0] != 0
                or offsets[-1] != len(seam_ids)
                or np.any(np.diff(offsets) < 0)
                or fluctuation.shape != seam_ids.shape
                or constants.shape != (a,)
            ):
                raise ValueError("invalid seam diagnostics shape")
            for q in range(a):
                segment = seam_ids[offsets[q] : offsets[q + 1]]
                if (
                    len(np.unique(segment)) != len(segment)
                    or not np.isin(segment, ids).all()
                ):
                    raise ValueError("invalid owned seam diagnostic IDs")
            for name in f:
                if not np.isfinite(f[name][:]).all():
                    raise ValueError("nonfinite " + name)
            if c.get("shared_face_heating", False):
                if not s.get("shared_face_heating", False) or not shard.get("shared_face_heating", False):
                    raise ValueError("missing shared-face feature identity")
                face_records.append({name: f[name][:] for name in [
                    "face_id", "face_anchor_global_id", "face_normal", "face_owner_rank",
                    "face_position_cm", "Fface"] + (["Iface"] if s["output_intensity"] else [])})
                if len(face_records[-1]["face_id"]) != shard["owned_faces"]:
                    raise ValueError("owned face count mismatch")
                if not np.isin(face_records[-1]["face_anchor_global_id"], ids).all():
                    raise ValueError("face anchor not owned by shard")
                if np.any(face_records[-1]["face_owner_rank"] != rank):
                    raise ValueError("face owner mismatch")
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
            ] + (["Qface", "mixing_w", "Qrad", "material_center_valid"]
                 if c.get("shared_face_heating", False) else []) + (["I"] if s["output_intensity"] else []):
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
            if (
                directions.shape != (a, 3)
                or weights.shape != (a,)
                or np.any(weights <= 0)
                or not np.allclose(
                    np.sum(directions * directions, axis=1), 1.0, rtol=0, atol=5e-14
                )
                or np.any(np.sum(directions[:, :D] ** 2, axis=1) == 0)
                or abs(np.sum(weights) - 4 * PI) > 5e-12
            ):
                raise ValueError("invalid quadrature directions/weights")
            if (
                c["quadrature"].get("rule") == "custom"
                and c["quadrature"]["count"] != a
            ):
                raise ValueError("custom angle count mismatch")
            if "angles" in fields and (
                not np.array_equal(directions, fields["angles"])
                or not np.array_equal(weights, fields["weights"])
            ):
                raise ValueError("inconsistent quadrature")
            fields["angles"] = directions
            fields["weights"] = weights
    if np.any(seen != 1):
        raise ValueError("global ownership missing or duplicate")
    if c.get("shared_face_heating", False):
        fields["faces"] = {key: np.concatenate([r[key] for r in face_records],
                            axis=1 if key == "Iface" else 0) for key in face_records[0]}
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
    checks = {"formal_scheme_metadata": True, "upstream_scheme_metadata": True}
    if c.get("shared_face_heating", False):
        from validate_faces import validate_faces
        checks.update(validate_faces(c, s, f))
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
    checks = {key: bool(value) for key, value in checks.items()}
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
