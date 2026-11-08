#!/usr/bin/env python3
"""Freeze and execute explicit RT Stage2 CPU qualification cases and retain raw evidence."""

import argparse, hashlib, itertools, json, math, os, pathlib, subprocess, sys, time, signal

ROOT = pathlib.Path(__file__).resolve().parents[3]
DEPS = pathlib.Path(os.environ.get("MAP_DEPENDENCY_ROOT", ROOT / "build/step2"))
sys.path.insert(0, str(DEPS / "validation-python"))
from reference import np, h5py, angles, PI, SIGMA, BSTAR, L
from validate_v2 import load, validate

DV = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]
SEED = 2026110802


def concrete():
    cases = []

    def add(
        name,
        D,
        shape,
        block=None,
        periodic=None,
        formula="smooth_nonuniform",
        tau=1.0,
        ranks=1,
        packs=4,
        batch=4,
        full=True,
        rule="LSE_S4",
        custom=None,
        expected="success",
        reference="dense_SC",
        env=None,
        maxcalls=1000,
        timeout=300,
        V=3,
        build="Release",
        family="numerical",
    ):
        cases.append(
            dict(
                id=name,
                D=D,
                V=V,
                build=build,
                shape=shape,
                block_shape=block or shape,
                periodic_axes=periodic or [False] * D,
                lower_cm=[0.0] * D,
                upper_cm=[L] * D,
                formula=formula,
                B_formula={
                    "smooth_nonuniform": "1+.12sin(2pi*x)+.07cos(2pi*y)+.04sin(2pi*z)",
                    "uniform": "1",
                    "Fourier": "1+.1cos(2pi*sum(x_d))",
                    "manufactured": "Bstar*(1+.1*sum(s_d)+.1*sum(s_d^2)), s=x/L",
                    "vacuum": "1",
                    "partial_zero": "1+.12sin(2pi*x)+.07cos(2pi*y)+.04sin(2pi*z)",
                    "partial_zero_legacy": "1+.12sin(2pi*x)+.07cos(2pi*y)+.04sin(2pi*z)",
                }.get(formula, formula),
                chi_formula=(
                    "0"
                    if formula == "vacuum"
                    else (
                        "tau*(1+.2cos(2pi*x)), zero where global_index%3!=0"
                        if formula == "partial_zero"
                        else (
                            "tau"
                            if formula in ["uniform", "Fourier", "manufactured"]
                            else "tau*(1+.2cos(2pi*x))"
                        )
                    )
                ),
                incoming_formula="exact exponential/Fourier characteristic if manufactured/Fourier, otherwise 0.7+.03*sum(x_d)+.02*n_x",
                tau=(10.0 if formula == "manufactured" else tau),
                quadrature={"rule": rule, "polar": 4, "custom_vectors": custom},
                ranks=ranks,
                packs_per_rank=packs,
                angle_batch_size=batch,
                output_intensity=full,
                expected_status=expected,
                reference=reference,
                scales={
                    "I": "sigmaSB*6000^4/pi",
                    "J": "Bstar",
                    "F": "4pi*Bstar",
                    "Qabs": "4pi*(sigmaSB*6000^4/pi)/1e8cm",
                    "Qdiv": "4pi*(sigmaSB*6000^4/pi)/1e8cm",
                },
                threshold=1e-8 if reference == "dense_SC" else 1e-12,
                timeout_seconds=timeout,
                env=env or {},
                periodic_max_matvec=maxcalls,
                family=family,
            )
        )

    for D, shape, block in [
        (1, [24], [4]),
        (2, [12, 8], [3, 4]),
        (3, [8, 6, 4], [2, 3, 2]),
    ]:
        add(
            f"partition-D{D}-baseline",
            D,
            shape,
            reference="partition",
            family="partition",
        )
        for r, p, b, o in itertools.product(
            [1, 2, 4], [1, 2, 4], [1, 3, 8, 24], [True, False]
        ):
            add(
                f"partition-D{D}-r{r}-p{p}-b{b}-full{int(o)}",
                D,
                shape,
                block,
                ranks=r,
                packs=p,
                batch=b,
                full=o,
                reference="partition",
                family="partition",
            )
        for label, vector in [
            ("axis", [1.0, 0.0, 0.0]),
            ("oblique", [1.0, 2.0, 3.0]),
            ("grazing", [1e-10, 1.0, 1.0]),
            ("ties", [1.0, 1.0, 1.0]),
        ]:
            vector = np.asarray(vector)
            vector /= np.linalg.norm(vector)
            add(
                f"geometry-D{D}-{label}",
                D,
                [4] * D,
                [1] * D,
                custom=[vector.tolist()],
                rule="custom",
                ranks=4,
                family="geometry",
            )
        add(f"geometry-D{D}-emptyrank", D, [2] * D, [2] * D, ranks=4, family="geometry")
        for rule in ["LSE_S4", "Carlson_A4", "GL", "A4"]:
            add(
                f"rule-D{D}-{rule}",
                D,
                [4] * D,
                [2] * D,
                ranks=2,
                rule=rule,
                family="quadrature",
            )
        for tau in [1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4]:
            add(
                f"periodic-uniform-D{D}-tau{tau:g}",
                D,
                [4] * D,
                [2] * D,
                periodic=[True] * D,
                formula="uniform",
                tau=tau,
                ranks=4,
                family="periodic",
            )
            add(
                f"periodic-nonuniform-D{D}-tau{tau:g}",
                D,
                [4] * D,
                [2] * D,
                periodic=[True] * D,
                formula="partial_zero",
                tau=tau,
                ranks=2,
                family="periodic",
            )
        add(
            f"periodic-partition-D{D}-baseline",
            D,
            [4] * D,
            periodic=[True] * D,
            formula="partial_zero",
            reference="periodic_partition",
            family="periodic_partition",
        )
        for r, p, b, o in itertools.product(
            [2, 4], [1, 4], [1, 3, 8, 24], [True, False]
        ):
            add(
                f"periodic-partition-D{D}-r{r}-p{p}-b{b}-full{int(o)}",
                D,
                [4] * D,
                [2] * D,
                periodic=[True] * D,
                formula="partial_zero",
                ranks=r,
                packs=p,
                batch=b,
                full=o,
                reference="periodic_partition",
                family="periodic_partition",
            )
        add(
            f"periodic-self-D{D}",
            D,
            [1] * D,
            [1] * D,
            periodic=[True] * D,
            formula="uniform",
            ranks=4,
            family="periodic",
        )
        add(
            f"vacuum-D{D}",
            D,
            [4] * D,
            [2] * D,
            periodic=[True] * D,
            formula="vacuum",
            ranks=4,
            expected="periodic_nonunique",
            reference="status",
            family="negative",
        )
        add(
            f"anchor-vacuum-D{D}",
            D,
            [4] * D,
            [2] * D,
            formula="vacuum",
            ranks=4,
            family="periodic",
        )
        add(
            f"forced-maxiter-D{D}",
            D,
            [4] * D,
            [2] * D,
            periodic=[True] * D,
            formula="Fourier",
            ranks=2,
            expected="periodic_maxiter",
            maxcalls=1,
            reference="status",
            family="negative",
        )
        for N in [16, 32, 64, 128]:
            add(
                f"manufactured-D{D}-N{N}",
                D,
                [N] * D,
                [N // 2] * D,
                formula="manufactured",
                ranks=2,
                reference="analytic",
                timeout=1800,
                family="manufactured",
            )
            add(
                f"Fourier-D{D}-N{N}",
                D,
                [N] * D,
                [N // 2] * D,
                periodic=[True] * D,
                formula="Fourier",
                ranks=2,
                reference="analytic",
                timeout=1800,
                family="Fourier",
            )
        for ranks in [1, 2, 4]:
            for repeat in range(5):
                add(
                    f"perf-D{D}-r{ranks}-rep{repeat}",
                    D,
                    [24] * D,
                    [6] * D,
                    ranks=ranks,
                    reference="none",
                    family="performance",
                )
    for D in [2, 3]:
        periodic = [True] * (D - 1) + [False]
        add(
            f"mixed-D{D}",
            D,
            [4] * D,
            [2] * D,
            periodic=periodic,
            ranks=4,
            family="periodic",
        )
        add(
            f"mixed-vacuum-closed-ray-D{D}",
            D,
            [4] * D,
            [2] * D,
            periodic=periodic,
            formula="vacuum",
            rule="custom",
            custom=[[1.0, 0.0, 0.0]],
            ranks=4,
            expected="periodic_nonunique",
            reference="status",
            family="negative",
        )
    add(
        "local-vacuum-loop",
        2,
        [4, 4],
        [2, 2],
        periodic=[True, True],
        formula="local_vacuum_loop",
        rule="custom",
        custom=[[1.0, 0.0, 0.0]],
        ranks=4,
        expected="periodic_nonunique",
        reference="status",
        family="negative",
    )
    add(
        "mixed-anchor-vacuum",
        2,
        [4, 4],
        [2, 2],
        periodic=[True, False],
        formula="vacuum",
        ranks=4,
        family="periodic",
    )
    for name, env in [
        ("invalid", {"MAP_RT_INVALID_RANK": "1"}),
        ("descriptor", {"MAP_RT_CORRUPT_DESCRIPTOR": "1"}),
        ("missing-shard", {"MAP_RT_REMOVE_SHARD_RANK": "1"}),
        ("ranklocal-read", {"MAP_RT_FAIL_READ_RANK": "1"}),
        ("ranklocal-write", {"MAP_RT_FAIL_WRITE_RANK": "1"}),
    ]:
        expected = {
            "invalid": "ranklocal_invalid",
            "descriptor": "communication_descriptor_mismatch",
            "missing-shard": "missing_output_shard",
            "ranklocal-read": "injected_ranklocal_read",
            "ranklocal-write": "injected_ranklocal_write",
        }[name]
        add(
            "negative-" + name,
            1,
            [8],
            [2],
            ranks=4,
            env=env,
            expected=expected,
            reference="status",
            family="negative",
        )
    add(
        "legacy-D2-mod3-vacuum-class",
        2,
        [4, 4],
        [2, 2],
        periodic=[True, True],
        formula="partial_zero_legacy",
        ranks=4,
        expected="periodic_nonunique",
        reference="status",
        family="negative",
    )
    for case in cases:
        case["coordinate_definition"] = (
            "s_d=x_d/L, L=1e8 cm; B terms include active axes only"
        )
        if case["formula"] == "partial_zero" and case["D"] == 2:
            case["chi_formula"] = (
                "tau*(1+.2cos(2pi*x)), zero only where all active global coordinate indices are even"
            )
        elif case["formula"] == "partial_zero_legacy":
            case["chi_formula"] = "tau*(1+.2cos(2pi*x)), zero where global_index%3!=0"
        elif case["formula"] == "local_vacuum_loop":
            case["B_formula"] = "1"
            case["chi_formula"] = "0 where s_y<.5, tau elsewhere"
        if case["reference"] == "periodic_partition":
            case["threshold"] = 1e-9
            case["full_moments_threshold"] = 1e-12
        for key in ["B_formula", "chi_formula"]:
            for old, new in [
                ("2pi*x", "2pi*s_x"),
                ("2pi*y", "2pi*s_y"),
                ("2pi*z", "2pi*s_z"),
                ("sum(x_d)", "sum(s_d)"),
            ]:
                case[key] = case[key].replace(old, new)
        if case["formula"] == "manufactured":
            case["incoming_formula"] = (
                "exact I=B-Bstar*sum(n_d*(.1+.2s_d))/10+Bstar*.2sum(n_d^2)/100"
            )
        elif case["formula"] == "Fourier":
            case["incoming_formula"] = (
                "exact I/Bstar=1+.1*tau*(tau*cos(k.s)+(k.n)*sin(k.s))/(tau^2+(k.n)^2), k_d=2pi"
            )
        else:
            case["incoming_formula"] = "0.7+.03*sum(s_d)+.02*n_x"
        case["Bstar_cgs"] = BSTAR
        if case["formula"] != "manufactured":
            case["B_formula"] = "Bstar*(" + case["B_formula"] + ")"
        case["chi_formula"] = (
            "10/L"
            if case["formula"] == "manufactured"
            else case["chi_formula"].replace("tau", "tau/L")
        )
        if case["formula"] not in ["manufactured", "Fourier"]:
            case["incoming_formula"] = "Bstar*(" + case["incoming_formula"] + ")"
    for case in cases:
        if case["family"] == "Fourier":
            case["fourier_actual_discrete_normalized_max"] = 1e-8
    return dict(
        format="map.rt.stage2.caseplan.v3",
        fourier_acceptance={
            "approval": "Explicit user approval relayed by parent on 2026-11-09; docs/RT_STAGE2_FOURIER_ACCEPTANCE.md",
            "algorithm": "unchanged linear/bilinear Stage1 SC",
            "actual_N": [16, 32, 64, 128],
            "actual_discrete_normalized_max": 1e-8,
            "continuum_finest_L1_max": 1e-3,
            "analytic_response_N": [512, 1024, 2048],
            "analytic_response_actual_solver_run": False,
            "analytic_response_min_order": {"1": 1.8, "2": 0.9, "3": 0.9},
            "retain_original_adjacent_orders_and_failures": True,
        },
        seed=SEED,
        baseline="47316a3e1b777750bf1d50cd6e332efa3056fea8",
        dv=DV,
        builds=["Debug", "Release"],
        cases=cases,
        thresholds={
            "partition": 1e-12,
            "dense_I": 1e-8,
            "dense_partition": 1e-9,
            "periodic_residual_I": 1e-10,
            "periodic_residual_rhs": 1e-10,
            "D1_order": 1.8,
            "D2_D3_order": 0.9,
            "fine_errors": 1e-3,
            "nonzero_heat_energy_residual": 0.01,
        },
    )


def fixture(case, directory):
    directory.mkdir(parents=True, exist_ok=False)
    D = case["D"]
    n = [
        case["shape"][d] + (0 if case["periodic_axes"][d] else 2) for d in range(D)
    ] + [1] * (3 - D)
    xyz = []
    for d in range(3):
        if d >= D:
            x = np.array([0.0])
        elif case["periodic_axes"][d]:
            x = (np.arange(n[d]) + 0.5) / case["shape"][d]
        else:
            x = np.r_[0, (np.arange(case["shape"][d]) + 0.5) / case["shape"][d], 1]
        xyz.append(x)
    z, y, x = np.meshgrid(xyz[2], xyz[1], xyz[0], indexing="ij")
    points = np.stack([x, y, z], axis=-1)
    s = points[..., :D].sum(axis=-1)
    if case["quadrature"]["rule"] == "custom":
        directions = np.asarray(case["quadrature"]["custom_vectors"])
        weights = np.full(len(directions), 4 * PI / len(directions))
    else:
        directions, weights = angles(
            case["quadrature"]["rule"], case["quadrature"]["polar"]
        )
    formula = case["formula"]
    tau = case["tau"]
    B = (
        1
        + 0.12 * np.sin(2 * PI * x)
        + (0.07 * np.cos(2 * PI * y) if D > 1 else 0)
        + (0.04 * np.sin(2 * PI * z) if D > 2 else 0)
    )
    chi = tau * (1 + 0.2 * np.cos(2 * PI * x))
    bc = 0.7 + 0.03 * s[None, ...] + 0.02 * directions[:, 0, None, None, None]
    exact = None
    if formula == "uniform":
        B = np.ones_like(x)
        chi = np.full_like(x, tau)
        exact = np.ones((len(weights),) + x.shape)
    elif formula == "manufactured":
        B = 1 + 0.1 * s + 0.1 * np.sum(points[..., :D] ** 2, axis=-1)
        chi = np.full_like(x, 10.0)
        gradient = 0.1 + 0.2 * points[..., :D]
        first = np.einsum("...d,ad->a...", gradient, directions[:, :D]) / 10
        second = 0.2 * np.sum(directions[:, :D] ** 2, axis=1) / 100
        exact = B[None, ...] - first + second[:, None, None, None]
        bc = exact.copy()
    elif formula == "Fourier":
        B = 1 + 0.1 * np.cos(2 * PI * s)
        chi = np.full_like(x, tau)
        a = 2 * PI * directions[:, :D].sum(axis=1)
        den = tau * tau + a * a
        exact = (
            1
            + 0.1
            * tau
            * (
                tau * np.cos(2 * PI * s)[None, ...]
                + a[:, None, None, None] * np.sin(2 * PI * s)[None, ...]
            )
            / den[:, None, None, None]
        )
        bc = exact.copy()
    elif formula == "vacuum":
        B = np.ones_like(x)
        chi = np.zeros_like(x)
    elif formula == "local_vacuum_loop":
        B = np.ones_like(x)
        chi = np.where(y < 0.5, 0.0, tau)
    elif formula in ["partial_zero", "partial_zero_legacy"]:
        if formula == "partial_zero" and D == 2:
            indices = np.indices(x.shape)
            isolated = np.logical_and.reduce(
                [indices[2 - d] % 2 == 0 for d in range(D)]
            )
            chi = np.where(isolated, 0.0, chi)
        else:
            chi = np.where(np.arange(x.size).reshape(x.shape) % 3 == 0, chi, 0.0)
    B *= BSTAR
    chi /= L
    bc *= BSTAR
    if exact is not None:
        exact *= BSTAR
    with h5py.File(directory / "medium.h5", "w") as f:
        f["T"] = (B[None, ...] * PI / SIGMA) ** 0.25
        f["chi"] = chi[None, ...]
        f["boundary"] = bc[:, None, ...]
        if case["quadrature"]["rule"] == "custom":
            f["angles"] = directions
            f["weights"] = weights
    config = dict(
        format="map.rt.input.v2",
        ndim=D,
        ncomp=case["V"],
        shape=case["shape"],
        block_shape=case["block_shape"],
        periodic_axes=case["periodic_axes"],
        lower_cm=case["lower_cm"],
        upper_cm=case["upper_cm"],
        medium_h5="medium.h5",
        quadrature={
            k: v for k, v in case["quadrature"].items() if k not in ["custom_vectors"]
        },
        packs_per_rank=case["packs_per_rank"],
        angle_batch_size=case["angle_batch_size"],
        output_intensity=case["output_intensity"],
        periodic_max_matvec=case["periodic_max_matvec"],
    )
    if config["quadrature"]["rule"] == "custom":
        config["quadrature"]["count"] = len(weights)
    (directory / "input.json").write_text(json.dumps(config, indent=2) + "\n")
    return exact


def binary(case):
    preset = "cpu-serial-" + case["build"].lower()
    D, V = case["D"], case["V"]
    suffix = f"-{D}d{V}v" if (D, V) != (2, 3) else ""
    return ROOT / "build/step2" / (preset + suffix) / "map_rt"


def run(plan_path, evidence, select):
    plan = json.loads(plan_path.read_text())
    evidence.mkdir(parents=True, exist_ok=True)
    results = []
    source_hash = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/source_hash.py"), str(ROOT / "solver")],
        text=True,
    ).strip()
    plan_hash = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    for case in plan["cases"]:
        if select and not any(case["family"] == s or case["id"] == s for s in select):
            continue
        directory = evidence / case["id"]
        receipt_path = directory / "receipt.json"
        binary_hash = hashlib.sha256(binary(case).read_bytes()).hexdigest()
        build = json.loads((binary(case).parent / "build_parameters.json").read_text())
        if (
            build["source_sha256"] != source_hash
            or build["map_rt_binary_sha256"] != binary_hash
        ):
            raise ValueError(
                "source/binary/build identity mismatch; rebuild frozen source"
            )
        if receipt_path.exists():
            old = json.loads(receipt_path.read_text())
            if (
                old["source_sha256"] != source_hash
                or old["binary_sha256"] != binary_hash
                or old["plan_sha256"] != plan_hash
                or old["case"] != case
            ):
                raise ValueError("stale evidence receipt: " + str(receipt_path))
            for filename, key in [
                ("input.json", "input_sha256"),
                ("medium.h5", "medium_sha256"),
            ]:
                if (
                    hashlib.sha256((directory / filename).read_bytes()).hexdigest()
                    != old[key]
                ):
                    raise ValueError("stale fixture bytes " + str(directory))
            if old.get("pass") and case["expected_status"] == "success":
                validate(directory / "output")
            results.append(old)
            continue
        exact = fixture(case, directory)
        output = directory / "output"
        cmd = [
            "mpirun",
            "-n",
            str(case["ranks"]),
            str(binary(case)),
            "--input",
            str(directory / "input.json"),
            "--run-dir",
            str(output),
        ]
        start = time.monotonic()
        receipt = {
            "case": case,
            "command": cmd,
            "source_sha256": source_hash,
            "binary_sha256": binary_hash,
            "plan_sha256": plan_hash,
            "build_parameters": build,
            "input_sha256": hashlib.sha256(
                (directory / "input.json").read_bytes()
            ).hexdigest(),
            "medium_sha256": hashlib.sha256(
                (directory / "medium.h5").read_bytes()
            ).hexdigest(),
        }
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                env=dict(os.environ, **case["env"]),
            )
            try:
                stdout, stderr = process.communicate(timeout=case["timeout_seconds"])
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    stdout, stderr = process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    stdout, stderr = process.communicate()
                raise TimeoutError("MPI process group terminated at timeout")
            result = subprocess.CompletedProcess(
                cmd, process.returncode, stdout, stderr
            )
            receipt.update(
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                elapsed_seconds=time.monotonic() - start,
            )
            (directory / "stdout.txt").write_text(result.stdout)
            (directory / "stderr.txt").write_text(result.stderr)
            if case["expected_status"] != "success":
                receipt["pass"] = (
                    result.returncode != 0
                    and case["expected_status"] in result.stderr
                    and not (output / "summary.json").exists()
                )
            elif result.returncode == 0:
                receipt["validation"] = validate(output)
                config, summary, fields = load(output)
                if (
                    summary["source_sha256"] != source_hash
                    or summary["binary_sha256"] != binary_hash
                ):
                    raise ValueError("output identity mismatch")
                receipt["pass"] = True
                if case["reference"] == "dense_SC":
                    from dense_stage2 import solve as dense_solve

                    oracle = dense_solve(
                        config, directory / "medium.h5", fields["angles"]
                    )
                    norms = {}
                    if "I" in fields:
                        norms["I"] = float(np.max(abs(fields["I"] - oracle))) / BSTAR
                    J = np.einsum("a,an->n", fields["weights"], oracle) / (4 * PI)
                    F = np.einsum(
                        "a,ad,an->nd", fields["weights"], fields["angles"], oracle
                    )
                    Q = 4 * PI * fields["chi"] * (J - fields["B"])
                    for name, value, scale in [
                        ("J", J, BSTAR),
                        ("F", F, 4 * PI * BSTAR),
                        ("Qabs", Q, 4 * PI * BSTAR / L),
                    ]:
                        norms[name] = float(np.max(abs(fields[name] - value))) / scale
                    receipt["dense_errors"] = norms
                    receipt["pass"] = max(norms.values()) <= 1e-8
                    np.savez_compressed(
                        directory / "dense_reference.npz", I=oracle, J=J, F=F, Qabs=Q
                    )
                elif case["reference"] in ["partition", "periodic_partition"]:
                    prefix = (
                        "periodic-partition"
                        if case["reference"] == "periodic_partition"
                        else "partition"
                    )
                    base = evidence / f"{prefix}-D{case['D']}-baseline" / "output"
                    if output != base:
                        _, _, baseline = load(base)
                        norms = {}
                        for name in ["I", "J", "F", "Qabs", "Qdiv"]:
                            if name not in fields:
                                continue
                            scale = (
                                BSTAR
                                * (4 * PI if name in ["F", "Qabs", "Qdiv"] else 1.0)
                                / (L if name in ["Qabs", "Qdiv"] else 1.0)
                            )
                            norms[name] = (
                                float(np.max(abs(fields[name] - baseline[name])))
                                / scale
                            )
                        receipt["partition_errors"] = norms
                        receipt["pass"] = max(norms.values()) <= (
                            1e-9 if case["reference"] == "periodic_partition" else 1e-12
                        )
                        if not case["output_intensity"]:
                            fullcase = (
                                evidence
                                / (case["id"].replace("full0", "full1"))
                                / "output"
                            )
                            _, _, fullfields = load(fullcase)
                            matching = {}
                            for name in ["J", "F", "Qabs", "Qdiv"]:
                                scale = (
                                    BSTAR
                                    * (4 * PI if name in ["F", "Qabs", "Qdiv"] else 1.0)
                                    / (L if name in ["Qabs", "Qdiv"] else 1.0)
                                )
                                matching[name] = (
                                    float(np.max(abs(fields[name] - fullfields[name])))
                                    / scale
                                )
                            receipt["full_moments_errors"] = matching
                            receipt["pass"] = (
                                receipt["pass"] and max(matching.values()) <= 1e-12
                            )
                if case["family"] == "Fourier":
                    from fourier_stage2 import check_actual

                    response = check_actual(case, config, fields)
                    receipt["fourier_discrete_response"] = response
                    (directory / "fourier_response.json").write_text(
                        json.dumps(response, indent=2) + "\n"
                    )
                    receipt["pass"] = receipt["pass"] and response["pass"]
                if case["reference"] == "analytic":
                    expected = {
                        "I": exact.reshape(len(fields["weights"]), -1),
                        "J": np.einsum("a,a...->...", fields["weights"], exact).ravel()
                        / (4 * PI),
                        "F": np.einsum(
                            "a,ad,a...->...d",
                            fields["weights"],
                            fields["angles"],
                            exact,
                        ).reshape(-1, 3),
                    }
                    with h5py.File(directory / "medium.h5", "r") as f:
                        B = SIGMA * f["T"][:].ravel() ** 4 / PI
                        chi = f["chi"][:].ravel()
                    expected["Qabs"] = 4 * PI * chi * (expected["J"] - B)
                    shape = tuple(
                        (
                            case["shape"][d] + (0 if case["periodic_axes"][d] else 2)
                            if d < case["D"]
                            else 1
                        )
                        for d in [2, 1, 0]
                    )
                    mask = np.ones(shape, dtype=bool)
                    for d in range(case["D"]):
                        if not case["periodic_axes"][d]:
                            at = [slice(None)] * 3
                            at[2 - d] = 0
                            mask[tuple(at)] = False
                            at[2 - d] = -1
                            mask[tuple(at)] = False
                    mask = mask.ravel()
                    errors = {}
                    for name, want in expected.items():
                        diff = fields[name] - want
                        values = abs(diff[:, mask]) if name == "I" else abs(diff[mask])
                        scale = (
                            BSTAR
                            * (4 * PI if name in ["F", "Qabs"] else 1.0)
                            / (L if name == "Qabs" else 1.0)
                        )
                        errors[name] = {
                            "L1": float(
                                np.mean(np.sum(values, axis=-1))
                                if name == "F"
                                else np.mean(values)
                            )
                            / scale,
                            "max": float(np.max(values)) / scale,
                        }
                    receipt["errors"] = errors
            else:
                receipt["pass"] = False
        except Exception as e:
            receipt.update(
                pass_=False, error=str(e), elapsed_seconds=time.monotonic() - start
            )
            receipt["pass"] = False
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        results.append(receipt)
        print(case["id"], receipt["pass"], flush=True)
    summary = {
        "plan_sha256": plan_hash,
        "source_sha256": source_hash,
        "cases": len(results),
        "passed": sum(bool(r.get("pass")) for r in results),
        "failed": [r["case"]["id"] for r in results if not r.get("pass")],
        "refinement": {},
        "original_strict_failed_aggregate_gates": [],
        "performance": {},
    }
    lookup = {r["case"]["id"]: r for r in results}
    for family in ["manufactured", "Fourier"]:
        for D in [1, 2, 3]:
            ids = [f"{family}-D{D}-N{N}" for N in [16, 32, 64, 128]]
            if not all(name in lookup and "errors" in lookup[name] for name in ids):
                continue
            row = {}
            passed = True
            for field in ["I", "J", "F", "Qabs"]:
                values = [lookup[name]["errors"][field]["L1"] for name in ids]
                orders = [
                    math.log(a / b, 2) if min(a, b) > 1e-14 else None
                    for a, b in zip(values, values[1:])
                ]
                ok = values[-1] <= 1e-3 and all(
                    order is None or order >= (1.8 if D == 1 else 0.9)
                    for order in orders
                )
                legacy_ok = ok
                if family == "Fourier":
                    ok = (
                        values[-1]
                        <= plan["fourier_acceptance"]["continuum_finest_L1_max"]
                    )
                row[field] = {
                    "L1": values,
                    "orders": orders,
                    "original_strict_pass": legacy_ok,
                    "pass": ok,
                }
                passed = passed and ok
            if family == "manufactured":
                energy = lookup[ids[-1]]["validation"]["energy"]
                row["energy"] = energy
                passed = (
                    passed
                    and energy["relative_residual"] <= 0.01
                    and abs(energy["volume_Qabs"]) > 0
                )
            if family == "Fourier":
                from fourier_stage2 import asymptotic

                row["original_strict_pass"] = all(
                    row[field]["original_strict_pass"]
                    for field in ["I", "J", "F", "Qabs"]
                )
                if not row["original_strict_pass"]:
                    summary["original_strict_failed_aggregate_gates"].append(
                        f"Fourier-D{D}-refinement"
                    )
                row["analytic_response_asymptotic"] = asymptotic(D)
                row["actual_discrete_comparisons"] = {
                    name: lookup[name]["fourier_discrete_response"][
                        "normalized_max_errors"
                    ]
                    for name in ids
                }
                passed = (
                    passed
                    and row["analytic_response_asymptotic"]["pass"]
                    and all(
                        lookup[name]["fourier_discrete_response"]["pass"]
                        for name in ids
                    )
                )
            row["pass"] = passed
            summary["refinement"][f"{family}-D{D}"] = row
            if not passed:
                summary["failed"].append(f"{family}-D{D}-refinement")
    for D, ranks in itertools.product([1, 2, 3], [1, 2, 4]):
        rows = []
        for repeat in range(5):
            receipt = lookup.get(f"perf-D{D}-r{ranks}-rep{repeat}")
            if not receipt or not receipt.get("pass"):
                continue
            out = evidence / receipt["case"]["id"] / "output"
            _, s, _ = load(out)
            shards = s["shards"]
            timing = {
                key: max(sh["timing_seconds"][key] for sh in shards)
                for key in shards[0]["timing_seconds"]
            }
            timing.update(
                messages=sum(sh["messages"] for sh in shards),
                peak_process_memory_bytes=max(
                    sh["peak_process_memory_bytes"] for sh in shards
                ),
                throughput_cell_directions_per_second=24**D
                * s["quadrature"]["count"]
                / timing["sweep_inclusive"],
            )
            rows.append(timing)
        if len(rows) == 5:
            summary["performance"][f"D{D}-r{ranks}"] = {
                key: float(np.median([row[key] for row in rows])) for key in rows[0]
            }
    summary["status"] = "pass" if not summary["failed"] else "failure"
    (evidence / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=pathlib.Path)
    parser.add_argument("--run", type=pathlib.Path)
    parser.add_argument("--evidence", type=pathlib.Path)
    parser.add_argument("--select", nargs="*")
    parser.add_argument(
        "--fixture", help="write one named frozen fixture, e.g. mixed-D3"
    )
    parser.add_argument("--directory", type=pathlib.Path)
    args = parser.parse_args()
    if args.fixture:
        if args.directory is None:
            parser.error("--fixture requires --directory")
        matches = [case for case in concrete()["cases"] if case["id"] == args.fixture]
        if len(matches) != 1:
            parser.error("unknown fixture case ID")
        fixture(matches[0], args.directory)
        print(args.directory / "input.json")
    if args.plan:
        args.plan.write_text(json.dumps(concrete(), indent=2) + "\n")
    if args.run:
        run(args.run, args.evidence, args.select)
