#!/usr/bin/env python3
"""Inspect deep-convection magnetic histories and spectra from committed MAP fields."""

import argparse
import json
from pathlib import Path

import numpy as np


def positive(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive value")
    return value


def select_interval(time, energy, args, parent_energy):
    inside = (energy > 0) & np.isfinite(energy)
    if args.time_window is not None:
        start, end = args.time_window
        if not start < end:
            raise ValueError("time-window endpoints must be increasing")
        inside &= (time >= start) & (time <= end)
    if args.ratio_window is not None:
        lower, upper = args.ratio_window
        if parent_energy is None or not lower < upper:
            raise ValueError("ratio-window requires a fixed parent kinetic energy and increasing endpoints")
        ratio = energy / parent_energy
        inside &= (ratio >= lower) & (ratio <= upper)
    selected = np.flatnonzero(inside)
    intervals = [idx for idx in np.split(selected, np.flatnonzero(np.diff(selected) != 1) + 1)
                 if len(idx) >= 4]
    if not intervals:
        raise ValueError("no contiguous qualifying window with at least four samples")
    # Keep complete excursions separate so that a fit never bridges a
    # threshold crossing or a gap of nonpositive magnetic energy.
    best = max(intervals, key=lambda idx: time[idx[-1]] - time[idx[0]])
    return best, [[float(time[idx[0]]), float(time[idx[-1]])] for idx in intervals]


def read_history(paths, component):
    time, energy, step = [], [], []
    geometry = None
    key = "magnetic_energy_" + component
    for path in paths:
        with path.open() as history:
            for line_no, line in enumerate(history, 1):
                row = json.loads(line)
                if row.get("schema") != 1:
                    raise ValueError(f"{path}:{line_no} unsupported magnetic history schema")
                actual = (row["area"], row["dz"], row["nz"])
                if geometry is not None and geometry != actual:
                    raise ValueError("magnetic history geometry changed")
                geometry = actual
                t, value, n = row["time"], row["profile"][key], row["step"]
                if not np.isfinite([t, value]).all() or value < 0:
                    raise ValueError(f"{path}:{line_no} invalid magnetic energy or time")
                if line_no == 1 and time and n == step[-1] and t == time[-1]:
                    if not np.isclose(value, energy[-1], atol=0., rtol=2e-12):
                        raise ValueError("magnetic energy differs across restart")
                    continue
                if time and (t <= time[-1] or n <= step[-1]):
                    raise ValueError("overlapping or out-of-order history")
                time.append(t)
                energy.append(value)
                step.append(n)
    if not time:
        raise ValueError("empty magnetic history")
    return np.asarray(time), np.asarray(energy), float(np.prod(geometry))


def log_fit(time, log_energy, correlation_time):
    duration = time[-1] - time[0]
    # Equally spaced quadrature prevents a change in the adaptive timestep
    # from over-weighting a physical epoch. Never upsample the native series.
    min_samples = 4
    cadence_count = int(np.round(duration / np.median(np.diff(time)))) + 1
    count = min(len(time), max(min_samples, cadence_count))
    regular = np.linspace(time[0], time[-1], count)
    values = np.interp(regular, time, log_energy)
    x = (regular - regular.mean()) / duration
    y = values - values.mean()
    xx = np.dot(x, x)
    slope_scaled = np.dot(x, y) / xx
    residual = y - slope_scaled * x
    cadence = duration / (count - 1)
    lag = (int(np.ceil(correlation_time / cadence)) if correlation_time is not None
           else int(np.floor(count ** (1. / 3.))))
    lag = min(lag, count - 2)
    # Bartlett-kernel Newey–West covariance for the log-energy slope with
    # the intercept already removed. The confidence interval is asymptotic.
    score = x * residual
    covariance = np.dot(score, score)
    for h in range(1, lag + 1):
        covariance += 2. * (1. - h / (lag + 1)) * np.dot(score[h:], score[:-h])
    stderr = np.sqrt(max(0., covariance) * count / (count - 2)) / (xx * duration)
    slope = slope_scaled / duration
    return {
        "start": float(time[0]), "end": float(time[-1]), "native_samples": len(time),
        "fit_samples": count, "cadence": cadence, "hac_lags": lag,
        "hac_bandwidth_time": lag * cadence,
        "largest_native_gap": float(np.max(np.diff(time))),
        "gamma_energy": slope, "gamma_amplitude": .5 * slope,
        "gamma_energy_stderr_hac": stderr,
        "gamma_energy_ci95_asymptotic": [slope - 1.96 * stderr, slope + 1.96 * stderr],
        "observed_efolds": float(log_energy[-1] - log_energy[0]),
        "fitted_efolds": slope_scaled,
        "r2": float(1. - np.dot(residual, residual) / np.dot(y, y)) if np.any(y) else None,
    }


def growth(args):
    time, energy, volume = read_history(args.histories, args.component)
    parent_kinetic_mean = args.parent_kinetic_mean
    if args.seed_manifest:
        clock = json.loads(args.seed_manifest.read_text())["clock"]
        seed = clock["deep_seed"]
        if seed["applied"] is not True:
            raise ValueError("checkpoint does not record an applied magnetic seed")
        parent_kinetic_mean = positive(seed["kinetic_fluctuation_mean"])
    parent_energy = parent_kinetic_mean * volume if parent_kinetic_mean is not None else None
    idx, intervals = select_interval(time, energy, args, parent_energy)
    t, e = time[idx], energy[idx]
    duration = t[-1] - t[0]
    base = log_fit(t, np.log(e), args.correlation_time)
    if args.turnover is not None:
        base["gamma_energy_times_turnover"] = base["gamma_energy"] * args.turnover
    sensitivity = {}
    for name, a, b in (("trim_start", .1, 0.), ("trim_end", 0., .1), ("trim_both", .1, .1)):
        keep = (t >= t[0] + a * duration) & (t <= t[-1] - b * duration)
        if keep.sum() >= 4:
            sensitivity[name] = log_fit(t[keep], np.log(e[keep]), args.correlation_time)
    return {
        "component": args.component, "fit": base, "window_sensitivity": sensitivity,
        "requested_time_window": args.time_window, "requested_energy_ratio_window": args.ratio_window,
        "qualifying_intervals": intervals, "parent_fluctuation_kinetic_energy": parent_energy,
        "energy_ratio_endpoints": [e[0] / parent_energy, e[-1] / parent_energy]
        if parent_energy is not None else None,
    }


def shell_geometry(nx, ny, dx, dy):
    kx = 2 * np.pi * np.fft.fftfreq(nx, dx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, dy)
    dk = min(2 * np.pi / (nx * dx), 2 * np.pi / (ny * dy))
    shell = np.floor(np.hypot(ky[:, None], kx[None, :]) / dk + .5).astype(int)
    modes = np.bincount(shell.ravel())
    return dk * np.arange(len(modes)), modes, shell


def shell_power(field, shell, nshell):
    """Return shell-integrated energy density and an independent real-space sum."""
    transform = np.fft.fft2(field, norm="forward")
    modal = .5 * np.abs(transform) ** 2
    return np.bincount(shell.ravel(), weights=modal.ravel(), minlength=nshell), .5 * np.mean(field ** 2)


def component_power(fields, shell, nshell):
    power = np.zeros(nshell)
    energy = 0.
    for field in fields:
        component, real_energy = shell_power(field, shell, nshell)
        power += component
        energy += real_energy
    return power, energy


def layer_spectra(data, layer, shell, nshell):
    rho = data["U"][0, layer]
    momentum = data["U"][1:4, layer]
    favre = momentum.mean(axis=(1, 2)) / rho.mean()
    perturbation = (momentum / rho - favre[:, None, None]) * np.sqrt(rho)
    kbins, kinetic = component_power(perturbation, shell, nshell)
    mean_b = data["B"][:, layer].mean(axis=(1, 2))
    centered = data["B"][:, layer] - mean_b[:, None, None]
    cbins, magnetic = component_power(centered, shell, nshell)
    x, y, z = data["B_faces"]
    # Omit the repeated periodic face. Keep both bracketing z planes
    # as separate transforms and average their energies, not their fields.
    planes = (x[layer, :, :-1], y[layer, :-1, :], z[layer], z[layer + 1])
    fbins = np.zeros(nshell)
    face_magnetic = 0.
    for plane, weight in zip(planes, (1., 1., .5, .5)):
        power, energy = shell_power(plane - plane.mean(), shell, nshell)
        fbins += weight * power
        face_magnetic += weight * energy
    return ((kbins, cbins, fbins), (kinetic, magnetic, face_magnetic))


def spectra(args):
    from nd_metrics import assemble

    raw = assemble(args.manifest)
    metadata = raw["metadata"]
    if metadata["config"]["problem"] != "deep_convection" or "B_faces" not in raw:
        raise ValueError("spectra require a 3-D ideal MHD deep-convection field event")
    nx, ny, nz = metadata["config"]["global_shape"]
    z0, z1 = metadata["config"]["bounds"][-2:]
    dx, dy, dz = raw["dx"]
    heights = (np.arange(nz) + .5) * dz + z0
    if args.heights is None:
        layers = np.arange(nz)
    else:
        if any(not np.isfinite(h) or not 0. <= h <= 1. for h in args.heights):
            raise ValueError("height fractions must be between zero and one")
        layers = np.unique([np.argmin(abs(heights - (z0 + h * (z1 - z0))))
                            for h in args.heights])
    wave, modes, shell = shell_geometry(nx, ny, dx, dy)
    power = np.empty((len(layers), 3, len(modes)))
    energy = np.empty((len(layers), 3))
    for index, layer in enumerate(layers):
        power[index], energy[index] = layer_spectra(raw, layer, shell, len(modes))
    closure = power.sum(axis=2) - energy
    relative = np.divide(abs(closure), energy, out=np.zeros_like(energy), where=energy > 0)
    if np.any(relative > 3e-13):
        raise ValueError("horizontal FFT Parseval check failed")
    np.savez_compressed(args.output, horizontal_wavenumber=wave, modes_per_shell=modes,
                        layer=layers, z=heights[layers],
                        z_over_depth=(heights[layers] - z0) / (z1 - z0),
                        kinetic_power=power[:, 0], magnetic_cell_power=power[:, 1],
                        magnetic_face_power=power[:, 2], real_space_energy_density=energy,
                        parseval_absolute_error=closure,
                        time=metadata["clock"]["time"], step=metadata["clock"]["nstep"])
    return {"layers": layers.tolist(), "max_parseval_relative_error": float(relative.max()),
            "time": metadata["clock"]["time"], "step": metadata["clock"]["nstep"],
            "output": str(args.output), "power": "energy density summed per horizontal shell",
            "real_space_columns": ["kinetic", "magnetic_cell", "magnetic_face"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    fit = modes.add_parser("growth", help="fit ln magnetic energy over a nominated physical window")
    fit.add_argument("histories", nargs="+", type=Path, help="JSONL segments in restart order")
    fit.add_argument("--component", choices=("total", "fluctuation", "mean_field"), default="total")
    fit.add_argument("--time-window", nargs=2, type=float, metavar=("START", "END"))
    fit.add_argument("--ratio-window", nargs=2, type=positive, metavar=("LOW", "HIGH"),
                     help="E_B divided by fixed parent fluctuation kinetic energy")
    parent = fit.add_mutually_exclusive_group()
    parent.add_argument("--seed-manifest", type=Path, help="read the parent normalization from seed provenance")
    parent.add_argument("--parent-kinetic-mean", type=positive, help="fixed parent kinetic energy density")
    fit.add_argument("--turnover", type=positive, help="parent convective turnover time")
    fit.add_argument("--correlation-time", type=positive, help="Newey–West bandwidth in solver time units")
    fit.set_defaults(process=growth)
    spec = modes.add_parser("spectra", help="horizontal FFTs with Parseval closure and face-field comparison")
    spec.add_argument("manifest", type=Path, help="field event manifest")
    spec.add_argument("--heights", type=float, nargs="+", help="selected heights as fractions of depth")
    spec.add_argument("--output", type=Path, required=True, help="output NPZ file")
    spec.set_defaults(process=spectra)
    args = parser.parse_args()
    try:
        result = args.process(args)
    except (ValueError, OSError, KeyError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
