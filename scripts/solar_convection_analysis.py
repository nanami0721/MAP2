#!/usr/bin/env python3
"""Time-average saved solar-convection fields or bracket a fixed bottom entropy."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from nd_metrics import assemble, events, sha
from radiation_metrics import stage_fields
from solar_metrics import accepted_solar_steps, gravity_solver


SIGMA_SB = 5.670374419e-5


def interval_weights(times, start, stop):
    if len(times) < 2 or start >= stop or start < times[0] or stop > times[-1]:
        raise ValueError("requested statistics window is not covered by snapshots")
    weights = np.zeros(len(times))
    for i, (left, right) in enumerate(zip(times, times[1:])):
        lo, hi = max(left, start), min(right, stop)
        if hi <= lo:
            continue
        trailing = .5 * (hi-lo) * ((hi-left) + (lo-left)) / (right-left)
        weights[i] += hi-lo-trailing
        weights[i+1] += trailing
    return weights


def mean_boundary_rates(run, summary, start_seconds, stop_seconds, terms):
    config = summary["config"]
    length, speed = (config[key] for key in ("unit_length", "unit_velocity"))
    time_unit = length/speed
    start, stop = start_seconds/time_unit, stop_seconds/time_unit
    if stop <= start:
        raise ValueError("accepted boundary window must have positive duration")
    integrated = np.zeros(len(terms))
    window_duration = 0.
    for row in accepted_solar_steps(run, summary):
        left = row["time_start"]
        dt = row["dt_solver"]
        lo, hi = max(left, start), min(left+dt, stop)
        if hi <= lo:
            continue
        a, b = (np.array([stage[key] for key in terms]) for stage in row["stages"])
        average = a + (b-a)*((lo+hi)/2-left)/dt
        integrated += average * (hi-lo)
        window_duration += hi-lo
    if abs(window_duration-(stop-start)) > 1e-10*(stop-start):
        raise ValueError("requested flux window is not covered by accepted RK steps")
    return integrated/window_duration


def horizontal_area(config):
    return math.prod(config["bounds"][2*a+1]-config["bounds"][2*a]
                     for a in range(config["solar_column"]["vertical_axis"]))


def flux_series(run, summary, start_seconds, stop_seconds, upper_flux=None):
    config = summary["config"]
    if not config.get("radiation"):
        raise ValueError("radiation flux requires an accepted coupled gray run")
    if upper_flux is None:
        rate, = mean_boundary_rates(run,summary,start_seconds,stop_seconds,("radiation_upper",))
        flux = rate * config["unit_density"] * config["unit_velocity"]**3 / horizontal_area(config)
    else:
        flux = upper_flux
    if not np.isfinite(flux) or flux <= 0:
        raise ValueError("effective temperature requires positive outward gray flux")
    return {
        "upper_flux_erg_cm2_s": flux,
        "effective_temperature_K": (flux/SIGMA_SB)**.25,
        "fixed_inflow_entropy_cgs": config["solar_column"]["lower_entropy_cgs"],
        "time_window_seconds": [start_seconds, stop_seconds],
    }


def boundary_statistics(run, summary, start, stop):
    config = summary["config"]
    mass_unit = config["unit_density"] * config["unit_velocity"] / horizontal_area(config)
    flux_unit = mass_unit * config["unit_velocity"]**2
    keys = ("mass", "gas_energy", "advected_enthalpy", "advected_kinetic", "potential", "radiation")
    terms = [key+"_"+side for side in ("lower", "upper") for key in keys]
    rates = mean_boundary_rates(run,summary,start,stop,terms).reshape(2,len(keys))
    return {side: {
        key + ("_g_cm2_s" if key=="mass" else "_erg_cm2_s"): value*(mass_unit if key=="mass" else flux_unit)
        for key,value in zip(keys,values)
    } for side,values in zip(("lower","upper"), rates)}


def optical_interpolate(tau, field, sample, transform=None):
    _, nx = tau.shape
    rows = np.full((len(sample), nx), np.nan)
    for x in range(nx):
        coordinate = tau[::-1,x]
        valid = coordinate > 0.
        raw = coordinate[valid]
        values = field[::-1,x][valid]
        if raw.size < 2:
            continue
        increasing = np.r_[True, np.diff(raw) > 0.]
        rows[:,x] = np.interp(np.log(sample), np.log(raw[increasing]),
                              values[increasing], left=np.nan, right=np.nan)
    present = np.isfinite(rows)
    if transform is not None:
        rows = np.where(present, transform(rows), np.nan)
    count = np.count_nonzero(present, axis=1)
    value = np.divide(np.nansum(rows, axis=1), count, out=np.full(len(sample), np.nan),
                      where=count > 0)
    return value, count/nx


def normal_emergent_intensity(chi, planck, dz, incident=None):
    """Synthesize mu_z=1 through the linear gray slab from its lower face."""
    if (chi.shape != planck.shape or chi.shape[0] < 3 or dz <= 0. or
            not np.isfinite(chi).all() or not np.isfinite(planck).all() or
            np.any(chi<0.) or np.any(planck<=0.)):
        raise ValueError("invalid linear gray column for normal intensity")
    if incident is None:
        if chi.shape[0]<4 or np.any(chi[0]<=0.):
            raise ValueError("invalid full-column diffusion boundary")
        first, second = planck[1:3]
        factor = 1. / (chi[0]*dz)
        incident = (1.5+factor)*first-(.5+factor)*second
    intensity = np.asarray(incident)
    if intensity.shape != chi.shape[1:]:
        raise ValueError("invalid normal intensity cut-face coverage")
    if np.any(intensity<0.) or not np.isfinite(intensity).all():
        raise ValueError("nonphysical synthesized mu=1 diffusion intensity")
    for k in range(len(planck)-1):
        distance = .5*dz if k in (0,len(planck)-2) else dz
        tau = .5*(chi[k]+chi[k+1])*distance
        extinguished = -np.expm1(-tau)
        # The source grows linearly in optical distance. Use the series
        # near zero to avoid subtracting unit-size numbers.
        downstream = np.empty_like(tau)
        small = tau<.01
        t = tau[small]
        downstream[small] = t*(.5+t*(-1/6+t*(1/24+t*(-1/120+t*(1/720-t/5040)))))
        downstream[~small] = 1.-extinguished[~small]/tau[~small]
        upstream = extinguished-downstream
        intensity = np.exp(-tau)*intensity + upstream*planck[k] + downstream*planck[k+1]
    return intensity


def layered_normal_intensity(fields, nx, nz, cut, dz):
    cut_state = fields["hybrid_cut_B_chi_gradB_cgs"]
    if cut_state.shape != (nx,5) or not 0 < cut < nz:
        raise ValueError("incomplete authenticated photospheric cut")
    chi = fields["chi"].reshape(nz+2,nx)[cut+1:]
    planck = fields["B"].reshape(nz+2,nx)[cut+1:]
    if np.any(chi<=0.):
        raise ValueError("photospheric slab requires positive true absorption")
    b_face, chi_face, grad_z = cut_state[:,0], cut_state[:,1], cut_state[:,3]
    if np.any(chi_face<=0.):
        raise ValueError("cut face requires positive true absorption")
    incident = b_face-grad_z/chi_face
    return normal_emergent_intensity(np.vstack((chi_face,chi)),
                                    np.vstack((b_face,planck)),dz,incident)


def centered_merged_vertical_flux(faces, nx, nz):
    vertical = faces["face_normal"]==1
    anchors = faces["face_anchor_global_id"][vertical]
    values = faces["Fface"][vertical]
    if not np.array_equal(np.sort(anchors),np.arange(nx*(nz+1))):
        raise ValueError("hybrid merged vertical-face coverage mismatch")
    normal_faces = values[np.argsort(anchors)].reshape(nz+1,nx)
    return .5*(normal_faces[1:]+normal_faces[:-1])


def gray_snapshot(run, manifest, data):
    clock = data["metadata"]["clock"]
    directory = run/"radiation_accepted"/f"state_{clock['nstep']}"
    if not directory.is_dir():
        return None, None, {}
    _, fields, meta = stage_fields(directory, True, accepted_context=manifest)
    axis = 1
    nx, nz, _ = meta["config"]["global_shape"]
    centers = fields["material_center_valid"].astype(bool)
    faces = fields["faces"]
    radiation = meta["config"]["radiation"]
    hybrid = radiation.get("hybrid")
    vertical = (fields["F"][centers,axis].reshape(nz,nx) if hybrid is None else
                centered_merged_vertical_flux(faces,nx,nz))
    points = faces["face_position_cm"]
    top = (faces["face_normal"] == axis) & np.isclose(points[:,axis], meta["upper_cm"][axis],
                                                    rtol=0., atol=1e-5)
    x = points[top,0]
    dx = (meta["upper_cm"][0]-meta["lower_cm"][0])/nx
    order = np.argsort(x)
    expected = meta["lower_cm"][0]+(np.arange(nx)+.5)*dx
    if len(order) != nx or not np.allclose(x[order], expected, rtol=0., atol=1e-5):
        raise ValueError("invalid accepted upper-face flux coverage")
    surface = {}
    if "Iface" in faces:
        directions = fields["angles"]
        outgoing = directions[:,axis]>0.
        intensity = faces["Iface"][outgoing][:,top][:,order]
        average = np.mean(intensity, axis=1)
        surface.update(
            angular_directions=directions[outgoing],
            angular_top_intensity_erg_cm2_s_sr=np.mean(intensity,axis=1),
            angular_top_intensity_rms_contrast=np.divide(
                np.std(intensity,axis=1),average,out=np.full_like(average,np.nan),where=average>0.),
        )
    intensity = None
    if (radiation.get("formal_scheme","linear")=="linear" and
            meta["augmented_shape"]==[nx,nz+2,1]):
        dz = (meta["upper_cm"][axis]-meta["lower_cm"][axis])/nz
        if hybrid is not None:
            intensity = layered_normal_intensity(fields,nx,nz,hybrid["cut_cells"],dz)
        elif radiation["boundary"]=="solar_diffusion_vacuum":
            intensity = normal_emergent_intensity(fields["chi"].reshape(nz+2,nx),
                                                  fields["B"].reshape(nz+2,nx),dz)
    if intensity is not None and np.mean(intensity)>0.:
        mean = np.mean(intensity)
        surface.update(disk_center_intensity_erg_cm2_s_sr=mean,
                       disk_center_intensity_rms_contrast=np.std(intensity)/mean,
                       disk_center_horizontal_profile_erg_cm2_s_sr=intensity)
    return vertical, faces["Fface"][top][order], surface


def photospheric_optical_depth(chi, dz, cut):
    """Absorption depth from the physical top, over SC center samples only."""
    if not 0 <= cut < chi.shape[0] or dz <= 0.:
        raise ValueError("invalid gray optical-depth support")
    active = chi[cut:]
    if not np.isfinite(active).all() or np.any(active<0.) or (cut and np.any(active<=0.)):
        raise ValueError("invalid photospheric gray absorption")
    d_tau = dz * active
    return np.cumsum(d_tau[::-1],axis=0)[::-1]-.5*d_tau


def snapshot_statistics(run, manifest, data, tau_grid):
    config = data["metadata"]["config"]
    nx, nz, _ = config["global_shape"]
    bx, bz, _ = config["block_shape"]
    length, speed, density = (config[key] for key in
                              ("unit_length", "unit_velocity", "unit_density"))
    rho = data["U"][0,0]
    en = 1 + config["ncomp"]
    velocity = data["U"][1:en,0]/rho
    vertical = velocity[1]
    kinetic = .5 * np.sum(velocity**2, axis=0)
    magnetic = .5 * np.sum(data["B"][:,0]**2, axis=0)
    internal = data["U"][en,0]/rho-kinetic-magnetic/rho
    pressure = data["p"][0]
    enthalpy = internal + pressure/rho
    transport = rho*vertical
    flux_unit = density*speed**3
    potential = -gravity_solver(config)*(np.arange(nz)+.5)*data["dx"][1]
    temperature = data["temperature_K"][0]
    cells = {
        "rho_g_cm3": density*rho,
        "temperature_K": temperature,
        "vertical_velocity_cm_s": speed*vertical,
        "vertical_speed_squared_cm2_s2": speed**2*vertical**2,
        "upflow_fraction": (vertical > 0.).astype(float),
        "vertical_mass_flux_g_cm2_s": density*speed*transport,
        "vertical_enthalpy_flux_erg_cm2_s": flux_unit*transport*enthalpy,
        "vertical_kinetic_flux_erg_cm2_s": flux_unit*transport*kinetic,
        "vertical_potential_flux_erg_cm2_s": flux_unit*transport*potential[:,None],
    }
    height = {key: field.mean(axis=1) for key, field in cells.items()}
    height["convective_enthalpy_flux_erg_cm2_s"] = flux_unit*np.mean(
        transport*(enthalpy-np.sum(rho*enthalpy,axis=1,keepdims=True)/
                   np.sum(rho,axis=1,keepdims=True)),axis=1)
    blocks = {key: field.reshape(nz//bz,bz,nx//bx,bx).mean(axis=(1,3))
              for key, field in cells.items()}
    optical, surface = {}, {}
    if "radiation_diagnostics" in data:
        hybrid = config["radiation"].get("hybrid")
        cut = 0 if hybrid is None else hybrid["cut_cells"]
        chi = data["radiation_diagnostics"][1,0]
        tau = photospheric_optical_depth(chi,data["dx"][1]*length,cut)
        for key in ("temperature_K", "rho_g_cm3", "vertical_velocity_cm_s"):
            optical[key], optical["column_coverage_fraction"] = optical_interpolate(
                tau, cells[key][cut:], tau_grid)
        vertical_on_grid = cells["vertical_velocity_cm_s"][cut:]
        optical["vertical_speed_squared_cm2_s2"], _ = optical_interpolate(
            tau,vertical_on_grid,tau_grid,transform=np.square)
        optical["upflow_fraction"], _ = optical_interpolate(
            tau,vertical_on_grid,tau_grid,transform=lambda velocity: velocity > 0.)
        flux, top, directional = gray_snapshot(run, manifest, data)
        if flux is not None:
            height["vertical_radiation_flux_erg_cm2_s"] = flux.mean(axis=1)
            blocks["vertical_radiation_flux_erg_cm2_s"] = flux.reshape(
                nz//bz,bz,nx//bx,bx).mean(axis=(1,3))
            mean = float(np.mean(top))
            if mean <= 0.:
                raise ValueError("expected positive outward bolometric surface flux")
            power = np.abs(np.fft.rfft(top-mean))[1:]**2
            k = np.fft.rfftfreq(nx, data["dx"][0]*length)[1:]
            surface = {"upper_flux_erg_cm2_s": mean,
                       "emergent_flux_rms_contrast": float(np.std(top)/mean),
                       "emergent_power_weighted_scale_cm": (
                           float(np.sum(power)/np.dot(k,power)) if np.any(power) else np.nan)}
            surface.update(directional)
    return {"by_height": height, "by_block": blocks, "by_gray_optical_depth": optical,
            "emergent_flux": surface}


def find_snapshots(run):
    unique = {}
    for manifest in events(run):
        clock = json.loads(manifest.read_text())["clock"]
        unique.setdefault(clock["time"], manifest)
    return sorted(unique.items())


def json_array(value):
    data = np.asarray(value)
    result = np.where(np.isfinite(data), data, None).tolist()
    return result


def average_snapshots(run, start, stop, tau_grid):
    run = Path(run)
    summary = json.loads((run/"run_summary.json").read_text())
    config = summary["config"]
    if config["ndim"] != 2 or config["problem"] != "solar_column":
        raise ValueError("convection statistics require a 2D solar column")
    rows = find_snapshots(run)
    time_unit = config["unit_length"]/config["unit_velocity"]
    times = [time*time_unit for time, _ in rows]
    weights = interval_weights(times, start, stop)
    accumulated = {}
    reference = []
    for weight, (time, manifest) in zip(weights, rows):
        if not weight:
            continue
        data = assemble(manifest)
        fields = snapshot_statistics(run, manifest, data, tau_grid)
        reference.append({"time_seconds": time*time_unit, "weight_seconds": float(weight),
                          "manifest": str(manifest), "manifest_sha256": sha(manifest)})
        for group, members in fields.items():
            state = accumulated.setdefault(group, {})
            for key, value in members.items():
                value = np.asarray(value)
                finite = np.isfinite(value)
                summed, duration = state.setdefault(key, (np.zeros(value.shape), np.zeros(value.shape)))
                summed += weight*np.where(finite, value, 0.)
                duration += weight*finite
    result = {}
    for group, members in accumulated.items():
        means = {key: np.divide(total, time, out=np.full(total.shape,np.nan), where=time>0.)
                 for key, (total,time) in members.items()}
        if "vertical_speed_squared_cm2_s2" in means:
            means["vertical_velocity_rms_cm_s"] = np.sqrt(means.pop("vertical_speed_squared_cm2_s2"))
        result[group] = {key: json_array(value) for key, value in means.items()}
    z0, z1 = config["bounds"][2:4]
    x0, x1 = config["bounds"][:2]
    nx, nz, _ = config["global_shape"]
    bx, bz, _ = config["block_shape"]
    length = config["unit_length"]
    result.update(
        time_window_seconds=[start,stop],
        snapshots=reference,
        height_cm=((z0+(np.arange(nz)+.5)*(z1-z0)/nz)*length).tolist(),
        x_center_cm=((x0+(np.arange(nx)+.5)*(x1-x0)/nx)*length).tolist(),
        block_x_center_cm=((x0+(np.arange(nx//bx)+.5)*(x1-x0)/(nx//bx))*length).tolist(),
        block_z_center_cm=((z0+(np.arange(nz//bz)+.5)*(z1-z0)/(nz//bz))*length).tolist(),
        gray_tau=tau_grid.tolist() if config.get("radiation") else [],
        run_config=config,
    )
    hybrid = config.get("radiation",{}).get("hybrid")
    if hybrid is not None:
        active_bottom = (z0 + hybrid["cut_cells"]*(z1-z0)/nz) * length
        result["gray_absorption_support_cm"] = [active_bottom,z1*length]
        result["disk_center_lower_boundary"] = "matched_SC_face_diffusion_incident_radiance"
        result["vertical_radiation_flux_source"] = "merged_flux_at_bracketing_faces"
    result["outward_boundary_flux"] = boundary_statistics(run,summary,start,stop)
    if config.get("radiation"):
        result["outgoing_flux"] = flux_series(run,summary,start,stop,
            upper_flux=result["outward_boundary_flux"]["upper"]["radiation_erg_cm2_s"])
    return result


def calibration_config(config):
    omit = {"output_times", "checkpoint_times", "t_end", "packs_per_rank"}
    reduced = {key: value for key, value in config.items() if key not in omit}
    reduced["solar_column"] = {key:value for key,value in config["solar_column"].items()
                               if key != "lower_entropy_cgs"}
    return reduced


def calibrate(runs, start, stop, target):
    baseline = None
    observations = []
    for directory in runs:
        summary = json.loads((directory/"run_summary.json").read_text())
        config = summary["config"]
        if config["solar_column"]["lower"] != "entropy":
            raise ValueError("entropy calibration requires the fixed-entropy lower boundary")
        identity = (summary["source_sha256"], summary["dependency_sha256"],
                    calibration_config(config))
        if baseline is None:
            baseline = identity
        if identity != baseline:
            raise ValueError("calibration trials must share physics, grid and numerical policy")
        observations.append({"run": str(directory), **flux_series(directory,summary,start,stop)})
    observations.sort(key=lambda row: row["fixed_inflow_entropy_cgs"])
    temperature = np.array([row["effective_temperature_K"] for row in observations])
    entropy = np.array([row["fixed_inflow_entropy_cgs"] for row in observations])
    output = {"status":"needs_temperature_bracket","trials":observations,"target_teff_K":target}
    if len(entropy)>1 and (np.any(np.diff(entropy)<=0.) or np.any(np.diff(temperature)<=0.)):
        raise ValueError("calibration trials lack a monotonic fixed-entropy response")
    if temperature[0] <= target <= temperature[-1]:
        # Interpolate total emergent radiative flux, not temperature.
        flux = SIGMA_SB * temperature**4
        output.update(status="bracketed",
                      solar_inflow_entropy_cgs=float(np.interp(SIGMA_SB*target**4,flux,entropy)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    stats = subparsers.add_parser("stats")
    stats.add_argument("run", type=Path)
    stats.add_argument("--tau-min", type=float, default=1e-4)
    stats.add_argument("--tau-max", type=float, default=100.)
    stats.add_argument("--tau-count", type=int, default=73)
    calibration = subparsers.add_parser("calibrate")
    calibration.add_argument("runs", type=Path, nargs="+")
    calibration.add_argument("--target-teff", type=float, default=5772.)
    for mode in (stats, calibration):
        mode.add_argument("--start-seconds", type=float, required=True)
        mode.add_argument("--end-seconds", type=float, required=True)
        mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.start_seconds) or not math.isfinite(args.end_seconds):
        parser.error("time window must be finite")
    if args.operation=="stats":
        if not 0.<args.tau_min<args.tau_max or not math.isfinite(args.tau_max) or args.tau_count<2:
            parser.error("positive increasing tau grid required")
        tau_grid = np.geomspace(args.tau_min,args.tau_max,args.tau_count)
        result = average_snapshots(args.run,args.start_seconds,args.end_seconds,tau_grid)
    else:
        if not math.isfinite(args.target_teff) or args.target_teff<=0.:
            parser.error("effective temperature target must be positive")
        result = calibrate(args.runs,args.start_seconds,args.end_seconds,args.target_teff)
    text = json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(text)
    print(text,end="")


if __name__=="__main__":
    main()
