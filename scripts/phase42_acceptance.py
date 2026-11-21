#!/usr/bin/env python3
"""Read-only cost, source gate, and turnover-window reports for solar Phase 4.2."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from nd_metrics import assemble
from solar_convection_analysis import SIGMA_SB, find_snapshots, horizontal_area, interval_weights
from solar_metrics import accepted_solar_steps


def read(path):
    return json.loads(path.read_text())


def compact_case(summary):
    return {
        "shape": summary["config"]["global_shape"][:summary["ndim"]],
        "physics": summary["config"]["physics"],
        "backend": summary["backend"],
        "ranks": len(summary["peak_process_memory_by_rank"]),
        "source_sha256": summary["source_sha256"],
        "binary_sha256": summary["binary_sha256"],
        "input_sha256": summary["input_sha256"],
    }


def cost_report(runs, settings):
    cases = []
    groups = {}
    for root in runs:
        info = read(root/"run_summary.json")
        identity = compact_case(info)
        stage_count = info["timed_steps"]
        if stage_count <= 0:
            raise ValueError("cost report requires positive timed accepted steps")
        sum_peak = sum(x["peak_process_memory_bytes"] for x in info["peak_process_memory_by_rank"])
        events = [path.parent for _,path in find_snapshots(root)]
        output_sizes = [sum(p.stat().st_size for p in event.iterdir() if p.is_file()) for event in events]
        sample = {
            "run": str(root), **identity,
            "timed_accepted_steps": stage_count,
            "warmup_accepted_steps": info["new_accepted_steps"]-stage_count,
            "loop_wall_seconds": info["loop_seconds"],
            "compute_wall_seconds_per_accepted_step": info["compute_seconds"]/stage_count,
            "loop_wall_seconds_per_accepted_step": info["loop_seconds"]/stage_count,
            "rejected_attempt_time_fraction": info["rejected_attempt_time_fraction"],
            "sum_rank_peak_RSS_bytes": sum_peak,
            "budgeted_peak_RSS_bytes": math.ceil(settings["headroom_factor"]*sum_peak),
            "largest_saved_fluid_event_bytes": max(output_sizes),
            "hybrid_enabled": "hybrid" in info["config"].get("radiation",{}),
        }
        cases.append(sample)
        groups.setdefault(json.dumps(identity,sort_keys=True),[]).append(sample)
    aggregate = [
        {"identity":json.loads(identity), "repetitions":len(series),
         "median_loop_wall_seconds_per_accepted_step":float(np.median(
             [row["loop_wall_seconds_per_accepted_step"] for row in series])),
         "max_budgeted_peak_RSS_bytes":max(row["budgeted_peak_RSS_bytes"] for row in series)}
        for identity,series in groups.items()
    ]
    return {"cases":cases, "same_identity_aggregates":aggregate,
            "batch_peak_budget_GiB":settings["batch_peak_budget_GiB"]}


def overlap_stage_metrics(role, stage):
    """Read the admission policy pinned in this run, including pre-policy records."""
    def metric(name):
        value = stage[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid hybrid metric {name}")
        return value

    def axis_max(name):
        axes = stage[name + "_axis"]
        if len(axes) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                 or not math.isfinite(v) or v < 0 for v in axes):
            raise ValueError(f"invalid per-axis hybrid metric {name}")
        return max(metric(name), *axes)

    raw = axis_max("max_overlap_native_flux_error")
    policy = role.get("overlap_flux_admission")
    if policy is None:
        return raw, raw, 0., 0.
    if policy != "local_tangent_flux_and_cell_heating_v1":
        raise ValueError(f"unknown hybrid flux admission policy {policy}")
    strong = axis_max("max_overlap_strong_flux_error")
    weak_flux = metric("max_overlap_weak_flux_jump_ratio")
    weak_heat = metric("max_overlap_weak_heating_ratio")
    count = stage["weak_overlap_faces"]
    if type(count) is not int or count < 0 or (count == 0 and (weak_flux or weak_heat)):
        raise ValueError("inconsistent weak overlap face count")
    if strong > raw:
        raise ValueError("strong flux error exceeds the all-face maximum")
    return raw, strong, weak_flux, weak_heat


def physical_report(run, summary, plan, source_record, allow_manufactured):
    c = summary["config"]
    role = c.get("radiation",{}).get("hybrid")
    if role is None:
        raise ValueError("physical preflight requires a hybrid radiation run")
    settings = plan["physical"]
    reasons = []
    identity = ["sc_absorption_table_sha256","diffusion_transport_table_sha256"]
    vertical = c['ndim']-1
    lo, hi = c['bounds'][2*vertical:2*vertical+2]
    dz_cm = (hi-lo)*c['unit_length']/c['global_shape'][vertical]
    cut_height_cm = lo*c['unit_length']+role['cut_cells']*dz_cm
    overlap_top_cm = cut_height_cm+role['overlap_cells']*dz_cm
    if not allow_manufactured:
        box = [[c["bounds"][i] for i in (0,2)],[c["bounds"][i] for i in (1,3)]]
        physical_box = np.asarray(box)*c["unit_length"]
        target = np.array([plan["geometry"]["start_cm"],plan["geometry"]["end_cm"]])
        if (not np.allclose(physical_box,target,rtol=0.,atol=1e-6) or
                c["global_shape"][:2] not in plan["geometry"]["resolutions"]):
            reasons.append("unexpected full-depth geometry or resolution")
        solar = c.get("solar_column",{})
        if (c["physics"]!="euler" or solar.get("lower")!="entropy" or
                solar.get("upper")!="transmitting" or not all(len(role.get(key,""))==64 for key in identity)):
            reasons.append("full-depth gate requires open Euler boundaries and pinned physical tables")
        if source_record is None or not source_record.get("source_qualified"):
            reasons.append("matching independent source qualification is pending")
        elif any(source_record.get(key)!=role[key] for key in identity):
            reasons.append("source qualification does not match the run tables")
        elif (not math.isclose(source_record.get("cut_height_cm", math.inf),cut_height_cm,
                               rel_tol=0.,abs_tol=1e-6) or
              not math.isclose(source_record.get("overlap_top_cm", math.inf),overlap_top_cm,
                               rel_tol=0.,abs_tol=1e-6)):
            reasons.append("physical cut and overlap must match the independently qualified geometry")
    entries = []
    rows = [json.loads(line) for line in (run/"radiation_steps.jsonl").read_text().splitlines()]
    if len(rows)!=summary["new_accepted_steps"] or not rows:
        raise ValueError("preflight accepted stage trace is incomplete")
    for row in rows:
        stages = row["stages"]
        if [stage["stage"] for stage in stages] != [0,1]:
            raise ValueError("preflight raw SSPRK stage order mismatch")
        for stage in stages:
            h = stage["hybrid"]
            norm = max(stage["absolute_source_cgs"]+stage["absolute_boundary_flux_cgs"]+
                       h["absolute_sc_defect_cgs"],1.)
            raw, strong, weak_flux, weak_heat = overlap_stage_metrics(role, h)
            entries.append([
                h["min_overlap_absorption_tau"],h["max_diffusion_knudsen"],
                strong,
                h["max_overlap_opacity_asymptote_error"],abs(h["merged_flux_closure_cgs"])/norm, raw, weak_flux, weak_heat,
            ])
    table = np.asarray(entries)
    if not np.isfinite(table).all():
        raise ValueError("nonfinite hybrid physical gate records")
    observed = {
        "minimum_overlap_absorption_tau":float(np.min(table[:,0])),
        "maximum_diffusion_knudsen":float(np.max(table[:,1])),
        "maximum_native_flux_relative_error":float(np.max(table[:,2])),
        "maximum_opacity_asymptote_relative_error":float(np.max(table[:,3])),
        "maximum_merged_flux_relative_defect":float(np.max(table[:,4])),
    }
    if "overlap_flux_admission" in role:
        observed["maximum_strong_flux_relative_error"] = observed.pop("maximum_native_flux_relative_error")
        observed["maximum_weak_flux_jump_ratio"] = float(np.max(table[:,6]))
        observed["maximum_weak_heating_ratio"] = float(np.max(table[:,7]))
    for name,value in observed.items():
        if (name.startswith("minimum") and value<settings[name] or
                name.startswith("maximum") and value>settings[name]):
            reasons.append(name)
    if "overlap_flux_admission" in role:
        observed["maximum_native_flux_relative_error"] = float(np.max(table[:,5]))
    bad = [path.name for path in run.glob("radiation_material_failure*.json")]
    for path in run.glob("radiation_failure_step_*.json"):
        error = read(path).get("error","")
        if any(word in error for word in ("opacity","too shallow","match rejected","diffusion Knudsen")):
            bad.append(path.name)
    if bad:
        reasons.append("material domain or hybrid admission rejection")
    return {"status":"fail" if reasons else "manufactured_pass" if allow_manufactured else "pass",
            "reasons":reasons,"observed":observed,"accepted_rk_stages":len(entries),
            "domain_and_hybrid_rejections":bad,"cut_height_cm":cut_height_cm,
            "overlap_top_cm":overlap_top_cm,**compact_case(summary)}


def turnover_clock(times, vertical_rms, length):
    if len(times)<2 or np.any(np.diff(times)<=0.) or length<=0. or np.any(vertical_rms<0.):
        raise ValueError("invalid turnover clock")
    return np.r_[0.,np.cumsum(np.diff(times)*.5*(vertical_rms[1:]+vertical_rms[:-1])/length)]


def physical_snapshots(run, summary, geometry_layer):
    times, velocity_rms, upflow, mass, thermal = [], [], [], [], []
    config = summary["config"]
    time_unit = config["unit_length"]/config["unit_velocity"]
    scale = config["unit_density"]*config["unit_velocity"]**2*config["unit_length"]**2
    manifests=[]
    for time,path in find_snapshots(run):
        a=assemble(path)
        rho=a["U"][0,0]
        ncomp=config["ncomp"]
        fluid_velocity=a["U"][1:1+ncomp,0]/rho
        z0=config["bounds"][2]
        z=(z0+(np.arange(rho.shape[0])+.5)*a["dx"][1])*config["unit_length"]
        selecting = (geometry_layer[0]<=z)&(z<geometry_layer[1])
        if not np.any(selecting):
            raise ValueError("turnover layer has no sampled vertical cells")
        vz=fluid_velocity[1,selecting]*config["unit_velocity"]
        volume=a["dx"][0]*a["dx"][1]
        internal=a["U"][1+ncomp,0]-.5*rho*np.sum(fluid_velocity**2,axis=0)
        times.append(time*time_unit)
        velocity_rms.append(np.sqrt(np.mean(vz*vz)))
        upflow.append(np.mean(vz>0.))
        mass.append(np.sum(rho)*volume)
        thermal.append(np.sum(internal)*volume*scale)
        manifests.append({"time_seconds":time*time_unit,"manifest":str(path)})
    return [np.array(a) for a in (times,velocity_rms,upflow,mass,thermal)],manifests


def radiative_energy_series(run,summary):
    values=[]
    c=summary["config"]
    time_unit=c["unit_length"]/c["unit_velocity"]
    power_unit=c["unit_density"]*c["unit_velocity"]**3*c["unit_length"]
    area_cm=horizontal_area(c)*c["unit_length"]
    for row in accepted_solar_steps(run,summary):
        stages=row["stages"]
        values.append([row["time_start"]*time_unit,row["dt_solver"]*time_unit,
                       stages[0]["radiation_upper"]*power_unit,
                       stages[1]["radiation_upper"]*power_unit])
    return np.asarray(values),area_cm


def integrated_surface_energy(series,begin,end):
    a,dt,p0,p1=series.T
    lo,hi=np.maximum(a,begin),np.minimum(a+dt,end)
    active=hi>lo
    if abs(np.sum((hi-lo)[active])-(end-begin))>1e-9*(end-begin):
        raise ValueError("turnover window not covered by accepted RK radiation stages")
    p=p0[active]+(p1-p0)[active]*(.5*(lo+hi)[active]-a[active])/dt[active]
    return float(np.dot(p,(hi-lo)[active]))


def sampled_windows(t, speed, upflow, mass, thermal, turn, rates, area, settings):
    windows=[]
    for number in range(int(np.floor(turn[-1]))):
        begin,end = np.interp([number,number+1],turn,t)
        weights=interval_weights(t,begin,end)/(end-begin)
        crossings=(t[:-1]<end)&(t[1:]>begin)
        gap=float(np.max(np.diff(turn)[crossings]))
        mass_a,mass_b=np.interp([begin,end],t,mass)
        th_a,th_b=np.interp([begin,end],t,thermal)
        outward=integrated_surface_energy(rates,begin,end)
        if outward<=0.:
            raise ValueError("thermal stationarity requires positive emergent energy")
        row={
            "turnover_indices":[number,number+1],
            "time_seconds":[float(begin),float(end)],
            "teff_K":(outward/(end-begin)/area/SIGMA_SB)**.25,
            "mean_vertical_rms_cm_s":float(np.dot(speed,weights)),
            "upflow_area_fraction":float(np.dot(upflow,weights)),
            "max_output_gap_turnovers":gap,
            "mass_fraction_change":float(abs(mass_b-mass_a)/mass_a),
            "thermal_storage_over_surface_output":float(abs(th_b-th_a)/outward),
        }
        row["stationary_within_window"]=(
            abs(row["teff_K"]/settings["nominal_teff_K"]-1.)<=settings["maximum_teff_relative_error"] and
            row["max_output_gap_turnovers"]<=settings["maximum_output_gap_turnovers"] and
            row["mass_fraction_change"]<=settings["maximum_mass_fraction_change_per_turnover"] and
            row["thermal_storage_over_surface_output"]<=settings["maximum_thermal_storage_over_surface_output"])
        prior=windows[-1] if windows else None
        row["matches_previous_window"]=(prior is not None and
            abs(row["teff_K"]/prior["teff_K"]-1.)<=settings["maximum_interwindow_teff_change"] and
            prior["mean_vertical_rms_cm_s"]>0. and
            abs(row["mean_vertical_rms_cm_s"]/prior["mean_vertical_rms_cm_s"]-1.)<=settings["maximum_interwindow_velocity_change"] and
            abs(row["upflow_area_fraction"]-prior["upflow_area_fraction"])<=settings["maximum_interwindow_upflow_change"])
        windows.append(row)
    return windows


def settled_measurement(windows,settings):
    warmup=settings["warmup_consecutive_windows"]
    production=settings["post_stationarity_turnovers"]
    start=None
    for i in range(len(windows)-warmup+1):
        warm=windows[i:i+warmup]
        if not all(w["stationary_within_window"] for w in warm) or not all(
                w["matches_previous_window"] for w in warm[1:]):
            continue
        later=windows[i+warmup:i+warmup+production]
        if any(not (w["stationary_within_window"] and w["matches_previous_window"]) for w in later):
            continue
        start=warm[-1]["time_seconds"][1]
        if len(later)==production:
            return {"status":"pass","stationary_start_seconds":start,
                    "production_time_window_seconds":[start,later[-1]["time_seconds"][1]],
                    "counted_turnovers":production}
        return {"status":"collecting_after_stationarity","stationary_start_seconds":start,
                "counted_turnovers":len(later)}
    return {"status":"waiting_for_stationarity","counted_turnovers":0}


def stability_report(run,summary,plan):
    cfg=summary["config"]
    if cfg["ndim"]!=2 or cfg["physics"]!="euler" or cfg.get("radiation",{}).get("hybrid") is None:
        raise ValueError("turnover stationarity requires the 2D nonmagnetic hybrid case")
    settings=plan["statistics"]
    samples,manifests=physical_snapshots(run,summary,settings["turnover_layer_cm"])
    t,rms,*_=samples
    turn=turnover_clock(t,rms,np.diff(settings["turnover_layer_cm"])[0])
    rates,area=radiative_energy_series(run,summary)
    windows=sampled_windows(*samples,turn,rates,area,settings)
    return {**settled_measurement(windows,settings),"turnover_elapsed_total":float(turn[-1]),
            "turnover_layer_cm":settings["turnover_layer_cm"], "windows":windows,
            "sampled_accepted_manifests":manifests}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    sub=parser.add_subparsers(dest="mode",required=True)
    cost=sub.add_parser("cost")
    cost.add_argument("runs",nargs="+",type=Path)
    physical=sub.add_parser("physical")
    physical.add_argument("run",type=Path)
    physical.add_argument("--source-record",type=Path)
    physical.add_argument("--manufactured",action="store_true")
    stability=sub.add_parser("stability")
    stability.add_argument("run",type=Path)
    args=parser.parse_args()
    plan=read(args.plan)
    if args.mode=="cost":
        output=cost_report(args.runs,plan["short_cost"])
    else:
        summary=read(args.run/"run_summary.json")
        if args.mode=="physical":
            sources=read(args.source_record) if args.source_record else None
            output=physical_report(args.run,summary,plan,sources,args.manufactured)
        else:
            output=stability_report(args.run,summary,plan)
    text=json.dumps(output,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(text)
    print(text,end="")


if __name__=="__main__":
    main()
