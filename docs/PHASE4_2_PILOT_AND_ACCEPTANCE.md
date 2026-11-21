# Phase 4.2 pilot cost and stationary-window acceptance

The machine-readable settings are in `solver/inputs/phase4/phase42-acceptance-plan.json`. They cover the two 6×2 Mm Euler grids, the candidate timing matrix, the existing hybrid admission thresholds, and a frozen rule for measuring five intervening turnover times after stationarity. Statistical tolerances are operational gates for the pilot. An empirical solar convection comparison still needs its stated reference and uncertainty.

## AMAX layout and short pilot

AMAX read-only inventory on 2026-11-21 found `/home/nanami`, 256 online logical CPUs, 755.8 GiB total and 745.4 GiB available RAM, about 1.1 TiB available under `/home`, and Open MPI 5.0.8 in `/opt/openmpi-5.0.8`. The current operation used only the inventory commands. Before launching a pilot, recheck available memory, cgroup limits, free disk, host load, physical core allocation and actual solver process affinity. [Project resource policy](../../docs/COMPUTE_RESOURCES.md)

Use versioned AMAX locations under `/home/nanami/map/phase42`:

| Path relative to that root | Contents |
| --- | --- |
| `versions/<source-sha>` | Exact solver source, platform build and dependency record |
| `data/<two-table-identity>` | Independently qualified absorption and transport tables and source record |
| `runs/<case-id>/admission` | Short full-depth, stage-resolved run and normal independent diagnostics |
| `runs/<case-id>/timing/r8` and `timing/r16` | Five same-identity timing replicates per selected rank count |
| `runs/<case-id>/stationarity` | Accepted output manifests and exact analysis windows |

The short timing matrix starts with 8 ranks and tests 16 using one physical CPU core per rank, with OpenMP and BLAS threads set to one. Verify the actual affinity masks. Each timing replicate uses 20 accepted warm-up steps followed by 80 accepted timed steps via the normal `--profile --benchmark-quiet` route, with `max_steps=100` and a terminal time beyond those steps. Save accepted endpoints with `--no-vtk`, set `radiation_audit=none` in the timing copy of the input, and preserve the physical parameters and input identity across replicates. Stage evidence comes from the separate admission run. A 32 GiB phase batch allocation is the initial ceiling used for planning. Per-rank peak process RSS is summed and multiplied by 1.25 for the recorded budget. The live process-tree and cgroup measurements govern actual memory use. Keep the existing host 65% pause and 70% stop thresholds. Measure bytes from real raw endpoint and auditable-stage trees before projecting a full archive.

On the local controls, the 192×64 EOS-only smoke at MPI2 used 0.909 wall seconds per accepted step and 58.1 MB summed peak rank RSS. The 384×128 EOS-only MPI2 smoke used 3.42 seconds per step and 86.3 MB summed peak rank RSS. The largest raw saved fluid events were 1.11 and 4.35 MB, respectively. These two-step controls omit the actual full-depth transport workload. The 4×32 manufactured hybrid control exercised the timing parser and the stage admission reader. Actual full-depth cost is measured from the physically qualified pilot.

## Numerical and physical admission

The run identity must pin the independently qualified absorption and transport tables. Supply a JSON source record with `source_qualified`, `sc_absorption_table_sha256`, `diffusion_transport_table_sha256`, `cut_height_cm`, and `overlap_top_cm`. The hashes identify the exact tables. The recorded physical interface and overlap top keep the same accepted geometry on both grids. The normal independent diagnostics check the raw shards, RK stages, mass, gas-plus-potential budget and hybrid face closure. The admission summary uses each accepted stage's recorded minimum true absorption depth, maximum diffusion Knudsen number, maximum native face flux discrepancy including each active direction, maximum absorption/transport thick-limit discrepancy, and relative merged-flux residual. Admission also checks the full-depth box and scans material-domain and matching failures. A manufactured verdict remains labeled `manufactured_pass`. The current synthetic control achieved a minimum overlap depth 563, maximum Knudsen number `1.54e−3`, and relative merged-flux closure `2.86e−16` over 40 stages.

In multidimensional runs with the recorded policy `local_tangent_flux_and_cell_heating_v1`, the two adjacent cells each supply a transverse reference from their other-axis merged faces. The smaller local maximum sets the scale R. Both cells must have complete evidence. A face enters the weak branch when R is positive and both native flux magnitudes are at most 0.001 R. Such a face must satisfy |F_SC − F_diff| ≤ 0.0001 R. In each adjoining cell, sum the absolute native jumps over all weak faces, divided by the respective spacing. This upper bound on the heating change must be at most 1% of max(|Q_face|, 0.001 Σ_d max(|F_d,+|, |F_d,−|)/Δd). All other faces retain the input relative tolerance and the original near-zero floor. The original all-face relative maximum remains in the report alongside the three acceptance metrics. Earlier run records retain their original all-face criterion.

Use the short physical admission run before numerical timing or the 2D production experiment. Freeze the calibrated inlet specific entropy in each production input. The source record, immutable deck, normal diagnostic output and pilot summary determine eligibility. The full-depth short pilot and production runs remain pending the completed matching-source and coupled admission evidence.

## Five measured turnover times

Define an interior measurement layer from −1.25 to −0.10 Mm. For each committed full-domain field event, compute the spatial RMS of vertical velocity in that layer. The accumulated turnover clock is

```text
N(t) = integral from t0 to t of rms(vz) dt / (1.15 Mm).
```

Integrate using trapezoidal quadrature over actual accepted event times. Intersect integer-turnover windows with the fitted clock to recover physical intervals. For every completed one-turnover window, require at most 0.25 turnover between raw saved events, effective temperature within 2% of 5772 K, mass change at most 0.5%, and absolute thermal internal-energy change at most 2% of time-integrated upper outward radiation. The latter energy uses accepted stage quadrature. Successive tested windows allow at most 1% change in mean effective temperature, 10% change in the mean vertical RMS velocity, and 0.03 absolute change in upflow area fraction. The checks concern statistical settling and global thermal drift, with conservation evaluated separately by the normal raw validator.

Three consecutive one-turnover windows must pass these checks before the measurement begins. Their end timestamp is the first permissible start. The next five complete windows count toward production statistics only while remaining within thresholds and consistent with the preceding window. A failed measurement window breaks the sequence and another three-window settling interval is required. The reported physical start/stop then feed the block and optical-depth statistics workflow. Use a conservative output cadence at first and check it against the measured clock. The same geometry, depth, frozen entropy and statistical rules apply to both resolutions.

## Commands and archived output

From the analysis checkout, use the same Python environment as `scripts/validate`, with its bundled NumPy and h5py. The following commands are read-only with respect to run fields and checkpoints.

```sh
phase42_plan=solver/inputs/phase4/phase42-acceptance-plan.json
python3 scripts/phase42_acceptance.py --plan "$phase42_plan" --output cost.json cost <timing-runs>
python3 scripts/phase42_acceptance.py --plan "$phase42_plan" --output physical.json physical <admission-run> --source-record <source-record.json>
python3 scripts/phase42_acceptance.py --plan "$phase42_plan" --output stability.json stability <accepted-run>
python3 scripts/solar_convection_analysis.py stats <accepted-run> --start-seconds <reported-start> --end-seconds <reported-stop> --output production-stats.json
```

The manufactured tests exercise complete stationarity, exclusion of warm-up windows, the need for five completed turnover times, and resetting the count after an intervening failure. The local inputs and generated metric reports are archived under `runs/phase42-prep`.
