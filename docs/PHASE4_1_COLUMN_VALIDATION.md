# Phase 4.1 one-dimensional solar-column CPU candidate

The candidate starts from 4A source `d8e7770`. The active vertical axis is the last spatial axis, increasing upward. The other axes are periodic. The solar column enables constant gravity `g = -27400 cm s^-2` and uses the solar Helmholtz free-energy EOS for pressure, temperature and entropy throughout.

## Discrete mechanics and boundaries

Given a lower face pressure and a temperature profile, the cell and next face solve
`p_i = p_(i-1/2) + (Delta z / 2) rho_i g` and
`p_(i+1/2) = p_(i-1/2) + Delta z rho_i g`.
The vertical face solver reconstructs perturbations in density and pressure onto a common reference face state. The momentum RHS subtracts the same reference pressure from the two face fluxes and advances the density perturbation with gravity. The full source is therefore `rho_i g`. Gravitational work in the gas energy RHS uses `g (F_rho,lower + F_rho,upper) / 2`, with the same mass flux that advances density. This discretizes `rho v g` and yields a conservative balance for gas energy plus `rho Phi` with `Phi = -g (z - z_lower)`. The radiation corrector uses the same gravity-work operator.

Closed stress-free boundaries reflect normal velocity and give zero mass, gas-energy and tangential momentum flux. The entropy boundary takes the pressure and velocity from the reconstructed interior face. Inflow uses the EOS to solve for density and energy with the configured entropy and the extrapolated pressure. Outflow extrapolates the interior state. The upper transmitting condition advances the outgoing linear acoustic characteristic about the hydrostatic face state, with the incoming amplitude reset to zero and the outgoing entropy mode extrapolated. It becomes direct outflow for supersonic outward motion.

The solar radiation boundary uses a stage-local Planck function extrapolation from the first two cell centers at the lower face and incident intensity `B_face - mu_z (dB/dz)/chi_boundary`. The upper external intensity is zero. The runs use linear gray short characteristics with LSE-S4 and qualification-only C1 Rosseland opacity. The original frozen qualification uses a configured fixed upper step cap and the fractional radiative-energy stage limit, including stage-2 checking and retry with a smaller step. The adaptive linear option is described in the magnetic-boundary follow-up. The gray optical depth is integrated from the upper face using cell extinction.

The stage ledger uses outward-positive boundary fluxes and solver units. It keeps gravity work, boundary potential transport, radiation heating, and outgoing radiation separately. The gas-plus-potential balance uses either the measured gas radiative heating or outward radiative flux. Their difference reports the spatial radiation heating/flux closure. Advected enthalpy and kinetic energy are computed from the upwind reconstructed state using the numerical mass flux. The difference from the numerical gas-energy flux is recorded separately. The inflow entropy discrepancy is the face-area integral of the absolute specific-entropy difference, in cgs specific-entropy units multiplied by solver face area. The cumulative ledger is checkpointed and only accepted attempts advance it.

## Validation gates for the candidate rerun

- Static mechanical columns, MPI1 at 32, 64 and 128 cells with a 1000 s endpoint for the shallow 600 km column. Expected sound crossing is about 75 s. Require a sub-`1e-4 cm s^-1` spurious velocity, mass and gas-plus-potential residuals below `1e-11` in solver units. Report residual scale versus resolution because EOS inverse roundoff precludes an asymptotic truncation-order claim for an exactly balanced state.
- Uniform-state gravity check in the central half of the closed column before sound can reach it from a boundary. Require `v=g t` to `1e-7` relative and gas internal energy to remain constant within `1e-10` relative.
- Finite pulse amplitude `0.015` solver velocity, with closed and transmitting upper surfaces under the same closed lower boundary. Compare returning velocity after the pulse reaches the upper surface. In the open-boundary pair, require projected endpoint fields to agree within `1e-9` between MPI1, MPI2 and restart from an MPI1 checkpoint. Inject a stage-2 failure on MPI rank 1 and compare the accepted field and cumulative ledger in its rollback proof.
- C1 gray qualification at 64 and 128 cells with `radiation_fixed_dt=0.0001` and a 0.4 s endpoint. Require all accepted EOS/opacity queries, top optical depth below 0.1 and bottom total optical depth above 1, resolved heating and cooling, positive upper escaping radiation and lower incident net radiation, and energy closure using the measured heating below `1e-11` in solver units. Separately require the radiation heating-plus-boundary defect below `1e-3` of cumulative absolute radiation heating. Save an intentionally out-of-domain hot-column run and its recorded stage and location.

The linear shallow column is the mechanical and gray qualification test. The tabulated deep EOS-only column spans `-0.8..0.6 Mm`, using the Spruit (1974) deep stratification constraint and the Fontenla, Avrett & Loeser (1993) model C upper temperature profile. The lower anchor uses `rho = 1.6024612176183435e-6 g cm^-3`; the table provides `T = 13816.92915 K` there. Its initial hot/dense states can exceed the C1 gray table's admitted domain.

## Reproduction

Build with `scripts/build --preset cpu-serial-release --ndim 1 --ncomp 1`.
Use `scripts/run --preset cpu-serial-release --ndim 1 --ncomp 1 --ranks 1 --input solver/inputs/phase4/solar-column-closed.ini --run-dir <fresh-run-directory> --no-vtk`.
The other supplied inputs cover open acoustics, free fall, the sourced deep column, and the gray qualification case. All table paths are resolved from their input file, and the EOS, opacity and tabulated solar profile are checksum-pinned. The gray input expects the archived Phase 3 C1 table in `rt-stage3-review/final-table/adaptive54-qualification-v1`.

The raw validation archive is `runs/phase41-validation-final`. It contains the input variants, stdout, rank HDF5 output, per-step and cumulative ledgers, and build fingerprints. The independent checker `scripts/audit_solar_column.py` uses the existing raw HDF5 assembly and independent EOS reference and can be pointed at that archive. It checks mass and gas-plus-potential balances, saved RK stage quadrature, acoustic reflection signal, full conservative HDF5 fields across rank layouts and restart, and the radiative structure and expected failure case.

## Local CPU acceptance

Mac Studio, Kokkos Serial and Open MPI. The normal-entry build and final run source SHA256 is
`ff4b5e79c215ae5bf9761c2514387cbdcb288d4c15705bc139712b944782731d`.
The independent report and normal `scripts/validate` results are in the archive.

| Check | Result |
| --- | --- |
| Closed hydrostatic column for 1000 s | Maximum endpoint `abs(v_z)` at 32/64/128 cells was 0, 3.51e−8 and 3.03e−8 cm/s. The startup pressure profile converged toward the independent continuous-HSE reference at approximately second order. |
| Sourced deep EOS-only column | 128 cells, 1000 s, zero endpoint vertical velocity. The tuned continuous and discrete pressure profiles agree to a maximum relative 2.88e−3 at startup. |
| Uniform free fall | Central reference `v = g t = −54800 cm/s` after 2 s, relative velocity error 2.22e−16 and no specific internal-energy change. |
| Finite acoustic pulse | At 55 and 75 s the reflected upper-third characteristic RMS for the transmitting boundary was 0.126 and 0.153 times the corresponding closed-wall RMS. |
| MPI, restart and rejection | Full open-column conservative fields agree bitwise across MPI1, MPI2, and MPI1-to-MPI2 restart. The gray case also passed cross-layout restart. Stage-2 corruption or opacity failure left accepted fields and the associated cumulative budgets unchanged before retry. |
| C1 qualification, 64/128 cells | Gray bottom optical depth was 8.19 at startup and 8.11 after 0.4 s. The peak cooling lay at gray optical depth 0.67–0.76. The radiation heating/flux defect fell from 2.76e−4 to 1.59e−5 of integrated absolute radiative heating. The endpoint gas-plus-potential source balance was within 1e−15 in solver units. |
| Extended qualification | The 64-cell, 400-step case reached 4 s with no domain rejection. Endpoint temperatures were 4709.75–6295.60 K and total gray optical depth was 7.55. A deliberately hot initial profile triggered 40 masked opacity queries despite successful EOS queries. The rejection recorded the first affected node, rank, time level, and domain status. |
| Ordinary validation | Phase 3 coupled-radiation and fresh thermal-only regression checks passed. The 2D2V periodic-horizontal, MPI2 solar hydro smoke passed. |

The archived 500 nm diagnostic is an independent monochromatic integration over the accepted column states. At 64/128 cells it places the initial unity surface at 161.93/161.89 km above the lower face and the 0.4 s surface at 159.66/159.70 km. These are separate from the gray depths used by the solver.

To reproduce the monochromatic diagnostic, pass a `solar_column_step_*.json` profile to `scripts/diagnose_500nm.py` with `--z height_cm --rho rho_cgs --temperature temperature_K --uniform-cells`. Use `--sources` to point to the archived Phase 3 atomic-source directory when it is outside the candidate checkout. The script checks the source and qualification-table identities before computing the depth.
