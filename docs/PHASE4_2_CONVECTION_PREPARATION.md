# Phase 4.2 full-depth startup and analysis preparation

## Geometry and reference column

The startup box is 6 Mm wide and 2 Mm high, from −1.4 to +0.6 Mm on the VAL-C height scale. The 192×64 and 384×128 grids have vertical block sizes 8 and 16, respectively. Use the same physical interfaces at both resolutions when the matched radiative source is selected. The provisional candidate interface at −150 km corresponds to face 40 on the coarse grid and 80 on the refined grid. The candidate overlap ending at −87.5 km corresponds to faces 42 and 84. The source and interface depend on measured opacity and flux overlap.

The temperature profile uses Spruit's superadiabatic excess below the −33 km join and VAL-C temperature above it. Ten Table II knots continue the previously checked gradient from 857.3 km down to 1508 km. The extended gradient file records depths and `GR`, `AGRAD`. The reconstruction uses the MAP solar Helmholtz EOS and surface density `2.727e−7 g/cm³` at `z=0`. The continuous reference gives `rho=4.66776533e−6 g/cm³` and `T=16355.76 K` at the lower face. The source data and generation method are documented with the earlier column. [Column source provenance](RT_PHASE4_COLUMN.md)

| Quantity | Value |
| --- | --- |
| Extended Spruit gradient SHA256 | `79cf8d7e7b5d7f728f0b72689382f9d6377050b2a43698d58f0c33fd6a3938a9` |
| Reconstructed temperature SHA256 | `819186178367c5ebe90bdfd9087e40362b74945f220db3d872682262a05244f2` |
| Independent HSE pressure closure | Maximum pointwise relative residual `2.27e−9` on 64 cells and `1.72e−9` on 128 cells, with two ghost layers |
| C1 gray table preflight, 64 cells | 44 eligible, 9 masked, 84 outside its rectangle on sampled faces, centers, and ghosts |
| C1 gray table preflight, 128 cells | 83 eligible, 18 masked, 164 outside its rectangle on sampled faces, centers, and ghosts |

## Startup seed

The `solar_perturbation=isobaric` option perturbs density with four deterministic horizontal modes and a smooth vertical sine-squared envelope. The modes use global cell centers and horizontal wave numbers 3, 5, 7 and 11 in the 6 Mm box. The solar EOS sets the internal energy at the new density and the discrete reference pressure. Momentum starts at zero. The source identity records `isobaric_fourier_v1` and the density amplitude.

The supplied `solar-convection-192x64-startup.ini` and `solar-convection-384x128-startup.ini` are two-step EOS-only smoke cases. They use horizontal periodicity, the fixed-entropy lower fluid boundary, and the transmitting upper fluid boundary. They reach 0.2 s with two output-aligned RK steps. MPI1 and MPI2 conservative arrays for 192×64 agree bitwise at initialization and at the short endpoint. The independent EOS raw pressure spread across each horizontal plane is at most `4.85e−13` for 192×64 and `6.01e−13` for 384×128. Peak relative density perturbations are `8.35e−4` and `8.38e−4`, respectively. Both normal validation entries pass. The source SHA256 is `3f5ef869ebcefa0deeefd4a724cfc3db63991037a881217da58ad9b7b2f29213`.

## Statistics and fixed-entropy calibration

`scripts/solar_convection_analysis.py stats` reads raw accepted events and independently inverts the EOS. Supply `--start-seconds` and `--end-seconds` for an interval covered by saved states. It time-averages density, temperature, vertical velocity, vertical RMS velocity, upflow fraction, and the advected fluxes by height and storage block. For gray runs it integrates each local optical-depth column from the upper surface, reports the fraction of columns covering each sampled optical depth, and summarizes temperature and velocity on those optical surfaces. The accepted RK ledger gives the window's outward fluxes, including mass, enthalpy, kinetic, potential, and radiation on both vertical surfaces.

Saved accepted RT face fields provide emergent gray energy flux, RMS flux contrast and a power-weighted horizontal scale. Runs with angle-resolved face audits also provide the separate upward `I_top` and intensity contrast for each quadrature direction. For full-domain linear SC with the solar diffusion/vacuum boundary, an independent normal ray gives `mu_z=1` intensity, contrast and horizontal profile. That ray uses the saved gray source and extinction and the same bottom diffusion law. The directional and disk-center intensity quantities are reported in radiance units. For a split diffusion/SC column, the offline ray begins at the authenticated matched interface. The ray uses the stored cut-face material and gradient together with the true absorption and Planck source in the upper slab.

`scripts/solar_convection_analysis.py calibrate <run> [<run> ...]` time-integrates the upper radiative flux using accepted RK stages, forms effective temperature from Stefan–Boltzmann flux, and retains each trial's immutable inflow entropy. With matched runs bracketing the target, it interpolates a candidate fixed entropy in flux. A single trial or an unbracketed target returns the measured trials and bracket status. The entropy then belongs in the input as `solar_inflow_entropy` for the frozen comparison across resolutions. The default target is the solar nominal 5772 K. The full-depth calibration and convection statistics await the matched-source gate.

Raw startup fields, independently inverted seed checks, continuous-column preflight, and the analysis smoke evidence are archived in `runs/phase42-prep`. The directional-radiation smoke uses the already qualified shallow gray geometry and a 0.02 s run. It checks the reporting path independently of the full-depth dynamics.

## Layered SC and diffusion snapshots

The accepted hybrid output identifies the global cut-face anchor for each horizontal column and stores `B_face`, `chi_abs,face`, and the three components of `grad B` in cgs. The disk-center ray starts there with `I_cut = B_face - (dB/dz)_face / chi_abs,face` and integrates through the upper SC slab. Each segment uses the trapezoidal absorption depth and the analytic linear-in-optical-depth source weights. The ray excludes the diffusion-only rows. The photospheric optical-depth profiles integrate active `chi_abs` from the physical top and report lateral coverage on their optical-depth grid. Samples below the supported optical interval are empty. Field statistics in geometric height use the fluid EOS throughout. For layered radiation, the height and block flux profiles use the mean of the actual two bounding merged face fluxes.

The accepted reader authenticates shard and checkpoint identity, verifies complete unique cut coverage and cut positivity, checks the native flux blend, reconstructs merged divergence, and compares the tapered SC correction to the native SC face divergence. A manufactured upper slab with linearly varying Planck function, column-dependent uniform absorption, and diffusion-matched incident intensity recovers the exact `I = B - (dB/dz)/chi`. An added perturbation to the incident value reaches the top attenuated by `exp(-tau)`. Separate tests verify optical-depth coverage and exclude the deep placeholders.

The normal-entry isothermal hybrid smoke used 4×32 cells, two MPI ranks and equal manufactured absorption and transport coefficients. It advanced 20 accepted steps through 0.01 s. All 40 raw RK stages passed the ordinary validation entry. The offline upper absorption support was 150 to 600 km. The initial synthesized disk-center intensity agreed with `sigma_SB T^4/pi` at 6000 K to `3.1e−15` relative. This comparison uses the initial event before the open radiative surface cooled. Raw states and the optical-depth and intensity reports are in `runs/phase42-prep/layered-manufactured-r3` and adjacent JSON reports.

## Horizontal mean pressure at the lower entropy boundary

Set `solar_lower_mean_pressure_cgs` to the prescribed exterior gas pressure in dyn/cm² with `solar_lower=entropy`. At each RK stage, take the area mean of the reconstructed interior lower-face gas pressure, including reconstruction fallback. Add the difference between the prescribed pressure and that mean to every exterior pressure. This retains horizontal pressure deviations. Local velocities and the inflow entropy prescription continue to determine the Riemann boundary flux. The mass flux can have either sign. Omitting the parameter retains the earlier copied-pressure condition. The checkpoint records the prescribed value and continuation requires the same value.

For the mature Euler slice the independent options `solar_reconstruction=relative` and `solar_upper=local_open` select the previously tested relative hydrostatic reconstruction and a top exterior state copied from the current interior face. For an initial pressure estimate one can use the column weight plus the vertical stress at the top minus the advective vertical momentum flux at the bottom. Specify units consistently and check mass drift over time. The imposed exterior gas pressure and the resulting Riemann momentum flux are distinct quantities.
