# Experimental Phase 4.1 short-characteristics and diffusion match

The opt-in candidate uses pure-absorption LTE short characteristics in an
upper slab and Rosseland transport diffusion at depth. The legacy radiation
configuration keeps its existing behavior. This candidate requires a
qualified opacity pair before a solar production run.

## Geometry and opacity

The cut identifies a physical vertical face above an integer number of
full fluid blocks. The lower opaque zone remains in the fluid grid and
never enters the short-characteristics geometry. The upper slab inherits
its blocks' full-grid MPI owners, including layouts where some ranks
contain only deep cells. Horizontal axes must be periodic and the vertical
axis bounded.

A fixed overlap extends upward a configurable number of cell widths from
the cut. Its cubic weight \(w=3u^2-2u^3\) uses normalized height \(u\).
Both vertical and tangential faces evaluate the same function at the face
position. The cut has \(w=0\). At the overlap top \(w=1\). The cut and
width stay fixed for a given input and restart identity.

The short-characteristics solver only evaluates the true-absorption
table in its active slab. The artificial-bottom source is interpolated from the two neighboring
cell centers and density is interpolated in log space. The resulting
face state must pass the absorption mask. The deep-side center
contributes only EOS material to this reconstruction. The diffusion lookup only evaluates
its measured transport coefficient in the deep and overlapping cells.
Both tables have separate pinned identities and their respective loaders
check EOS compatibility and roles. The alternative constant opacity inputs
are for manufactured comparisons.

At each SSPRK2 stage, every column must have sufficient absorption optical
depth measured from the physical top to the upper overlap face. The
default minimum is 10. Every contributing diffusion face also checks the
per-mean-free-path logarithmic changes of its adjacent temperature,
density, and transport extinction. In the overlap the check additionally
includes the true-absorption extinction. Their default maximum is 0.1.
These matter both along vertical rays and on faces normal to horizontal
directions. A face with significant native flux must satisfy the relative
flux match in its own normal direction. The gate also directly compares
the thick-limit coefficient \(1/\chi\) of each branch in the overlap.
Both relative tolerances default to 0.1. The absolute floor for tiny
normal flux comparisons is \(10^{-10}\pi B\), where the larger source of
the two adjacent cells sets the scale. Source qualification, diffusion
admission, and native flux agreement take place before feedback.

Artificial-bottom upward rays receive
\(I=B-\hat n\cdot\nabla B/\chi_{\rm abs}\). The normal derivative uses the same two half-cells as the diffusion flux,
so the upward input and the outward formal solution approach the same
gradient at the shared cut. The tangential derivative uses the adjacent
tangential centers of the first active layer. The
latter approximates the bottom tangential derivative with an offset of
half a normal cell. The individual face, angular-intensity positivity,
and cut-shift gates provide independent checks on this approximation.
The physical solar top has zero incident radiation. A fixed or
material-temperature top remains available for manufactured comparisons.

At the **physical** lower boundary the table-driven default is a one-sided
temperature gradient from the first two physical cells, using their
own opacity and thermodynamic derivative. Constant-opacity manufacture
can instead prescribe lower face flux. The bottom thermal flux is an
independent term in the energy ledger, separate from the fluid enthalpy
flux set by the entropy reservoir.

## Face flux and gas heating

For an interior face with normal spacing \(h\), the finite-volume
diffusion branch uses two half-cell resistances in series.

$$
F^{\rm diff}_f
  =-\frac{4\sigma}{3}\frac{2}{\chi_{\rm L}+\chi_{\rm R}}
        \frac{T_{\rm R}^{4}-T_{\rm L}^{4}}{h},
\qquad
\chi_{\rm L,R}=\rho_{\rm L,R}\kappa^{\rm transport}_{R,\rm L,R}.
$$

The lower-coordinate cell owns each oriented physical face, using the
existing periodic wrap convention. It forms one merged normal flux
\(F^*_f=w_f F^{\rm SC}_f+(1-w_f)F^{\rm diff}_f\).
The assembled value is exported to the other owner when the face crosses
an MPI partition. Dedicated cut-plane exchange carries the SC boundary
flux for the native flux comparison. The same \(F^*_f\) enters adjacent
cells with opposite signs.

$$
Q_i=-\nabla_h\cdot F_i^*
  + w_i\left(Q^{\rm SC,legacy}_i-Q^{\rm SC,face}_i\right).
$$

The legacy optically thin correction is retained above the cut and tapered
through the overlap. The deep correction is zero. In particular, the
model has one diffusion flux and one upper transfer contribution in a
stage. The source function uses true absorption and the transport table
never creates emission. The correction is a separately integrated term
of known sign per cell. The merged-flux divergence telescopes independently
of that term. The trace, checkpoint budget, and terminal solar gas plus
potential energy budgets keep the correction distinct.

The default timestep uses both branches' recomputed stage response bounds. For
diffusion it differentiates the face conductivity and \(T^4\) with respect
to the energies on both sides, using the actual \(C=\rho c_v\) and
\(d\log\chi/d\log T\). The row bound sums absolute face derivative
contributions divided by cell widths. The separately guarded absorption
response includes the artificial-boundary source and gradient sensitivity.
The local energy fraction cap uses absolute merged divergence plus
absolute SC correction. Stage 2 can reject an oversized step and reuse the
existing rollback/retry logic.

The explicitly selected `radiation_hybrid_sc_timestep=fixed_cap` uses
a positive `radiation_fixed_dt` cap for short characteristics. It still
enforces the recomputed nonlinear diffusion response and local thermal
fraction and records the original conservative SC response for comparison.
This capped branch supports empirical step refinement. Its physical
stability is limited to the tested cap and trajectories. Restart requires
the same policy and numerical cap, including when the MPI layout changes.

## Experimental inputs and recorded fields

Set `radiation=gray_lte` with the usual coupling and quadrature keys.
At present this candidate uses linear formal and linear upstream schemes.
Required matching controls are
`radiation_hybrid_cut_cells` and `radiation_hybrid_overlap_cells`.
Use `radiation_absorption_table` and `radiation_transport_table`
with their respective `_sha256` keys for EOS-bound sources. The
constant test path takes `opacity_kappa` and `radiation_diffusion_kappa`.
`radiation_diffusion_bottom_boundary` accepts `one_sided_gradient`
or `prescribed_flux`. In the latter mode
`radiation_diffusion_bottom_flux` is oriented upward and in cgs units.
`radiation_hybrid_min_tau`, `radiation_hybrid_max_kn` and
`radiation_hybrid_match_tolerance` override the documented thresholds.
Checkpoint compatibility fixes cut, width, thresholds, bottom, and
whether a role-bearing table or constant supplies opacity.

Use `radiation_audit=events` to save moments and shared faces once per
stored accepted state in `radiation_accepted/state_*`. Convection statistics
consume these snapshots. The normal radiation and solar step ledgers still
record each accepted step. For independent reconstruction of RK radiation
and fluid stages, use `radiation_audit=moments`. The event audit verifies the
snapshot shards and applies the scalar ledger checks. An exact storage
roundoff certificate requires raw RK fields. Audit mode can change at
checkpoint restart. Each run records the SHA-256 of its own input file.

Moment shards include total merged face flux, native SC flux,
native diffusion flux, face weight, and the explicit upper SC defect. The
cut-face anchor and raw face reconstructions are stored as
`hybrid_cut_anchor_global_id` and `hybrid_cut_B_chi_gradB_cgs`, with
columns `B_face, chi_abs_face, dB_dx, dB_dy, dB_dz`. These allow
evaluation of the vertical disk-center lower incident intensity as
`B_face - dB_dz / chi_abs_face`.
SC-only quantities in deep rows are storage zeros beyond the SC coverage.
The stage ledger includes the minimum overlap absorption depth, peak
diffusion Knudsen number, total and per-axis native mismatch, the
opacity-limit discrepancy, and integrated correction. The cumulative
volume-level and physical-face closure can be calculated directly as
`source_cgs + boundary_cgs - sc_defect_cgs`.

## Qualification scope

The manufactured reference chooses the same positive opacity for both
branches. A quadratic source function in inward optical depth tests the
sign of the local flux and the nonzero diffusion volume heating. Change
the cut without changing the reference material to separate cut sensitivity
from physics. A deliberate 1.44 diffusion-to-absorption opacity ratio
is an incompatible thick-limit control and must be rejected. A deliberately
shallow transition must also be rejected. A manufactured low-density
surface skin exposes the retained optically thin SC correction and its
grid sensitivity. A multidimensional reference includes a horizontal
temperature modulation to exercise the tangential faces and the oblique
artificial-boundary inflow.

These checks concern the numerical method. A line-inclusive or
continuum-only solar closure still requires its own source consistency,
material coverage, native flux match, energy ledger, and trajectory tests.

## Results on the isolated candidate

CPU Serial runs used Kokkos 4.5.01 and local Open MPI at 1, 2, and 4 ranks
for each dimension. Both directions of the linear flux matched within
1.3e−11 relative error. The manufactured diffusion timestep changed by a
factor of 4.00346 for factor-of-two refinement in every active dimension.
Every case enforced a normalized merged-face telescoping residual below
1e−12. The deliberately shallow and 1.44 opacity-ratio fixtures failed
the appropriate gates. The fine-grid manufactured thin-skin correction
was 0.441% in 1D and 0.212% in 2D and 3D, expressed as the sum of local
absolute correction against the source and boundary budget magnitudes.
The 1D thermal-only normal entry point passed a forced stage-2 MPI
failure and a restart from 2 to 4 ranks.

A provisional solar run used a same-source line-inclusive ATLAS9/GS98
trial pair, absorption SHA256
`8fd912139595c72411927d38f3ded5648b62732747ac68134bf7da517719bbd6`
and transport SHA256
`41684bb117c273c48f07e13e94e239ef7b8af8510b32af5b7c1aca1276726a33`.
At the −275 km cut, 1D native overlap mismatches on 64, 128, and 256
cells were 3.90%, 1.85%, and 0.90%. Moving the cut to −150 km gave
6.65% and 3.03% on 64 and 128 cells. Over a two-second 128-cell trial,
0.20 and 0.10 s caps gave maximum temperature differences of
4.89e−5 and 8.54e−6 relative to the 0.05 s cap. A separate +2% warm
Gaussian temperature profile centered at +100 km with a 90 km width
gave 4.74e−5 and 8.23e−6 with the same cap comparisons. The merged
flux closure was within 1.36e−16 normalized and the explicitly tracked
optically thin correction was below 0.035%. A +25% warm profile centered
near −200 km failed the role-domain gate. These short runs are
trial input evidence. The v1 table pair has unresolved held-out
interpolation errors and is not a production dependency.

## Integrated CPU trial with the v2c opacity pair

The integrated CPU build used solver source SHA256
`003f71ad7d23c4d1e06bc4be12d5e5e4c847bce9b46d804366042969b654e30c`.
The v2c input used the absorption digest
`87578a8b596d144386a77e6f696943cd9b476492ad0820ae3372158937680c9a`
and transport digest
`c78e213006e877330ac367b747b755ae07127d2fbb24d24d5d180024e2b23a98`.
The 2 s trajectories test the solver and the matching procedure. Opacity
source qualification is a separate acceptance requirement.

- The −275 km cut had maximum native SC–diffusion flux differences of
  3.901%, 1.848%, and 0.8995% at 64, 128, and 256 cells. At −150 km,
  the corresponding 64 and 128 cell results were 6.649% and 3.034%.
- At 128 cells and the −275 km cut, the maximum terminal temperature
  differences relative to the 0.05 s cap were `8.53e-6` and `4.89e-5`
  for the 0.10 and 0.20 s caps. With a +2% Gaussian temperature
  perturbation centered at +100 km and width 90 km, the differences
  were `8.23e-6` and `4.74e-5`. The +25% warm perturbation near the cut
  was rejected at startup by the declared opacity domain.
- The flux-divergence closure after accounting for the SC correction was
  within `1.46e-16` of the integrated absolute source plus boundary
  scales. The absolute SC correction was below 0.0347% on the same
  scale. All in-domain trajectories passed the stage-wise audits.
- The baseline MPI 1, 2, and 4 runs agreed bitwise in the terminal
  conservative fields. Both the baseline and +2% warm run restarted
  at 1 s on four ranks from two-rank checkpoints and reproduced the
  terminal conservative fields bitwise. The cumulative radiative
  quantities agreed within `3.31e-16` relative.
- The CPU manufactured suite passed in 1D, 2D, and 3D on 1, 2, and 4
  ranks. The 2D normal-entry isothermal case passed the independent
  audit of all 40 accepted radiation stages and the disk-center
  diagnostic. The existing adaptive gray hydro and magnetic runs
  also passed independently on the integrated build.

Run artifacts are in `runs/integration` of the integrated checkout.
`provenance.json` records the solver and input digests, `inputs/`
contains the exact recipes, and each accepted run preserves its
`command.txt` and raw audits. `matrix-v2c.csv` and `matrix-audit.json`
contain the numerical results. Build and run statements apply to
this specific short-duration test matrix.

## Shared Phase 4.1 and Phase 4.2 numerical sources

The local CPU numerical decks use the same v2c true-absorption table in
the upper branch, refined v3 Rosseland transport table in the deep
branch, and pinned solar EOS and temperature profile. The shared cut
is at −275 km and the overlap spans 62.5 km in both decks. The commands below use separate 1D1V and 2D2V Release builds
and Open MPI.

```sh
MAP_MPI_ROOT=/usr/local/openmpi scripts/run --binary build/local/1d/map_solver \
  --ndim 1 --ncomp 1 --ranks 2 --no-vtk \
  --input solver/inputs/phase4/phase41-layered-v2c-v3-128.ini \
  --run-dir runs/phase41-layered-pilot
MAP_MPI_ROOT=/usr/local/openmpi scripts/run --binary build/local/2d/map_solver \
  --ndim 2 --ncomp 2 --ranks 2 --no-vtk \
  --input solver/inputs/phase4/phase42-layered-v2c-v3-192x64.ini \
  --run-dir runs/phase42-layered-pilot
```

The deck locators refer to the existing sibling `phase4-opacity-work`
directory. The solver authenticates the two tables, the EOS and the
temperature profile on startup. The numerical identity record
`solver/inputs/phase4/phase4-layered-numerical-identity.json` pins the
actual materials and executed inputs, binaries and audits.

The 1D, 128-cell deck took 20 steps over 2 s. A 0.1% isobaric density
perturbation was used in the 2D, 192×64 deck, which took two steps
over 0.2 s. Both ran on two MPI ranks with zero rejected attempts.
The independent raw audit verified 40 and 4 radiation stages.
Maximum native SC–diffusion flux mismatches were 1.844% and 3.855%,
and relative merged-flux closure errors were `2.99e-17` and
`7.41e-16`, respectively. The numerical identity leaves production
qualification pending.

The separate standalone MAP-occupation 500 nm candidate was exercised
through the accepted-snapshot audit on the existing 2D 192×64 and
384×128 EOS-only startup records and 3D 8×8×16 CT footpoint records.
Both roles covered every native cell and found a tau=1 crossing in every
column. In the 192×64 case, MPI 1 and MPI 2 diagnostic arrays were
bitwise identical at all three stored times. The raw audit used the
candidate's structural masks in explicit numerical smoke mode.
The formal full-column command returned its expected rejection status
while retaining the structural audit. This 500 nm coefficient enters
only the snapshot diagnostic.
