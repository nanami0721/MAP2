# Numerical implementation and source provenance

The dated sections below record the scope at each historical stage. The current
shared six-configuration core includes 3D CT and the source-informed AMRVAC
contact method; the earlier independent-implementation statements do not
override that later source attribution and GPLv3 obligation.

The Euler conservative form, MC limiter, Davis wave bounds, HLLC star state and HLLE fallback are independently implemented from the complete equations frozen in `step1-design/04_NUMERICS.md`. No reference solver source or book code was copied. Algorithm attribution: Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed. (2009); Shu–Osher SSPRK2; van Leer MC limiter. The formal KHI initial condition is project-defined v1, not represented as a literature reproduction.

Third-party source: Kokkos 4.5.01 (Apache-2.0 with LLVM exception; its source distribution contains license), HDF5 1.14.6 (HDF license; COPYING preserved in source/install), nlohmann/json 3.11.3 (MIT; bundled header and LICENSE.MIT). See dependencies.lock for immutable source checksums and commits. No source from MAP or MHD-reference is incorporated into the tested solver.


## Step 2.5 execution repair (2026-10-30)

Implemented within this project's original numerical source: contiguous host
owner intervals (the previously tested project candidate), single-Pack default,
one-pass mandatory state statistics, reuse of a successfully checked final RK
candidate, compile-time directions, and cell-centered MC slope reuse through a
resident temporary View. Existing MC/HLLC/SSPRK2 arithmetic and guard/fallback
branches are retained; no external numerical solver source was copied. AthenaK
was consulted as an execution-organization reference (separate reconstruction
and direction specialization), not as a source of replacement numerical code.
Optional diagnostic selection and digest validation are execution/provenance
changes. Tests and measured tradeoffs are recorded in step2_5-repair/.


## Step 3 ideal MHD (2026-10-30)

The MHD module is independently implemented for this project's Kokkos View,
Pack, MPI staging, SSPRK2, conservative budgets and output/restart contracts.
No MAP, AthenaK, Idefix or other reference solver numerical source is copied
or adapted. See the full source/license/read-only consultation record in
`step3-work/SOURCES.md` (project root) and the frozen method design in
`step3-work/00_DESIGN.md`.

- Ideal-MHD conservation and Faraday equations with mu0=1 define cell
  U=(rho,mx,my,mz,E,Bz), E=p/(gamma-1)+rho*v²/2+Bcell²/2, face Bx/By,
  momentum stress rho*v_i*v_j+(p+B²/2)delta_ij-B_i*B_j and energy flux
  (E+p+B²/2)*v_d-B_d*(v dot B). Fast magnetosonic eigenvalues bound both
  directional CFL rates and Riemann fans.
- Harten–Lax–van Leer / Einfeldt two-wave flux: SL=min(0,vL-cfL,vR-cfR),
  SR=max(0,vL+cfL,vR+cfR), with the conservative HLL intermediate flux.
  Normal B is the unique face value before evaluating either state.
- Evans & Hawley constrained transport: shared EdgeZ electric field
  E=-(v cross B), Bx_t=-d_y Ez, By_t=+d_x Ez. Opposite edge increments
  cancel in the same two-point face-divergence operator.
- Londrillo & Del Zanna (2004), JCP 195, 17–48,
  https://arxiv.org/abs/astro-ph/0310183, §3.2 Eqs.(54)–(56): two-sided fast
  wave bounds and HLL-UCT corner electric field. The candidate uses its own
  geometrical source-cell quadrants SW/SE/NW/NE, weights proportional to
  ax+ay+, ax-ay+, ax+ay-, ax-ay-, and magnetic jump terms
  +ax+ax-/(ax++ax-)*(ByR-ByL)
  -ay+ay-/(ay++ay-)*(BxU-BxD). Device tests compare the actual corner routine
  with the selected face HLLE induction flux in asymmetric and supersonic
  x/y one-dimensional limits, including vanishing incoming waves.
- MC primitive reconstruction and SSPRK2 follow the existing Euler design;
  MHD adds face-tangential magnetic reconstruction, complete corner halos,
  shared face/edge owner copies, simultaneous stage updates and all-state
  rollback. Its code and tests are newly written rather than copied from a
  reference implementation. The earlier LLF-corner proposal was only a
  pre-implementation design and was replaced by matching HLL-UCT before
  any MHD production implementation.

The method uses conservative total energy without silent floors or magnetic
energy corrections. Low-beta/high-kinetic recovery is validated over the
specified representable FP64 cases; no dual-energy method is claimed. This
phase does not implement AMR prolongation/restriction, EMF reflux or 3D CT.

## Optional AMRVAC contact CT (2026-10-31)

`ct=uct_contact` is a source-informed adaptation of the scalar contact
formula in MPI-AMRVAC, branch amrvac3.3, commit
`9b88501a53ed08b30b5063daf018e30cf32e6231`,
`src/mhd/mod_mhd_phys.t`, `mhd_get_ct_velocity_contact` (3928) and
`mhd_update_faces_contact` (8332, ideal Cartesian Ez terms through 8490).
AMRVAC attributes the method to Gardiner & Stone (2005), JCP 205, 509,
https://doi.org/10.1016/j.jcp.2004.11.016, Eqs.41/50.

The scalar EL/ER upwind expression and zero-speed branch are inherited from
that GPLv3 reference. C++ translation and different storage do not remove
source-derived licensing obligations. The consulted AMRVAC distribution is licensed under GNU General Public
License version 3; its original authorship remains with the MPI-AMRVAC
contributors (no new copyright date is asserted here). A copy is preserved in
`third_party/AMRVAC-GPL-3.0.txt`. Distribution of the source-informed derived
combined solver must comply with applicable GPLv3 source/notice obligations;
this record does not assert a newly permissive license for that combined work.
Original source and precise file hashes are recorded in project-root
`amrvac-ct-review/SOURCE_IDENTITY.json`. No original MAP or archived reference
sources are modified. The earlier independently written HLL-UCT code remains
available with its original attribution above.

Implementation details: face aux variables hold instantaneous Ez and the
arithmetic mean of reconstructed left/right normal velocity (after the same
native positivity fallback as its HLLE flux). x-face Ez=-Fx(By), y-face
Ez=Fy(Bx). Four adjacent faces are averaged; each orthogonal correction chooses
left/down for positive speed, right/up for negative speed, arithmetic average
for exactly zero. Production `contact_emf` computes cell Ez directly from
resident primitive q, and never re-evaluates EOS or fast waves. One extra
transverse face layer is evaluated from the existing two-cell halo. Shared-edge
owner copy is unchanged. dt appears only in the common SSPRK2 face curl, not
in the instantaneous edge field. No numerical resistive heating, background
field or nonideal electric terms have been inherited.

## Contact velocity roundoff tie (six-configuration development)

This project adds a local numerical robustness rule to the source-informed
contact CT adaptation. The arithmetic reconstructed face velocity keeps its
usual sign except when left/right normal velocities have opposite signs and
`abs((vL+vR)/2) <= 64*epsilon*max(abs(vL)+cfL,abs(vR)+cfR)`. Such an unresolved
cancellation uses the existing zero-speed average in `contact_upwind`.
The characteristic speeds are the complete fast magnetosonic bounds already
computed by the same HLLE solve. State, physical Riemann flux, reconstruction,
pressure/energy recovery, CFL and positivity protections are unchanged;
nonfinite values retain their original failure handling. Same-sign tiny flows
keep their sign, and the criterion scales with velocity units.

The change follows actual CPU/CUDA stage dumps: a z-normal arithmetic mean at
a symmetry face changed from about -1.36e-19 to +9.98e-18, with reconstructed
opposite states around 6.86e-6. Pressure-flux roundoff from the preceding RK
stage made a normal-velocity-only epsilon bound insufficient. The exact
contact formula then selected different finite EMF corrections; its zero-speed
counterfactual restored rounding-level agreement. This rule is this project's
robustness addition, not a claim that the consulted AMRVAC source contains it.


## Shared six-configuration core (2026-11-02)

The current executable uses `src/nd/` for all six compiled D/V configurations,
with one direction-independent physical flux and cyclic coordinate-plane CT
implementation. Three spatial face fields are updated from Ex/Ey/Ez in 3D;
non-spatial magnetic components remain finite-volume cell variables in lower
dimensions. The scalar contact expression retains its AMRVAC provenance above;
cyclic extension and shared execution/storage code were implemented in this
project. No new external solver source was incorporated in this extension.
The former `src/mhd/` and `src/hydro/` implementations remain baseline material.
Validation includes three-axis Alfvén-wave PDE convergence, cyclic-plane scalar
oracles, div(curl) checks, full MPI halos, and actual CPU/CUDA runs. See the
project-root `dimension-six-review/ACCEPTANCE.md` for accepted source identity,
evidence, performance tradeoffs and limits.
