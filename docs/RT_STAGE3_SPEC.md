# RT Stage 3 candidate specification — review gate 0

Status: proposal for parent review, 2026-11-18. No opacity table generation or
dynamic coupling is authorized by this document alone. The authorized plan in
rt-stage3-review/AUTHORIZED_PLAN.md remains binding; all its mandatory gates
are retained. Baseline f0db571 / solver SHA256
e5f618f722f0d90232974a524c5248bdfa4e7e2ca17ec0bcfcc9eb3a6c55fa30.
Executor seed 2026111801; independent reviewer seed 2026111802.

## 1. Shared-face transport

Keep the Stage 2 center solve byte-for-byte algorithmically unchanged. After
its physical center sweep for each direction batch, evaluate actual face
intensities. A face has (axis, global lower cell) identity, with periodic seam
identified with the last-to-first face. Nonperiodic endpoint faces are at the
physical boundary. Tangential coordinates are cell centers. Owner is the
rank/block containing the lower cell, except lower physical faces belong to
the first cell. One owner computes each face; neighbors receive its value.
Pack/slot does not affect identity. Keep geometry plans and communication
stencils reusable; field storage and kernels use Kokkos Views; MPI uses the
existing host-staging descriptor/epoch conventions.

For target face position x and direction n, consider every active d with
n_d != 0. Find the nearest center/physical-endpoint plane strictly behind x
along that axis. Its ray distance is s_d=(x_d-p_d)/n_d>0. For periodic axes,
use an unwrapped coordinate first and wrap only array IDs. Choose min s_d;
exact equal distances choose smallest axis index (no tolerance may select a
farther plane). On that plane construct the tensor product bracketing stencil
in the other active coordinates. There are at most 2^(D-1) nodes, and all
weights must be nonnegative and sum to 1. At an exactly coincident center
use that one coordinate, eliminating zero-weight links. Interpolate upstream
I, B and chi using those weights. Target B and chi are the convex normal
average of the adjacent cells (1/2 each on a uniform mesh), or the material
physical-face state at an endpoint. Use

    tau = .5*(chi_up + chi_face)*s
    I_face = exp(-tau)*I_up + c_up(tau)*B_up + c_down(tau)*B_face

with the existing stable linear-source coefficients. This never replaces s
with normal half-width/normal cosine: a tangential plane may be closer.
An incoming physical endpoint uses its prescribed incident I. An outgoing
endpoint uses the same strictly upstream-plane procedure. Rays tangent to a
face contribute zero normal flux, so no artificial inflow is introduced.
Edges/corners derive material state by convex averaging the current stage's
fluid boundary primitives before EOS evaluation. Face intensity I is angular;
F_face,d=sum_q w_q*n_qd*I_face,q. Communicate owner-computed F exactly once.
Raw face IDs, positions, owners, I (when requested), F, interpolation IDs,
weights, selected axis and ray distance are exposed for independent checks.

    B=sigma_SB*T^4/pi; chi=rho*kappa; sum angular weights=4*pi
    Qabs=4*pi*chi*(J-B); Qface=-sum_d(Fplus-Fminus)/h_d
    tau_cell=chi*hmax; w=exp[-(tau_cell/.1)^2]
    Qrad=w*Qabs+(1-w)*Qface; Qrad=0 exactly where chi=0

Keep old Qdiv, Qabs, Qface, w, Qrad and owner face F. In vacuum keep Qface as a
diagnostic even though Qrad is forced to zero. No global correction or heating
redistribution is allowed.

## 2. Opacity and material interface

Static LTE pure absorption. Same selected kappaP (default) or kappaR enters
transport chi and heating, never one mean in transport and another in Q.
Use the exact frozen solar_free_energy_table abundance and energy zero.
Offline populations must come from generate_free_energy.frozen_model and
Model.solve; never invert ne to estimate populations. Resolve individual
microstate populations for H I/He I/He II bound-free and sum ion charges for
H/He ion free-free; use H-minus and neutral populations for its bf/ff. Keep
metal ion/electron contributions from the existing equilibrium model.

Required processes: H I, He I, He II bf; H/He ion ff; H-minus bf and ff.
The separate source inventory is not frozen until parent review. Stimulated
emission belongs in net LTE absorption once, with j_nu=alpha_nu*B_nu.
Do not add electron scattering to absorption. Omitted processes include bound
bound lines, metal bf/ff, molecular bands/collision-induced absorption and
scattering; report these as gray physical-model errors, not table errors.
The validity mask is the intersection of EOS valid cells and each actual
cross-section/fit/level prescription's validity. No extrapolation, clamping,
unreviewed constant Gaunt factor or dropped required process is permitted.

    kappaP = integral(kappa_nu B_nu dnu)/integral(B_nu dnu)
    1/kappaR = integral((1/kappa_nu) dB_nu/dT dnu)/integral(dB_nu/dT dnu)

Use positive log-bilinear interpolation in (ln rho,ln T). Return analytic
first log derivatives of that very interpolant. Return explicit status for
invalid cells, out-of-domain, nonfinite input/output and bad identity.
Constant and analytic power-law opacity are separate controlled-test modes.
Ideal-gas physical tests explicitly specify mean molecular weight and cv.
All data include source URL/version/hash/units/ranges/license, source model,
frequency quadrature and convergence receipts; bulk raw records live in build.

## 3. Explicit stability gate — proposed derivation

Let C_i=rho_i*cv_i and b_i=4*sigma_SB*T_i^3/pi. At fixed opacity in a thick
cell, the shared-face operator is linear in B. Write Qface=-L B, and obtain
its actual coefficients from the face SC plus periodic center response;
for translation-invariant tests their Fourier symbols are independently
reconstructed. The diffusion limit is

    Qface_i = sum_d [4*pi/(3*chi*h_d^2)]*(B_{i+e_d}-2B_i+B_{i-e_d})
    lambda_max <= 2*sum_d [16*sigma_SB*T^3/(3*chi*C*h_d^2)]*2
    dt_FE <= 1 / (2*sum_d[16*sigma_SB*T^3/(3*chi*C*h_d^2)])

The last bound follows from FE nonnegative diagonal / SSPRK2's SSP coefficient
one, rather than an energy-fraction limiter. It is only the asymptotic limit;
the actual finite-tau face response must be bounded too. Proposed production
bound: propagate positive sensitivity majorants through the same center SC
and face plans. For center mapping I=A I+b, differentiate coefficients with
respect to local T (including chi_T); solve (1-A) Z = |A_T I|+|b_T| for a
row-sum response bound Z, using the actual periodic closure. Include face
coefficient derivatives and target interpolation. Bound Qabs/Qface in material
energy variables by division of each source column j by C_j and include the exact mixing derivative

    dw/dT = -2*w*(chi*hmax/.1)^2*(d ln chi/d ln T)/T
    dQrad = w*dQabs+(1-w)*dQface+(Qabs-Qface)*dw.

The computable sensitivity response bounds supply conservative explicit
relaxation and face-response timestep scales. Do not demand a universal
nonpositive-row/positive-offdiagonal certificate: real temperature-dependent
opacity can support physical thermal instability, and the discrete face
operator may have signed offdiagonals even when all modes damp. Freeze a
finite-tau matrix/eigenanalysis and independent high-accuracy ODE comparison
covering the intended cases before dynamics. Distinguish numerical growth
from a converged physical instability. The stability proposal remains under
review until the actual bound algorithm and case matrix are frozen.

Additional dt limits: MPI min(hydro CFL,event delta, .1*C*T/|Q|,
.1/sensitivity rate, certified face bound). At Q=0 the sensitivity/relaxation
bound remains finite whenever radiative response is nonzero; truly inert
vacuum may return infinity. SSPRK2 stage 2 recomputes all limits and rejects
the entire attempt on violation; halve dt and retry. Every rank participates.

## 4. Coupling and transactional state

Introduce opacity query, fluid-to-RT adapter, radiation RHS. Each RHS recovers
e=E-kinetic-magnetic, queries EOS T/cv/ne, builds stage boundary/material,
queries opacity, solves centers/faces and converts Q cgs through units adapter.
SSPRK2 is unsplit: U1=U0+dt*(L0+S0), U2=.5*U0+.5*(U1+dt*(L1+S1)).
Only total energy gets S. Thermal-only shares this exact path but freezes
rho,momentum,B and L=0. Then enable Euler/MHD and both uct_hll/uct_contact.
Budgets use dt/2 for each accepted RHS. Cache identity includes state version,
attempt,stage,EOS/opacity/abundance/boundary identities. Reuse only geometry
when valid; discard failed-attempt state caches. Rank-local EOS/opacity/RT/
illegal-state failures coordinate rollback. Accepted U/B/time/event cursors
and budgets change only on successful commit. Output recomputes diagnostics
at accepted output state; final RK-stage fields are not accepted diagnostics.
Schema5 stores all physics identities, mean, tau_switch and cumulative budgets;
schema3/4 remain radiation-off. Restart rebuilds RT caches; identity mismatch
fails before evolution. Cross-layout restart retains physical state/budgets.

## 5. Frozen qualification proposal

Formal runs start only after case JSON freezes concrete inputs and tolerances.
N=16,32,64,128 in D1/D2/D3. All formal cases retain raw arrays, input/source/
binary hashes, commands, rejected-attempt records and original failures.
Manufactured center/face analytic fields use positive T and chi with smooth
sines plus oblique ray forcing; D1 order>=1.8, D2/D3>=.9 and finest scaled
L1 error<=1e-3. Fixed physical refinements are separate from manufactured
source tests. Test tau_cell=0,1e-6,.01,.1,1,10,100,1e4, variable chi, vacuum
islands, interfaces, oblique rays, aspect ratios 1:1,1:4,1:16 and permutations.
Temperature modes m=1,N/2-1,N/2 test damping and the old Qdiv blind mode.

Opacity: same-population independent direct monochromatic integration;
quadrature refinement<=1e-4, seeded off-grid kappaP/R<=1e-3; significant
nonzero log derivatives<=1%, near-zero derivative uses frozen absolute scale.
Compare gray vs spectral transport separately from integration/interpolation.
Thermal: Planck equilibrium, thin cooling, irradiation, thick diffusion,
nonlinear solar EOS relaxation; three halved dt and temporal order>=1.8 vs
high-accuracy semidiscrete ODE/small-grid reference. Euler/MHD: damped sound/
magnetosonic waves, heated/cooled flows, controlled shocks, both opacity modes
and both CT schemes. Compare energy change to actual RK heating plus fluid
boundary budget to <=1e-10 scaled error.

Define instantaneous physical defect D=|sum_i V_i Qrad_i + sum_boundary A F.n|.
Scale S=sum_i V_i |Qrad_i|+sum_boundary A |F.n|. Report absolute D and
D/max(S,S0), where S0=1e-30*V_domain*4*pi*chi_ref*B_ref (positive frozen
reference chi/B for each case, including equilibrium). For fixed endpoint,
accumulate signed defect with actual accepted RK dt/2 weights, then absolute;
normalization accumulates the same weighted absolute-heating/flux terms. Also report sum of absolute per-stage defects to expose cancellation.
Instantaneous and accumulated signed physical defects must decrease with N
and finest<=1% for nonzero-heating cases. Equilibrium instead uses absolute
D<=1e-10*4*pi*chi_ref*B_ref*V_domain, with its time-integrated counterpart;
relative values near equilibrium are informational only.
No cancellation by correction is permitted.

MPI1/2/4, Pack1/2/4, angle batches1/3/8/24, empty ranks, cross-layout restart:
fixed-dt scaled differences<=1e-9. Inject corrupt data/identity/domain/EOS/RT
and rank-local failures in both RK stages, assert coordinated failure and
identical accepted-state hashes. All six D/V pairs (1/1,1/2,1/3,2/2,2/3,3/3)
Debug/Release; existing EOS/MHD/static-RT and radiation-off normal-entry runs.
Five quiet timing repeats to identical physical endpoint; median EOS,opacity,
center,face,periodic,comm,reduction,I/O,memory,total and accepted/rejected count.

## 6. Earliest commands and work boundaries

Only rt-stage3-work changes. No parent review/main/reference modifications.
Use DEVELOPER_DIR=/Library/Developer/CommandLineTools, BUILD_JOBS=2,
OPENBLAS_NUM_THREADS=1, MAP_DEPENDENCY_ROOT=/Users/nanami/workspace/2608_MAP/build/step2,
CMAKE=/Users/nanami/workspace/2608_MAP/build/step2/local-python/cmake/data/bin/cmake.

    scripts/build --preset cpu-serial-debug --ndim 1 --ncomp 1
    build/step2/cpu-serial-debug-1d1v/rt_test
    build/step2/cpu-serial-debug-1d1v/rt_distributed_test

New permanent face tests will be a separate target called rt_face_test.
Gate sequence: reviewed spec/data/stability; isolated face acceptance; reviewed
opacity+thermal+rollback; Euler/MHD/schema5; final frozen 12-build campaign;
independent parent acceptance; only parent merges and pushes.

## 7. Static interface frozen with parent

V2 optional `shared_face_heating: true`, default false. V1 unchanged and does
not expose this option. Enabled rank shards add center-aligned Qface, mixing_w,
Qrad and material_center_valid. All augmented nonmaterial nodes have finite
zero Qface/mixing_w/Qrad and validity 0; physical centers have validity 1.
Face arrays contain only owned unique records: face_id=normal*prod(n)+anchor,
face_anchor_global_id, face_normal, face_owner_rank, face_position_cm[nf,3],
Fface[nf], and Iface[angle,nf] iff output_intensity. Incoming Iface uses the
same face boundary node as the Stage2 incoming center endpoint. Summary
records shared_face_heating, local_owned_face_count and face_seconds.
Stable complementary mixing beta=-expm1(-tau_cell^2/.1^2) is evaluated
independently of w, so tiny face contributions do not vanish by subtraction.
