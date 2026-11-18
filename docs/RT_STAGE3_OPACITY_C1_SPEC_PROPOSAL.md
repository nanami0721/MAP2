# Review proposal: shared C1 log-bicubic opacity

Status: **document only, not approved for production**, 2026-11-19. User
permission to change the original log-bilinear plan is pending. This document
creates no table, changes no production query and authorizes no large run.
Parent technical freeze and independent acceptance would still be required
after any user approval.

## 1. Scope, evidence and chosen first grid

Keep the exact frozen nonideal equilibrium, abundance, energy zero, isolated
cross sections, six required continuum components, stimulated-emission rules,
John UV prescription and source applicability. Both means still come from the
same monochromatic model. The target envelope remains rho1e-18–1e-4g/cm3 and
T1500–10080K, intersected with EOS/source validity. No coverage above10080K
or new atomic/gray-model accuracy is implied by changing interpolation.

**Proposed first implementation: a conforming, nonuniform rectangular tensor
grid.** Each axis is sorted once; refinement inserts an entire x or y coordinate
line. Start from the existing64×96 coordinates for an eventual global pilot,
only after a small mixed-jet pilot and a reviewed resource estimate. Marked
errors may refine either axis; there is no automatic unbounded refinement.
If global axis insertion proves too expensive, stop with the failed candidate
and measurements rather than silently switching to local patches.

Local adaptive C1 patches/hanging nodes are **not part of this first design**.
They need compatible edge value, tangential derivative, normal derivative and
mixed-jet constraints, not just the C0 midpoint value rule. Their topology,
constraint graph, continuity proof and new layout would require a separate
review. The existing C0 forest/KD studies remain alternative studies of the
original bilinear algorithm.

Available evidence is limited to one difficult Pmax base cell. The independent
parent and executor diagnostics using a3×3grid's own first derivatives to
estimate its mixed jets used **9training states**, stored9vertices and tested
3049other cached states: maximum mean error2.4341e-6 and maximum derivative
budget ratio.572, with no sampled failures. A separate estimate using a17×17
auxiliary grid used **289training states**, even when storing only9vertices;
it must not be described as a9state computation. Neither result establishes
mixed-jet convergence, global accuracy, global grid size or production cost.
The full64×96 **bilinear** qualification failed5306of5628physical cells; those
failures and raw samples remain retained, not reclassified as invalid physics.

## 2. Shared nodal jets and the actual interpolant

For either mean define x=lnrho, y=lnT, F(x,y)=ln kappa(x,y). Store one jet
per mean at each shared coordinate vertex:

    J = (F, Fx, Fy, Fxy),
    Fx = dln(kappa)/dlnrho,  Fy = dln(kappa)/dlnT,
    Fxy = d²ln(kappa)/(dlnrho dlnT).

Jets are derivatives of the log mean, not of kappa, chi, B or an independently
fitted derivative table. Vertex IDs and jets are unique for all incident valid
cells. For cell widths hx,hy and normalized coordinates u,v, set

    H0(t)=2t³-3t²+1,       H1(t)=-2t³+3t²,
    K0(t)=t³-2t²+t,        K1(t)=t³-t²,

    F(u,v) = sum[a,b=0,1] {
        Ha(u) Hb(v) F_ab
      + hx Ka(u) Hb(v) Fx_ab
      + hy Ha(u) Kb(v) Fy_ab
      + hx hy Ka(u) Kb(v) Fxy_ab }.

Return kappa=exp(F) and Fx,Fy from analytic differentiation of **this same
polynomial**, including the physical hx/hy factors. Do not substitute the
stored derivative jets away from vertices. One selected mean supplies the
same chi=rho*kappa to transport and heating; Planck remains default.

Positivity follows from exponentiating a finite F. This does not guarantee
bounded error, monotonicity or absence of overshoot. Any overshoot violating
the direct value/derivative budgets is a numerical failure requiring revised
jets/refinement, not clipping or a new physical mask. Exponent or chi
underflow/overflow remains an explicit failure; it is never physical vacuum.

## 3. Direct vertex values and first derivatives

F comes from the reviewed source-knot spectral integral and exact frozen
`Model.solve` populations. Fx,Fy use the parent-accepted constrained KKT
population response plus fixed-frequency monochromatic derivative formulas.
Keep density's explicit1/rho factor, actual n/ne responses, both Gaunt-axis
chains and John **net** absorption without a second stimulated factor.

The accepted first-derivative implementation, its scalar/batch parity evidence
and the original direct finite h/h2 checker are retained. Spectral order2/4
(and higher order on actual failure), population residual guards and the KKT
forcing-step checks are still performed. A disagreement of the reference
itself is not an interpolation error that mesh refinement can conceal.

Do not use coarse self-grid gradients as the sole production mixed-jet rule.
They are the existing local diagnostic. A production candidate needs the
independently displaced direct-response construction and checks below.

## 4. Proposed mixed derivative algorithm and certification

At every consumed vertex form two independent chains from direct first
responses, at fixed physical state coordinates:

    A_h = [Fx(x,y+h_y)-Fx(x,y-h_y)]/(2h_y),
    B_h = [Fy(x+h_x,y)-Fy(x-h_x,y)]/(2h_x).

Evaluate h,h/2,h/4, initially proposing h_x=h_y=2e-4 in log coordinates.
The parent would freeze the initial steps, minimum steps and retry cap after
the small pilot. Where a centered stencil crosses a physical/support boundary
or a documented source interpolation branch, use a declared second-order
one-sided stencil **inside one connected valid support region**, for example

    A_h^+ = [-3Fx(x,y)+4Fx(x,y+h)-Fx(x,y+2h)]/(2h).

Apply the same convention at h/2 and h/4 and in the density chain. Record every
actual coordinate, stencil direction, source branch, equilibrium solve and
response. No invalid-side samples, extrapolated source values, silent step
clamping or cross-hole stencil is allowed. Refining a stencil means creating
a new documented attempt and retaining the old one.

Require both chains to show stable convergence or a resolved noise plateau,
and require their finest estimates to agree on the actual mixed-jet scale
below. Second-order Richardson extrapolation may be used only when the three
levels support its observed order; otherwise reduce/reposition the stencil
or improve reference precision. A provisional shared estimate is

    M = (A_* + B_*)/2,

where each star is its certified finest/extrapolated estimate. Retain A and B
separately; averaging is not a way to hide a chain disagreement. The mixed
uncertainty estimate must include both chain differences, h-halving changes,
and propagated first-response/reference noise. Step agreement alone is not a
rigorous atomic error bound, so direct interpolation holdouts remain mandatory.

For a true mixed-jet error bounded by deltaM at all four cell vertices,
Hermite basis bounds give

    |deltaF|  <= hx*hy*deltaM/16,
    |deltaFx| <= hy*deltaM/4,
    |deltaFy| <= hx*deltaM/4.

These use sum|K_a|<=1/4 and sum|K'_a|<=1. Proposed certification allocates at
most10%of the existing numerical budgets to mixed-jet uncertainty. A
conservative per-cell mixed tolerance is therefore

    deltaM <= min[ 16*ln(1+1e-4)/(hx*hy),
                   4e-4/hy, 4e-4/hx ].

Use the strictest bound among every valid incident cell. This allocation does
not replace or loosen the final1e-3mean and frozen derivative tests. If mixed
uncertainty cannot be resolved, report an unresolved numerical-reference
failure. Do not disable its otherwise physical cells merely to pass.

The frozen monochromatic interpolation may itself have small derivative
kinks, notably at Gaunt gamma² grid crossings. Do not assert the source is
analytically C1 everywhere. Freeze one-sided reference conventions and test
both sides of all such crossings in the valid temperature envelope. If a
source derivative jump cannot be approximated within the unchanged budgets,
return to parent review; do not smooth/change source data or mask a strip to
force the C1 representation to pass.

## 5. C1 seams, physical boundaries and public query behavior

On a vertical shared edge the value trace is the same cubic determined by
shared F,Fy endpoint data. Its x-normal derivative trace is the same cubic
determined by shared Fx,Fxy. Thus F,Fx,Fy agree on the complete edge even
when neighboring hx differ. Horizontal edges follow by exchanging x and y.
The common exp transformation preserves positive C1 kappa. This proof assumes
one shared jet and correctly scaled widths; duplicate patch-local jets or
unconstrained hanging nodes are not covered.

Every physical cell must still intersect only valid EOS cells and satisfy the
actual source/UV tests at corners and specified interior probes. Physical
mask reasons are unchanged. Numerical errors, mixed-jet failures, C1 seam
failures and polynomial overshoot go in separate numerical receipts and force
rework; they must not be converted into physical mask bits.

At an invalid-neighbor boundary, only the valid-side trace is meaningful; do
not evaluate or bridge across the invalid cell. Construct its consumed vertex
jets using documented valid-side support. For vertices touching disconnected
valid components, verify that a single shared jet satisfies each component's
valid-side reference checks. If not, the rectangular shared-jet design is
unresolved there; do not invent component-specific hidden jets. Unused nodes
with no valid incident cell may have finite storage placeholders with explicit
unused status, but cannot be consumed by any accepted cell.

Preserve the current bilinear query's deterministic exact-knot policy: search
right/up first, then inspect only incident cells at an **exact** coordinate
knot in its fixed right-first order. An accepted incident valid cell can supply
the boundary value; this is not interpolation across an invalid cell. Interior
invalid states return explicit status. Outer upper bounds remain closed.
Outward excursions are rejected; no new coordinate snapping or tolerance is
introduced by this interpolation change. If a common representational-roundoff
canonicalization is separately agreed, it must be identical for both backends
and explicitly tested. C1 values/derivatives must agree regardless of which
of several valid incident cells supplies an exact-knot query.

## 6. Conditional storage and bilinear compatibility

Proposed distinct format: `map_continuum_opacity_logbicubic_hermite_v1`.
Do not write it or add its production loader before user approval and parent
technical freeze. A proposed dataset contract is

    logrho[nr], logT[nt]                   float64LE
    log_jets[2,nr,nt,4]                    float64LE
    jet_order = [F,Fx,Fy,Fxy]
    valid_cell[nr-1,nt-1]                  uint8
    mask_reason_flags[nr-1,nt-1]           uint16
    metadata                              byte JSON

The mean order, units, source identities, independently accepted table SHA,
qualification/test flag and external immutable acceptance ledger keep their
existing meanings. Validation includes shapes/count overflow, finite data,
strict axes, mask consistency, field order and consumed-jet qualification.
Kokkos Views own resident arrays; a query gathers a selected mean's four
shared4component jets and evaluates fixed-size polynomial arithmetic. No
device dynamic allocation, CUDA-specific API or per-query host transfer.
Actual GPU/backend correctness and performance remain separate later gates.

Retain `map_continuum_opacity_logbilinear_v1`, its loader, constants/power-law
controls, source candidates and all tests. Dispatch by an explicit validated
layout/format; never reinterpret old values as jets, infer missing mixed jets,
or fall back silently after a C1 failure. Do not replace an old checkpoint's
opacity identity. A deliberate restart migration would be a separate action.

The current continuum manifest includes interpolation text in its hash. A C1
manifest therefore needs a **new version/hash**, even though its monochromatic
physics is unchanged. Preserve the old hash and record an explicit manifest
diff. Atomic/EOS/abundance/energy-zero fields must remain identical. Any new
numerical schema/jet-stencil identity is independently pinned, not retroactively
assigned the meaning of an old model hash.

## 7. Required verification before any broad acceptance

1. **Mathematical controls:** reproduce centered/scaled log-polynomials in
   Q3 with analytic jets, including pure/mixed cubic terms, nonuniform cell
   widths, zero derivatives and genuine extrema. Check values and both
   derivatives. Demonstrate a deliberately inaccurate mixed jet fails the
   direct gate; positive exp alone must not count as accuracy.
2. **Mixed pilot:** independently recompute both mixed chains/h levels, raw
   first-response residuals and their influence budget on a bounded9vertex
   case. Include asymmetric/physical-boundary support and source branch knots.
   The existing9node diagnostic is not this certification.
3. **Global numerical gate:** every physically eligible cell gets the frozen
   center+seeded interior probes for both means, with relative mean error<=1e-3
   and |Dtable-Ddirect|<=.01*max(|Ddirect|,.1) for each log coordinate. Include
   nodes, physical boundaries, cold/molecular and Hminus/ionization transitions,
   and independent searches for near-zero derivatives/extrema. Source spectral
   refinement and cutoff errors remain separately<=1e-4. Training, auxiliary
   stencil and mixed-jet states are excluded from scored holdouts.
4. **Seams:** validate exact shared jet identity and complete polynomial edge
   traces analytically, then check all internal edges/corners from both sides,
   fractions0,.25,.5,.75,1 and seeded positions. Proposed representation checks
   are |deltaF|<=5e-14 and |deltaD|<=5e-12*max(1,|Dleft|,|Dright|), while each
   side must independently meet the physical direct-reference budgets above.
   At a physical boundary check only the valid-side trace and explicit invalid
   behavior; do not populate a fictitious continuation through the mask.
5. **Independent parent holdout:** retain executor seed2026111801 and parent
   seed2026111802. Parent reconstructs the polynomial/query independently and
   uses separate direct spectra and finite h/h2 derivative/mixed checks,
   including targeted extrema, branch crossings, masks and seams. No executor
   acceptance report substitutes for this independent gate.
6. **Integration/compatibility:** retain corrupt/identity/nonfinite/domain
   failure tests, coordinated MPI rollback, accepted-state diagnostics and
   checkpoint identity checks. Test prescribed trajectories and actual
   SSPRK2 thermal/flow/wave cases crossing rho knots, T knots and their
   intersections, including near extrema. Recheck temporal order and all
   previously frozen energy/transport/MPI/Pack/CPU build gates; C1 continuity
   alone proves none of these coupled properties.
7. **Final freeze and cost:** one immutable source/binary/input/table candidate,
   full evidence and external accepted SHA ledger, followed by normal-entry
   build/run/restart checks. Measure native CPU query/derivative cost and
   end-to-end RT cost in five quiet repeats after stopping heavy generation.
   Compilation, numerical accuracy and performance remain distinct results.

## 8. Cost arithmetic, unknowns and bounded launch proposal

Stored shared values are16bytes/vertex for two bilinear means versus64bytes
for two4jet C1 means. Thus64×96shared C1 jets occupy393216bytes versus
98304bytes of bilinear values, before masks/HDF metadata. C1 queries gather
16numbers/selected mean instead of4 and evaluate a4×4polynomial and its
derivatives. This is a constant-factor arithmetic/access estimate, not a
measured device or CPU slowdown; fewer total vertices may alter cache behavior.

For the three-level centered mixed construction, a nominal vertex can need
its base state plus6T-displaced and6rho-displaced direct-response states:
**up to13equilibrium states per vertex**, before retries. Temperature-column
reuse gives up to7distinct nominal T locations per original T column. Count
all auxiliary states, first-response/KKT work, spectral orders and repeated
basis builds. Boundary one-sided stencils/caching can reduce counts; failed
stencils or retries can increase them and must be recorded.

A64×96first grid would therefore plan for up to79872training states and
672nominal T locations (1344order2/4basis builds), not6144states alone.
Observed earlier full-reference rates were about.0404s EOS+.0212s responses+
.0388s spectral work per state, plus1.70s per basis build. Applying those
measured rates gives roughly2.9hours for this nodal-training arithmetic,
**excluding** retries, extra mask/interior work, global qualification and parent
holdouts. Earlier full coarse qualification itself took59.3minutes. These
are planning estimates on the recorded Mac/Accelerate stack, not timing bounds
or an assertion that64×96will pass globally. Source spectral bases dominate
memory: observed process RSS7.706GB is much larger than the1.900GBbasis array;
small C1 jet-storage size does not remove that offline memory cost.

Proposed post-approval sequence: parent-freeze a9vertex mixed pilot first,
with review caps256new states/128distinct T locations/600s and one worker,
BLAS thread caps set for the actual backend. Stop with an unresolved report
if precision/support/resource limits are reached. Only after that pilot is
reviewed choose/freeze a global grid, actual cost limit and refinement policy.
No local9vertex result predicts global acceptance, and no budget exhaustion
may be repaired by masking numerical failures or narrowing the target domain.
