# Retained Stage3 failures and rework

## 2026-11-18: translated D3 affine fixture normalization

Parent snapshot74942e5 D3V3 Debug rt_face_test failed its newly added translated
geometry affine interpolation sanity check. Executor reproduced in own D3
Debug and retained raw build/rt-stage3-smoke/d3-affine-failure.log:

    value=-47.276098290089514 exact=-47.276098290089536
    error=2.1316282072803006e-14 anchor=728 normal=2 angle=8 translated=1

The original fixture used a fixed 2e-14 absolute tolerance even after adding a
translated affine field of magnitude47.3. Error is4.51e-16 relative, consistent
with double precision convex interpolation. Changed this sanity test to an
explicit 8-epsilon scaled bound. No production algorithm changed for this
failure, and no formal manufactured/transport/energy tolerance changed. Parent
independent raw face acceptance is a separate gate and retains its own norms.

## 2026-11-18: periodic thermal audit denominator

First executor thermal audit incorrectly normalized actual gas-energy change
minus RK source by the absolute value of the *signed spatial total* source.
Periodic redistribution has near-zero signed total, so this magnified a
2e-6–2e-5 cgs integral summation roundoff into a false failure. Retained raw
`build/rt-stage3-thermal-r1/executor-audit.failed-signed-normalization.json`.
Corrected audit to use the frozen spatial absolute-heating integral accumulated
with actual accepted dt/2 stage weights. No production change. All12 cases
then pass, maximum scaled algebraic energy defect2.1413e-12; equilibrium is
exactly unchanged. Temporal orders remain2.0002–2.0038.

## 2026-11-18: per-step actual energy delta precision

Parent Release C-dt2 found one-step gas_delta from the difference of two large
global energy sums exceeded1e-10 (2.1167e-10), although endpoint algebraic book
passed. Replaced that diagnostic with the actual cell differences U2_EN-U0_EN
before commit, Kokkos then MPI summed. No source replacement/correction.
Executor Debug C-dt2 400steps/800rawRHS now has maximum5.63015e-11 and normal
validator passes. Parent retains original Release failure artifacts.

## 2026-11-18: controlled injection step selection

First MPI2 rank-local RT injection matched attempt0 at every accepted step,
instead of only step0. This repeatedly halved remaining event time and created
artificial tiny endpoint steps; its audit eventually failed on roundoff at
that artificial scale. Retained build/rt-stage3-controls/inject-stage2-RT-mpi2.
Added explicit MAP_RADIATION_FAIL_STEP (default0); negative attempt selection
means persistent failure within that selected step. Production evolution is
unaffected; qualification injection semantics are now precise.

## 2026-11-19: accepted Qabs identity arithmetic

The original normal validator compares recomputed sigma*T**4 with a C++ source
formed from T*T*T*T. The analytic Euler wave ladder retained four false failures
in `build/rt-stage3-waves-development/analytic-ladder-validation.json`; for
constant N64 the raw event_0000/0001 maximum Qabs reconstruction discrepancy is
9.58825e-15, only1.469 emission-scale eps, but2.49e-12 relative to weak net
heating. Parent independently checked all10 raw ladder fields in
QABS_IDENTITY_ARITHMETIC_REVIEW.json and approved a bounded arithmetic term.
The accepted-Qabs identity now retains its existing1e-11 relative and
1e-12 net-heating-scale terms, adding only per-cell8eps*(4pi*chi*B).
The permanent arithmetic fixture exercises weak net heating and corruptions
above the explicit envelope. No transport, heating, wave, or energy-budget
physical tolerance changed. Original failed evidence is retained.

## 2026-11-19: pure radiation timestep retries and fluid reconstruction

Original development shock `build/rt-stage3-flow-development/shock-rad` completed
189steps with157rejections, all stage2 response-timestep violations. The old
`retry>0` switch also selected first-order fluid reconstruction/flux/CT on
157successful steps. This confounded a timestep adjustment with a fluid safety
fallback; original fields and failed attempts are retained.

Parent approved typed global rejection classification. MPI maximum classifies
any EOS/RT/illegal-state/fluid failure above a pure stage2 timestep limit. Only
that globally pure bound rejection halves dt while retaining MC-PLM; all other
failures and control_retry keep the prior safety fallback. Once required, the
safety flag persists throughout the current step. Scalar ledgers and fluid
root/shard manifests identify actual reconstruction. Summary counters and wall
timers separate accepted safety steps, pure-bound rejection, and other rejection.

Identical input development `shock-rad-preserve-MC` completes180steps with139
pure bound rejections and zero safety steps. Actual raw-state/RK/source/boundary
validation passes, maximum strict source-scaled defect1.5362e-12. New measured
rejected-attempt time fraction is0.40875; no retrospective exact time fraction
is claimed for the original run, which lacked per-attempt timers. The largest
new rejected dt exceeds its recomputed bound by only9.1781e-5 relative.
No timestep-growth limiter, relaxed threshold, or source/global-energy
correction was introduced. Final qualification still requires the frozen
source/data/input/binary snapshot and independent parent checks.

## 2026-11-19: short uniform-flow time error in profile comparison

The64 analytic Euler flow/shock/profile runs and their refined numerical
references pass normal raw-field validation. Their baseline reference comparisons
show16decreasing ladders and preserve all uniform off controls within12eps.
The required16 half-timestep reference runs expose four short uniform heated/
cooled radiation controls with an unresolved energy-time-error budget. The
reference time difference corresponds to0.00174–0.0380K, while the N64 versus
same-auto-timestep refined reference difference is much smaller; the ratio to
the frozen25percent time budget is235–53401. Using the improved-time reference
also removes energy monotonicity in three short controls. Thus their apparent
baseline spatial convergence was contaminated by common temporal error.

Retained reports are `build/rt-stage3-flow-ladder-development/`:
`analytic-euler-profiles-baseline.json`, `analytic-euler-profiles-timehalf.json`,
and `analytic-euler-profiles-vs-timehalf.json`. These short-control profile gates
are not passed. Advected-profile and controlled-shock rho/momentum/E ladders
and their initial half-timestep reference budgets pass. No frozen subgroup or
threshold is changed here. Further time-qualified coarse profiles or an explicit
revision of the short-control argument responsibilities require parent review.

## 2026-11-19: independent potential-EOS reference conditioning

Four representative real-EOS/coarse-opacity waves complete normally, but the
original independent raw validator differs from online minimum pressure by
6.66e-12–6.74e-12, above its unchanged3e-12 gate. Actual-state C++ eos_probe
reproduces online minimum pressure exactly and has an energy-inversion residual
below1.93e-14. At the identical stored T, Python and C++ forward pressure differ
by only3.91e-14, but the original Python transformed polynomial energy differs
by about2e-12. A Fraction-exact Hermite constraint inverse and independent
Decimal70 tensor evaluation establishes the cause: the old Python energy is
low by1.966e-12, whereas production C++ forward energy differs from Decimal by
only5.55e-16. Original failures and high-precision diagnostics are retained in
`build/rt-stage3-real-wave-coarse-development/`.

The independent reader now forms the same polynomial coefficients using exact
rational inversion and centers each cell's function values before transformation,
then restores only the constant coefficient. It still uses its independent
coefficient/Horner formulation; production EOS, table bytes, energy zero and
all numerical thresholds are unchanged. Minimum-pressure differences become
5.37e-14–1.21e-13 and all four normal validators pass. A permanent synthetic
large-offset test checks exact derivative invariance and Hermite constraints.

The normal schema5 reader additionally checks production Solar accepted T
against raw internal energy through independent forward EOS evaluation, using
the existing public1e-10 inverse-energy budget including endpoint snapping.
A retained negative fixture coherently copies every initial RT diagnostic column
into an unchanged actual final U/B shard. The old reader accepted that stale
but internally consistent diagnostic; the strengthened reader rejects it for
T/energy inconsistency. Shard hashes in the copied fixture are intentionally
refreshed so this tests numerical freshness rather than only file integrity.
The opacity table remains explicitly unqualified development data; passing
these coupling checks does not grant production-data acceptance.

## 2026-11-19: failure-fixture observability and fatal-ledger proof

The development failure matrix deliberately checks actual rejection and endpoint
fields, not merely that an injection environment flag was set. Its original
Solar EOS exhaustion fixture at6000K did not exhaust stage0 iterations:6000K is
an EOS node, so the inverse can correctly return an exact endpoint without any
Newton iteration even with max_iterations=0. Retained `matrix-r0` therefore
fails its comparison with the explicit half-step safety control. The revised
EOS-exhaustion-only fixture uses6001K, an interior state, and a matching6001K
control; both stages now produce a genuine nonconverged record, exactly one
safety retry, four unchanged accepted-field rank hashes and matching endpoints.
No EOS algorithm, physical default problem, or numerical tolerance was changed.

The initial matrix also omitted the optional MAP_RT_AUDIT_ROLLBACK flag for some
radiation-only injections and used an incorrect literal for the accepted-
manifest publication error. The runner now enables rollback auditing explicitly,
requires actual retry counts and rank proofs, records its own hash, and verifies
source/binary/build receipts. Original receipts and the corrected fatal-output
single-case rerun are retained. These were harness issues, not waived solver
failures.

With auditing enabled, a fatal scalar-ledger failure now records accepted U/B
before/after hashes plus accepted step/time and cumulative source books before
throwing. A shared coordinated proof writer serves both this fatal path and
ordinary rejected attempts. MPI4 including two empty ranks proves all four
hashes unchanged, step/time/books stillzero, rejected attempt status, and no
successful summary or final event in `fatal-ledger-with-hash-proof`. A transient
RT rejection through the same writer still passes normal raw validation and
has an exactly equal endpoint to the old explicit half-step control. This adds
failure evidence and coordinated diagnostic publication; healthy stepping and
physical operators are unchanged.
