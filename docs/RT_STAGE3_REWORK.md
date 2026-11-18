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
