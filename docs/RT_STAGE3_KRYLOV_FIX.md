# Stage3 periodic Krylov subspace correction

The saved stage0 medium from `probe-23` (thin periodic MHD flow,
`uct_contact`, ideal gas, constant opacity) has a unique positive transfer
solution. At accepted state21, restarted GMRES40 exhausted the original1000
operator-call budget in directions17/21. Nine timestep halvings repeated
exactly the same medium and residual history, so timestep reduction did not
address this transport solve.

The default restart is now80. Explicit40/60 remain available in the RT Options
API and the standalone staticRT JSON interface. This is a Stage3 failure-driven
implementation parameter correction; Stage2's original restart40 evidence is
retained. The original dual true-residual tolerance1e-10, total1000-call budget,
and fluid retry cap are unchanged.

The isolated frozen-state comparison reproduced the original40 history exactly.
Restart60 passed in170 calls (full-I relative error1.10e-12 against an independent
512-node bordered direct solve); restart80 passed in121 calls (error9.61e-15).
Both passed the original native seam true-residual gates. These static results
do not establish full coupled trajectory or final campaign acceptance.

`rt_periodic_failed_medium_test` is built for2D3V and, with no arguments, solves
the saved directions17/21 using the production default. It requires a positive
finite full intensity field, both original true-residual gates, no more than1000
calls, and full-I relative Linf error at most1e-8 against the independently
generated reference. The fixture JSON records raw-medium and reference hashes.
With explicit `medium.json restart output.json` arguments the executable retains
the diagnostic comparison mode and complete raw residual history and solution.

## Subsequent coupled energy arithmetic correction

The first restart80 complete flow run reached t_end0.3 with342 accepted steps
and zero rollback, but failed the unchanged normal single-step energy budget at
steps272/273. Per-cell70-digit reconstruction from saved fluxes, heating and
endpoint states reproduced both old split additions bitwise and localized the
defect to rounded state additions, rather than a change in the SSPRK2 source.

The radiation-on energy update now recomputes the fluid energy divergence and
combines it with the radiation RHS before the SSPRK2 state addition. Other
variables, CT and the radiation-off update are unchanged. There is no global
energy correction, changed source, new energy floor or relaxed validation gate.
`rt_coupled_energy_arithmetic_test` executes this scalar device helper on the
actual512-cell saved RHS arrays; the old split residual is reported without a
compiler-dependent failure requirement, while the fused arithmetic must pass against per-cell high/low reference
values generated with70-digit arithmetic. Saved-RHS replay does not substitute
for a fresh coupled trajectory and full acceptance campaign.

## Butcher accumulation trial after fixed-step failure

The first fused convex combination passed the342-step automatic trajectory but
failed the unchanged energy gate in a687-step fixed-cap diagnostic. All its
raw outputs remain separate. At the saved fixed-step failures, the centered
convex form also failed one original budget; retaining the first combined RHS
and using the equivalent SSPRK2 Butcher final expression reached the
correctly-rounded per-cell reference in the seven audited saved steps.

The trial keeps the rounded first-stage predictor and its same second-stage
EOS/RT/fluid evaluation. Only the radiation-on energy corrector becomes
`E0 + .5*dt*(RHS0 + RHS1)`. There is no global or cellwise energy correction.
Radiation-off, thermal-only, CT and other state components retain their paths.

`run()` owns a Kokkos View with one double per local RT node (including unused
non-center slots), allocated only for coupled radiation. It stays in the
default execution-space memory for the run lifetime; no host transfer is
introduced. Every retry invalidates its host version/attempt tag. Every first
stage overwrites every consumed center entry and marks the tag ready only
after its kernel fence. The corrector checks version, attempt and extent on
all ranks, then invalidates it after consumption. Restart constructs it empty;
it is auxiliary workspace, never part of physical state or checkpoint data.
The summary exposes its local allocation bytes and lifecycle.

The permanent arithmetic fixture v2 retains the prior two saved failures and
adds all seven violating/neighbor fixed-step states. Tests gate the production
Butcher result against the original signed budget and a1ulp per-cell bound
around the70-digit correctly-rounded oracle, exercise stale/version/attempt
and retry invalidation, and report historical split/convex/centered residuals
without requiring any old form to fail on a different compiler. Frozen-RHS
tests are not new trajectory acceptance.
