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
