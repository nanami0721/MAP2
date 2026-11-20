# Separate max_steps/output duplicate-publication defect

Actual reproduction: AMAX `thermal-only-butcher-r2/thermal-workspace-lifecycle/`.
The full thermal case passes; prefix input adds max_steps=10 while output_times
includes the same step's physical midpoint `.001` (solver time), with t_end=.002.
At accepted step 10 the configured output is published successfully; the subsequent
prefix snapshot tries to publish the same accepted radiation audit again. Native
MPI exit 2 and `radiation RHS audit already exists` are retained. The failed prefix
has no successful-run summary and is not counted as a passed lifecycle test.

The actual call chain is `solver/src/nd/driver.hpp` configured-event block
(lines 449-453) calling `radiation->refresh_output(r.step)` and `publish(event)`,
followed by the max_steps prefix block (lines 456-460) calling refresh_output for
the same step and `publish(-1)`. `radiation.hpp::refresh_output` calls
`write_audit(rhs,true)`, whose exclusive publication rejects the already present
`radiation_accepted/state_10` audit. Those publication blocks are unchanged from
baseline 1ce2e00; the actual failed reproduction is on d369.

The separate `thermal-workspace-lifecycle-r2` protocol uses the normal physical
half endpoint t_end=.001, then checkpoint continuation to .002. This tests the
same thermal workspace lifecycle without max_steps. It does not replace or alter
any of the three named cumulative-failure inputs or the approved 18-case matrix.
The duplicate-publication defect remains unmodified in d369 and must be tracked
separately from energy rounding, restart-workspace and production acceptance.
