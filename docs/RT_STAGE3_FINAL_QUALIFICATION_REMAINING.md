# Stage 3 remaining acceptance work

Status 2026-11-19: active CPU implementation and qualification, not complete.
The user has approved shared C1 log-bicubic opacity and the limited MMS Qrad
amendment. No outstanding request to repeat those approvals is needed. The
physical model, domain, direct-spectrum/derivative budgets, dynamical energy
budgets and original non-Qrad transport gates remain fixed. Original failures
are retained as evidence; an amendment is not a retrospective pass.

## Evidence already available

- `c7a5f00`: independent EOS reference stabilization and accepted-T/energy
  check, now independently accepted by parent at unchanged pressure/EOS gates.
- `ad82079`: observable two-stage failures and fatal-ledger rollback. Immutable
  source `b470c43df0f1970287ba5736b975eff6bd1a10c619c599925b7c52c554d5d2a5`:
  Planck and Rosseland matrices each32/32 pass, with16 exact transient/control
  actual-field endpoint comparisons per mean. Original failed injection runs
  remain excluded from this pass.
- Short uniform controls:48 supplemental native runs isolate time error.
  The parent independently accepted physical dt5e-5s and reference dt2.5e-5s
  for four unchanged analytic Euler heated/cooled controls. All four spatial
  ladders decrease and the largest time difference is.6881677926963187of the
  unchanged25%budget. These pilot inputs have `radiation_audit=none`; final
  inputs must restore the frozen stage/moment outputs and get new hashes.
- Immutable c0 preconditioner source:429nonperformance Stage2 cases pass;
  36analytic MHD plane/diagonal runs pass their normal and wave validators.
  These establish development evidence, not final-source acceptance.
- `e3be4ac`: C1 online Hermite/query/loader, schema and corrupt/compatibility
  tests pass CPU D1V1 Debug+Release. Parent independently built a snapshot and
  ran11permanent tests. No physical C1 table has yet been accepted.
- The spatial sibling produced actual D1 N256/512/1024 supplementary fields
  on immutable fe332ac source. Parent independently reconstructed the fields;
  Qrad orders1.823812/1.955820 and Qface1.979930/1.989931 support the authorized
  asymptotic amendment. Final same-source replay is still required.

## Required work before a final candidate can be frozen

| Area | Still required |
| --- | --- |
| C1 mixed jets | Bounded9vertex direct-response pilot, both mixed chains and three steps, propagated uncertainty, one-sided support/source-branch tests, independent parent acceptance and actual resource estimate. |
| C1 global table | Parent-frozen grid, cost/refinement cap and protocol; unchanged full physical envelope; all eligible-cell value/derivative probes, extrema/near-zero searches, spectral errors, exact seams and parent holdouts. Numerical failures cannot become physical masks. |
| Identity | New model/schema/protocol/table hashes, external accepted-table ledger plus independent report. The old coarse bilinear table remains unqualified. |
| C1 coupling | Actual thermal, flow and wave trajectories across rho/T knots and intersections, including extrema; temporal order, all-RHS material/query agreement, MPI rollback and cross-layout restart. |
| Formal inputs | Preserve original frozen plan group hashes. Record approved MMS and four-short-control supplements separately, restore required raw audits and freeze new input receipts. |

## Final same-source/data/input/binary qualification

Once the physical C1 table is independently accepted, freeze one immutable
source, data, inputs and native binaries. Then run and retain the complete
frozen qualification, including:

- All12CPU Debug/Release legal D/V builds, permanent tests, radiation-off and
  legacy EOS/MHD/static-RT regressions. Earlier429case replay is not a final
  source receipt;45performance cases were explicitly excluded from it.
- Space/energy refinements with the approved limited MMS supplement; other
  I/J/F/Qabs/transport and actual dynamical energy gates remain unchanged.
- Six real-EOS thermal cases plus all smooth temporal and thermal-reference
  ladders, with Planck/Rosseland and accepted physical data where required.
- The72frozen plane-wave entries and12oblique entries. The48flow/shock base
  contracts expand to384resolution/on-off/reference inputs; include approved
  explicit-dt short-control supplements and qualified time references. Current
  64analytic Euler and four coarse-real-wave runs do not complete this matrix.
- MPI1/2/4, Pack1/2/4, batch1/3/8/24, empty ranks, fixed-step partition gates,
  cross-layout restarts and identity/corrupt/domain/two-stage failure cases.
- Five quiet timing repeats at identical physical endpoints after heavy table
  work stops, including accepted/rejected costs, communication, reductions,
  I/O and memory. Numerical success is separate from performance acceptance.

The parent independently recomputes mandatory direct spectra, transport,
thermal/temporal references and actual energy books, then owns acceptance,
merge, normal-entry build/run/restart, roadmap/source receipts and push.
The executor does not merge or push. GPU and domestic-platform acceptance
remain later roadmap stages.
