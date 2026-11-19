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

## C1 evidence and remaining physical acceptance

The original raw collection (74545 states, 666 temperatures, 5787 jets) and
nested-T31 new-only collection (25668 states, 217 temperatures, 1984 jets)
are complete. The actual composite lineage validator passed 16234 pins;
7771 consumed nodes retain separate original owner identities and bitwise
certificate bindings. The nested table is 64 by 127 with 7581 valid cells.
Cached replay of 22512 points passed, with maximum derivative budget ratio
0.9785981756. Independent whole-cell positivity and whole-edge C1 polynomial
checks passed. These are structural/preparation evidence, not physical acceptance.

The candidate SHA `9b8bb11ee2f51695daf9165995ed4d63aeca638a37321acfd17b788138ba17a5`
**failed fresh validation** at state2520 (Planck temperature derivative budget
ratio1.213781965136). The preserved interrupted collection contains 5040 points
in80 complete temperature groups plus its partial next group. It remains
`prototype_only`; neither this table nor a final accepted-SHA ledger exists.
If used to choose refinement, all5040 points become validation-informed and
must be replayed under their original identities. They cannot count as four
fresh samples per cell on a changed grid.

The fixed-T near-zero package freezes3594 coverage records on2343 cells:
1743 exact reused direct references plus675 new source states in404 temperature
groups. Parent independently checked the geometry, excluded quadtree regions,
coverage and original reference rows. All675 source states and strict direct
reference controls passed. Full interpolation replay failed21 points across16
T intervals:17 Planck and4 Rosseland temperature-derivative failures; both mean
and density-derivative gates passed. Maximum temperature-derivative budget
ratios are3.8040554 (Planck) and2.1495380 (Rosseland). The complete failure
set remains recorded. Diagnostic continuation did not waive any final gate.

The existing sources contain none of the42 exact same-rho temperature-endpoint
references needed to decompose these21 failures. An eight-state endpoint
package for four representative original anchors (184,359,492,528) is prepared
for a separately released direction diagnostic; it has not selected a final
refinement grid. The prior low-temperature local pilot is not evidence that
all16 intervals need T-only refinement. The flat third-source implementation
is explicitly limited to T refinement with the original rho axis retained;
a need for rho refinement requires separately reviewed geometry support.

| Area | Still required |
| --- | --- |
| C1 physical table | Complete targeted diagnostics, select bounded refinement from all failures, collect only genuinely new source states, assemble with honest separate source lineage, replay all prior failures and validation-informed points, then freeze genuinely fresh four-per-new-cell references. No failure becomes a physical mask. |
| Independent physical gates | Complete finite-cutoff tails for each actual raw source; direct source-seam and extrema/near-zero coverage, parent source holdouts and their independent acceptance remain separate. Whole-edge polynomial continuity does not replace direct source validation. |
| Identity | Bind final model/schema/protocol/table hashes, checked full inner scorer journals and an external accepted-table ledger. A partial/stopped/pilot report cannot become final pass through an outer envelope. A third raw source must retain its own original identity, keys and certificates. |
| C1 coupling | Actual thermal, flow and wave trajectories across rho/T knots and intersections, including extrema; temporal order, all-RHS material/query agreement, MPI rollback and cross-layout restart. |
| Formal inputs | Preserve original plan hashes; separately bind approved MMS/four short-control supplements and restore required raw audits. Freeze temporal caps from an authorized bounded preflight, then freeze final inputs and replay formally. |

Current preparation catalog contains1175 mandatory tasks (12CPU builds,
132native tests,17Python scripts and the remaining scientific campaign tasks).
The historical combined-preparation-r4 directory contains1170 tasks and is not
a final receipt. No final same-source native campaign has run.

For temporal caps,96 tokens remain:16 development ideal-Euler candidates and
80null entries (32ideal-MHD and48solar-EOS). Earlier control summaries report
final-step dt, which is not a trajectory maximum. Short-control approved
5e-5s/2.5e-5s overrides are separate. An authorized bounded baseline preflight
must record actual time-step history and physical endpoint on the bound final
source/data, derive caps from the documented rules, then replay the formal
references. Unbound template bundles cannot be used to run this pilot. Source,
binaries, actual wave/flow bindings, quiet-window and parent-ledger receipts
must be frozen before the final campaign.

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
