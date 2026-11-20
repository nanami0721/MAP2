# C1 candidate coupling qualification handoff — not production accepted

The requested extra candidate gates and independent six-case time-accuracy check
are complete. The table must **not** be promoted: three named original cumulative
energy gates remain failed. No sample, threshold, cumulative allowance or physical
state correction was introduced to make them pass.

## Candidate identities and scope

- Table: `1eab184170718ad0654ae043595c5fb320be5f589c20f15dc8413dd5fef579ec`.
- EOS: `14750da6e522b03bd94288c83240948582efd83258654d56219973c4da27eace`.
- Original source/96-case epoch remains e4db4ad...37e9, commit 1ce2e00; untouched.
- Isolated corrected solver SHA: `d3691533955d49fd72b8d4f45577ea30bc0b0072918762616b10be6d094eced0`.
- Corrected source snapshot is local `source/` and AMAX
  `/home/nanami/map-stage3-cpu-20261120/thermal-only-butcher-r2/source/`.
- Patch: `thermal-only-butcher-and-proof-protocol.patch`, SHA256
  `ab34443befab9468c5d752e21644005eaa4405d08746a4a96b3febe0328bb0d4`.
- Physical inputs are the exact 18 files originally independently released by
  parent recipe SHA `36d26a739e6fb3704c33d1cce90d62b0648dd57ad62c92c7a228f2e1bcb695cb`.
- All native table consumers still explicitly use qualification=1, no accepted
  production ledger. No merge, push or edits to the old frozen source were made.

## Results

| Check | Actual result |
|---|---|
| 12 actual knot/extremum trajectories | PASS: both means; thermal T, flow/Euler/MHD rho/T/joint, both CT, near-extremum T/Fy sign crossings |
| Independent chi/EOS reconstruction | PASS at unchanged 1e-12 chi and 1e-10 material-energy limits |
| 6 real-EOS thermal fixed-endpoint runs | All normal gates PASS, 20/40/80 steps per mean, physical endpoint 0.2 s |
| Independent thermal temporal order | PASS, Planck 2.0014573121 / 2.0009009440; Rosseland 2.0010047043 / 2.0015247717 |
| Independent reference refinement | Frozen RK4 4096/8192 steps; returned FP64 temperatures match; all six errors resolved under frozen floor |
| 18-case normal qualification | 15 PASS, three original cumulative FAIL retained |
| 12 corrected-source CPU configurations | All Debug/Release six D/V builds PASS, 158 native unit invocations PASS |
| Permanent Python catalog | 22 scripts PASS, including accepted/output/snap corruption controls |
| Actual MPI2 rank placement | 18/18 jobs observed post-exec on assigned individual physical cores; no quiet performance claim |
| Thermal MPI2 checkpoint → fresh MPI1 restart | PASS, complete U/B/RT/owner-face/cumulative-budget comparison max difference 0 |
| Thermal rank1 fault in stage0 and stage1 | PASS, all-rank unchanged accepted-state hashes; half-step control max difference 0 |
| Normal compare on shared old-source real MHD/Euler restart raw | PASS with complete fields and faces max difference 0; shared accepted 7/event 7 negative controls PASS per run |

The finest thermal L1 errors are 1.7937090888153762e-6 K (Planck) and
1.0537091839069035e-6 K (Rosseland). NumPy longdouble RK accumulation is explicitly
recorded with epsilon 1.0842021724855044e-19; transport/output arrays remain FP64.
A measured zero coarse/fine temperature difference is not a claim of exact ODE
integration or zero total reference error.

## Three unchanged cumulative failures

- `thermal-planck`: exact raw defect 0.009603060917333454, original L=0.001463542458929583.
- `thermal-rosseland`: 0.0025569819700264076, L=0.0019671930463825292.
- `near_extremum-planck`: 0.12182842793464903, L=0.037171962127719164.

Each has **all 64 accepted steps × all 16 cells**, predictor and final, independently
certified nearest-even from exact rational saved Q/units/dt. This includes the one
original-passing step in Rosseland and near-extremum Planck. Final storage bounds
apply only to individual failed steps; no storage allowance was added cumulatively.
`CUMULATIVE_CONSTRAINT_EVIDENCE.md` gives the conditional identity
`D = sum C*(RN(z)-z) + unit-conversion difference`, exact rational data and the
fixed-input incompatibility condition. These named failures remain production blockers.

## Isolated corrections and remaining publication defect

The old thermal-only implementation used the rounded-predictor convex form and
failed final nearest-even checks. The isolated correction uses the existing shared
Butcher predictor/corrector and run-local RHS0 workspace for both radiation modes.
Attempt invalidation/overwrites, rollback, final invalidation and restart-local
reconstruction are retained and tested. Non-energy thermal conservative/face
variables remain copied from the initial state. No global energy redistribution.

The independent checker fixes authenticate stage=-1 only with zero attempt and
an actual same-run output context, preserve strict stage0/1 RHS identities, expose
already validated output diagnostics, distinguish output block-owner schema from
ranked RHS schema, and recognize a clock snap only through configured next-event,
actual dt, committed matching version/cursor/identity/raw-state evidence. Inactive
velocity defaults are excluded from the D1V1 stationary guard.

A separate max_steps/mid-output collision is reproduced and unmodified in d369:
the same accepted radiation audit is refreshed twice. See
`MAX_STEPS_OUTPUT_DUPLICATE_REPRODUCTION.md`. Its original failure remains under
`thermal-workspace-lifecycle/`; the passing lifecycle supplement uses the normal
physical half endpoint under `thermal-workspace-lifecycle-r2/`.

## Local evidence

- `raw-evidence/thermal-only-every-step-exact-diagnosis.json`: every-step exact proof,
  original pass/fail statuses and exact cumulative numerator/denominator.
- `raw-evidence/independent-real-thermal-temporal-report.json`: six-case independent
  reference, native identity/raw pins, errors/orders/refinement/arithmetic.
- `raw-evidence/actual-trajectories-report.json`: actual same-node witnesses and
  authenticated RHS/output versions, chi/EOS checks.
- `raw-evidence/native-execution-summary.json`: all 18 original input pins, guarded
  execution reports and actual rank affinity.
- `receipts/`: all 12 builds/native units, 22-script Python catalog and normal
  compare compatibility/negative controls.
- Raw HDF5/JSONL, binary/build receipt, six time cases and lifecycle runs are
  unpacked in `raw-evidence/unpacked/thermal-only-butcher-r2/`.
- Three-failure archive SHA:
  `7dabb23b2ddb5db4c68f6ba5bfe240367ec6877fd01fb9275ab606d0529086d0`.
- Six-case/lifecycle archive SHA:
  `d2a34fa08fe88796bb6aa51bacea9fbf2383f09bd64137ba8d47cb595e03d07c`.

## Production promotion still missing

1. Resolve the three original cumulative gates under an explicitly reviewed
   compatible state/precision contract; current data cannot be relabeled as passed.
2. Parent independent acceptance of the isolated corrected source and its full
   final-source qualification epoch. Existing e4db 96-case/Flex evidence retains
   that source identity; it is not silently assigned to d369.
3. Final single-candidate binding of all remaining frozen global energy/transport,
   MPI/Pack/batch, restart/fault and other mandatory gates, plus five quiet timing
   repeats where required. This lane's concurrency timings are not quiet evidence.
4. Parent-controlled offline/bridge acceptance, complete external independent
   report and accepted-SHA production ledger, followed by the authorized normal
   mainline build/run/restart and release handoff. No ledger was created here.

The duplicate-publication bug is separately retained for source/release review.
All this lane's AMAX processes have finished; no reminder/automation was created.
