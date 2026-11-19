# Final same-source campaign driver

`solver/tools/rt_stage3/final_qualification.py` provides preparation, bounded
execution and evidence checking. Preparation is not a qualification result.
It currently enumerates1162mandatory tasks from the unchanged frozen plan and
approved supplements:

| Requirement | Mandatory tasks |
| --- | ---: |
| CPU Debug/Release, all six legal D/V targets |12builds |
| Eleven native permanent tests per build |132 |
| EOS/reference/completeness/offline-identity Python controls |4 |
| Original static transport plus actual D1 N256/512/1024 supplement |39 |
| Physical-energy refinements |12 |
| Ideal thermal and real-EOS thermal runs |12+6 |
| Plane and oblique waves |72+12 |
| Flows/shocks, four grids and on/off controls |384 |
| Time-refined references for all96flow/on-off ladders |96 |
| Four approved short controls, four grids, two fixed steps |32 |
| All six D/V × MPI1/2/4 × Pack1/2/4 × batch1/3/8/24 |216layout suites |
| Two target restart layouts for all six D/V |12suites |
| Observable development-derived failure/control cases, both means |64 |
| Additional representative original failure-contract obligations |21 |
| Legacy EOS/MHD/static-RT/radiation-off suites |4 |
| Two performance cases, five distinct repeats each |10 |
| Scientific aggregate and independent acceptance gates |22 |

The64development-derived fault entries alone are insufficient. The additional
21representative suites cover the other five D/V configurations, rank0 at both
stages, actual MHD B corruption, nine checkpoint/data identities, schema3/4
radiation-off semantics and an actual stage2 timestep rejection retaining MC.
Every original obligation maps to required actual task IDs in the bundle and
completeness report; a missing obligation remains failed regardless of count.
This is a representative mapping, not a fault-type×rank×stage×D/V product.

The1D1V partition suite has no transverse field or velocity. Its MHD entry is
longitudinal with constant Bnormal and verifies only interface/partition
behavior. Transverse fast-wave and substantive CT coverage resides in1D2V,
1D3V and higher dimensions, requiring both CT methods there.

The216partition entries are layout suites, each requiring the frozen case
families, not an assertion that216individual native calls are sufficient.
The remaining abstract suite commands and exact native-case expansion must be
bound and frozen before execution. In particular, a report cannot omit a
family and still satisfy a layout. A prepared catalog with unbound entries
returns `incomplete_or_failed` and a nonzero exit.

## Preparation and binding

Use `prepare --source-root SNAPSHOT --plan PLAN --thermal-plan THERMAL
--out BUNDLE`. The12builds and permanent tests have explicit normal commands;
all data-dependent/native scientific tasks start unbound. `--bindings FILE`
provides task command arrays, output/receipt paths, input pins and reports.
Bindings cannot change mandatory IDs, numerical contracts or remove tasks.
Every command must pin a finite positive `timeout_seconds`. Native cases also
need a normal `scripts/validate` or `scripts/validate-rt` command with
`role=validate`; a successful launcher alone is insufficient.

A binding contains `tasks`, `physical_data` and `quiet_window`. Each task can
bind `commands`, `artifacts`, `input`, `run_summary`, `launch_receipt`,
`build_receipt`, `gate_report`, `raw_receipts`, `raw_receipt_paths` and `environment`. Input and frozen-reference
receipt pins have `{path,sha256}`. Newly generated raw output paths/directories
use `raw_receipt_paths`; their actual hashes are captured after execution and
rechecked later, rather than inventing hashes before files exist. `commands` contain argv strings, expected
exit, role and timeout; no shell expansion is used. Abstract numerical suites
must produce a successful source-tagged report and hashed raw receipts.
Partition/restart reports additionally bind their exact layout/schema/coverage.
The report adapters for those suites remain explicit final-preparation work;
placeholder strings or an old development pass cannot supply them.

`physical_data` pins exactly the EOS table, opacity table, model manifest,
numerical schema, mixed protocol, accepted-table ledger and independent report.
The model identity uses the established canonical JSON hash; the manifest's
exact file SHA is checked separately. C1 metadata must agree with the model,
schema/protocol and EOS pins, and the external ledger must pin the same table
and independent report. Final execution refuses missing or unaccepted data.

All authored solver files, generated-data SHA identities, entrypoint and
validation scripts are frozen. Generate the final bundle after all source and
validator commits are complete; changing a script invalidates its preparation.

## Execution and completeness

`run --bundle BUNDLE --out EVIDENCE [--only TASK_IDS...]` executes the selected
already-frozen tasks in order. Each attempt gets an immutable record and log;
an existing record is never overwritten. Timeouts terminate the command's
process group, retain output and record failure. A timeout can never count as
an expected negative exit. New evidence requires a fresh directory.

`check --bundle BUNDLE --out EVIDENCE --report REPORT` checks the exact required
ID set, actual commands/exits/timeouts, source/build/native binary/input
identities and hashes of every native output shard. It re-reads actual native
identities and numerical reports instead of trusting retained pass strings.
Distinct mandatory runs cannot reuse one output directory. Five distinct
performance outputs must use identical input, identical physical endpoint,
required timers/counters/memory, no stage audit/rollback hashing, and no overlap
with other campaign tasks. A frozen quiet-window receipt and process snapshots
are retained for review; snapshots do not automatically prove every unrelated
system process was idle. Parent independent acceptance remains mandatory.

## Approved short-control preparation

`write_short_control_inputs.py --plan PLAN --out FRESH_DIR` creates32inputs,
all with `radiation_audit=stages`, physical dt5e-5s or2.5e-5s and unchanged
physical parameters. The input receipt is a new freeze candidate. The existing
pilot files had no RHS output; they remain evidence of time resolution and
are not reused as formal execution records. All32new configurations were
compared with the corresponding retained pilot inputs: only the audit mode
changes semantically; numerical serialization is separately identified.

## Synthetic C1 integration fixture

`c1_entrypoint_test.py --source-root SNAPSHOT --out FRESH_DIR --eos-table EOS`
creates clearly named synthetic exact-polynomial table/model/ledger fixtures,
then uses normal native entrypoints for both means, MPI2 baseline, MPI4 restart
with empty ranks, table/model/ledger corruption and checkpoint mean mismatch.
No synthetic ledger grants physical opacity acceptance. Every actual RHS chi
is reconstructed from raw rho/T using the independent coefficient reader.
The fixture includes same-node trajectories across density and temperature
knots and their intersection. `--audit-existing` rechecks retained raw evidence
without launching the native solver again.

## Offline data source provenance

The five physical opacity gates use `map.opacity.offline_evidence.v1`, separately
from the final online runtime source. The envelope preserves the actual
generation commit/source SHA and its original provenance receipt. It verifies
table/EOS/model canonical and byte/schema/protocol identities, the complete
local transitive generator import closure (including continuum, source parsers,
spectral preparation, direct/batched responses, equilibrium/KKT and partition
code), all frozen original EOS bundles/raw source inventories, independent
checker/environment receipts and scored raw evidence. Every corresponding
current generator file must still have the recorded bytes. Changed runtime
qualification scripts alone do not cause source integrals to be regenerated;
changed relevant dependencies invalidate this envelope and require reviewed
recomputation. No report is relabeled with a later online source SHA. Native
builds, runs, coupled references and the final acceptance gate still require
one exact final runtime source.
