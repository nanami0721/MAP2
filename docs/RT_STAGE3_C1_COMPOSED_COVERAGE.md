# C1 composed coverage and mapped references

`c1_composed_qualification_replay.py` performs read-only source validation and
actual table queries. It never draws the4032 supplement points or runs EOS,
spectra, KKT solves, or native cases. Source inputs and full raw point objects
remain immutable; `(target_cell,slot,source_id,source_state_id,key)` is separate
coverage metadata. A changed grid does not justify changing old source IDs or
point fields.

## Composed random coverage

A `map.opacity.composed_random_coverage.v1` manifest pins:

- `table`, final `geometry` (`logrho`, `logT`, `valid_cell`),
  `coverage_entries` JSONL, and exactly two `sources` descriptors.
- `original_frozen_30324`: original input SHA870016..., all30324 original
  points and504 complete T groups under their original authorization/identity.
- `new_supplement_4032`: separately frozen4032-point input with format
  `map.opacity.composed_random_supplement_input.v1`, final geometry and
  `selected_on_table` pin. These coordinates have not yet been drawn.
- `original_feedback_journal`: exact preserved5040-point journal SHA8cc42b....
  `feedback_epoch` pins a `map.opacity.candidate_feedback_epoch.v1` receipt
  with status `parent_frozen_candidate_feedback`, actual `table` pin,
  original input/journal SHAs, `complete_original_flow_used_for_refinement=false`,
  and the preserved80-group stopped source snapshot in
  `original_source_at_candidate_freeze`.
- `training_lineage` pins the actual final table's flat three-source lineage;
  `training_inputs` must equal those three original input pins.
  `protected_parent_points` pins the unchanged parent1024-point plan.

Each source descriptor has `id`, `input`, `index`, `authorization`,
`reference_acceptance`, `continuation_receipts` and optionally an explicit
`raw_directory` locator. The final index must be complete. Raw identity,
full exact keys, local IDs, receipt/population hashes, solved/nonnegative finite
populations, generator closure, EOS/protocol/microphysics/source inventory,
and the existing `reference_controls` are checked. Same-SHA copied locators
are permitted; copied source bytes never receive a new generation identity.

Coverage JSONL has one row per logical slot with `target_cell`, `slot`,
`source_id`, `source_state_id`, `key`, and `reference_role`. Final8589 valid
cells require exactly34356 entries, four unique slots each, with no duplicate
source point or exact coordinates and no training/auxiliary/parent overlap.
Roles at candidate freeze are5040 `validation_informed`,25284
`existing_frozen_not_yet_scored`, and4032 `new_supplement`. The role names do
not claim references remain unseen after this scoring run. If the complete
original stream informs another refinement, it becomes validation-informed;
this fixed epoch/geometry contract must be replaced rather than reused.

## Original targeted and parent points on a new grid

A `map.opacity.mapped_reference_coverage.v1` manifest has `point_family`,
`table`, original `protected_input`, one full `source` descriptor, and
`coverage_entries` JSONL. Entries contain `protected_id`, the unchanged full
`protected_point`, `source_id`, `source_state_id`, `key`, canonical actual
`target_cell`, and `reference_role`. They have no random-coverage slot.

`mapped_targeted` locks the original675 input and its actual final raw index;
all points are `validation_informed_targeted`. `mapped_parent` locks the
unchanged1024-point parent plan; all points are
`independent_parent_holdout`. An explicitly frozen mapping may bridge parent
protected IDs to source-local IDs, but physical coordinates/keys and each raw
source point remain unchanged. Final-cell lookup is canonical at knots;
old-axis equality is neither required nor forged.

Parent mode additionally requires `parent32_report`, `parent32_release` and
`parent32_checker` pins. It consumes the existing
`review_c1_fresh_integrals.py` REPORT/point schema:32 selected original IDs,
each with nine independent order6 integrations at the original center and
h=2e-4/1e-4 rho/T offsets. It recomputes FD arithmetic, original budgets,
parent saved-query errors from the parent's original quantities, actual new
table queries, and independent order6/direct controlled order4 agreement.
There is no invented independent order4 or quadrature-change array.

The scalar mean tolerance remains1e-3, table derivative budget remains
`.01*max(abs(D),.1)`, independent spectral agreement remains1e-4, and independent
FD/direct agreement remains`.001*max(abs(D),.1)`. Roundoff comparison between
different table coefficient representations applies only to saved original
query values; every actual query independently passes the unchanged gates.
Missing/partial32 evidence blocks the final parent gate.

## Commands and final entry

Use the same command with family `composed_random`, `mapped_targeted`, or
`mapped_parent`:

```sh
MAP_DEPENDENCY_ROOT=/path/to/dependencies python3 solver/tools/opacity/c1_composed_qualification_replay.py \
  --family composed_random \
  --coverage-manifest FROZEN_MANIFEST --coverage-manifest-sha256 EXACT_SHA \
  --table FINAL_HDF --table-sha256 EXACT_TABLE_SHA --out NEW_IMMUTABLE_OUTPUT
```

This is an interface example, not a released source/native command. Reports
contain full actual-query journals, failures, provenance/source sets, and
checker/helper pins. Integrity/reference failure exits1; interpolation failure
exits2 while retaining all failed points. No subset can produce a full report.

Final offline records use contract `composed_random_v1` with outer role
`random`, `mapped_targeted_v1` with role `targeted`, and `mapped_parent_v1`
with role `parent`. Each record pins `table`, `coverage_manifest`, and `report`.
The manifest, accepted-ledger consumer and final gate paths revalidate the
actual source data/query arithmetic, and return every consumed source-index
SHA to cutoff closure. A historical failed or partial report cannot be wrapped
into a final pass. Physical source/cutoff/mixed/seam/coupled gates and the
external parent acceptance ledger remain separately required.
