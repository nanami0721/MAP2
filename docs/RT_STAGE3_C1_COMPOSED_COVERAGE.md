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
  `selected_on_table` pin. Those coordinates are frozen against failed0ee
  and remain unexecuted; this is an archived profile.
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

## Complete30324-informed adaptive54 profile

The archived0ee/T16 profile above remains `T16_prefix5040_v1` (the default).
It is a failed historical candidate; its frozen4032 input cannot be rebound.
The narrow new profile is `adaptive54_full30324_v1`, candidate epoch
`adaptive54-full30324-v1`, feedback epoch
`full30324-complete-validation-informed-99c72f4c-v1`.

The flat assembler and strict composite validator accept exactly one additional
named owner, `adaptive54_new_refinement`, after `old`, `new`, `new_refinement`.
All three prior descriptors, raw local IDs, original certificates and actual
serialized old jet bits must remain unchanged. `grid.adaptive_input` pins the
fourth full source; `grid.refined_input` still pins the historical T16 source.
The union receipt adds `adaptive54_new_refinement_states`; lineage and source
carry the exact candidate/feedback epoch. The fourth layer must retain the
reviewed midpoint arithmetic and explicit previous-node/cell mappings. Every stage retains
its previous axes/mask and exact consumed-node set; every new source owns only
new consumed coordinates. A prior two/three-source path remains valid.

The existing array/publisher entrypoints work for either three or four sources:
`assemble_flat_arrays(prior_lineage_pin, prior_assembly_pin, new_source)` and
`publish_flat_prototype(..., output_prefix)`. These require **complete actual**
raw collection and all certificates; a first7T source cannot be published.
Publication still means `prototype_only`, with no accuracy or physical gate
acceptance. The interval93 diagnostic828 input has a different namespace and
identity, is rejected as a production owner, and must be recomputed in the
full43697 production source.

The adaptive composed manifest uses the same format/fields and explicitly adds:

- `profile: adaptive54_full30324_v1`;
- source IDs `original_frozen_30324` and `new_supplement_17324`;
- `original_feedback_report`: the immutable parent full30324 failed0ee audit
  SHA93320322..., replacing the prefix-only journal for this profile;
- all four exact `training_inputs` and the actual final `training_lineage`;
- a new `feedback_epoch`, with `complete_original_flow_used_for_refinement=true`,
  `candidate_epoch` and `feedback_epoch` as above,
  `original_feedback_report_sha256`, a complete original source pin in
  `original_source_at_candidate_freeze` (SHA99c72f4c...), and the reviewed
  `geometry` pin (SHAd4cb8bce...).

The fourth production input is fixed at SHA03bf9cfb...,43697 states/3377 nodes.
The reviewed geometry is64x197 with11912 valid cells. Four slots per cell require
47648 immutable references:30324 `validation_informed` and17324 `new_supplement`.
There are no `existing_frozen_not_yet_scored` original points in this epoch.
A future supplement must be separately frozen on the actual candidate and
collected under its own authorization; this code does not draw it.

`protected_parent_points` continues to protect every original1024 coordinate,
including the18 exposed points. `additional_protected_parent_point_sets` can
pin later parent replacement-point files for exclusion. The composed random
profile does not certify blind status or replace the independent parent gate.
The original17 complete/18 consumed ledger remains preserved; a new parent
holdout composition and its independent execution require their separate
reviewed mapping/receipts. This extension supplies no unseen-point claim.

The adaptive54 profile now requires `adaptive_parent_points`,
`parent_replacement_points`, and `parent_exposure_receipt` pins. These bind
exactly 1006 original unexposed points plus 18 replacements: the 17 completed
prior-candidate IDs and the conservatively consumed inflight ID 567. The old
1024 plan and stopped evidence remain immutable. Replacement points retain
physical cell, temperature, stratum and independent32 flag, with new protected
IDs 1024–1041 and fresh density coordinates. Logical and physical overlap with
the composed random source is rejected. `mapped_parent` uses the narrow
`adaptive54_full30324_v1` profile to bind this composed protected plan; the
historical mapped-parent profile keeps its original contract. Collector-local
IDs remain dense 0–1023 and `protected_point_id` retains the protected ID.
