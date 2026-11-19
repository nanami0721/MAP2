# Offline opacity evidence interface

Offline physical-data evidence uses
`solver/data/opacity/offline-evidence-schema-v1.json` and the coordinated
`solver/tools/rt_stage3/offline_evidence.py` validator. The native/coupled RT
campaign has a separate final-runtime source identity. Changing a pure RT
qualifier does not rewrite the source identity of previously generated data.

## Read-only commands

After complete raw collection, `c1_assemble_cached.py` takes the frozen raw
input, final raw-index SHA, original cached samples and their receipt, and the
accepted direct-reference receipt. Its required switches are shown by
`python3 solver/tools/opacity/c1_assemble_cached.py --help`. It performs no
equilibrium or spectral computation. It checks physical-model agreement and
requires exactly four unique sample IDs per eligible cell, unique coordinates
and full coverage (22,512 samples for the original grid). Outputs are:

- `<prefix>.json`: complete coverage, error maxima and every failed sample ID.
- `<prefix>.cached-errors.jsonl`: newly scored errors against the unchanged old
  direct references, explicitly labelled cached rather than fresh.
- `<prefix>.h5`: `prototype_only` forensic candidate even when screening fails.

The cached screen is insufficient for final acceptance. No fresh direct
reference or nested-refinement calculation starts merely because assembly ran.

`c1_frozen_points_reference.py --help` describes the separately released exact
point-reference job. It reads the parent's point file without resampling,
groups identical temperatures and reuses the accepted source contractions.
It requires an independent exact-runner/point-file authorization. It does not
score or adjust the candidate. Its raw JSONL/HDF and per-temperature receipts
remain separate from the parent's independently implemented integral/FD oracle.

The read-only aggregate command is:

```sh
python3 solver/tools/opacity/c1_evidence_manifest.py \
  --source-root /absolute/source/root \
  --data-bindings /absolute/data-bindings.json \
  --data-bindings-sha256 DATA_BINDINGS_SHA \
  --generation-snapshot /absolute/actual-components-snapshot.json \
  --generation-snapshot-sha256 ACTUAL_COMPONENTS_SNAPSHOT_SHA \
  --gate opacity_physical_sources /absolute/physical-envelope.json PHYSICAL_SHA \
  --gate opacity_spectral_cutoffs /absolute/spectral-envelope.json SPECTRAL_SHA \
  --gate opacity_global_values_derivatives /absolute/values-envelope.json VALUES_SHA \
  --gate opacity_mixed_jets_seams /absolute/mixed-envelope.json MIXED_SHA \
  --gate opacity_parent_holdout /absolute/parent-envelope.json PARENT_SHA \
  --output /absolute/new-offline-manifest.json
```

`data-bindings.json` has the five `path`/`sha256` objects `opacity_table`,
`eos_table`, `model_manifest`, `numerical_schema`, `mixed_protocol`. The manifest
contains their six identities, including both canonical model identity and
manifest byte SHA. Each gate envelope uses `map.opacity.offline_evidence.v1`.
A `pass` envelope is checked by the shared validator, including its historical
snapshot, complete transitive generator closure and mandatory nine core files,
all `required_data(root)` names, and nonempty validation/raw pins. Missing,
pending and failed gates cannot make the aggregate pass. Even five bound
passes do not modify the HDF metadata or the parent's accepted-SHA ledger.

## Actual generation provenance

`solver/data/opacity/c1-generation-source-snapshot-v1.json` records the actual
13 physical generator/EOS/reference component hashes and their original
sources: the global authorization, accepted direct reference, original
continuum freeze and frozen EOS HDF `source_files`. Current corresponding
files were checked against those recorded hashes. Its component paths use
`solver/` as their root; normalized envelope dependencies use the project root.

The first 16 temperature groups were generated while the already frozen
runner/certifier files were untracked; commit `7930a7b` followed that batch.
No complete RT-tree source hash was recorded then. The coordinated
`components_only_tree_unrecorded` mode must preserve that fact, with null
unrecorded generation fields and explicit pins of the original authorization
and component receipt. A later assembly receipt is never described as an
original complete-tree generation receipt. Later validator hashes belong in
`validation_dependencies`, not in historical `generator_dependencies`.

## Five independent evidence roles

| Gate | Actual evidence required |
| --- | --- |
| Physical sources | Frozen original sources, EOS/atomic/abundance/model identity, source controls and actual generation dependencies. |
| Spectral cutoffs | Per-state order-2/order-4 checks **and separate cutoff-extension evidence** under the frozen budget. A 24-state source pilot or Gray-transfer cutoff test alone is not full continuum-domain cutoff acceptance. |
| Global values/derivatives | Complete cached screen followed by separately frozen executor fresh tests; all failures retained. |
| Mixed jets/seams | Every consumed jet certificate, actual source-seam checks and independent whole-cell/whole-edge polynomial checks. |
| Parent holdout | Parent's exact independent point set and source references, plus the separately implemented integral/FD subset oracle. |

The original candidate already has known interpolation failures. Source and
mixed certification can continue to build reusable nested-grid evidence; that
does not turn the original candidate's values/derivatives gate into a pass.
