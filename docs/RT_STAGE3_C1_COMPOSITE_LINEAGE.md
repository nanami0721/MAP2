# Composite C1 lineage contract

The refined table is an assembly of two immutable collections: 74545 old
states / 5787 nodal certificates and 25668 new-only states / 1984 certificates.
The 7771 consumed-node union supports 7581 valid child cells; 357 unused nodes
remain status 0. This contract is a read-only integrity check. It neither
runs physical sources nor replaces direct, targeted, cutoff, parent or coupled
qualification. All original numerical and physical gates remain unchanged.

The offline v1 envelope now additionally accepts
`generation.identity_scope="composite_lineage_v1"`, with `lineage_receipt`
and `assembly_receipt` path/SHA pins. It must not claim a single historical
commit or source-tree SHA. Legacy single-source full-tree and component-only
branches retain their existing meaning and tests.

## Preassembly lineage

`map.opacity.composite_lineage.v1` contains:

- `sources.old` and `.new`, each with actual `input`, `index`, `authorization`,
  `reference_acceptance` and `generation` records. The old descriptor preserves
  its actual `component_snapshot`. The new authorization's contemporaneous
  component pins prove its own bytes. Both actual collections have
  `components_only_tree_unrecorded`, with null commit and whole-tree SHA.
  These are distinct original raw identities even where helper bytes match.
- `continuation_authorization` records the real parent continuation receipt
  when more than the initial review batch was collected. It must name the
  correct initial authorization SHA. The old collector did not include this
  pin in `raw.identity`; the lineage explicitly supplements that evidence and
  never rewrites the historical identity.
- `grid.original_input` and `.nested_input` are the source inputs above.
- `node_provenance` pins JSONL rows of
  `target:{i,j,key}`, `owner:"old"|"new"`,
  `original:{i,j,state_id}`, `certificate:{path,sha256}`. Original source-local
  coordinates and IDs are preserved; target coordinates identify the nested
  position. Each consumed target node has exactly one owner.
- `cached_references` pins the old `samples` and `receipt`. Its original
  parent-cell/sample IDs, physical source identity, reference acceptance,
  completeness and disjointness from both training collections are checked.
  Old cached interpolation errors are not reused as final errors.
- `union_training`, `owner_counts` and `consumed_nodes` state derived counts;
  labels alone are never evidence of their correctness.

The preassembly file deliberately contains no final table hash. Its SHA can
therefore appear in the table metadata without a circular dependency.

## Table and independent assembly receipt

The HDF metadata keeps `qualification_status="prototype_only"`, and records
`composite_lineage_sha256` and `node_provenance_manifest_sha256`, alongside
unchanged physical/model/schema/protocol identities. Actual axes, masks,
status and jets must agree with the lineage. Unused nodes cannot be presented
as certified or carry nonzero jets.

`map.opacity.composite_assembly.v1` separately pins the preassembly `lineage`,
output `table`, actual historical `assembly_code` and an `assembly_source` descriptor.
Historical assembly file locators can remain in their immutable archive; same-byte
locator overrides are allowed. They are not required to be inside the final
runtime checkout. The current assembler records `identity_scope="assembly_code_and_components"`,
explicit code/component byte pins and null whole-tree/commit fields. This is
honest evidence of this new assembly operation; it does not re-sign either
old raw collection or imply that the final online runtime source generated it.

## Strict validation

`composite_lineage.py` is called by the existing offline validator/CLI and the
manifest builder. It checks both source input/index/auth/reference identities,
all exact-T group receipts, raw and population hashes, local IDs, solved flags,
finite populations and exact complete state-key coverage. It uses completed
group counts, not the collector's resume-session `new_states` counter. New-only
and old state keys must be disjoint. Actual EOS bytes and identities, source
inventory, microphysics bundle, protocol and transitive physical helper bytes
must agree for both sources.

Original rho/T node bits must survive exactly. Every nested child must stay
inside its declared original parent and inherit its physical mask/reason.
The old/new nodal sets must equal the consumed-node union. Every assembled
float64 jet must be bitwise identical to the pinned original certificate.
Old certificate hashes and source-local identities are additionally tied back
to the already frozen nested input's `reused_nodes` records; changing a
non-jet certificate field cannot silently mint a new original certificate.
The frozen read-only mixed certifier then reconstructs both chains and their
uncertainties from actual raw references, using the nested incident-cell
widths and budgets. A stored `certified=true` or a reused-node claim cannot
waive that calculation. Original certificate uncertainty is cross-checked
against the reconstruction. This is numerical postprocessing, with no new
EOS or spectral calculations.

A real HDF carrying composite/provenance/old-index metadata is rejected by
single-generation envelope and manifest paths. Missing sources, overlapping
keys, omitted batches or certificates, incorrect continuation ownership,
retagged historical identities, modified axes/masks/jet bytes, fabricated
unused status and false cached coverage all fail.

## Manifest interface and final scoring

The existing `--generation-snapshot` / SHA interface remains for genuinely
single-source tables. Composite input instead requires all four arguments:
`--composite-lineage`, `--composite-lineage-sha256`, `--assembly-receipt`,
`--assembly-receipt-sha256`. Mixing the interfaces is rejected. Every supplied
composite gate envelope must use the same complete lineage/assembly pair.
Pending or failed gates remain incomplete; this wrapper cannot manufacture
an acceptance ledger.

The original cached replay remains 22512 points on 5628 original parents.
The executor's separate fresh stream remains 30324 points on 7581 nested
children. Parent holdouts and near-zero/true-source seam/physical knot
trajectories remain separately mandatory. Direct reference errors, cutoff
coverage and final runtime qualification are not inferred from a successful
composite-lineage check. Freeze and validate those actual scored reports
before any production acceptance or final CPU campaign.

Synthetic negative tests cover coherent re-pinning of a changed nested mask
or removed original knot, matching HDF plus a falsified `certified=true` jet,
missing/duplicate/wrong-owner nodes, missing source batches, stale uncertainty,
wrong/missing continuation, wrong cached coverage, history replacement,
HDF corruption and attempts to use only a single raw lineage. They do not
claim physical opacity qualification.

## One additional flat refinement source

The structural validator also permits exactly `old`, `new` (the unchanged
T31 source), and `new_refinement`. This extension supports T-only refinement:
the rho axis remains bitwise equal to the original axis. A direction gate
requiring rho refinement needs a separately reviewed geometry extension; it
cannot silently use this validator. This prepares a possible refinement; it
chooses no intervals and creates no physical states. Four sources or recursive
source descriptors are rejected. The prior two sources must equal their
original descriptors in pinned `prior_lineage`; `prior_assembly` must bind that
lineage and the actual prior HDF. Prior node proofs, cached-reference pins,
original grid pins, source-local IDs, certificate hashes, and actual prior HDF
jet bits remain unchanged. The former two sources never become one synthetic
historical generation snapshot.

`grid.nested_input` continues to name the T31 input; `grid.refined_input` names
the third source's complete target geometry. Its `reused_nodes` contains the
previous consumed node union, adds an explicit `owner`, maps `i,j` to the new
target grid, and preserves each source's `original_i`, `original_j`,
`original_base_state_id`, identity and certificate. Only newly consumed nodes
belong to `new_refinement`. All three raw state sets must be disjoint. The
union receipt adds `new_refinement_states` and
`all_source_pairwise_overlap=0`. Both earlier T axes remain bitwise present;
physical cells retain the original parent mask/reasons. Every source's raw
mixed chains are checked against the actual final incident-cell budgets.

This code path has synthetic positive and negative coverage only. Actual
refinement geometry, source release, final table, fresh coverage composition,
parent holdouts and physical acceptance remain separately pending. The T31
candidate failed fresh interpolation; successful structural provenance does
not change that result.
