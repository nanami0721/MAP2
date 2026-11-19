# Final CPU campaign binding procedure

This is preparation, not a numerical or physical-opacity acceptance report.
The original plans, gates and retained failures remain authoritative. The
parent owns independent acceptance, merge and push. Do not run the formal
matrix or performance repeats while the source qualification work is active.

## Preparation tools

- `formal_bindings_templates.py prepare` expands the frozen qualification and
  thermal plans into concrete native/suite inputs and command recipes. Inputs
  containing `__TOKENS__` are templates and must never be executed.
- `materialize --suite-bindings FILE` may be repeated for reviewed spatial,
  legacy, coupled, wave/flow and physical-knot adapters. It substitutes explicit
  values, hashes the resulting inputs and retains external receipt identities.
  Unknown or duplicate external IDs, stale source expectations, unresolved
  external tokens and changed pinned bytes are errors. Existing output roots
  are preserved; use a new destination for each preparation.
- `final_qualification.py prepare` combines those bindings with the mandatory
  build/test catalog. `verify_bundle(..., require_bound=True)` is the execution
  boundary: every task must be bound, production data must be accepted and all
  native input/command templates must be resolved. A count of prepared recipes
  is never qualification.

## Freeze order after physical data acceptance

1. Freeze the actual C1 table, EOS, canonical model identity, model-file hash,
   numerical schema, mixed protocol, independent report and external accepted
   ledger. Preserve original generator snapshots and historical component-only
   provenance. Do not assign the final runtime source to older generation.
2. Freeze one complete runtime source. Regenerate source-dependent spatial and
   legacy commands using its exact SHA. Rebuild all twelve CPU targets from
   that source. The previously reviewed helper runs remain development evidence.
3. Fill the explicit data/report/ledger and time-reference-cap values. The
   physical-data bindings JSON used by the offline CLI is the flat dictionary
   of named `{path, sha256}` pins, matching the final bundle's `physical_data`.
   All locators are actual absolute paths. No future output is given an
   invented hash. Time-reference caps require their actual measured reference
   basis; never replace these tokens with a guessed common step.
4. Materialize native and suite inputs. Generate a preliminary source-checked
   bundle to pass to `wave_flow_campaign.py commands`, with `--final-bundle`
   naming the fixed final bundle path. Its selected native input hashes must
   refer to these actual materialized inputs. Commands generated from a
   structural seed retain `template_only=true` and are rejected by materialize.
5. Select and freeze physical-knot controls against the actual accepted C1
   axes/table, including the actual Fy extrema and same-node crossings. The
   development fixture is not eligible. Obtain the recipe approval required
   by that adapter; then generate its final bindings.
6. Materialize again into a fresh destination, supplying the first materialized
   `bindings.json` as one `--suite-bindings` file, then the newly completed gate
   adapters (including the parent's independent-acceptance binding). This
   preserves the concrete native/suite input paths and hashes already inspected
   by the gate adapters. Do not also supply duplicate adapter IDs from the
   first pass. Generate the final campaign bundle at the fixed path. Recheck
   input paths/hashes in every adapter against that bundle before executing. Any source/input/data change
   invalidates the affected freeze; regenerate the affected bindings honestly.

## Gate responsibilities

`coupled_aggregate.py commands` supplies six gates: ideal/real thermal,
partition, restart, failure and performance. Ideal non-equilibrium temporal
errors must exceed four times the larger of the reference refinement and
1e-12 K; both measured orders must be finite and at least 1.8. An unresolved
ladder fails. Equilibrium temperature errors are informational; its original
absolute radiation/energy checks and all normal validators remain mandatory.

Five offline opacity recipes call the read-only `offline_evidence.py` CLI.
Each freezes the data-bindings file and original gate-envelope hashes, then
calls the existing closure/provenance validator. This performs no spectral
recomputation, table generation or production acceptance. The original offline
envelope remains the gate report; the CLI does not rewrite its generation.

The two performance inputs retain their frozen geometry, endpoints, EOS and
CT choices, with periodic axes/material radiation boundaries and mode 1,
amplitude .01. All five repeats per case require normal numerical validation,
zero rejected attempts, distinct outputs, identical input hashes and actual
positive periodic-operator/RHS/material call counters. Rank-max inclusive
transport diagnostics overlap and must not be summed. The two cases differ
in physics and normalization; their timings do not isolate EOS overhead.
Run these repeats only after heavy table and qualification work stops.

## Evidence integrity

Partition/restart suites reconstruct actual U, cell and owner-face B, accepted
radiation fields and angular intensities; compare finite matching shapes,
unique owner IDs and complete budget key sets. Restart additionally requires
schema 5, a strictly interior checkpoint, actual new accepted steps and the
requested runtime layout. Batch is pinned by the actual input SHA; runtime
metadata has no separate batch field, and reports say so.

The half-step failure control is not an injected rejection: it expects zero
rollback proofs. One actual injected rejection requires four all-rank proofs;
nine persistent rejections require 36. Endpoint comparisons to the half-step
controls, typed errors, actual corrupted material and immutable accepted
state/clock/budget proofs remain mandatory. Old failures are not relabelled.
