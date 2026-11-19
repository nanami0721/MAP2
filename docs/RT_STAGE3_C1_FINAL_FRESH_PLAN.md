# Final nested C1 random qualification: preparation only

The prepared plan is in
`build/rt-stage3-opacity-c1/final-fresh-plan-r3/PLAN_REPORT.json`; its exact
source input, execution recipe and deliberately unrecognized draft release
are adjacent. No new equilibrium, spectrum, spectral basis or native run was
executed. The input is not an accepted physical table or an execution release.

## Frozen sampling and exclusions

The original global execution plan SHA is
`933df6db013af914484fe57fdb0a5e21989e9f801ae90d5442909522fcc5dd21`.
The nested 64x127 input SHA is
`7ca49720cca9195f5b302dc717d9da9ba5581c684061e03b4f257a5b9306c91e`.

The planner follows the existing `qualify.py`/`qualify_batched.py` consumption
order: ascending T interval j, sample 0..3, one shared v draw, then ascending
eligible rho cell i with an independent u draw. The frozen fresh differences
from the old cached sampling are explicit: use
`Generator(PCG64(2026111801).jumped(1))`, and all four samples are random; there
is no forced midpoint. u/v are in (.05,.95). Coordinates use the original
`(1-u)*x[i]+u*x[i+1]` arithmetic and NumPy exponentiation. No rejection
resampling is allowed; a duplicate or exclusion conflict stops preparation.

The resulting 7581 valid child cells each have exactly four samples:
30324 distinct states, 504 distinct temperatures, 30828 uniform draws and
1008 order-2/order-4 spectral basis builds if the future collection is released.
The canonical point-record SHA is
`b3c906e88a93ea4f00c9ded6af06063f4d37b2a52b9779023e404c41099f2fab`.
A complete independent vector-draw replay checked every point's float.hex
coordinates, u/v, cell/sample IDs and final RNG state. Repeated generation is
identical. These are geometry/stream checks, not physical-source checks.

Both log-coordinate keys and physical float64 rho/T pairs have zero overlap
with all 74545 original training states, 25668 nested new training states,
22512 old cached reference points, 432 actual seam-probe states, 108 seam
centers and the 1024 parent holdouts. The parent holdout file remains unchanged,
SHA `c1a289537b5a2f550f75f752ef47989a026dae46182f94344ce7dc33222372ca`.
A separate synthetic copy with one conflicting point was correctly rejected;
it never replaced or edited the parent's holdout file.

## Cost and resource decision

The estimate uses all 666 completed original exact-T receipts, with SHA-pinned
receipt identities. For each planned T, the nearest existing T donates one
basis-preparation cost; EOS, response, spectral and raw-I/O costs are scaled
by the state's group size. No new spectral knot/basis construction is used
for this estimate. The exact frequency-point count is consequently unclaimed.

| Phase | Estimated seconds |
| --- | ---: |
| Basis preparation | 1589 |
| EOS | 1251 |
| Response | 652 |
| Spectral contraction | 1991 |
| Raw I/O and other | 1421 |
| Total | 6903 (1.92 hours) |

The planning range is 5178–12081 seconds (1.44–3.36 hours), rather than a
performance guarantee. The frozen original 7200-second cap remains recorded;
the upper estimate exceeds it. A parent-reviewed four-hour cap is a separate
technical budget proposal, not a release and not a change to physics or error
gates. No samples have been dropped. The proposed first review batch is four
exact-T groups / 252 states. Single-worker execution, 16 GB RSS, 8 GB incremental
output and the existing shared 32 GB accounting remain explicit proposals.

New source raw data are estimated at 2.86 GB (2.71 GB populations plus .147 GB
JSON). At r3 preparation, existing retained data under the shared data root
occupied about 8.07 GB; the projected source-only total was 10.93 GB. Future
cutoff/tail outputs and other new retained products are not included. The
existing collector guards its own output directory, not the shared total;
the parent must remeasure and monitor global storage before release.

## Real runner reuse and release boundary

`execution-recipe.json` names the unchanged `c1_collect_states.py`, its exact
input SHA, source paths, reference acceptance and thread settings. The input
uses `nodes=[]`: it requests only the frozen fresh source states, with no
nodal mixed-jet retraining. The collector already supports that empty-node
case. It still writes its legacy `all_raw_states_and_mixed_jets_complete...`
status; zero mixed nodes in this run cannot be read as interpolation, seam,
cutoff or production acceptance. Atomic per-T raw/population receipts,
all source/reference guards, bounded batches and explicit resume stay intact.
No RNG draws occur during collection or resume.

The draft authorization status is deliberately rejected by that collector.
Only a separate parent release may authorize it, after completed nested
training and mixed certification, all 22512 cached references passing on the
final nested table, and review of exact points, exclusions, cost and current
resource use. Four-T raw evidence must then pass independent parent review
before a separately pinned continuation. Do not run heavy source, tail or
native jobs concurrently. Any failed guard preserves raw/partial evidence;
there is no automatic resampling, numerical masking or budget extension.

The existing collector retains exact-source physical/EOS identities, chemical
and charge/moment residuals, constrained KKT responses at h=2e-5/1e-5,
order-2/order-4 spectra, both forcing packets, finite positive absorption,
UV envelope <=1e-3, means refinement <=1e-4 and derivative reference discrepancy
<=max(1e-5,.001*abs(Ddirect)). The final read-only table replay must independently
compare all 30324 point/cell/sample IDs: both means <=1e-3 relative and both
Fx/Fy <=.01*max(abs(Ddirect),.1) absolute error.

Base-band order convergence is not a cutoff check. Accepted separate finite
cutoff/tail evidence at the unchanged <=1e-4 budget, including photon-support
guards, must bind the relevant final fresh population/index/input keys and
have its own coverage/release recipe. The old training-node tail result is
not claimed to cover 30324 arbitrary fresh points. Targeted near-zero slopes,
true source seams, shared-C1 edge checks, parent holdouts and physical
knot-crossing trajectories remain separately mandatory.

## Read-only compatibility audit: required follow-up, no changes here

| Component | Current behavior and required adaptation |
| --- | --- |
| `offline_evidence.py` and its CLI | No hardcoded 5628/22512 or single raw-index field. The current v1 generation contract proves one snapshot/closure; arbitrary extra raw pins do not themselves prove the old/new node union. A strict composite branch must retain each source's honest generation and validate both immutable ledgers and node coverage. |
| `c1_evidence_manifest.py` lines 14, 28–32 | One generation-snapshot argument and one HDF `raw_input_sha256` comparison. A composite lineage input plus separate assembly receipt must replace the assumption of one source generation for a refined table, without relabelling old raw. |
| `c1_assemble_cached.py` lines 39–61 | One raw index/identity, every node certificate under that same identity, and four cached samples per current valid cell. It cannot consume only 1984 new certificates as if they cover all 7771 consumed nodes; old 22512 cached points must remain old cached replay, not be renamed as 30324 fresh points. |
| `offline-evidence-schema-v1.json` | Current historical full-tree/component-only branches remain valid. Composite lineage must separately record 5787 old + 1984 new node certificates, their source-local identities and an independently identified table assembly. |
| `final_qualification.py`, formal bindings and `scripts/opacity_reference.py` | No fixed 5628/22512 requirement or single raw-index field found. They bind final table/model/schema/protocol/ledger SHAs and dynamic HDF shapes. Final offline validation remains delegated to the evidence validator, so it must enforce the new composite coverage before final acceptance. |

The old raw collection is 74545 states/666 T/5787 jets; the nested new-only
collection is 25668 states/217 T/1984 jets. Their identities and state IDs stay
separate and immutable. A table assembly is a new operation with its own code,
input and output receipts; it is not permission to assign a new whole-tree
SHA or commit to the old component-only generation history.

Preparation failures are retained as r0/r1 logs: r0 incorrectly selected the
nested-plan SHA while checking the global plan; r1 tried the resume-session
`index.new_states` as a total. The planner now pins the actual global plan and
counts all completed group states (74545), preserving the historical resume
counter instead of changing it. Neither failure launched a source operation.
