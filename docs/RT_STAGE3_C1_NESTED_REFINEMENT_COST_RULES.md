# Nested C1 refinement: preflight and cost rules

This is a planning rule, not authorization to generate a refined table. The
original 64×96 collection continues under its existing freeze. Its cached
interpolation failures remain failures under the original budgets.

## Select intervals from the complete cached screen

Use the complete immutable 22,512-point error file, with its hash and the
original physical mask. For either mean, a failed density derivative adds
that sample's original density interval to the candidate split set; a failed
temperature derivative adds its temperature interval. A mean-only failure
adds both intervals. Deduplicate interval indices. Record separate reasons,
counts and the cells introduced by the tensor cross-product. This deterministic
first proposal does not establish that the refined grid passes.

Retain all original float64 coordinates without recalculating a linspace.
Insert `(lower + upper) / 2` only in selected intervals, checking strict order
and exact old-coordinate containment. Splitting every interval once gives
127×191 nodes, not 128×192. Children inherit their original parent's physical
eligibility and reason; interpolation failures never create invalid children.

## Reuse state and jet evidence

Enumerate the refined consumed nodes from valid children. For each genuinely
new node, enumerate the frozen three-step, same-source-branch centered/forward/
backward mixed stencils. Check all auxiliary states against unchanged EOS and
source support; classify unsupported cases explicitly. Deduplicate exact pairs
of `float.hex()` coordinates and compare them with every completed original raw
row. Report consumed old/new nodes, cache hits, new-only states and support
failures before any new solve.

All original shared jets remain candidates for exact reuse. Recompute each
jet's allowed mixed budget from its new incident valid cells and compare its
original certificate with that budget. The reduced cell widths normally
increase the allowed mixed uncertainty. Reuse requires unchanged physical
inputs, source/reference helpers and protocol, plus verified raw/certificate
hashes. Changed interpolation cell widths alone do not justify rerunning a
certified nodal equilibrium or response.

## Count the bases that must actually be rebuilt

Report three distinct temperature counts:

- Newly introduced numerical temperature coordinates.
- Existing temperature coordinates that nevertheless contain new-only states.
- All temperature groups with any new-only states, which determine basis cost.

The third count is decisive. A new density row can require new states at many
of the original 666 temperature groups; cached equilibrium rows do not cache
their large spectral bases. Thus `2 × number of newly introduced T coordinates`
is an incorrect basis-work estimate. With one order and one temperature in
memory at a time, the required order-2/order-4 build count is twice the number
of temperature groups containing new-only states. New temperature-only rows
can avoid rebuilding old-temperature bases when every old nodal jet is reused.

Use actual spectral interval counts at the executed temperatures when cheap
source-knot enumeration is available. Otherwise label nearest-old-temperature
counts as estimates. Estimate EOS, response and spectral-contraction work from
new-only states, and preparation work from all executed temperature groups;
update measured rates with the completed original global collection rather
than relying solely on the small pilot. Include raw disk already occupied and
temporary/retry evidence in the shared disk cap.

## Bound and review each attempt

The existing proposal permits planning at most two refinement rounds, each
with at most 50,000 new states and six hours; it does not authorize either
round. The suggested 384-new-T ceiling must be accompanied by an explicit
ceiling on all temperature groups with new-only states and on basis builds,
because density refinement can rebuild bases at old temperatures. Keep the
16 GB RSS and 32 GB total-disk limits unless a separate freeze changes them.

Submit exact refined axes, inherited mask, state/cache lists, support
classification, all three temperature counts, build counts, measured cost
estimate, caps and hashes for parent review. A round exceeding a cap requires
a different explicit proposal. First perform a bounded batch with immediate
mixed certification. After complete assembly, replay all cached direct
references to map remaining failures. Previously examined references remain
diagnostics; the separate executor and parent fresh holdouts retain their
independent acceptance roles.
