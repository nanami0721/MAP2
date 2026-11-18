# Proposal: C0 adaptive opacity forest

Status: joint executor proposal for parent review,2026-11-19. No adaptive
production table or new online format is authorized by this document. The
existing tensor format/generator remain immutable. Parent approved study of
patch storage, requiring actual C0 seams and unchanged numerical budgets.

## Reason and invariant

Two independently checked low-density opacity-maximum states give coarse-grid
T-derivative errors about.19 against the frozen near-zero absolute budget.001.
A global tensor refinement propagates small T intervals over every density.
The proposed alternative refines actual failed regions while retaining full
physical-domain coverage. Pure numerical failures cannot become invalid masks.
The first64×96 tensor candidate and its entire failure history are retained.

Within every leaf retain exactly the approved positive log-bilinear
interpolant of log κP/log κR in logρ/logT, and its analytic first derivatives.
The physical EOS/microstate/continuum model and all qualification budgets are
unchanged. In particular no higher-order interpolant silently replaces it.

## Topology and device-resident representation

Use a balanced dyadic quadtree forest with the original tensor cells as roots.
Each split divides both log-coordinate intervals at canonical midpoints into
four children. Face-adjacent leaves differ by at most one refinement level.
The initial implementation deliberately uses an isotropic dyadic tree for a
simple C0 constraint proof; anisotropic variants are not part of this proposal.
Measure closure-induced over-refinement before committing a large production
run. Exhausted depth/resources is an unresolved failure, not qualification.

Proposed new format name `map_continuum_opacity_c0_forest_v1`, distinct from
`map_continuum_opacity_logbilinear_v1`. Retain the same mean ordering, units,
physical identities, source ledger and immutable external acceptance ledger.
All arrays are flat Kokkos-compatible data, with no pointer-based device tree:

| Array | Shape | Meaning |
|---|---|---|
| logrho/logT | nr/nt | Original root-grid axes |
| root_index | nr-1,nt-1 | Root node per initial cell |
| children | nnode,4 | Child IDs; all-1 means leaf |
| leaf_index | nnode | Compact leaf ID, -1 on branches |
| bounds | nnode,4 | xlow,xhigh,ylow,yhigh, taken from unique vertices |
| node_address | nnode,4 | rootID,level,dyadic ix,dyadic iy |
| leaf_values | 2,nleaf,4 | log means at corners00,10,01,11 |
| leaf_corner_vertex | nleaf,4 | Unique vertex IDs |
| valid_leaf/reason_flags | nleaf | Physical applicability only |
| vertex_coordinate | nvertex,2 | Single stored x,y per canonical key |
| direct_vertex_logkappa | 2,nvertex | Original direct spectral means |
| constrained_vertex_logkappa | 2,nvertex | Actual interpolant values |
| hanging/constraint provenance | nvertex | Source edge endpoints and weights |

Host HDF5 uses explicit little-endian float64 and signed64bit indices;
online narrowing, if desired, must check representable counts. Parent/runtime
loader validates unique ownership, children, acyclic topology, exact tiling,
level balance, finite arrays and physical masks before publishing Views.
Only leaves carry physical validity, avoiding branch masks that look like
missing physical coverage. Topology/acceptance status is separate.

Query first locates the original root cell by the existing root-axis search,
then traverses child indices using stored midpoints. At exact internal ties
choose right/upper; outer upper limits are closed and use the final root/leaf.
Only existing8epsilon outer coordinate roundoff canonicalization is retained.
No extrapolation, internal clamping, coarse fallback across an invalid leaf,
or dynamic device allocation. Guard traversal depth and return explicit bad-
identity/topology/nonfinite/domain/invalid status. The selected leaf uses the
same four-value interpolation and derivative formulas as the tensor backend.
MPI/Kokkos ownership, residence and host-staging contracts remain unchanged;
actual NVIDIA/device qualification remains a later platform stage.

## Shared vertices and C0 proof

A vertex key for each axis is (base_interval,reduced_dyadic_numerator,exponent).
Reduce even numerators; canonicalize an upper interval endpoint to the next
base-axis index with numerator0. Therefore adjacent root cells, different
refinement paths and multiple levels identify exactly one vertex. Coordinates
and values are stored once, not recomputed independently on neighboring cells.

Conforming neighbors share the same edge endpoints and values, hence the same
edge affine function in log κ. Under2:1balance the only possible hanging point
is a midpoint. Constrain its **log** κP and log κR to the neighboring coarse
edge affine value. Each fine subedge then has endpoint values from the same
coarse affine function, so its linear interpolation equals that function at
every edge point. Taking exp preserves C0 in positive κ. Constraint dependencies
run from finer-born midpoints to coarser edge endpoints, so evaluation proceeds
coarse-to-fine; root dyadic keys also remove floating shared-coordinate drift.

These constraints are table approximation, not new atomic data: retain both
the actual direct spectral vertex values and the constrained interpolant
values with provenance. Every constrained vertex must pass direct mean/error
checks. Source-model applicability uses actual source states/UV envelopes,
never the altered interpolant values. If a constraint causes a value or
derivative failure, refine its adjacent coarse leaf, rebuild constraints and
requalify every leaf touched by changed vertices. Never mask numerical failure.

## Proposed frozen validation before production

1. Small analytic log-power cases, both means: shared coordinates/vertices,
  2:1closure, deterministic corner/edge tie rules, outer upper limits,
  degeneracy/corrupt graph and explicit invalid status. Affine log-power data
  are reproduced exactly to floating precision before physical tests.
2. Every internal interface, including between original roots: evaluate both
  leaf expressions at fractions0,.25,.5,.75,1, all hanging points and seeded
  seam positions. Require scaled C0 difference<=5e-14 for both means. Because
  both edge expressions are affine, endpoints plus the constraint identity
  establish the entire-edge equality; sampled checks also detect data/layout
  mistakes. Do not infer continuity from per-patch error alone.
3. At each seam test both selected one-sided leaf log derivatives against the
  same direct source model, including near-zero derivative states. Frozen
  mean<=1e-3 and abs(Dtable-Ddirect)<=.01*max(abs(Ddirect),.1) apply to both
  sides, corners, constrained hanging vertices and original4seeded interior
  samples. Record normal derivative jumps explicitly; C1 is not claimed.
4. Values at x/y offsets toward either leaf plus exact tie queries must agree
  with offline reconstruction. Preserve parent seed2026111802 holdouts and
  direct finite h/h2 reference checks. Test actual RTP RHS/seam-crossing
  SSPRK2 temporal behavior after the online forest backend is implemented;
  no assumption that independent local patch accuracy guarantees that gate.
5. Physical mask is the same EOS intersection and actual source/UV checks.
  Compare complete leaf union to the original target envelope, quantify
  excluded physical regions and ensure no numeric-error holes. Count leaves,
  constraints, balance refinements, neighbor-forced refinements, maximum depth,
  memory and time; report if closure approaches a full tensor refinement.
6. Before a large run freeze an estimated/error-driven pilot tree, concrete
  counts/depth/resource limits, source/binary/input identities and seam test
  receipt. Parent reviews flat query/C0/direct/seam evidence first. Existing
  tensor tables/loader tests remain supported unchanged.
