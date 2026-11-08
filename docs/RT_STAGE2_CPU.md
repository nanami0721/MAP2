# RT Stage 2 CPU specification (frozen before qualification)

Baseline: 47316a3e1b777750bf1d50cd6e332efa3056fea8. Seed 2026110802.
Scope: static gray LTE pure absorption, uniform Cartesian D1/D2/D3,
MPI block transport, periodic closure, CPU Kokkos Serial. No coupling/GPU.

## API and ownership

`map::rt::distributed::{Geometry,CommunicationPlan,Medium,Boundary,Options,Results}`
are separate from fluid state. Geometry accepts shape/block_shape, bounds,
periodic_axes, packs_per_rank, and caller MPI_Comm; it duplicates the communicator.
ND x-fast global block IDs, balanced contiguous rank ranges, round-robin Packs
and per-Pack slots are preserved. Each augmented global node has exactly one
block owner: physical endpoints are owned by nearest exterior block. Periodic
axes have N centers; incident axes have N+2 nodes. Interior interfaces use real
neighbor centers; never an artificial endpoint. Medium and intensity Views are
Pack/block/node and direction/Pack/block/node; rank stores only owned nodes and
needed halo values. Boundary values retain one value per global edge/corner.

CommunicationPlan constructs actual nonzero interpolation dependencies for
each direction. Wrap dependencies become seam unknowns; cutting them yields a
DAG scheduled by block wavefront. Same-sign direction batches default to four.
Messages use host staging, nonblocking point-to-point, preposted receives,
independent communicator, ordered descriptor/count hash validation and epoch.
Local dependencies use View copy. Empty ranks join all collective operations.

Periodic closure solves (I-M)x=b after eight zero-initialized warmups, using
restarted GMRES(40), reorthogonalization and at most 1000 operator calls per
direction. Signed Krylov states are allowed. Reachability from positive optical
depth or prescribed inflow rejects every unanchored closed vacuum class before
iteration. Stable transmission losses use expm1 and separated constant response.
A final physical sweep independently checks finiteness, positivity and both
I-scale and RHS-scale residuals <=1e-10.

## Input/output

V1 remains compatible. V2 requires shape/block_shape, accepts periodic_axes
(default false), packs_per_rank=4, angle_batch_size=4, output_intensity=true,
periodic_relative_tolerance=1e-10, periodic_max_matvec=1000. Global HDF5 T/chi
use [1,z,y,x], boundary uses [angle,1,z,y,x]. Each rank reads owned hyperslabs.
Per-rank HDF5 shards contain global node/block IDs, ownership, coordinates,
medium, quadrature and I (optional), J/F/Qabs/Qdiv. Full mode keeps all I;
moments mode retains only batch I and accumulates moments. Face fluxes are
shared, periodic seams cancel and exterior fluxes use actual outgoing values.
Rank zero gathers metadata only and publishes the final success manifest after
all ranks close and checksum their shards. Failure never publishes success.

## Qualification policy

`RT_STAGE2_CASE_PLAN.json` is frozen before first qualification execution.
All thresholds are inherited from the authorized stage-2 requirements; no
threshold may be relaxed during qualification. Raw arrays, command receipts,
identities, failures, timings and peak memory are retained. Compile success,
numerical acceptance and measured performance are reported separately.

## Repeated calls and memory accounting

`PlanCache(geometry)` may be passed to `solve(...,&cache)` to retain topology
and ordered communication plans. All ranks of the caller communicator must
collectively use the same cache membership, geometry, options and quadrature.
Medium and incoming fields may change between calls; transport coefficients
are rebuilt. Diagnostics report per-call communication increments.

Only required halo nodes are Kokkos-packed into persistent staging buffers.
Operator sweeps retain owned intensity Views and gather seam unknowns only
for CPU Krylov control. Final physical Views directly feed batched moment
kernels. Moments-only work intensity scales with the requested batch budget;
input boundary currently retains all direction-dependent owned values.
The output reports this boundary allocation separately and reports measured
process peak RSS, including medium, metadata, work, Krylov and I/O allocations.
It does not claim total memory is independent of quadrature count.

The thin-medium closure retains the solution as a separate scalar constant and
zero-mean seam fluctuation. Krylov updates project their constant component
before updating this representation. The stable operator applies expm1-based
transmission deficit to the constant, and the ordinary homogeneous sweep to
the fluctuation. The final physical sweep uses their sum; both the independently
recomputed stable-equation residual and direct physical seam discrepancy are
checked. This avoids losing the small fluctuation when adding it to a large
cgs intensity during iteration.

The approved partial-zero success fixture uses isolated even-coordinate zeros
in D2, preserving the original mod3 fixture as a nonunique regression. Original
D1 and D3 mod3 success cases, including the retained D3 tau=1e-6 failure input,
remain in the revised frozen 474-case plan. Earlier failure artifacts are kept.

Final shards include the owned seam CSR diagnostics
`periodic_seam_offsets`, `periodic_seam_global_ids`,
`periodic_seam_constant`, and `periodic_seam_fluctuation` in both output modes.
They retain the split representation for independent residual reconstruction;
their allocation is reported separately and included in measured process peak.

## User-approved Fourier acceptance revision

The user approved the narrowly scoped revision recorded in
`RT_STAGE2_FOURIER_ACCEPTANCE.md`. The final 474 actual cases retain their
original fields and continuum orders. Actual Fourier I/J/F/Qabs must match the
independent discrete response at normalized max <=1e-8; finest continuum L1
errors remain <=1e-3. Analytic response coefficients at N512/1024/2048 establish
the original asymptotic order limits using exact uniform-phase averaging.
Those coefficient evaluations are not high-resolution solver runs. Original
strict Fourier adjacent-order failures remain in both old raw logs and the
final summary's explicit original-strict fields. Manufactured gates and every
other threshold remain unchanged.
