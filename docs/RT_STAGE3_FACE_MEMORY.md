# Shared-face plan memory and execution ownership

Candidate30d4f13 compresses uniform Cartesian face stencils into reusable
(direction,normal,boundary-position-category) templates. The six coordinate
classes distinguish lower endpoint, the only center, first/interior/last
center, and upper endpoint; unused combinations are absent. MPI selects the
same representative anchor for each category. Relative node offsets preserve
periodic wrapping and unique-owner face identities. Dependencies are the
union of actual nonzero template links, not a gathered global intensity field.

A template contains at most4 upstream and2 target offsets/weights. At24angles
andD3 the upper allocation is24*3*216*144=2,239,488bytes, independent of Nface.
Per-face metadata, fluxes and node index maps scale with owned faces/nodes.
The int global-ID lookup is geometry metadata (4*global_augmented_nodes bytes
per rank); actual I/B/chi values retain only owned and needed halo entries.
AtD3N128 periodic that lookup is8,388,608bytes/rank. Replacing that replicated
index metadata with hierarchical block indexing is a later scaling option.

The former all-angle/per-face kernel array would use approximately14.5GB at
N128D3/24angles and had a much larger temporary host geometry ledger. Neither
is retained by the compressed plan. Full requested Iface output is still
24*Nface*8bytes (about1.21GB at periodicN128D3); moments-only allocates no
Iface output and retains only the center direction batch. Formal large-grid
moments-only runs and small-grid full-angle audits are identified separately.

Geometry templates, addresses, normals and halo descriptors persist across
RHS calls. Primary owned center intensity remains in execution memory; MPI
stages only needed packed halos. Radiation volume/boundary books use Kokkos
reductions and MPI on4scalars, and angular geometric factors are cached once.
Explicit audit and accepted-output I/O may mirror fields; normal performance
runs disable stage auditing and accepted-state hash probes. Actual process
peak RSS and timing are recorded by the qualification campaign; estimates
above are allocation accounting, not measured peak claims.
