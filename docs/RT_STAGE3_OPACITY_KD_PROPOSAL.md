# Proposal: directional C0 log-bilinear prototype

Status: read-only design/resource proposal,2026-11-19. No KD production format
or large generation is frozen. This retains the original interpolation
algorithm; it is an alternative to the separately proposed C1 algorithm change.

## Evidence and proposed split rule

In the one-cell Pmax pilot, all256isotropic leaves pass both density-derivative
budgets (maximum ratios.326/.319), but temperature ratios remain82.78/78.26.
Means already pass5.72e-5. Estimated density step.098 versus temperature
step1.5e-5 suggests about6×1336directional cells instead of level11isotropic
4.19million leaves. This is a measured-curvature estimate, not a claim that
8016cells pass mixed/seam tests. Actual near-zero-T budget stays absolute.001.

The next bounded experiment, if approved, would split a failed leaf only along
its dominant derivative-error axis. Mean failures without directional evidence
would first get paired center/edge probes to determine which axis to split.
Keep the exact same four-corner positive log-bilinear value and analytic
leaf derivatives; no higher-order reconstruction or numerical-error mask.

A binary cell stores separate dyadic levels/addresses for logρ and logT.
Canonical vertex keys are reduced rational addresses for each axis exactly as
in the quadtree prototype. Root axes/root selection and physical identities
are unchanged. A separately versioned prototype layout adds split_axis and
two-child nodes; it must not reinterpret the existing four-child format.
Device data remain flat Views, with deterministic right/upper ties and closed
outer upper boundaries. Validate children, counts, exact tiling and bounds;
C++ index narrowing requires an explicit representable-count check.

## Continuity and constraint safety

Use the same coarse-edge log-affine value for every hanging vertex, evaluated
at its actual stored canonical coordinate. Both means share vertex IDs but
have separate log values. On each fine subedge, endpoints belong to the same
coarse affine edge, so interpolation matches the complete edge and exp gives
positive C0 κ. This proof does not depend on isotropic cell sizes.

Unlike an isotropic quadtree, a directional mesh does **not** automatically
inherit the simple scalar-level dependency ordering. Therefore do not assume
its constraint graph is acyclic. The prototype would:

1. Enforce at most2:1tangential edge-level disparity so each coarse edge has
   at most one hanging midpoint. Report normal/tangential balance closure.
2. Build the actual hanging-vertex dependency graph and topologically sort it.
   Conflicting master edges or a cycle are explicit unresolved topology, never
   an approximate averaging or physics mask.
3. Break an offending dependency by splitting its adjacent coarse edge in the
   tangential direction, rebuild vertices/constraints and repeat within caps.
   A fully conforming finite mesh has no hanging constraints, so the guard has
   a verifiable correct endpoint; useful termination within resource caps must
   be demonstrated, not assumed.
4. Recompute constraints coarse-to-fine only after the graph passes. Validate
   all edge identities and sampled full-edge C0 differences<=5e-14. Record
   normal derivative jumps; C1 is not claimed.
5. When a constrained value/direct or seam one-sided derivative test fails,
   refine the implicated coarse neighbor, release obsolete constraints only
   through a complete graph rebuild, and retest every touched leaf. All raw
   direct values remain alongside the constrained table approximation.

The online query consumes only the validated, already constrained leaf values;
no graph solve, pointer traversal or dynamic allocation occurs on device.
The offline graph guard and continuity receipts are part of the immutable
acceptance evidence. If closure expands toward a tensor grid, stop and report
that result rather than increasing limits silently.

## Same-cell experiment plan and limits

Reuse exactly the Pmax domain, frozen model,3058cached source points and seeds
from `forest-pilot-cases-v1.json`. First replay the existing256leaf physical
mesh to separate per-axis budgets. Then start directional refinement from
its coarsest actual density-passing resolution, retain the unchanged source
mask and test corners, all seam sides and four seeded interior points.

Keep max10000leaves/depth-per-axis12, uniqueT256 and wall900s for an initial
resource pilot. Report unresolved errors when any cap is reached. Separate
cached point reuse from newly solved atomic states, uniqueT from repeated
basis constructions, balance/cycle/seam-forced refinements, actual RSS and
source preparation/EOS/response/spectral time. A second cap review would be
needed before extending the temperature-basis budget or physical envelope.

No algorithm change is needed for an accepted directional representation, but
its topology/C0/coverage/query and coupled seam-crossing tests still require
parent review and a separate format freeze. The C1 proposal may reduce the
underlying approximation cost more strongly; it requires the user's explicit
approval because the original plan specified log-bilinear interpolation.
