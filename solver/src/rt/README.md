# Static gray LTE pure absorption transfer

`map_rt` is independent of the fluid state. Its public module is `rt.hpp`.
V1 retains the Stage1 one-block, one-rank interface. V2 adds CPU distributed
uniform Cartesian blocks and per-axis incident/periodic closure. See
`docs/RT_STAGE2_CPU.md` at repository root for the public distributed API,
input/output ownership, cache, memory and qualification contract. EOS/opacity
coupling, scattering and higher-order interpolation remain later stages.

The frequency-integrated cgs equation is `n.grad I = chi (B-I)`, with
`B = sigmaSB*T^4/pi`, `sigmaSB=5.670374419e-5`, `T>0` and `chi>=0` in cm^-1.
This chi is extinction per length; mass opacity would require `chi=rho*kappa`.
The full three-dimensional unit direction is retained in D=1/2; it is never
renormalized after projection. F always has three components, independent of
fluid velocity/magnetic component count V. `sum(w)=4pi`, `J=sum(wI)/(4pi)`,
`F=sum(wnI)`, and `Qabs=4pi chi(J-B)` is positive for matter heating.

## Array ownership and execution

`Geometry`, `Medium`, `Angles`, `Boundary`, and `Results` own reference-counted
Kokkos Views in `DefaultExecutionSpace` memory. Array dimensions are explicit:
medium and scalar results `[block=1,node]`, intensity/boundary
`[angle,block=1,node]`, flux `[node,3]`, directions `[angle,3]`, weights `[angle]`.
Flattening is x fastest. Coordinates are `[axis,max_augmented_count]`; only the
first augmented count of each axis is used. Inactive axes contain one point.
Every active axis contains physical left endpoint, N interior cell centers,
and physical right endpoint. Given T, chi and angle-specific incoming values
cover all augmented nodes, including unique edge and corner values.

Host code constructs geometry, validates input and builds signed-index-sum
wavefront schedules. Local transport and moments are Kokkos kernels. Every
wavefront is fenced before the next wavefront; all interpolation dependencies
are on earlier levels. The nearest upstream coordinate plane uses the first
axis on exact ties. Zero components are skipped. Convex fractions are checked
before clamping roundoff. Incoming nodes on *any* incoming face use their one
specified boundary value; remaining surface nodes are swept to obtain actual
outgoing boundary flux. Source integration is exact for linear B in optical
depth, with trapezoidal endpoint extinction. Vacuum transmits Iu exactly.

The solver owns output Views after inputs go out of scope. `solve` validates
shapes/positivity/geometry and returns after terminal finite-value checks.
Low-level `sweep_direction` and `moments` are advanced interfaces requiring the
same previously validated shapes and geometry; they fence before returning.
I/O uses host mirrors explicitly. The current qualified backend is Kokkos
Serial CPU. No GPU or multi-rank acceptance is implied.

## Input and output

JSON `format=map.rt.input.v1` specifies `ndim`, active `shape`, `lower_cm`,
`upper_cm`, `medium_h5`, and `quadrature` (`LSE_S4` (default), `Carlson_A4`, `GL` with even `polar` in
4..32, or `custom` with `count`). An optional ncomp must match the executable;
otherwise the same D input is intentionally independent of V. HDF5 T and chi
are `[1,nz,ny,nx]`; boundary is `[nangle,1,nz,ny,nx]`. Custom angles and weights
are `[nangle,3]` and `[nangle]`. The built-in rules are normalized solid-angle rules;
custom directions need positive weights summing to 4pi, but need not reproduce
isotropic moments (useful for single-ray transport diagnostics).

Output `rt.h5` retains all input physical arrays, coordinates, B, directions,
weights, every I, J, F, Qabs and Qdiv. `summary.json` is the final completion
record with format `map.rt.output.v1`; it is published last after successful
HDF close, input copy, and checksum generation. A failure never publishes a
successful completion record. Existing directories are rejected.

Qdiv uses internal face fluxes linearly interpolated between interior centers
and the actual boundary flux values at physical boundary faces. The volume
integral of Qdiv therefore equals minus the midpoint boundary-face flux sum up
to roundoff. Qabs is a distinct collocation diagnostic; its disagreement with
Qdiv and the volume-Qabs versus outward-flux energy residual are reported.

## Angular rule selection

Set `"quadrature": {"rule": "LSE_S4"}` or `{"rule": "Carlson_A4"}`.
Both use the three permutations of `(b,a,a)` times eight sign masks (24 rays),
with weight `4pi/24`. LSE-S4 uses `a²=(5-sqrt(10))/15`,
`b²=(5+2sqrt(10))/15`; Carlson A4 uses `a=1/3`, `b=sqrt(7)/3`.
When changing rules, regenerate direction-dependent incoming `boundary` arrays
for the selected nodes; changing only `rule` while reusing old angle-dependent
boundary data changes their physical meaning even though both rules have 24 rays.
Large-component axis is x, y, z in order; masks 0..7 select positive components
with bits 0/1/2 for x/y/z. LSE-S4 has normalized fourth moments `1/5` and
`1/15`; Carlson A4 has `17/81` and `5/81` and is not fourth-moment exact.
Both have zero first moment and second moment `delta_ij/3`.
Carlson nodes follow Bruls et al. (1999), A&A 348, 233, Appendix B (B5,
B6, B12); the LSE-S4 identification follows Kayakol & Selcuk (1999), Table 3.

Legacy `"A4"` is a deprecated alias for **LSE_S4**, preserving historical
nodes, order, weights and transport results. The executable and normal launcher
print a deprecation warning. It never selects Carlson A4. Omitted `rule` uses
LSE_S4. GL remains `{"rule":"GL","polar":8}`; custom remains
`{"rule":"custom","count":N}` plus HDF5 angles/weights.
`summary.json.quadrature` records canonical `rule`, `requested_rule`, `count`
and GL `polar` (null for other rules). An omitted rule records the effective
default request LSE_S4. Historical acceptance numbers labelled A4 refer to LSE-S4.

## Reproduction

From repository root:

```sh
scripts/build --preset cpu-serial-release --ndim 1 --ncomp 1
scripts/run-rt --preset cpu-serial-release --ndim 1 --ncomp 1 \
  --input inputs/rt/manufactured-1d.json --run-dir /tmp/unique-rt-run
scripts/validate-rt /tmp/unique-rt-run
```

Use `--mpirun` for an explicit `mpirun -n 1` launcher. Direct invocation also
initializes MPI and enforces size=1. The Python validator uses the existing
locked validation NumPy/h5py packages. `tools/rt/reference.py` constructs
fixtures and independent whole-characteristic oracles. `qualify.py --plan`
freezes concrete case parameters before `--run` executes them. All failed
qualification outputs and receipts are retained; they are evidence, not a
successful acceptance claim.

## Accepted linear-baseline accuracy policy

The user selected the linear/bilinear upstream interpolation baseline for Stage1.
Smooth manufactured solutions must show L1 orders >=1.8 in D1 and >=0.9 in D2/D3,
with finest normalized I/J/F/Qabs errors <=1e-3 in every dimension. The energy
residual threshold remains1%; the explicitly refined D3N128 case supplies that
energy check, while the original D3N64 miss remains recorded. Linear upstream
intensity interpolation accumulates transport diffusion in multiple dimensions;
it is not described as globally second order. Higher-order upstream interpolation
remains Stage4. All acceptance thresholds are explicit in the frozen qualification
plan and consumed by the qualifier. Original stricter-plan failures are retained.

Quadrature regression after a D1V1 build:

```sh
build/step2/cpu-serial-release-1d1v/rt_test
python3 solver/tests/rt/quadrature_regression.py --evidence /tmp/unique-rt-quadrature
```

The regression covers default, both named 24-ray rules, the deprecated alias,
GL and custom through the normal launcher and validator. `rt_test` checks all
angular monomials through degree four against each rule's mathematical moments.
New qualification plans include both 24-ray rules and the compatibility alias;
old frozen plans remain reproducible without relabelling their stored evidence.

V2 outputs per-rank `rank-N.h5` shards and publishes `summary.json` last.
`global_node_ids` is signed int64 with x-fast global augmented-grid indexing;
`global_indices` gives x/y/z indices and `pack_slot_node` gives local addresses.
Scalar fields are `[owned_node]`, F is `[owned_node,3]`, I/boundary are
`[angle,owned_node]`. `scripts/validate-rt` validates both output formats.

Both V2 output modes retain `periodic_seam_offsets` (angle CSR offsets),
`periodic_seam_global_ids`, `periodic_seam_constant` and
`periodic_seam_fluctuation`. These small owned-surface diagnostics preserve the
constant/fluctuation representation used by the final periodic solve so an
independent checker can recompute thin-medium closure from raw fields.

Stage2's user-approved periodic Fourier gate separates actual-solver agreement
with an independent discrete response, finest continuum L1 accuracy, and
analytic-response asymptotic order. Original actual adjacent orders and their
strict failures remain visible. See `docs/RT_STAGE2_FOURIER_ACCEPTANCE.md` at
repository root; manufactured and other qualification criteria are unchanged.

## V2 normal entry example

With the locked CPU dependencies available (set `MAP_DEPENDENCY_ROOT` when
reusing another checkout), generate a small D3 fixture with horizontal
periodicity and incident vertical faces, then run the normal launcher:

```sh
python3 solver/tools/rt/qualify_stage2.py --fixture mixed-D3 \
  --directory /tmp/unique-rt-v2-input
scripts/build --preset cpu-serial-release --ndim 3 --ncomp 3
scripts/run-rt --preset cpu-serial-release --ndim 3 --ncomp 3 --ranks 2 \
  --input /tmp/unique-rt-v2-input/input.json --run-dir /tmp/unique-rt-v2-output
scripts/validate-rt /tmp/unique-rt-v2-output
```

The generated JSON records `shape`, `block_shape`, `periodic_axes`, Pack/batch
options and quadrature. For this example the global input T/chi datasets are
`[1,6,4,4]` and boundary is `[24,1,6,4,4]`: periodic axes have four centers,
and the vertical incident axis has four centers plus two physical endpoints.
Set `output_intensity` to false to retain moments and seam diagnostics while
omitting I from the rank shards. Existing fixture/output directories are
rejected so reproduction cannot overwrite evidence.

## Opt-in quadratic Bézier formal solution

Set `"formal_scheme": "bezier2"` in static v1 or v2 input. The default is
`linear`. Use v2 with `shared_face_heating=true` for actual ray intensities
at shared faces. The fluid input uses `radiation_formal_scheme=bezier2` plus
a positive `radiation_fixed_dt`. The fixed cap applies to both thermal-only
and coupled gray feedback. See [Stage 4A.1 qualification](../../../docs/RT_STAGE4A1_SPEC.md).

Set `"upstream_scheme": "limited_quadratic"` independently to enable
monotone, strictly causal quadratic interpolation of upstream intensity.
The fluid option is `radiation_upstream_scheme=limited_quadratic`.
It also requires a positive fixed radiation step cap. Periodic v2 runs
report outer limiter updates and separately verified full-map residuals.
See [Stage 4A.2 and 4A.3](../../../docs/RT_STAGE4A23_SPEC.md).

### Heating on a stratified grid

For shared-face heating the upper face of the last active axis is the atmospheric
top. For a bounded vertical axis the default uses the Bifrost-style weight
`exp[-(tau_column/0.1)^2]` on the LTE absorption heating. The center depth is
the sum of all overlying center absorption coefficients times their cell width,
plus one half of the target cell. An SC slab uses its physical upper boundary.
With a periodic vertical axis there is no surface, so the local-cell weight
remains in use. Static output and coupled audit metadata identify the rule.
The explicit timestep bound for the weight uses the maximum opacity sensitivity,
including material above the target. A vacuum cell has zero material exchange.
