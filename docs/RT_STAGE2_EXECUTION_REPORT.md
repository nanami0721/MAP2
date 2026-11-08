# RT Stage 2 CPU execution report

**Status: the complete qualification passed under the explicitly user-approved periodic Fourier revision.** All 474 individual cases and all final aggregate gates passed. Original strict Fourier-D2/Fourier-D3 adjacent-order failures remain visible. The linear SC algorithm and every manufactured/other threshold remain unchanged. Mainline acceptance and publishing remain with the parent agent.

## Frozen identities

- Tested source candidate: `d56982dcb8e710cc2c6e5e2556c1576327eecc5c`.
- Solver source SHA256: `e5f618f722f0d90232974a524c5248bdfa4e7e2ca17ec0bcfcc9eb3a6c55fa30`.
- Baseline: `47316a3e1b777750bf1d50cd6e332efa3056fea8`.
- Approved revised 474-case plan SHA256: `de12eaca88ef688ef8a2d33ad5ab68d7b54c247bcfd2ecf74a12105418cc40c3`.
- Execution seed: `2026110802`; fixtures use the explicit deterministic formulas in the plan.
- All twelve final build receipts match this source identity, and their `map_rt` binary SHA256 values were independently rehashed. Complete build/binary/cache identities and raw JSON receipts are indexed by `docs/RT_STAGE2_EVIDENCE.json`.

## Implemented scope

Static gray LTE pure absorption SC transport supports D1/D2/D3 uniform Cartesian multiblock geometry, caller MPI communicators, arbitrary incident/periodic active-axis combinations, direction batching, full intensity and moments-only output. V1 single-block input/output and the historical A4 alias remain compatible. Source integration, convex linear/bilinear upstream interpolation and full 3D directions retain the Stage1 discrete equations and cgs convention. No coupling or GPU acceptance is claimed.

ND x-fast global block IDs, balanced contiguous rank ownership and round-robin Packs are preserved without fluid state. Each global center or physical endpoint has one owner. Internal interfaces use actual neighbor centers; periodic axes contain only centers. Kokkos block/direction wave kernels operate on owned resident Views; nonzero interpolation links define dependencies. Wrap links alone are cut for closure. Dedicated communication contexts, ordered descriptor hashes, persistent host staging, preposted nonblocking receives and buffer lifetime through completion isolate direction exchanges. Rank zero gathers completion/file metadata only.

Periodic closure propagates absorption/inflow anchors to reject unanchored vacuum classes, performs eight fixed-point warmups, and uses independent per-direction restarted GMRES(40) with reorthogonalization and the unchanged 1000-operator bound. The solution constant and fluctuation remain separate. Both output modes retain owned seam CSR IDs/constants/fluctuations for independent residual reconstruction. Final finite/positivity/residual checks precede output publication. `PlanCache` is collectively reusable when geometry and quadrature are fixed and medium/boundary change.

## Qualification results

| Check | Result | Raw evidence |
|---|---|---|
| Six allowed D/V combinations, Debug and Release | 12 builds passed | `build/rt-stage2-evidence-d56982d/build-*.json` |
| All default C++ permanent test executables and independent Python reference unit | 96 C++ commands plus 1 reference-unit command passed | Per-build `*_test.json` receipts |
| V1 six angular-rule/default/alias entry paths | Debug and Release passed | `v1-debug`, `v1-release` |
| V1 LSE_S4/A4 normal launch + validate in all 12 configurations | All HDF5 datasets bitwise equal | `v1-all-dv/results.json` |
| Frozen numerical plan | 474/474 individual cases passed | `numerical/*/receipt.json` |
| Independent NumPy dense systems | Maximum normalized error `1.3267692521390638e-9` < `1e-8` | `dense_reference.npz` and dense error receipts |
| Nonperiodic and periodic partition/layout/batch comparisons | Maximum normalized max difference `4.892315622410766e-16` | Partition error receipts |
| Full/moments-only comparisons | Maximum normalized max difference `0` | Full/moments receipts |
| Expected solver failures | 15/15 correctly rejected, no success manifest | Negative-case receipts |
| Mutated/missing output and metadata failures | 12/12 correctly rejected | `validator-negative/results.json` |
| Representative existing EOS and 3D MHD normal MPI2 entry points | Launch + basic validation passed | `entry-regression-eos.json`, `entry-regression-mhd.json` |
| Original strict Fourier refinement gates | D2/D3 aggregate failures retained | `numerical/summary.json` |

The permanent MPI API test includes two simultaneous split communicators with different media, empty ranks, repeated cached solves after changing T/chi/boundary, equality against uncached solves, per-call communication counters, malformed Views, inconsistent cache use, zero block size, NaN tolerance, overflowing augmented shape and nonfinite geometric spacing.

Expected solver failures cover full and local vacuum loops, incident axes with a ray that remains in an unanchored periodic class, forced operator limit, rank-local invalid medium, descriptor corruption, missing output shard and rank-local read/write failures. MPI cases use process-group timeouts and terminate the whole group on timeout; no timeout occurred in final execution. Mutated-output tests also exercise manifest geometry/output mode, block IDs, ownership, duplicate nodes, coordinates, custom unit directions and weight sums, escaped shard paths, nonfinite residual metadata and duplicate seam IDs.

The retained original D3 partial-zero `tau=1e-6` failure input now converges in at most 28 operator calls: maximum final I-scale residual `3.51694385653543e-18`, RHS-scale residual `8.898927114601611e-12`. Its independent dense intensity error is `1.3267692521390638e-9`. The original D1/D3 mod3 partial-zero media remain in the plan.

## Spatial accuracy and energy

All norms use fixed `L=1e8 cm`, `Bstar=sigmaSB*6000^4/pi`, and scales Bstar, 4pi Bstar and 4pi Bstar/L. L1 flux error sums the absolute three-component error before volume averaging. Max errors are retained separately. The energy residual is `abs(volume_Qabs + outward_flux)/(volume_abs_Qabs + absolute_outward_flux)`; zero solutions additionally have an independent absolute balance check.

| Manufactured dimension | Finest I L1 | Finest J L1 | Finest F L1 | Finest Qabs L1 | Finest energy residual |
|---|---:|---:|---:|---:|---:|
| D1 N128 | 9.6041655e-07 | 9.6041655e-07 | 3.532061e-08 | 9.6041655e-06 | 0.050513% |
| D2 N128 | 1.0942124e-05 | 1.0942124e-05 | 9.4318556e-07 | 0.00010942124 | 0.307761% |
| D3 N128 | 2.8965005e-05 | 2.8965005e-05 | 2.8871422e-06 | 0.00028965005 | 0.559591% |

Every manufactured I/J/F/Qabs adjacent refinement order passed the frozen D1>=1.8 or D2/D3>=0.9 criterion, finest errors were below 1e-3, and all nonzero-heating energy residuals were below 1%.

| Fourier series | I adjacent L1 orders | J/Qabs adjacent L1 orders | F adjacent L1 orders | Finest I/J/F/Qabs L1 |
|---|---|---|---|---|
| D1 N16/32/64/128 | 2.005273, 2.002345, 2.000037 | 1.997964, 1.999512, 1.999879 | 2.010929, 2.002732, 2.000683 | 4.2952846e-06, 1.5983726e-06, 1.7803901e-06, 1.5983726e-06 |
| D2 N16/32/64/128 | 1.179774, 1.090020, 1.043585 | 0.868317, 0.936707, 0.969198 | 1.447042, 1.295348, 1.175377 | 7.2354809e-05, 5.8549448e-05, 2.3790975e-05, 5.8549448e-05 |
| D3 N16/32/64/128 | 0.865879, 0.929274, 0.964646 | -1.979218, 0.292833, 0.699123 | 1.063826, 1.026679, 1.012808 | 0.00054558604, 8.3381805e-05, 0.00010612207, 8.3381805e-05 |

All Fourier finest errors satisfy 1e-3, but the original strict evaluator required every adjacent order for every field. D2 J/Qabs first order is 0.868317; D3 I first order is 0.865879, and D3 J/Qabs orders are -1.979218, 0.292833 and 0.699123. These original strict failures remain preserved in `original_strict_failed_aggregate_gates` and prior raw logs. The user explicitly approved replacing only the periodic Fourier order interpretation: actual fields must match an independent discrete response, finest continuum L1 errors remain <=1e-3, and an analytic-response study establishes the unchanged asymptotic order thresholds. The implementation and all actual case definitions remain unchanged; see `docs/RT_STAGE2_FOURIER_ACCEPTANCE.md`.

## Approved Fourier gate results

All 12 actual D/N Fourier cases match the independent discrete SC response: normalized maximum I/J/F/Qabs error <= 7.324774949873398e-12 against the frozen 1e-8 limit. The reference module imports no candidate C++ transport kernel. Its permanent dense-system cross-check spans all dimensions and six optical depths, with maximum discrepancy 2.4766614e-10.

The following are **analytic response coefficients with continuous uniform-phase L1 averaging** using the exact mean 2/pi. They are not actual N512/1024/2048 solver runs or N-point grid phase averages.

| Dimension | I analytic orders | J/Qabs analytic orders | F analytic orders | Required |
|---|---|---|---|---|
| D1 | 2.00000224, 2.00000058 | 1.99999134, 1.99999783 | 2.00000388, 2.00000099 | 1.8 |
| D2 | 1.00514877, 1.00256451 | 0.99626726, 0.99813414 | 1.02622255, 1.01329365 | 0.9 |
| D3 | 0.99536958, 0.99768123 | 0.96618643, 0.98320924 | 1.00163194, 1.00082124 | 0.9 |

Both analytic refinement segments pass every field. Every finest actual continuum L1 error is <=1e-3. Manufactured orders and energy gates are unchanged and passed.

## Memory and timing

Hardware: Apple M5 Pro, Mac17,9, arm64, 64 GiB host memory. Backend: Kokkos Serial CPU 4.5.1; Apple LLVM 15.0.0 (clang-1500.3.9.4); Open MPI 5.0.5; HDF5 1.14.6; IEEE float64. The launcher uses its default binding. These are local CPU measurements, not GPU or cluster performance acceptance.

Moments-only working I allocation follows the configured batch budget. On the D3 partition test at MPI2/Pack4, per-rank working-I bytes were 2304, 6912, 18432 and 55296 for batch 1, 3, 8 and 24; full output retained 55296 bytes for every batch. All modes retained 55296 input-boundary bytes per rank. Thus total memory is not angle-independent. Seam diagnostics are also counted separately. Measured process peak includes metadata, Krylov/work Views, input boundary and I/O; the maximum final numerical rank peak was 2,547,286,016 bytes on manufactured D3 N128.

Primary performance values below are a separate quiet rerun of all 45 nonperiodic timing cases and 15 supplemental D3 periodic Fourier cases, after the parent confirmed its MPI, builds and large-field analysis were idle. Parameters and five repetitions per D/rank configuration were unchanged. Their raw medians are in `quiet-performance/summary.json` and `quiet-periodic-performance/summary.json`. Original formal performance runs remain unmodified in `numerical` and `periodic-performance`. Nonperiodic closure time is zero because closure is not invoked. Every phase, messages, RSS and throughput are recorded.

| D3 problem (24^3) | MPI ranks | Sweep inclusive (s) | Closure (s) | Wait (s) | Reduce (s) | I/O (s) | Messages | Peak rank RSS (bytes) | Cell-directions/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| incident | 1 | 0.120375 | 0.000000 | 0.000007 | 0.000004 | 0.046766 | 0 | 57901056 | 2756193 |
| incident | 2 | 0.069832 | 0.000000 | 0.002166 | 0.000065 | 0.024074 | 318 | 35553280 | 4751062 |
| incident | 4 | 0.043635 | 0.000000 | 0.002957 | 0.000110 | 0.014196 | 954 | 27738112 | 7603510 |
| periodic | 1 | 0.191272 | 0.081162 | 0.000132 | 0.000186 | 0.039994 | 0 | 50085888 | 1734574 |
| periodic | 2 | 0.188319 | 0.126867 | 0.021278 | 0.004685 | 0.020881 | 17442 | 33570816 | 1761777 |
| periodic | 4 | 0.148139 | 0.113023 | 0.023169 | 0.009338 | 0.011867 | 34896 | 27131904 | 2239631 |

Timing categories overlap deliberately: inclusive sweep includes plan construction, medium exchange, transport, closure and reductions; closure includes operator transport/reductions; transport includes kernels and halo staging/wait. Exclusive kernel time is separately measured. Initialization and medium-exchange timings for every row, together with D1/D2 results, are in `quiet-performance/summary.json` and `quiet-periodic-performance/summary.json`. No artificial phase sum or performance target claim is made.

## Reproduction and retained artifacts

```sh
export MAP_DEPENDENCY_ROOT=/Users/nanami/workspace/2608_MAP/build/step2
export CMAKE=/Users/nanami/workspace/2608_MAP/build/step2/local-python/cmake/data/bin/cmake
export BUILD_JOBS=2
scripts/build --preset cpu-serial-release --ndim 3 --ncomp 3
mpirun -n 4 build/step2/cpu-serial-release-3d3v/rt_distributed_test
python3 solver/tools/rt/qualify_stage2.py --run docs/RT_STAGE2_CASE_PLAN.json \
  --evidence /absolute/new-evidence-directory
scripts/validate-rt /absolute/one-case/output
```

Repeat builds for allowed D/V=(1,1),(1,2),(1,3),(2,2),(2,3),(3,3), using both cpu-serial-debug and cpu-serial-release. The raw matrix receipts preserve each exact command and output. Standalone `scripts/run-rt --ranks N` is the normal v2 entry point; all source, build and binary identities must agree before formal execution.

Final raw evidence is retained at `/Users/nanami/workspace/2608_MAP/rt-stage2-work/build/rt-stage2-evidence-d56982d`. Inputs, global HDF5 fixture files, every rank shard, output manifests, command stdout/stderr, dense-reference NPZ arrays, build receipts, timing data and failure artifacts are retained. Large generated data remain outside Git; `docs/RT_STAGE2_EVIDENCE.json` indexes their identities.

## Failure and rework record

1. Prototypes leading to 72ffbee: reviewed and reworked communication buffers, data residency, true sign-group batch kernels, Kokkos moment/source/divergence kernels, communicator isolation, geometry guards and cache semantics. Development smoke data remain in `build/rt-stage2-smoke`.
2. 5a78558: energy normalization and unit-aware Qdiv checks were corrected. Its first formal case solved successfully but receipt serialization failed on a NumPy boolean. The corrected validator converts checks to native bool. The earlier matrix includes development builds around this Python-only change and is retained as superseded evidence, not final acceptance evidence.
3. Small-grid preflight found D2 mod3 partial-zero media have real unanchored diagonal vacuum classes. The independent review confirmed this. The approved revised plan changes only the D2 success pattern to isolated zero cells and preserves the old pattern as `legacy-D2-mod3-vacuum-class`.
4. The original D3 mod3 tau=1e-6 case reached the unchanged operator bound. Keeping the solution constant separate from its fluctuation, including projected Krylov updates, resolved cancellation without changing equations, tolerances or iteration limits. Original failures and corrected outputs remain in `build/rt-stage2-preflight-serialization-fix` and `build/rt-stage2-preflight-splitconstant`.
5. 7eacc5b reran the original strict plan: all individual cases passed, with the two Fourier adjacent-order aggregate failures retained at `build/rt-stage2-evidence-7eacc5b`; its qualifier exited 2. The parent independently reproduced the discrete-symbol behavior.
6. 40979cb added three missing checks on output-publication MPI collective return codes. Its rerun was explicitly stopped when the user approved the narrow Fourier gate revision; the partial raw directory remains retained.
7. d56982d froze the approved Fourier criteria, independent discrete-response module and permanent dense/reference cross-check together with those MPI checks. Every final build and all 474 actual cases were rerun under one new source identity. The new gates pass, while old orders and strict failures remain explicitly reported.

The working candidate passed the user-approved qualification. The parent reports its independent final-source build, raw-field/CSR, holdout, mutated-output, and EOS/MHD baseline comparisons also passed. This execution report records executor evidence; merging and publishing remain with the main agent.
