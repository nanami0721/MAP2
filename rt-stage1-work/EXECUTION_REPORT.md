# Stage1 linear SC CPU execution report

The final static gray LTE pure absorption short-characteristics candidate passes the user-approved linear-baseline criteria. It is ready for the parent's independent acceptance and promotion; this work has not modified mainline.

## Frozen implementation and criteria

Final candidate: `/Users/nanami/workspace/2608_MAP/rt-stage1-work/final-linear-candidate`. Compiled-source SHA256: `481f5aec877010935ffbd300fa6291a6789c0829f1403871d9e4897e296d6778`.

The exact delta from the pre-decision 8c8c source comprises only `solver/tools/rt/qualify.py` and `solver/src/rt/README.md`. Numerical `rt.hpp`, standalone `main.cpp`, static data, wrappers and common build declarations are byte-identical. `FINAL_SOURCE_DELTA.json` provides both old/new per-file hashes. All 74 final RT HDF5 outputs are independently bitwise identical, dataset by dataset, to the preserved 8c8c outputs (`FINAL_NUMERICAL_EQUIVALENCE.json`).

`FINAL_FROZEN_PLAN.json` was frozen before these formal runs. Its criteria are consumed by the qualifier: manufactured D1 orders >= 1.8, D2/D3 >= 0.9; finest normalized I/J/F/Qabs errors<=1e-3; energy residual<=1%. Higher-order upstream interpolation remains Stage4. The original stricter-plan failures remain unchanged. Policy tests demonstrate that restoring 1.8 in D2/D3 recovers exactly 8 original failed gates, and tightening fine-error or energy values triggers the corresponding assessment failures.

## Final-source validation

| Check | Result | Evidence |
|---|---|---|
| Six D/V Debug + Release builds | 12/12 pass | final-qualification/build-*.json |
| Existing permanent + new RT tests | 84/84 pass | final-qualification/test-*.json |
| Frozen RT physical cases | 74 completed; all approved gates pass | final-qualification/assessment.json |
| Failure cases | 12/12 explicit rejections; no success publication | final-qualification/negative-results.json |
| Actual mpirun 1 / mpirun 2 | successful size 1; executable size 2 rejection | final-qualification/mpirun-one-command.json and negative/multi_rank/command.json |
| Same-D/different-V | all RT arrays bitwise equal | final-qualification/dimension-equality.json |
| Legacy ideal and real solar-EOS MHD regression | 12 cases; 36 snapshots; 276 numerical datasets bitwise equal to rebuilt fd17 baseline | final-regression/results.json |
| Anisotropic count1/2, ties/nextafter ties/grazing exact vacuum data | 6/6 pass; max normalized I error <= 1.64e-16, Qabs=0 | final-geometry-exact/assessment.json |

Independent Python validation recomputes Planck B, J/F/Qabs, Qdiv from face fluxes, volume heating, outward boundary flux and the discrete Qdiv-flux telescoping identity. Analytic fixtures and whole-characteristic layered references do not share the C++ SC stencil.

## Manufactured accuracy and energy

L1 scales are Bstar for I/J, 4pi Bstar for vector-L1 F, and4pi Bstar/L for Qabs, with L=1e8cm and Bstar=sigmaSB*6000^4/pi.

| D | I/J minimum order | F minimum order | Qabs minimum order | Largest normalized N64 field error | Finest energy residual | Energy N |
|---|---|---|---|---|---|---|
| 1 | 1.9375506 | 2.1239587 | 1.9375506 | 3.82194446e-05 | 0.00200246525 | 64 |
| 2 | 1.2733675 | 1.2195521 | 1.2733675 | 0.000244912775 | 0.00684632694 | 64 |
| 3 | 1.093437 | 1.1192093 | 1.093437 | 0.000599032218 | 0.00559591374 | 128 |

Linear upstream intensity interpolation introduces accumulated transport diffusion in D2/D3; the implementation is not described as globally second order in multiple dimensions. The original D3 N64 energy residual 1.149668% remains a recorded refinement failure. The explicitly authorized D3 N128 case gives 0.559591%, passing the unchanged 1% threshold.

Local coefficients: independent 90-digit Decimal maximum relative error7.796481501e-15, below 5e-13; nonnegative source weights and exact zero depth verified. A4/GL normalized moments pass 5e-14, including A4 fourth moments. Exact 1D axial/oblique thin/thick slabs, multi-D equilibrium/axial slabs and invariant vacuum fixtures pass 1e-10 normalized maximum error.

All layered tau 0.01/1/100 finest I/J/F and per-direction errors pass 1e-3, including compatible1D embeddings in D2/D3. Continuous slab angular checks distinguish analytic discrete-angle quadrature error from actual map_rt spatial error; GL32 passes 1e-3 and improves over GL4. A4 is reported separately. Beam centroid/direction, positivity and spread convergence pass. Multi-D oblique nonequilibrium box cases remain spatial-convergence diagnostics; no roundoff-exact claim is made.

## Actual CPU cost

Five repeated 32^3 A4 manufactured runs; Kokkos Serial, float64. Medians in seconds:

- initialization: 0.002426292
- sweep: 0.017047542
- moments: 0.000610916
- io: 0.158513041

Median augmented cell-directions/s:55333255.7. Actual persistent Kokkos View span bytes:17924208. Peak scratch Views, interior throughput, exact compiler/MPI/Kokkos/HDF5 identities and each binary/config/medium/boundary/output SHA256 are recorded in the raw summaries. Host planning containers are not counted as View allocations.

## Scope and preserved evidence

The module solves frequency-integrated cgs n.grad I=chi(B-I), with sigmaSB = 5.670374419e-5, T>0, chi>=0 in cm^-1 and positive Qabs heating matter. D1/2 retain full 3D unit directions without projection renormalization; F always has 3 components. It supports one Cartesian endpoint-augmented uniform block and one MPI rank. MPI/block transport, periodic closure, EOS/real-opacity energy coupling, scattering, multigroup and GPU acceptance remain outside this Stage1 delivery.

Original frozen v1/v2 candidates, strict-plan raw failures, the N64 energy miss and regression-driver development failures are retained. Original pre-decision handoff/report/checksum index is copied under `predecision-delivery/`; the final index supersedes the root report locations only. Mainline solver/scripts/AGENTS/ROADMAP, dependencies, MAP and reference sources were not edited. The parent owns independent review, promotion and ROADMAP updates.
