# Final CPU performance evidence

Both frozen D2V3 thermal-only templates completed five sequential quiet repeats on AMAX. Every repeat reaches 0.001 code time = 0.1 s, passes `scripts/validate --suite performance`, has zero rejected attempts, and has positive RHS, EOS, opacity and actual periodic-operator counters. Actual post-exec `/proc` affinity was CPU 2 for all ten runs (physical core 2, socket 0, NUMA 0). `OMP_NUM_THREADS`, OpenBLAS and MKL thread counts were one. MPI was launched with `--bind-to none` inside a fixed CPU2 process tree. No overlapping native/build/table workloads were observed in per-repeat process snapshots.

Hardware: AMD EPYC 7763, two sockets, 64 cores per socket, SMT2, eight NUMA nodes. CPU Serial Kokkos 4.5.1, GCC 9.4.0, Open MPI 5.0.8, FP64. Host topology, process, disk and I/O snapshots accompany raw outputs. Disk had approximately 1.1 TB free. This is CPU timing; no GPU or multi-rank speed claim is made.

Final solver SHA256: `53a9d16b3efc9d3a9fc34aa72c1517275ad8f900966ae69b830301023b2a0e0b`. D2V3 Release binary: `af9f50c946d6f51dbb0f08a7a1934125f0b195e1173d374e3fcb813bf967c017`. Fourteen final-source D2V3 native unit executables passed. Both full-endpoint template preflights with stage audits passed normal diagnostics, and both midpoint checkpoint restarts passed restart validation. Their timings are excluded from performance medians.

| Case | Accepted steps | Median loop s | Median compute s | Median I/O s | Median peak process RSS B |
|---|---:|---:|---:|---:|---:|
| thermal-analytic-perf | 3 | 0.228111935 | 0.159486319 | 0.028205961 | 30982144 |
| thermal-solar-perf | 51 | 4.946408394 | 4.838927798 | 0.039110662 | 33796096 |

`PERFORMANCE.json` retains all repeat values, counters, View memory and EOS/opacity/center-sweep/face/periodic/communication/reduction timers. `MEDIANS_RECOMPUTED.json` independently reconstructs the original `coupled_aggregate.performance_metrics` medians from all ten raw summaries. Inclusive timers overlap and must not be summed. The cases have distinct EOS, opacity, CT and density normalization, so their difference does not isolate EOS cost.

Runtime EOS SHA256 is `14750da6e522b03bd94288c83240948582efd83258654d56219973c4da27eace`; opacity SHA256 is `1eab184170718ad0654ae043595c5fb320be5f589c20f15dc8413dd5fef579ec`. Solar opacity remains qualification-only (`opacity_qualification=1`), with no invented production acceptance ledger.

The frozen performance contract uses `radiation_audit=none`, `MAP_RT_AUDIT_ROLLBACK=0` and `--benchmark-quiet`. The explicit performance validator checks raw endpoints, positivity, divergence, integrals, energy budget and authenticated quiet semantics, and reports zero independently certified raw RK stages. These timing runs do not provide per-step raw energy certification. `TASK_BINDINGS.json` contains the ten actual performance bindings; a full `coupled_aggregate audit` requires the complete all-gates final campaign bundle and is not claimed by this isolated lane.

Preserved history: the first source archive contained a macOS metadata sidecar, giving a mismatched hash; it was removed and rebuilt before numerical runs. A launcher `--version` query failure occurred before native execution. The first successful native repeat initially failed the full diagnostic validator because audit-off quiet output intentionally lacks the per-step ledger. The final explicit performance suite validated that same raw run, and all remaining runs used that suite. These failures remain in the bundle. No physical input or numerical acceptance threshold was changed.
