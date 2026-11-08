# RT 阶段 2 CPU 独立验收报告

2026-11-09，主线程验收。执行者为 GPT-6.1 Sol / Medium 子 agent。

## 验收结论与身份

候选通过用户批准后的全部必需验收项，已快进合入本地 main。正常主线入口复验结果在文末记录。

| 身份 | 冻结值 |
| --- | --- |
| 原主线提交 | `47316a3e1b777750bf1d50cd6e332efa3056fea8` |
| 原 solver SHA256 | `575e29b5e6443443e2e7384db0eeaf60675698501b28418ead90e7a230e53689` |
| 正式测试代码提交 | `d56982dcb8e710cc2c6e5e2556c1576327eecc5c` |
| 含执行报告的最终候选提交 | `2bdd2737dc6c54d1434c2d169c7d184f534d2530` |
| 最终 solver SHA256 | `e5f618f722f0d90232974a524c5248bdfa4e7e2ca17ec0bcfcc9eb3a6c55fa30` |
| 批准后的 474 算例计划 SHA256 | `de12eaca88ef688ef8a2d33ad5ab68d7b54c247bcfd2ecf74a12105418cc40c3` |
| 执行方种子 / 主线程留出种子 | `2026110802` / `2026110803` |

合入前再次逐文件核对 677 个基线版本文件的 SHA256，主线 HEAD 及工作树均符合冻结基线。最终候选相对正式测试代码仅新增两份根 docs 报告，solver 与 scripts 一致。后续主线使用说明和验收报告变更保持上述 solver 摘要。

## 独立验证方法

主线程在 `candidate-final/` 创建不可变代码快照并独立构建，使用自编全局节点 SC 稠密矩阵参考、70 位 Decimal 局地积分系数、约束可达性参考及 Fourier 离散响应分析。参考程序分别构造节点、插值与线性系统。

从每个 rank 的 HDF5 原场重算全局节点归属、坐标、J、三个通量分量、Qabs、Qdiv、体积加热与外边界通量。周期残差使用输出中的接缝 CSR 常量／扰动数据独立扫描重算。最薄介质在补偿表示中核查 RHS 归一化残差，以保留小透射亏损。

| 检查 | 实测结果与证据 |
| --- | --- |
| 独立重建 | 六 Release 配置及 3D3V Debug，共 7 构建、49 永久单测通过，见 `candidate-final-builds.json` |
| 冻结留出样本 | 25 组介质 × 4 布局，共 100 次真实 MPI 运行通过，含 88 成功输出与 12 预期非唯一失败，见 `final-holdout/results.json` |
| API 与输出补充 | 7 次四 rank split-communicator API 测试、4 次仅矩模式、11 次损坏输出拒绝，共 22 项通过，见 `extra-acceptance-final/results.json` |
| 执行方全部正式成功输出 | 459 组原场、辐射矩、能量账目与周期接缝复算通过，见 `EXECUTOR_RAW_RECOMPUTATION_FINAL.json` |
| 安静性能复测原场 | 45 组非周期与 15 组周期原场独立复算通过，见 `QUIET_PERFORMANCE_RAW_RECOMPUTATION.json` 与 `QUIET_PERIODIC_RAW_RECOMPUTATION.json` |
| EOS/MHD 正常入口对照 | MPI2 太阳 EOS 解离激波与 3D MHD KHI，12 个 HDF5 文件、90 个物理数值数组与原主线逐位一致，见 `legacy-entry-final-rechecked/results.json` |

执行方在同一最终源码身份下完成 12 个 Debug/Release 构建、96 个 C++ 永久测试命令及 1 个 Python 参考单测、474 个正式算例。其中 459 个成功输出，15 个预期失败均按定义退出。12 配置的 v1 输入和 LSE_S4/A4 兼容性通过。详细命令、二进制身份与输入哈希保存在执行方证据索引。[执行报告](../docs/RT_STAGE2_EXECUTION_REPORT.md) · [执行方证据索引](../docs/RT_STAGE2_EVIDENCE.json)

## 数值结果

- 稠密参考最大强度尺度误差约 `1.32677e-9`，通过 `1e-8` 指标。不同分区最大差异约 `4.89232e-16`，全强度／仅矩输出的矩差异为零。
- 主线程重算全部正式周期输出的最大 RHS 归一化闭合残差为 `8.30198e-11`，通过 `1e-10` 指标。保留的 D3 局部零吸收、总光学厚度 `1e-6` 原困难算例在最多 28 次算子调用内收敛，独立稠密强度误差约 `1.32677e-9`。
- 平滑制造解按冻结阶数要求通过。D3 N128 的 I/J、F、Qabs 归一化 L1 误差约为 `2.89650e-5`、`2.88714e-6`、`2.89650e-4`，能量残差为 `0.559591%`。
- 能量残差使用 `abs(volume_Qabs + outward_flux)/(volume_abs_Qabs + absolute_outward_flux)`。1% 门槛用于预定平滑加密算例，粗网格随机非平滑介质另外报告空间截断残差。

## 用户批准的周期 Fourier 判据修订

线性上游插值在多维产生方向相关数值扩散，角度矩的误差项在预渐近网格上相互抵消。D3 J/Q 的 N16→32→64→128 相邻阶数为约 `−1.979218`、`0.292833`、`0.699123`。D2 J/Q 首段为 `0.868317`，D3 I 首段为 `0.865879`。原严格相邻阶数门槛失败及其原始输出完整保留。

用户明确批准仅替换周期 Fourier 项的判据。全部实际 N16/32/64/128 原场及连续解误差保留，实际 I/J/F/Qabs 必须与独立离散 Fourier 响应一致至 `1e-8`，最细连续解 L1 误差仍须 ≤`1e-3`，并通过 N512/1024/2048 解析离散响应检查 D1≥1.8、D2/D3≥0.9 的渐近阶数。制造解及其他门槛继续执行原标准。

独立参考采用

\[
H=\frac{\psi_u W+\psi_d}{1-e^{-\Delta\tau}W},\qquad
H_{\mathrm{continuous}}=\frac{\chi}{\chi+i\boldsymbol n\cdot\boldsymbol k}.
\]

12 组实际 Fourier 输出与独立离散响应的最大归一化误差为 `7.32477e-12`。D3 N128 J/Q 连续解误差为 `8.33818e-5`。解析响应的 D3 J/Q 最后两段阶数为 `0.966193`、`0.983211`，I 为 `0.995376`、`0.997684`，全部维度和场通过渐近阶数门槛。

N512/1024/2048 数据来自解析离散响应求值。主线程按有限网格精确相位平均，执行方按连续均匀相位平均 `2/pi`，两者均通过并分别记录。完整结果见 `FOURIER_REVISED_INDEPENDENT_FINAL.json`。[批准记录](USER_APPROVED_FOURIER_ACCEPTANCE.md) · [判据说明](../docs/RT_STAGE2_FOURIER_ACCEPTANCE.md)

## 返工与验收程序修正

1. 修正六 D/V 列表，展开冻结算例与误差定义，重新检查源代码可读性。
2. 将整场波前传输改为驻留 View 与边界打包，落实同符号方向批处理、设备可调用物理算子及 seam-only Krylov 传输。
3. 补充几何溢出、NaN、View 形状、缓存集体一致性、调用方 communicator 及 MPI 返回码检查。
4. 修正能量归一化、检查器量纲容差及 NumPy 布尔值 JSON 序列化。
5. 独立参考确认旧 D2 mod3 局部真空介质具有真正无约束闭环，将其保留为预期失败项，D2 成功样本使用孤立零点。D1/D3 原样本保留。
6. 原 D3 极薄周期介质迭代停滞，经常量／扰动分离存储和 Krylov 投影返工后通过原容差与迭代上限。
7. 主线程最初 EOS/MHD 比较器将 uint8 编码的 provenance `metadata` 误列为物理数组，触发源码身份差异。修正比较器后在新目录复跑，90 个物理数组全部一致。旧检查失败记录保存在 `legacy-entry-final/`。
8. 按用户批准修订周期 Fourier 项，最终代码重新完成全部正式资格测试。先前候选、失败与中止记录保留。

初始审查问题已逐项关闭。[审查过程](REVIEW_LOG.md)

## 性能与当前适用范围

实际平台为 Apple M5 Pro / Mac17,9，64 GiB 内存，Apple LLVM 15.0.0，Kokkos Serial 4.5.1，Open MPI 5.0.5，HDF5 1.14.6。执行方在主线程停止构建、MPI 和大原场分析后进行安静五次重复测量。

| 24³、24 方向 | MPI 1 | MPI 2 | MPI 4 |
| --- | --- | --- | --- |
| 给定入射的扫描包含时间中位 / s | 0.120375 | 0.069832 | 0.043635 |
| 周期 Fourier 扫描包含时间中位 / s | 0.191272 | 0.188319 | 0.148139 |

这些为独立运行冷求解，扫描时间包含计划构造，closure 包含算子扫描与归约，各类别时间有重叠。周期小网格的通信和全局归约成本明显，后续优化需保留同精度比较。

仅矩模式的工作强度随方向批大小增长。代表性 MPI2/Pack4 案例的 batch 1/3/8/24 每 rank 工作强度为 2304/6912/18432/55296 B，全方向边界输入始终为 55296 B。总内存仍受角度数影响。正式矩阵的最大单 rank RSS 为 2,547,286,016 B，出现在三维 N128 制造解。

本阶段覆盖静态灰 LTE 纯吸收、固定均匀多块、一至三维和单机 MPI。EOS／真实 opacity／物质能量推进、耦合重启回滚进入阶段 3，高阶、多频组和散射进入阶段 4，新增物理的 NVIDIA、国产平台和跨节点验收按路线后续推进。

## 主线正常入口与发布

合入后主线 12 个 CPU Debug/Release 配置重新构建，84 个永久单测命令全部通过。D1 极薄非均匀全周期、D2/D3 混合边界各完成 MPI2 全强度与仅矩输出，共 6 次 v2 正常运行，全部经 `scripts/validate-rt` 和独立原场／周期残差检查。默认 D2V3 Debug 的 v1 制造解正常入口与验证也通过。主线源码摘要再次核对一致，结果见 `mainline-entry/results.json`。

ROADMAP、根 README、solver README、仓库布局和源码快照清单已同步更新。推送目标为用户个人私有仓库 `git@github.com:nanami0721/MAP2.git` 的 main。提交后远端 HEAD 核对记录保存于本地 `publication.json`，其中包含本地与远端完整提交及源码摘要。

## 证据与复现

独立参考、测试驱动、冻结计划和选定 JSON 结果纳入 Git。不可变源码快照、构建目录、HDF5 原场及完整日志保存在本地 `rt-stage2-review/` 和 `rt-stage2-work/build/rt-stage2-evidence-d56982d/`。Git 中的证据索引保留其 SHA256，重跑使用新的证据目录。

```sh
python3 rt-stage2-review/prepare_holdout.py
OPENBLAS_NUM_THREADS=1 python3 rt-stage2-review/generate_dense_references.py
python3 rt-stage2-review/run_holdout.py --candidate /absolute/candidate \
  --evidence /absolute/new-holdout-evidence
python3 rt-stage2-review/audit_executor_outputs.py \
  --evidence /absolute/executor/numerical --output /absolute/new-audit.json \
  --source-hash e5f618f722f0d90232974a524c5248bdfa4e7e2ca17ec0bcfcc9eb3a6c55fa30
```

新增的独立稠密参考生成入口已对全部 22 组唯一解重新生成检查，与原冻结参考的最大尺度差异为 `8.15386e-16`，另确认 3 组非唯一介质，见 `DENSE_REPRODUCTION_CHECK.json`。

`prepare_holdout.py` 在已有冻结输入目录存在时会拒绝覆盖，应在新 checkout 生成参考输入。构建及运行需要相应本机 MPI 权限与 `build/step2` 依赖。
