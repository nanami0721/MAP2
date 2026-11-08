# 六种编译期维度/分量配置：独立验收

日期：2026-11-02。用户指定 GPT-6.1 Sol / Medium 子 agent 实施，主 agent 独立验收。

**结论：六种编译期D/V配置的功能与数值验收通过，已合入正式主目录；二维执行效率仍有下表所列回退，作为后续优化项保留。**

候选源码 SHA256：`80b946533c0bb0e3a51bad45e76bbdcf41237c93da9fe1f3c89f6c27765de686`。旧正式源码：`74c01d45b536e0fdb77c3dc4ef5965f09a855a85d3f3fbfcdd5b71c81b78260d`。摘要算法见 `scripts/source_hash.py`，覆盖 CMake、源代码、测试及锁定依赖等，不包含 README、输入或脚本；交付文件另存清单。

## 实现与使用

通过 `--ndim D --ncomp V` 编译选择 1D1V、1D2V、1D3V、2D2V、2D3V、3D3V，默认2D3V。数值核心共用 `solver/src/nd/`；D决定空间导数、面B、邻接方向，V决定动量与磁矢量分量。未启用方向无常规ghost，未启用物理分量不分配演化数组。2D2V仍需要几何Ez。

活动方向B使用权威面场，3D由Ex/Ey/Ez离散curl推进；非空间磁分量留在单元守恒量中，通过有限体积感应通量推进。1D法向B保持常数。保留FP64、MC、HLLE/HLLC、SSPRK2、sum-CFL及CPU4/GPU1默认Pack。主要状态常驻执行空间；设备核使用非拥有View句柄，host持有生命周期。MPI仍使用显式host staging。

新HDF5 schema 3记录维度/分量与字段位置，支持同一D/V跨块/rank/Pack/后端重启。旧schema 2 MHD检查点须只读离线转换，原文件保留。旧schema 1 Euler检查点暂无迁移器。

## 独立核查证据

| 项目 | 最终版本结果 | 原始记录 |
| --- | --- | --- |
| 六CPU配置和用户例子 | 实际二进制/cache SHA与六例原场通过 | `user-examples-80b946/RESULTS.json` |
| CPU矩阵原场 | 86运行；max normalized divB 4.72e-16，周期守恒4.44e-16 | `CPU_RAW_AUDIT_80b946.json` |
| 原二维Euler/MHD | 9项全部通过，max归一化原场差3.31e-15 | `REGRESSION_80B946.json` |
| 三维三方向Alfvén PDE | x/y/z、两CT、16/32网格共12运行；六组阶数约2.1045，循环旋转一致 | `alfven-80b946/RESULTS.json` |
| schema 2迁移续算 | 两CT、改变block/Pack通过，max U差1.23e-15，旧文件不变 | `migration-80b946/RESULTS.json` |
| 验证器防伪 | 真重启通过，fresh冒充重启和错误parent拒绝 | `VALIDATOR_80b946.json` |
| 最终Debug MPI2 | 两CT × 非立方KHI/halo sentinel共4项通过 | `debug-80b946/RESULTS.json`、`DEBUG_RAW_AUDIT_80b946.json` |
| contact原失败复验 | CPU/CUDA1/CUDA2各3时刻；t0逐位相同，终点max U9.72e-16、B4.17e-17 | `CONTACT_TIE_AUDIT_80b946.json` |

远端12个CPU/CUDA构建全部通过实际smoke和设备数值单元测试。`GPU_RAW_AUDIT_80b946.json` 独立检查36份schema3原场，最大归一化divB `6.67e-16`；`GPU_COMPARISON_80b946.json` 的22个配对全部通过，最大归一化场差 `1.1281e-15`。所有运行的source/binary/input/dependency、MPI链接、GPU UUID/绑定及restart parent/hash均核对；父级直接读取远端实际二进制和cache的记录为 `REMOTE_BUILD_IDENTITY_80b946.json`。执行者63项资格结果均为pass，最后完成收据不能覆盖任何失败。

两CT均覆盖3D ABC单/双GPU、跨CPU→双GPU与块/Pack布局重启、真实z扰动KHI及二维挤出控制。异常注入后两rank全状态SHA不变，重试结果与控制一致；完整halo sentinel含空rank/Pack。最终CUDA三平面独立标量oracle最大差 `1.11e-16`，制造curl误差0；contact单位缩放/同号tiny/可分辨均值/非有限保护共8项设备测试失败数0。实际日志在 `dimension-six-work/gpu-80b946/logs/final80-*`。

`NEGATIVE_AUDIT_80b946.json` 核对25项异常/控制收据与最终CPU二进制和日志，全部满足预期。

## 审查中修复的问题

- 初版把旧Euler diagnostic_field点值初始化改成体积平均；恢复原语义后通过旧二维全场回归。
- 泛化初版有明显性能回退；修复内核传参的managed View复制、无效atomic_add(0)、运行时方向分支和冗余交换描述构造等，保留最终仍存在的可测成本。
- 版本219861在含z扰动的3D `uct_contact` KHI中CPU/GPU不一致，父级拒绝合入。阶段原始数据证明：异号法向速度相消到舍入量后发生选支符号差，放大为棱电场差；正常单/双GPU一致，排除MPI分解。
- 最终规则仅在左右法向速度严格异号，且均值不超过 `64 epsilon max(|vL|+cfL, |vR|+cfR)` 时，将contact辅助选支速度规范为零，复用已有HLLE波速。同号tiny流速保留符号；不修改状态、Riemann通量、CFL或floor，不吞掉非有限值。设备测试覆盖单位缩放、可分辨均值与非有限保护。
- 旧资格驱动只记录比较fail却继续写完成收据；最终驱动已修复为fail-fast。219861的失败报告与旧执行收据保留，不作为通过证据；最终版本不得有隐藏的fail状态。

根因和反事实复算见 `CONTACT_STAGE_AUDIT_219861.json`、`CONTACT_VN_SCALE_219861.json`、`CONTACT_EMF_COUNTERFACTUAL_219861.json`；过程见 `REVIEW_LOG.md`。

## 最终性能与已知代价

本轮对照为相同 amax、同 MPI 工具链与绑定、相同 `uct_contact` KHI、block64、CFL .3、20 预热 + 100 计时完整 RK 步；三次重复中位数。CPU32 用1024²/Pack4，GPU用2048²/Pack1，故表格用于各模式新旧比较，不用于CPU/GPU跨网格加速比。旧版为 `e6ab7757…` 的冻结Pack默认值版本，新版为 `80b94653…`。

| 模式 | 旧→新每完整RK步（ms） | 推进耗时变化 | 旧→新初始化（s） | 旧→新整个120步短任务（s） |
| --- | ---: | ---: | ---: | ---: |
| CPU32 | 79.680 → 85.767 | +7.64% | 0.575 → 0.391 | 14.036 → 14.537 |
| 单GPU | 29.225 → 33.273 | +13.85% | 14.100 → 21.033 | 18.397 → 25.856 |
| 双GPU | 17.380 → 19.544 | +12.46% | 8.188 → 11.036 | 11.288 → 14.390 |

原始18次收据及父级复算见 `dimension-six-review/performance-raw-80b946/`、[性能审计](PERFORMANCE_AUDIT_80b946.json)。这些测量不是效率无回退的结论；本轮功能验收通过，后续应优先优化泛维面通量、本地通信和主机初态计算。

此前219861的侵入式单卡剖析只用于定位，不充当最终80b正式计时：40步面通量累计时间0.579→0.663s，状态归约0.170→0.187s，本地pack+unpack0.061→0.092s；MC、原始量恢复、CT与单元更新近乎相同。父级从时间线复算，最后初态host mirror分配→第一次U回传设备区间10.755→19.973s；该区间无Kokkos kernel/copy事件，源代码对应host初态积分。之后到阶段flag分配区间3.273→1.162s。不能把整个启动回退归因于边界图或GPU kernel，也未逐一测量各初态表达式的比例。见 `PROFILER_INTERVAL_AUDIT_219861.json` 和执行者 `PROFILE_KERNELS_219861.json`。

二维状态/暂存内存约增加0.37%（2.410→2.419GB）；单卡设备边界索引映射约215.3→430.7MB，仍是后续优化点。三次重复、单机特定网格并非所有平台最优配置的证明。


## 能力边界

- 本轮为固定笛卡尔网格、理想EOS、Euler/理想MHD；未实现AMR、动态负载均衡、辐射、非理想项或复杂EOS。
- 实测为本地CPU和amax双EPYC 7763/RTX 5880 Ada；国产卡、A6000与跨节点未新增验证。
- 不宣称GPU-aware MPI、GPUDirect或通信计算重叠已实现。
- 正常 `regress basic` 为默认2D3V；`backend`可比较已有真实后端输出。历史 `regress multi-gpu/restart/decomposition/khi` 自动流程未适配schema3，明确返回pending（3），不是静默通过。相应功能使用本轮专门资格驱动及`validate`验证。
- 旧二维目录保留用于来源与基线审查，活动求解器入口是`src/nd/main.cpp`；修改旧`src/mhd/`不会改变当前生产求解器。
- 来源及GPLv3归属保留于 `solver/ALGORITHM_SOURCES.md`。未修改原MAP和参考源码。

## 主目录合入与交付

合入前核对正式solver/scripts与冻结基线一致，并保留副本于 `pre-promotion/`。候选solver/scripts、合并后的README/算法来源说明及六个用户输入已进入正式目录；最终源码SHA保持 `80b946533c0bb0e3a51bad45e76bbdcf41237c93da9fe1f3c89f6c27765de686`。文件清单见 `PROMOTED_FILES_SHA256.json`。

`root-entry-80b946/RESULTS.json` 记录正式根目录的默认2D3V和显式3D3V `scripts/build --preset cpu-serial-release`、生产设备数值单元测试、MPI2 `scripts/run`、`scripts/validate --suite diagnostics`，以及 `scripts/regress --suite basic --preset cpu-serial-release --ranks 2`，全部通过。对应原始场复算在 `root-entry-80b946/RAW_*.json`。这一步使用真正的正式源码入口与新构建，未用开发副本二进制冒充。

[使用说明](../solver/README.md)列出六配置选择、用户参数、变量布局和重启方法；[ROADMAP](../GPU_MHD_DEVELOPMENT_ROADMAP.md)已更新为v0.11，历史Athena/AMRVAC/AGILE性能表保持旧二维版本身份。

