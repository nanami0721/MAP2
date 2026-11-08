# MAP：共享维度核心的 Euler / 理想 MHD 求解器

C++17 + MPI + Kokkos，FP64，固定笛卡尔多块网格。通过编译选择空间维度 D 和矢量分量数 V：**1D1V、1D2V、1D3V、2D2V、2D3V、3D3V**。默认 2D3V。各配置共用 `src/nd/` 中的数值实现，CPU 和 CUDA 共用源代码。新增解析氢与太阳混合物 EOS 本轮在 CPU 上验收；下面已有的理想气体 CUDA 用法保持适用，新增物理的实际 GPU 验收安排在后续平台阶段。

## 构建与运行

在项目根目录使用以下入口。需要 C++ 编译器、MPI 和 Python；`scripts/bootstrap` 安装项目锁定的 Kokkos/HDF5/CMake 等依赖，不安装 MPI、GPU 驱动或 CUDA SDK。

```bash
scripts/bootstrap
scripts/build --preset cpu-serial-release --ndim 3 --ncomp 3
scripts/run --preset cpu-serial-release --ndim 3 --ncomp 3 \
  --input solver/inputs/nd/khi-3d3v.ini --ranks 2 \
  --run-dir runs/my-khi3d --no-vtk
PYTHONPATH=build/step2/validation-python python3 scripts/validate_mhd.py --run-dir runs/my-khi3d
```

省略 `--ndim` 和 `--ncomp` 使用 2D3V。构建目录为 `build/step2/<preset>`；非默认配置追加 `-1d1v` 等后缀。`scripts/run` 必须选相同配置。直接 CMake 的对应选项为 `MAP_NDIM`、`MAP_NCOMP`；非法组合在配置阶段拒绝。

NVIDIA 上选择 `cuda-release`，先配置实际 CUDA/MPI 工具链。在 amax 可使用 `scripts/amax-env`；实际测试设备是 RTX 5880 Ada。双卡从每张卡一个 MPI rank 开始：

```bash
scripts/build --preset cuda-release --ndim 3 --ncomp 3
scripts/run --preset cuda-release --ndim 3 --ncomp 3 \
  --input solver/inputs/nd/khi-3d3v.ini --ranks 2 \
  --binding-mode isolated --transport host-staging \
  --run-dir runs/my-khi3d-gpu --no-vtk
```

## 用户配置

`solver/inputs/` 保存输入例子；`inputs/nd/` 提供六配置的小型例子。用户通常编辑 `.ini` 并调用 `scripts/build`、`scripts/run`、`scripts/validate`。每次运行使用新目录，避免覆盖已有结果。

| 设置 | 用途 |
|---|---|
| 编译 `--ndim D --ncomp V` | 决定空间方向与物理分量；修改后重新编译 |
| 输入 `ndim`、`ncomp` | 可选一致性检查，不能改变二进制布局 |
| `physics`、`problem` | `euler` / `ideal_mhd` 和初始问题 |
| `eos` | `ideal_gas`（默认）、`hydrogen_saha`、`solar_lte_table`、`solar_free_energy_table` |
| `unit_density,unit_length,unit_velocity` | 物理 EOS 的 cgs 单位尺度；温度返回 K，电子密度返回 cm^-3 |
| `eos_table,eos_table_sha256` | 太阳混合物表与精确 SHA256；相对路径以输入文件目录为基准 |
| `riemann` | 理想 MHD 默认 `hlle_mhd`，物理 EOS MHD 默认 `hlld_general`；Euler 默认按 EOS 选择 `hllc_ideal/general` |
| `nx,ny,nz`、`block_nx,block_ny,block_nz` | 全域及块大小，活动方向必须整除；非活动方向长度为 1 |
| `boundary_x/y/z` | 活动方向的边界；MHD 支持 periodic/outflow，Euler 还支持 reflecting |
| `ct` | `uct_hll`（默认）或 `uct_contact` |
| `cfl` | 默认 0.3，允许 `0 < cfl <= 0.95`；按活动方向信号速率求和 |
| `packs_per_rank` | 可选正整数；CPU 默认 4，设备后端默认 1 |
| `t_end`、`output_times` / `output_dt`、`checkpoint_times` | 终止时刻、输出与检查点计划 |
| `magnetic_x/y/z`、`velocity_x/y/z` 等 | 按所选初始问题解释；显式请求禁用分量会报错 |

`cfl=0.95` 是输入上限，并非对所有问题验证过的推荐值。Pack 默认值是现有测量的起点，可以按平台调整。`--diagnostics events` 是默认诊断频率；`every-step` 用于调试，`off` 关闭可选诊断但保留阶段安全检查。`--profile` 排除前 20 个已接受步，要求实际运行超过 20 步。

## 数值布局与并行

MC 重构、SSPRK2。理想气体保持原 MHD HLLE / Euler HLLC 默认路径；物理 EOS 使用 Euler HLLC/PVRS 与 MHD HLLD，带计数的 HLLE 回退。有限磁场使用分侧 Davis 外波速；有效 PVRS 波速在后续 HLLE 回退时保留，PVRS 估计失败才保留原分侧波速。`hllc_davis`、`hlle_general` 是显式 Euler 比较选项。一个完整 RK 步使用同一个 dt；仅最终阶段计算下一步的 CFL，两个阶段均检查合法性。失败时全局回滚并缩短 dt，不添加压力/能量 floor 或磁能修正。

| 配置 | MHD 单元守恒量 | 独立面磁场 |
|---|---|---|
| 1D1V | rho, mx, E | Bx |
| 1D2V | rho, mx, my, E, By | Bx |
| 1D3V | rho, mx, my, mz, E, By, Bz | Bx |
| 2D2V | rho, mx, my, E | Bx, By |
| 2D3V | rho, mx, my, mz, E, Bz | Bx, By |
| 3D3V | rho, mx, my, mz, E | Bx, By, Bz |

Euler 只存 rho、启用的动量分量和 E。活动方向 B 使用面中心 View；三维 Ex/Ey/Ez 在棱上，完整离散 curl 更新面场。2D2V 仍需几何上的 Ez；一维法向 B 保持常数，横向 B 由有限体积感应通量演化。

MPI 分配连续全局块编号；每个 rank 的块按 Pack 批量组织。主要数组常驻选定执行空间，同 rank 交换在设备上完成；跨 rank 使用显式 host staging，经 MPI 传输边界缓冲区。三维 ghost 包含面、棱和角；重复面、通量、棱电场按统一 owner 同步。尚无 AMR 或动态负载均衡，也不假设 MPI 支持设备地址直传。

## 输出与重启

新输出采用 **HDF5 schema 4**，增加 EOS、表/原子/丰度身份、单位和能量零点。原 schema 3 检查点可作为旧版理想气体输入直接重启，不能解释为物理 EOS。原始字段包括：原始 U、活动面 B、派生场和包含 D/V、中心位置、时钟、配置与构建身份的元数据。每个 shard 有 SHA256；完整事件写入后原子发布。只有 checkpoint 可以重启，snapshot 不可以；同一 D/V 可更换合法块、rank 和 Pack 分解，不能跨 D/V 重启。

```bash
scripts/run --preset cpu-serial-release --ndim 3 --ncomp 3 \
  --input solver/inputs/nd/khi-3d3v.ini --ranks 1 \
  --restart runs/my-khi3d/event_0001/manifest.json \
  --run-dir runs/my-khi3d-restart --no-vtk
```

原 schema 2 的 2D3V MHD checkpoint 需显式离线转换；原文件只读，转换后保存原始来源信息：

```bash
PYTHONPATH=build/step2/validation-python python3 scripts/migrate_schema2.py \
  --manifest /path/to/old/checkpoint/manifest.json \
  --output /path/to/new/converted-checkpoint
```

旧 schema 1 Euler checkpoint 没有迁移工具；旧 schema 1/2 数据仍可用历史读取器分析。`validate_mhd.py` 和 `validate --suite diagnostics` 自动选择 schema 3/4 读取器；比较、重启和后端验收要求实际参考运行。单次平滑误差不是收敛验证。三维绘图输出明确标出选取的 z 切片。

`scripts/regress --suite basic --ranks 2` 已适配默认 2D3V；`backend` 可检查已有的实际 CPU/CUDA 运行对。历史 `regress` 的 `multi-gpu/restart/decomposition/khi` 自动流程尚未适配 schema 3/4，会明确返回 pending（退出码 3）。这些功能本身的本轮验收由专门驱动完成；已有输出可使用 `scripts/validate --suite restart/backend/diagnostics` 核查。新维度不直接套用固定二维的历史输入。

## 源码入口与范围

当前流体求解器入口为 `src/nd/main.cpp`，共享核心包括 traits/state/numerics/exchange/initialize/io/driver。活动依赖还包括 `src/core/config.hpp`、`src/platform/binding.hpp`、`src/eos/general.hpp`、`src/eos/load_table.hpp`、`src/eos/load_free_energy.hpp`、`src/eos/free_energy.hpp`、`src/eos/units.hpp` 和 `src/io/sha256.hpp`。旧 `src/main.cpp`、`src/mhd/`、`src/hydro/` 等留作基线资料，其数值内核已不用于当前求解器；可选 `MAP_BUILD_LEGACY_TESTS=ON` 只测试旧基线。`nd_numerics_test` 调用当前生产更新算子。

`uct_contact` 的法向选支速度仅在左右异号且相消到局部特征速度的舍入尺度时取零，进入原有零速平均分支；同号微小速度保留符号，不修改物理状态或 Riemann 通量。该规则已覆盖 CPU/CUDA 与单位重标定检查。

`uct_contact` 的来源及 GPLv3 条件见 [ALGORITHM_SOURCES.md](ALGORITHM_SOURCES.md)；保留归属，不以改写语言或泛化维度代替来源说明。旧 CT 名称 `hll_uct`、`amrvac_uct_contact` 仍可作为输入别名。

维度核心原验收见 [独立验收记录](../dimension-six-review/ACCEPTANCE.md)，新增 EOS 见 [设计与来源](docs/EOS_CPU_ROUND1.md)、[CPU 数值验收](docs/EOS_CPU_ROUND1_ACCEPTANCE.md) 和 [物理数据/重建命令](data/eos/README.md)。开发阶段见 [ROADMAP](../GPU_MHD_DEVELOPMENT_ROADMAP.md)。当前 CPU 范围包含理想气体、解析氢、第一轮稀薄 LTE 太阳混合物与统一自由能非理想平衡扩展，运行于固定笛卡尔 Euler/理想 MHD 框架。自由能后端的 Model S/Falc82 及邻域覆盖、六 D/V、两种 CT、MPI 和重启已独立验收。[本轮物理与生成命令](docs/EOS_CPU_EXTENSION.md) · [当前 EOS 物理报告](docs/EOS_PHYSICS_REPORT_ZH.md)。完整大气耦合、非平衡电离、AMR、跨节点及新增物理的 NVIDIA/国产设备验收按后续阶段推进。

物理 EOS 的 CPU 例子：

```bash
scripts/build --preset cpu-serial-release --ndim 1 --ncomp 1
scripts/run --preset cpu-serial-release --ndim 1 --ncomp 1 \
  --input solver/inputs/eos/solar_free_energy/solar-dissociation-n128.ini --ranks 1 \
  --run-dir runs/my-solar-eos
scripts/validate --suite diagnostics --run-dir runs/my-solar-eos
```

表身份与单位必须和重启一致；迁移后可用 `validate --eos-table PATH` 或绘图的同名参数指定同一 SHA 的新位置。自由能表的 owning Kokkos Views 为 1,859,864 B/rank，第一轮 `solar_lte_table` 表约为 665 MB/rank。性能与实际设备验收分别记录。


## 静态灰 LTE 辐射形式解

阶段 1 的独立入口 `map_rt` 已完成 CPU 验收，公共模块为 `src/rt/rt.hpp`。支持六 D/V 配置中的一至三维空间，采用单块、单 rank、给定 T/χ 和入射边界，输出全部方向强度、J、F、Qabs 及 Qdiv。线性基线按用户确认的一维 ≥1.8 阶、二维／三维 ≥0.9 阶验收，高阶插值安排在阶段 4。

```sh
scripts/build --preset cpu-serial-release --ndim 2 --ncomp 3
scripts/run-rt --preset cpu-serial-release --ndim 2 --ncomp 3 \
  --input solver/inputs/rt/manufactured-2d.json --run-dir runs/my-static-rt
scripts/validate-rt --run-dir runs/my-static-rt
```

方向相关边界数组需匹配求积顺序，GL 的 μ 从正到负排列。详细输入约定、LSE_S4／GL 角度误差、能量诊断和完整资格命令见 [静态 RT 使用说明](docs/RT_STAGE1_CPU.md)，核查记录见 [独立验收](../rt-stage1-review/INDEPENDENT_ACCEPTANCE_REPORT.md)。下一阶段接入多块、MPI 与周期边界闭合。
