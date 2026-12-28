# MAP 平台适配基准与回归记录

2026-12-28 · [路线图](../GPU_MHD_DEVELOPMENT_ROADMAP.md) · [源码索引](../README.md) · [验证数据](pre-port-results.json)

## 版本选择

首选 `baseline/pre-port-v1` 做工具链迁移。它同时包含太阳和深层算例，默认走 CPU Serial，使用 MPI 做进程间交换。要复核早期 200 G 磁对流，请切到 `baseline/solar-cuda-200g-v1`。该版本的完整双卡轨迹与早期 CPU32 轨迹采用不同的 HLLD 实现。

| 用途 | Git 版本 | 求解器 SHA-256 前缀 |
|---|---|---|
| CPU32 的 200 G 历史对照 | `35e510c` | `c3c63364a231` |
| 双卡 200 G 连续运行，原始数值提交 d6383bc | `5ce9750` | `091c652c1ea0` |
| 追加 HLLD 单星压强准入测试，原始提交 f796c9c | `8276082` | `b01461a5ddfd` |
| P0 分层对流、冷热源与分层账 | `8520f64` | `37bbf0b16062` |
| P1 加种、磁能诊断、检查点和弱场测试 | `5f75491` | `42882265d745` |

在仓库根目录运行 `python3 scripts/source_hash.py solver`。该摘要包括测试及指定数据目录，排除运行生成表、算例和脚本。二进制、运行输入和表文件分别核验。公开 P0/P1 使用 24×24×12 的短程算例，物理研究中的长序列、原场及检查点由实验方另行管理。

## 工具链和最小回归

需要 C++17、MPI、CMake 3.23 或更新版本和含 NumPy、h5py 的 Python。依赖版本与散列见 [dependencies.lock](../solver/dependencies.lock)。可在适用平台运行 `scripts/bootstrap`。在已配好依赖的机器上，将 `MAP_DEPENDENCY_ROOT` 指向包含 `deps/kokkos-4.5.01` 与 `install/hdf5` 的目录，确保 `mpicxx`、`mpirun` 和 `cmake` 在 PATH 内。也可用 `CMAKE` 指定可执行文件。Python 依赖装在该目录下时，设置 `PYTHONPATH` 包含其中的 `validation-python`。

```bash
scripts/build --preset cpu-serial-release --ndim 3 --ncomp 3
scripts/check-pre-port
```

[回归入口](../scripts/check-pre-port) 在新目录运行，并打印结果位置。要求至少两个可用 MPI 进程。包括基础数值、EOS 与压强回退、辐射面、磁壁、180 组弱场通量、两种 CT 的快速场环与三向波动、成对冷启动、热账和磁种子重启。加种从严格零面场父态派生，普通续算关闭加种选项，负例必须按预期拒绝。详见[深层输入说明](../solver/inputs/deep/README.md)。

六种维度使用同一构建入口，依次选 `1 1`、`1 2`、`1 3`、`2 2`、`2 3`、`3 3`。针对 3D3V 的双进程示例如下。

```bash
out=$(mktemp -d)
bin=build/step2/cpu-serial-release-3d3v
mpirun -np 2 "$bin/map_solver" --input solver/inputs/nd/khi-3d3v.ini \
  --run-dir "$out/khi" --diagnostics every-step --no-vtk
python3 scripts/validate_nd.py --run-dir "$out/khi"
```

1D 选择 [entropy](../solver/inputs/nd/) 输入，2D 与 3D 选择 KHI，文件名与编译维度对应。默认 2D3V 构建目录不带维度后缀。1D1V 可运行 [闭合太阳柱](../solver/inputs/phase4/solar-column-closed.ini) 与 [灰辐射资格柱](../solver/inputs/phase4/solar-column-grey-qualification.ini)。后者显式使用资格表。六份名称含 coarse-candidate 的历史试验输入还需要外部粗表，不能与随仓库的资格表混用。

NVIDIA 版本采用 `scripts/build --preset cuda-solar-release --ndim 3 --ncomp 3`。按实际可见设备选择一个或两个 MPI 进程，分别用新的输出目录重复上述小算例。硬件前提为 CUDA、受支持的主机编译器及 Ada 8.9 配置。太阳资格预设仅对 map_solver 使用 `--fmad=false`。初次移植要核对舍入对 HLLD 分支的影响。各设备的编译选项和绑定方式须由实际工具链决定。

## 本次独立复核

**CPU。** 从干净克隆构建 3D3V 全目标。其余五种配置分别构建求解器、数值和 EOS 通量测试。六配置双进程各三个原场时刻通过分片散列、覆盖、共享面、正性、散度和收支检查。最大归一磁散度为 2.02×10⁻¹⁶ 以内，最大相对守恒残差为 2.67×10⁻¹⁵ 以内。闭合太阳柱、40 步灰辐射资格柱、独立 3D 制造解及双进程 mixed-D3 均通过。后两个使用 map_rt 和独立验证器。

**深层。** 快速弱场演化共 16 例，比较了两档网格和两种 CT。两档种子及重分块检查的最大压强误差为零，最大 Δx‖∇·B‖∞/Bᵣₘₛ 为 6.80×10⁻¹⁶ 以内。单卡及双卡短程终点、CPU 与 CUDA 双向恢复、同一无磁父态派生的 CPU 与双卡加种结果，其守恒变量和面场均逐值相同。KHI 的两端输入散列相同，默认 CPU 每进程 4 个 Pack、GPU 每进程 1 个，终点守恒量和格心磁场逐值相同。快速测试用于回归，长时间场环的耗散随网格和 CT 而变，不能从短测推断自激。

**太阳。** 使用 64×64×70 网格、同一份 2040 s 无磁母态、统一自由能 EOS、Castelli Rosseland 灰表、竖直 200 G 和双精度。历史数据身份见 [CPU 验收](phase4-3-cpu-200g-120s/README.md)。转移到新后端时先比较相同物理时刻，逐分量取最大绝对差并除以该分量 CPU 峰值。比较量包含守恒变量、面场、压力、温度和十项辐射诊断，阈值为 10⁻⁹。

- [顶部 CT 回放](SOLAR_CT_EDGE_REPLAY.md)从 116.995848 s 的父事件恢复。CPU32 与单卡均到第 1603 步、117.036675 s，最大归一误差 4.230×10⁻¹⁰ 以内。
- 本次同源 CPU32 与双卡 CUDA 均从加场时刻推进到 1 s（代码时间 0.01），16 步、零拒步。最大归一差为 4.488×10⁻¹⁰ 以内，来自辐射诊断。守恒变量、面场和温度的最大归一差分别为 8.30×10⁻¹⁵、6.69×10⁻¹³ 和 1.21×10⁻¹³ 以内。
- 早期 120 s 两条完整轨迹分别使用 CT 修正版与后续 HLLD 稳定版，灰光球下沉区有符号竖直磁通份额为 78.82% 与 78.73%。终点最大局部温差为 307 K。本轮未重跑两条全程轨迹。

[验证数据](pre-port-results.json)中的时间为代码单位。太阳算例一个时间单位等于 100 s。KHI 的 CPU 和双卡分别标为 khi-c 和 khi-g。深层成对测试中 c、g、g2 分别指 CPU、单卡和双卡，cg 和 gc 分别表示由 CPU 父态在双卡恢复和由单卡父态在 CPU 恢复，sc 和 sg 表示加种后的 CPU 和双卡。cr 和 gr 是故障步回放。

## 适用限制

低维 Clang 构建对三维磁诊断中的常量索引给出数组边界警告。相关循环由 `if constexpr (D == 3)` 限定，配置解析也拒绝低维深层算例。保留经过验证的数值源码和诊断记录。使用更严格的编译器时应单独复查。平台适配前还应记录各后端 FP64 选项、MPI 主机中转、单卡和多卡的分区与设备映射。此版本尚未在国产加速卡上验收。
