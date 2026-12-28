# MAP

MAP 是面向太阳物理的 C++17、MPI 和 Kokkos 求解器。固定网格 Euler/MHD、太阳灰辐射磁对流和深层热对流共用多块计算核心。当前支持 CPU Serial 与 NVIDIA CUDA，其他加速平台待实机验证。

**平台适配从 [工程基准与验收记录](docs/PORTABILITY_BASELINE.md) 开始。** 该文档列出太阳与深层两个版本的身份、可独立运行的回归以及需要外部输入的历史实验。后续计划见[开发路线](GPU_MHD_DEVELOPMENT_ROADMAP.md)。

## 三维 CPU 回归

需要 MPI、CMake、C++17 和包含 NumPy、h5py 的 Python 3 环境。使用项目依赖目录时可以这样运行。

```sh
scripts/bootstrap
export PYTHONPATH="$PWD/build/step2/validation-python${PYTHONPATH:+:$PYTHONPATH}"
scripts/build --preset cpu-serial-release --ndim 3 --ncomp 3
scripts/check-pre-port
```

测试会创建独立输出目录，覆盖两种 CT、EOS、灰辐射、磁壁、场环、Alfvén 波和加种恢复。[深层对流示例](solver/inputs/deep/README.md)可以从解析初态直接启动。Linux 引导脚本的验证依赖预设针对 x86_64 与 Python 3.8，其他环境可复用已安装的依赖，详见[工具链说明](docs/PORTABILITY_BASELINE.md)。

## 代码在哪里

| 路径 | 内容 |
| --- | --- |
| `solver/src/nd/` | 当前 Euler/MHD 生产入口与共享数值核心 |
| `solver/src/eos/` | 理想气体、解析氢、太阳混合物查表及统一自由能 EOS |
| `solver/src/rt/` | 静态辐射形式解内核与 `map_rt` 入口 |
| `solver/src/core/`、`platform/`、`io/sha256.hpp` | 配置、运行平台和身份校验支持 |
| `solver/tools/` | EOS 数据生成、探针和 RT 参考计算工具源码 |
| `solver/tests/` | C++ 数值单测及入口回归测试源码 |
| `solver/third_party/` | 随仓库提供的依赖头文件、许可证与来源声明 |
| `solver/inputs/` | 可编辑的运行输入 |
| `solver/data/` | EOS 物理数据、必要运行表和 RT 小型样例介质 |
| `scripts/` | 依赖安装、构建、运行、检查与分析入口 |
| `solver/docs/`、`spec/` | 当前模块说明、物理范围与接口规格 |

`solver/src/main.cpp`、`hydro/`、`mhd/` 等早期实现保留为历史基线，当前默认构建的 `map_solver` 使用 `solver/src/nd/main.cpp`。详细目录角色、生成文件和本地开发归档见 [仓库布局](docs/REPOSITORY_LAYOUT.md)。

## 独立辐射转移示例

完成上述依赖准备后，可以单独运行静态辐射转移。

```sh
scripts/build --preset cpu-serial-release --ndim 2 --ncomp 3
scripts/run-rt --preset cpu-serial-release --ndim 2 --ncomp 3 \
  --input solver/inputs/rt/manufactured-2d.json --run-dir runs/rt-example
scripts/validate-rt runs/rt-example
```

静态 RT 样例介质随仓库提供。方向规则可选择 `LSE_S4`、`Carlson_A4`、`GL` 或 `custom`，默认 `LSE_S4`。详细参数见 [RT 使用说明](solver/docs/RT_STAGE1_CPU.md)。

多块与 MPI 的 v2 示例可按以下命令生成并运行，每次使用新的输出目录。

```sh
python3 solver/tools/rt/qualify_stage2.py --fixture mixed-D3 --directory runs/rt-v2-input
scripts/build --preset cpu-serial-release --ndim 3 --ncomp 3
scripts/run-rt --preset cpu-serial-release --ndim 3 --ncomp 3 --ranks 2 \
  --input runs/rt-v2-input/input.json --run-dir runs/rt-v2-output
scripts/validate-rt runs/rt-v2-output
```

输入中的 `block_shape`、`periodic_axes`、`packs_per_rank`、`angle_batch_size` 和 `output_intensity` 控制分块、边界及内存使用。格式、公共 API 和失败状态见 [阶段 2 接口说明](docs/RT_STAGE2_CPU.md)。

流体运行、六种 D/V、MPI、检查点和物理 EOS 用法见 [求解器说明](solver/README.md)。当前 bootstrap 的 Linux 验证依赖路径针对 x86_64 和 Python 3.8，macOS 使用独立 Python 依赖目录。其他工具链需按现有安装说明配置对应依赖。

## EOS 数据

当前统一自由能运行表 `solar-potential-v3.h5` 约 1.9 MB，随 Git 仓库提供。第一轮稀薄 LTE 运行表 `solar-lte-v10-runtime-v1.h5` 为 718,384,452 字节，保存在维护者的独立本地归档中，gzip 压缩后约 504 MB。运行 `solar_lte_table` 样例可按生成说明重建，或取得归档后执行

```sh
python3 scripts/fetch-eos-data --archive /path/to/solar-lte-v10-runtime-v1.h5.gz
```

恢复入口校验压缩文件及解压后表格的固定 SHA256，并安装到输入文件预期路径。表格来源、生成器和重建方法见 [EOS 数据说明](solver/data/eos/README.md) 与 [大文件清单](docs/DATA_ARTIFACTS.json)。当前统一自由能 EOS 和静态 RT 样例所需运行数据均随 Git 提供。

## 当前验收范围

- 基础 Euler/MHD 使用固定笛卡尔多块网格，支持六种 D/V、MPI、两种 CT 和检查点续算。
- 新增 EOS 与静态 RT 已进行 CPU 验收。RT 支持均匀多块、MPI 1/2/4、周期／入射边界组合，以及全方向强度或仅辐射矩输出。阶段 3 的 CPU 主线已接入 EOS、灰不透明度与物质能量更新。太阳不透明度表目前仅支持显式资格模式，数据身份和范围见[阶段 3 交付记录](docs/RT_STAGE3_DELIVERY.md)。
- 太阳灰磁对流和深层对流已有 NVIDIA 短程对照。完整的 200 G 运行范围、版本差异及跨后端验证见[基准记录](docs/PORTABILITY_BASELINE.md)。

[开发路线](GPU_MHD_DEVELOPMENT_ROADMAP.md) · [EOS 物理模型](solver/docs/EOS_PHYSICS_REPORT_ZH.md) · [RT 阶段 2 独立验收](rt-stage2-review/INDEPENDENT_ACCEPTANCE_REPORT.md) · [角度规则更新验收](rt-quadrature-review/INDEPENDENT_REVIEW.md)

历史报告保留当时的源码身份和本地证据路径。完整原场、构建目录及开发候选保存在本地工作区，仓库包含选定验收报告及可复现测试源码。

## 来源与许可

AMRVAC 来源的 contact CT 包含 GPLv3 义务，nlohmann/json、构建依赖和物理数据分别保留来源与许可说明。具体范围见 [许可与来源索引](LICENSES.md) 和 [算法来源](solver/ALGORITHM_SOURCES.md)。
