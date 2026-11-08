# 仓库布局与本地工作区

## 生产源码

当前两个可执行程序由 `solver/CMakeLists.txt` 定义。

- `map_solver` 从 `solver/src/nd/main.cpp` 编译，使用 `nd/` 的状态、初始化、数值更新、MPI 交换、I/O 和驱动实现。
- `map_rt` 从 `solver/src/rt/main.cpp` 编译，使用 `rt/rt.hpp` 的几何、角度、局地短特征线和辐射矩实现，以及 `rt/distributed.hpp` 的多块 MPI 扫描与周期闭合。
- `solver/src/eos/` 提供流体热力学后端。`core/config.hpp`、`platform/binding.hpp`、`io/sha256.hpp` 提供生产支持。
- `solver/src/physics/atmosphere_contract.hpp` 保存后续完整大气耦合接口约定。
- `solver/tools/` 和 `solver/tests/` 分别保存离线工具源码与测试源码。

## 历史源码

`solver/src/main.cpp`、`hydro/`、`mhd/` 及其旧驱动、状态与 I/O 支持文件保存早期 Euler/二维 MHD 基线。默认生产入口使用共享维度核心 `nd/`。`MAP_BUILD_LEGACY_TESTS=ON` 可启用对应历史测试。保留路径便于核查演进与历史验收。

原始老工程 `MAP/` 和外部参考集合 `MHD-reference/` 属于本地研究档案，由根 `.gitignore` 排除。当前 GitHub 仓库中的项目根名 MAP 对应新求解器工程。

## 输入、数据与依赖

- `solver/inputs/` 保存文本运行配置。
- `solver/data/eos/` 保存组成、配分函数、能级、数据来源、生成清单与表身份。
- `solver/data/rt/` 保存随样例提供的小型 HDF5 静态介质。
- 当前约 1.9 MB 的统一自由能运行表纳入 Git，第一轮约 718 MB 的稀薄 LTE 表保存在独立本地归档中，支持从生成流程重建或从校验归档恢复。
- `solver/dependencies.lock` 保存外部构建依赖身份，`scripts/bootstrap` 将依赖放入本地 `build/step2/`。
- `solver/third_party/` 保存随仓库分发的 JSON 头文件与许可证。它与项目自产数值源码在目录上分开。

## 生成结果和开发档案

`build/`、`runs/`、各 `*-work/` 和 `*-review/` 中的完整候选副本、二进制、原始场、日志和缓存由 `.gitignore` 排除。选定设计文档、来源记录与验收报告通过显式规则纳入版本管理，保持历史相对路径。

因此，历史报告中的原场和构建日志链接可能指向本地完整档案。生产源码、测试生成器和当前运行所需的小型数据随仓库提供。需要完整科研结果归档时，可以按单次验收的输入、源码身份和原场清单另外归档。

## 日常开发

在当前项目根目录提交 `solver/`、`scripts/`、规格和文档变更。新源码和测试置于对应目录，算例输出使用 `runs/<case>`，构建产物使用 `build/step2/<preset>`。根目录的忽略规则采用显式纳入方式，新建项目级目录时同步更新 `.gitignore`。

```sh
git status --short
git diff
git add solver scripts docs
git commit -m "Describe the change"
git push
```

阶段 2 的执行规格、算例计划和执行报告位于根 `docs/RT_STAGE2_*`，主线程独立参考与选定结果位于 `rt-stage2-review/`。完整场与构建产物保留在本地排除目录。

源文件与数据快照索引见 `SOURCE_SNAPSHOT.json`，运行表摘要见 `DATA_ARTIFACTS.json`。
