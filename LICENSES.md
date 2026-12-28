# 许可与来源索引

本仓库公开提供工程源码和选定的验收材料。公开可读不代表所有依赖和数据可按相同条件再分发。项目统一授权方案由维护者另行确定，已有第三方许可与源代码派生义务继续适用。

| 内容 | 来源与适用说明 |
| --- | --- |
| Contact CT 的源代码派生实现 | MPI-AMRVAC，GPLv3。保留 [许可证](solver/third_party/AMRVAC-GPL-3.0.txt) 与 [精确来源](solver/ALGORITHM_SOURCES.md) |
| nlohmann/json 3.11.3 | MIT，[许可证](solver/third_party/nlohmann/LICENSE.MIT) |
| Kokkos 4.5.01 | Apache-2.0 with LLVM exception，bootstrap 获取的源分发保留许可证 |
| HDF5 1.14.6 | HDF 许可，bootstrap 获取的源分发保留 COPYING |
| MURaM 元素丰度来源 | 保留 [原许可证](solver/data/eos/MURAM_LICENSE.txt) 与丰度数据身份 |
| 原子、分子数据及参考材料 | 见 [EOS 数据目录](solver/data/eos/README.md)、raw 下的来源记录及模型 JSON 中的 source_files |

来源与派生范围以具体文件及 `solver/ALGORITHM_SOURCES.md` 为准。公开发布或向其他接收者分发组合求解器时，应依照其中记录的 GPLv3 及各数据来源条件处理。
