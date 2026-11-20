# 第 4 项：灰不透明度表身份桥接与处置

2026-11-20。已将现有表、EOS、模型、协议、许可证和只读校验器按字节复制到 `adaptive54-qualification-v1/`，并重新完成实际 HDF5 数值数据集逐字节比较及全包 SHA256 校验。可以用于明确设置 `opacity_qualification=1` 的候选算例。当前处置为 **资格模式可用，生产验收阻塞**；本目录不包含 accepted ledger。

| 身份 | SHA256 |
|---|---|
| 已离线验收原表 | `8e978b6131b3d717fde1066d81e88b781f9588bda454183047ee355b3edfdd86` |
| 实际运行资格表 | `1eab184170718ad0654ae043595c5fb320be5f589c20f15dc8413dd5fef579ec` |
| 数值载荷证书 | `3ad38e8814ba266c25e5b8ab26953102ad9d08ae82dc576b17d14aac1b33f47d` |
| EOS | `14750da6e522b03bd94288c83240948582efd83258654d56219973c4da27eace` |

原表和运行表的全部数值数据集、形状、类型及属性一致，元数据仅 `qualification_status` 从 `prototype_only` 改为 `parent_frozen_candidate`。该差异及历史来源如实保留；未重写原离线报告，也未把新运行源码身份补签给历史生成源。

`adaptive54-qualification-v1/RUNTIME_DATA.json` 使用包内相对路径，绑定物理数据和原始离线验收文件。`BRIDGE_AUDIT.json` 另记录本次校验、原证据及加载策略文件的 SHA。三项反向检查分别尝试将 production_accepted 改为 true、将资格标志改为 0、填入 accepted ledger，均被校验器拒绝。

从工程根目录复核（需要 h5py；本地现成依赖位于下列路径）：

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=build/step2/validation-python python3 rt-stage3-review/final-table/audit_bridge.py
```

可单独复核可搬运数据包：

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=build/step2/validation-python python3 rt-stage3-review/final-table/adaptive54-qualification-v1/verify_runtime_data.py verify rt-stage3-review/final-table/adaptive54-qualification-v1/RUNTIME_DATA.json
```

## 保留的生产阻塞

三个固定输入原累计门仍为 FAIL，确切数值和原始证据在 `../thermal-only-butcher-fix-r1/CUMULATIVE_CONSTRAINT_EVIDENCE.md`。逐单元最近偶数舍入证书没有更改累计判据；累计存储附加额度为零。它们分别为 thermal-planck、thermal-rosseland、near_extremum-planck。

用户要求跳过第 3 项最终矩阵，因此本轮不启动矩阵，也不据此声称最终阶段 3 验收完成。重复输出修复属于独立源码修复；本数据包本身不为修复后的源码/二进制/输入元组提供新数值运行证明。

当前加载器只有在资格模式或存在 SHA 正确、表身份一致、独立报告 SHA 正确的 accepted ledger 时才允许候选表加载。离线汇总工具还要求五项实际证据 envelope、复合生成来源和原始物理数据绑定；已有离线科学验收和本次身份桥接没有自动完成这些生产手续。任何后续生产签署都必须先有独立、明确且符合未变更累计门的验收依据。

本轮新增模拟和新物理源计算均为零，未修改主线源码、原表、原证据、阈值或物理状态。
