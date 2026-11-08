# 技术继承与来源

版本：2026-10-29 / Step 1。源码快照版本：AGILE `639f765a7f0bc55dbe56285bf71725a0b0d35965`；AthenaK `c5a0d7f9155a70149931bf0be5a4ffb673f2532a`（本地 metadata/*-commit.json）；逐文件哈希见 evidence。版本是收集元数据，哈希约束实际审查内容；未构建运行。

## 定点对照

下列 AGILE 路径基于 `MHD-reference/snapshots/AGILE/`，AthenaK 路径基于 `MHD-reference/snapshots/AthenaK/`。

|本项目实际问题|MAP 结构|参考源码与吸收设计|代价/不继承内容|
|---|---|---|---|
|如何消除逐块状态分配|block 内各变量独立数组|AGILE `src/mod_physicaldata.fpp:7–40` 的 block_grid_t.w/ws 与 geo_t 跨块数组；AthenaK `src/hydro/hydro.hpp:80–100` 的 u0/w0/u1，`src/mesh/meshblock_pack.hpp:45–85` 的 MeshBlockPack|块组重建和预分配峰值；不继承 AGILE 旧 state 指针兼容层|
|阶段状态/依赖如何闭合|amr 调用每块 integrate|AGILE `src/mod_advance.fpp:159–168,386–455` 明确 RK 阶段与 getbc；AthenaK `src/hydro/hydro_tasks.cpp:52–77` 明确 flux→send/recv flux→RK→boundary→c2p→newdt|首版固定两个阶段即可，无需复制全 task runtime、STS 或相对论机制|
|远程边界谁拥有与同步|neigh_exchange 显式 buffer 与 Waitall|AGILE `src/mod_connectivity.fpp:58–102,481–704` 的分邻居缓冲、`src/mod_ghostcells_update.fpp:1234–1259,1424–1449,1569–1570`；AthenaK `src/hydro/hydro_tasks.cpp:339–349` 委派 pbval_u pack/send 与 recv/unpack|只吸收边界服务职责，不能据此假定 GPU-aware MPI 可用；首版 staging|
|重网格如何保守|regrid / block_update / block_reflux|AGILE `src/mod_fix_conserve.fpp:16–22,381–475,600–688,961` 的消息布局/通量同步；AthenaK hydro tasks:57–59,63–68 的粗细同步顺序|保留 flux register 接口；动态 AMR、复杂同步到 Step 5|
|如何扩展物理与 EOS|scheme / 固定 MHD 变量列表|AGILE `src/physics/mod_physics.fpp:18–40` 的物理职责分派；AthenaK `src/eos/eos.hpp:27–47` 的 kernel EOS 数据与声速查询|不复制逐单元函数指针/虚调用；AthenaK 此入口仍显式 gamma，不能当作通用表格 EOS 已解决|

特别边界：AGILE `mod_physicaldata.fpp:76–91` 的 dsC/surface 注释明确有永不关联和 stagger-grid 不支持的路线。存在 ws 或 we 字段不等于该快照 CT 可运行。AthenaK 快照 `.gitmodules` 声明 Kokkos，但本地无 kokkos/CMakeLists.txt；不能以快照有 CMake 推断依赖完整。

## 继承矩阵（Step 1 设计决定）

|子系统|MAP 证据|继承内容|重设计/未来接口|外部参考|直接源码复用|许可/验证方式|
|---|---|---|---|---|---|---|
|网格拓扑|block_define:37–70; regrid:157–229|规则块、层级 ID、父子/邻居和所有者语义|MeshTopology + BlockId→slot 映射|MeshBlockPack|否，继承 MAP 思想|MAP GPL-2.0-or-later；边界/迁移拓扑测试|
|场存储|block_generate:94–158|块内规则网格与 ghost|FieldStore device View、批量 Pack|AGILE block_grid_t、AthenaK u0|否，吸收架构经验|不得把思想宣称首创；分解/布局回归|
|几何|block_define:50–51|块间距/坐标|CartesianGeometry 值对象，未来 metric views|AGILE geo_t|否|维度/体积通量一致性测试|
|数值算子|integrate:64–98; tvd_lf:624–640|有限体积、重构/Riemann/守恒更新经验|Euler+MC+HLLC+SSPRK2；公开算法独立实现|参考分层，不移植表达式|否|精度/激波/KHI；算法出处见 04|
|推进|amr:84–98,191–205|全局稳定 dt 与阶段化职责|固定阶段 Driver；不搬逐块推进|AGILE/AthenaK 阶段组织|否|阶段状态与重启走查|
|通信|neigh_exchange:340–445|显式打包/匹配/完成条件|ExchangePlan + HostStagingTransport|两者 bvals 职责|否|CPU 多 MPI、设备 staging 测试|
|AMR|framework_sync:197–287; block_reflux:41–89|细化/合并/限制/reflux/Hilbert 经验|Step 5 重建事务与 FluxRegister|两者粗细同步|本阶段暂缓|守恒、散度、迁移组合测试|
|I/O/重启|save_state:51–153|必要状态完整保存经验|显式格式，不兼容旧二进制|不需外部框架|否|round-trip / 改 rank 重启|
|用户问题|main:model_initial|团组问题入口和单位经验|Problem policy：初始化/边界/诊断|AGILE 物理职责|否|问题初值逐单元/平均验证|

“以 MAP 为起点”的实质是继承块结构 AMR 的拓扑和保守同步设计、负载分配和太阳问题经验，再设计设备数据与批量执行。并非另选 AthenaK fork 为底座，也不是将换语言视为原创贡献。Step 2 不直接搬运 MAP/AGILE/AthenaK 源码；若具体实现需要改编，先更新来源清单和许可证审查，不静默转为复制。

## 来源、许可证与贡献记录

MAP 源文件首部写明 Copyright 2012 Ronglin Jiang，GPL version 2 or any later version；AGILE LICENSE 为 GPLv3 文本，单文件头/上游权利信息须在实际复用时再核实；AthenaK LICENSE 为 BSD-3-Clause，需保留版权/条款。Kokkos 作为独立依赖须保留其实际选用版本许可。不在本次设计阶段自行给整个新项目发布许可证：建议内部开发先记录作者和模块来源，对外发布前由团组确定许可；直接引入 GPL 实现将影响组合发布条件。项目名、署名和合作邀请不是执行者替用户确定的事项。

每个模块使用以下记录模板（首版也必须填写“无直接复制”）：

```yaml
module: src/hydro/riemann_hllc.hpp
owner_author: 待实际贡献登记
algorithm_reference: 公开算法书目与公式位置
source_snapshot_and_sha256: 若有改编，填写精确路径/版本/范围
reuse_kind: independent_algorithm_implementation | adapted_source | architecture_reference
copied_lines_and_changes: 无 / 具体范围
license_and_notices: 适用条款与保留位置
map_inheritance_and_delta: 保留的方法、重设计职责
verification: 输入、环境、报告路径；未经运行写 pending
```
