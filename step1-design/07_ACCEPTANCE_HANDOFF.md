# Step 1 综合技术验收与 Step 2 交接

**当前状态入口：主 agent 已完成 [10_INDEPENDENT_RECHECK.md](10_INDEPENDENT_RECHECK.md)，R1—R5 规格关闭，Step 1 条件通过；工具链实证留在 Step 2 首个 smoke build。以下保留返工提交时的执行者自检，“等待独立复验”是当时状态，不再是当前状态。**

**修订后执行者自检（2026-10-29）：R1—R5 已按唯一规格03/04/05/06修订，详见 [09_REPAIR_LOG.md](09_REPAIR_LOG.md)，等待主agent独立复验。本文件不宣布独立验收通过或编码准入；历史独立结论仍见 [08_INDEPENDENT_REVIEW.md](08_INDEPENDENT_REVIEW.md)，该历史报告未改写。**

日期：2026-10-29。**本文件是修订后执行者技术自检；此前“条件通过”的自检结论已撤回，等待独立复验，用户评审尚未进行；没有任何求解器数值/后端测试被填写为已通过。**正式设计以 03/04/05/06 的唯一规格为准。

## S1.9 五个扩展场景走查

|场景|新增对象与具体接口变化|数据/生命周期推演|验证与不可避免成本|设计处理结果|
|---|---|---|---|---|
|细化一个块、迁移和reflux|MeshTransaction、cell prolong/restrict policy、FluxRegister；`rebuild(topology,field_registry)`、`migrate_persistent_fields(old_epoch,new_epoch)`|accepted step后Waitall/fence→按BlockId打包U_n等全部持久字段→生成ratio2子块→保守延拓→以owner重新分配slot→新View/plan→重建ghost→释放旧epoch；合并反向体积限制。重试步不提交dt/2加权通量|跨粗细平滑输运、守恒、迁移后重启；重建时旧/新Pack共存造成显存峰值，Step5必须重新预算；全局dt先行|03已禁止BlockId=slot，字段枚举迁移和epoch合同已明确；首版不写树内核。高阶保守/正性延拓、负载策略和MHD AMR算子后置|
|CT磁场扩展检查|独立FaceX/Y/Z B、EdgeX/Y/Z EMF、face/edge boundary和EMF reflux；`update_face_B(EMF,dt)`与cell energy stage耦合|几何面通量/边环量方向明确，cell中心B由面场派生；EMF每stage生成、权重积累；checkpoint保存持久面B而非仅cell B；Face/Edge ExchangePlan按descriptor extents构建|磁通环、离散divB、粗细磁通/电场一致性、跨rank面场唯一性；新增面/边内存/通信，不能复用Cell slab尺寸|03的centering枚举与分容器避免全字段cell硬编码；需新增MHD算子而非改每个Euler kernel。CT未最终选择/未实现，Step4正式比较CT/GLM；GLM先行也不删除Face/Edge边界|
|表格EOS|TableEOS拥有device table/axes/units，查询p/T/c²/derivatives与反演status；`from_rho_e`和`from_rho_p`实现替换；Riemann trait拒绝未验证EOS进入HllcIdealGas|表加载在host验证域/单调性→deep_copy常驻device→kernel只读；反演失败全局reject/report，越界不静默夹值。Composition字段若需要则注册持久scalar且随迁移/重启|双向热力学一致性、导数/声速、越界/反演、激波与能量；成本包括查询缓存/表格显存和通用Riemann适配|04已显式HLLC理想气体限定，不隐藏gamma；预计先用验证过general-EOS HLLE或专用HLLC设计，需改EOS/转换/Riemann模块而非Driver全部主循环|
|非局部辐射|RadiationState、RadiationTransport（独立communicator/plan）、iterate()和matter_energy_couple()；Driver添加明确operator阶段/收敛循环|辐射场独立时间角色/持久字段；迭代需要跨rank归约和边界；收敛后能量耦合到U，不把迭代当逐cell source；失败恢复/重试规则在接入时确定|扩散/自由传播/能量守恒/耦合刚性和AMR通信；必然增加Driver阶段控制、辐射内存与通信，不承诺零改动|03允许专用advance/iterate hook、并非只给source回调；首版固定RK不预造通用runtime，未来需新增有限阶段及coupler，Euler通量内核不变|
|国产Kokkos后端|platform构建/MemorySpace/ExecPolicy/Transport选择、依赖lock；应用层算法接口不变|替换编译器和SDK→View/归约smoke→host staging→T01–07；查真实device执行，非CPU fallback|C++17、double math、Kokkos分支/API、MPI ABI及传输语义均实际记录；代价可能是版本回退/局部policy调整、不能保证零物理变化|03/06不使用CUDA类型、warp或UVM；性能与正确性独立验收。海光/沐曦/摩尔线程均未实测；大量算法改写需要先复查抽象并重新ADR|

场景伪代码（非实现）：

```cpp
// AMR: only at accepted step boundary
boundary.drain(); exec.fence();
auto payload = fields.pack_persistent(old_epoch);
auto next_mesh = topology.refine_coarsen_and_assign_owners();
auto next_pack = allocate_for(next_mesh, descriptors);
transfer.restrict_prolong_migrate(payload, next_pack);
exchange.rebuild(next_mesh, next_pack.epoch());
// CT: new centered stores and dedicated stage operators, not Cell aliases
emf = mhd.compute_emf(stage_cell, stage_face_B);
mhd.update_faces(stage_face_B, emf, rk_weight);
// Radiation: explicit nonlocal loop outside per-cell Euler kernel
radiation.advance_iterate(dt, radiation_exchange, global_convergence);
coupler.apply_conservative_exchange(gas_U, radiation_state);
```

## S1.10 从空白配置到恢复的纸面验收

1. 解析05的khi256输入，拒绝未知key；验证Nx/块尺寸>=g且整除、checkpoint属于output、gamma/域合法，建立global整数坐标与稳定BlockId。按03 explicit/isolated/shared-visible与物理身份校验完成MPI/Kokkos初始化、rank-device映射后分配03预算中的全部数组，记录实际sizeof/显存。
2. Problem以4×4积分初始化U_n interior，validate与全局归约合法；t0在线归约和snapshot只从accepted interior读取，输出event索引推进；离线验证器读已提交HDF5重组周期全局场计算enstrophy，不读accepted ghost。
3. interior W归约lambda得到dt。stage1 fill U_n(t_n)：本地device拷贝、远程按有向源面key rank级聚合（跨全部Pack）device pack→host staging→Waitall→device unpack、physical face互斥；GhostToken就绪才转换slabs/算F0。
4. 计算U_s和全局validate；stage2只用U_s(t_n+dt)的新ghost重复全过程，计算F1/U_c并validate。任何失败所有rank回滚、不推进事件、不提交通量register；retry减半后重新判定是否真正到达输出事件，避免半步误跳时钟。
5. accept后swap U_n/U_c、t+=accepted_dt、nstep++；输出点才snapshot，读完pack mirror后同步写HDF5/VTK；单步性能计时fence且以rank max汇总。
6. t1步边界写shards、全局成功后manifest最后提交。恢复时先校验schema/哈希/EOS/单位；可改rank/同级块划分，从global cell映射重组interior，派生W/ghost和plan重建；旧BlockId只定位源shard，新划分用global_cell_start按cell重组后生成新拓扑ID。保存当前事件处理后的游标；如增添未来事件验证旧前缀不变，按时间重定位。保留origin输入hash、另记restart配置/hash。按T07对比连续至t2。
7. 以上每个消费者都能追溯输入状态/epoch/生产完成条件；03中g=2与04的法向MC stencil相符，变量恒为5、三个动量；05所有输入gamma与解析参考局部明确（Sod=1.4，其余=5/3）。无额外数组隐式分配；新增字段依照场景表扩展。

## 本轮交叉检查与纠正记录

- 02 明确AGILE保留字段不等于staggered/CT能力、AthenaK缺Kokkos子模块，避免结构证据越界；03把Cell/Face/Edge、BlockId/slot、epoch与通信完成责任分别定义。
- 数值事件走查纠正：原步截断到输出事件后若retry减半，接受时只推进accepted_dt，并重算是否到事件；04已同步，不沿用原事件赋时。
- 内存算术复核纠正：03示例device显式数组为22,941,696 bytes（21.87890625MiB），先前手算差额16,384 bytes已修正；可复核JSON保存各项。
- 验证输入走查纠正：T05基础测试沿各自终点、KHI按0/.5/1/2；T06明确block<=N且整除，并列实际兼容子集与空rank小测试，不生成N32/block64非法组合。
- 平台表纠正：5880是Ada sm_89，A6000是Ampere sm_86；候选Kokkos/工具链未写为已构建。

## A1—A9 修订后执行者自检（等待独立复验）

|验收|执行者自检/独立状态|证据与边界|
|---|---|---|
|A1|原静态自检保留|01/02来源与许可；本轮无原始资料编辑；不表示MAP数值运行正确|
|A2|修订自检完成，待独立复验|R3：03/05/06明确在线interior归约与离线HDF5周期全局重组，不读无效ghost|
|A3|修订自检完成，待独立复验|04公式保留；checkpoint解析为output子集、retry实际事件判定与重启游标合同统一|
|A4|修订自检完成，待独立复验|R1/R2：03唯一源面key、rank多Pack聚合、逐层映射及三模式设备身份；轻量反例自检不是MPI/GPU实测|
|A5|修订自检完成，待独立复验|05 S2-BND/BIND/DIAG、T01—T09；T09真实双GPU在Step2完成前mandatory；阈值是尚未经校准的预先目标|
|A6|修订自检完成，待独立复验|R4：06改块白名单、整数global_cell_start、来源链与未来事件重定位；工具链仍未构建|
|A7|原场景自检保留|上文五场景，不代表CT/AMR/EOS/辐射已实现|
|A8|修订自检完成，待独立复验|DECISIONS追加D13—D17并同步D07/D11；未改变总体路线|
|A9|等待主agent独立复验|09记录变更与正反例；08历史退回结论保持，00/ROADMAP/执行计划由主agent复验后统一更新|

本轮仅完成设计修订及轻量规格自检；**不自宣Step1独立通过，不启动Step2，不把规格自检当作运行验证**。CPU/CUDA/MPI/双卡、参考与数值/性能测试全部pending。最初的“条件通过”自检已由08退回，本次新自检只能作为复验输入。

## Step 2 交接顺序、文件责任与验收映射

|顺序/预计文件|输入→输出|完成门槛/测试|
|---|---|---|
|2.0 `CMakeLists.txt`, `CMakePresets.json`, `cmake/platform/`, `dependencies.lock`, `src/main.cpp`, `core/types.hpp`, `core/config.*`|06候选依赖+05输入→可重复构建、解析config、初始化/退出与实际backend报告|CPU和真实CUDA的View/parallel/reduce/deep_copy最小smoke及S2-BIND映射/拒绝测试；CMake/HDF5/toolkit路径与锁文件先补齐，不得将未运行smoke标为通过|
|2.1 `mesh/topology.*`, `mesh/pack.*`, `field/descriptor.hpp`, `field/store.hpp`, `mesh/geometry.hpp`|global网格/块尺寸→BlockId/slot、几何、设备字段|尺寸/有效域/内存预算和epoch检查；inactive z、不同块划分、空rank；初始化t0重组一致|
|2.2 `boundary/plan.*`, `boundary/host_staging.*`, `boundary/physical.*`|stage View+topology→g层有效slab/GhostToken|按05 S2-BND逐层坐标哨兵，必须覆盖单块self-periodic、两块分属两rank的周期同peer、普通邻接、跨Pack rank聚合、物理、空rank与wrong-key拒绝；CPU rank1/2/4及T09a真实GPU；无corner依赖|
|2.3 `eos/ideal_gas.hpp`, `hydro/convert.hpp`, `hydro/reconstruct_mc.hpp`, `hydro/riemann_hllc.hpp`, `hydro/flux.hpp`, `hydro/update.hpp`, `driver/rk2.*`|04完整公式→双stage accepted U_n和dt/回退统计|T01、T02、T03、T08，CPU/GPU第一批kernel即都跑；不得先做另一套CPU算法再GPU改写|
|2.4 `tests/exact_sod.*`, `tests/metrics.*`, `scripts/validate`|独立解析/精确平均→表格指标与exit状态|解析参考不用被测Riemann；05所有范数/尺度/阈值固定；错误输入/NaN/超retry必须非0|
|2.5 `problems/khi.hpp`, `io/hdf5.*`, `io/checkpoint.*`, `io/vtk.*`, `diagnostics.*`, `inputs/*.ini`|05KHI→完整初值/诊断/数据/重启|T04独立参考先资格冻结，再做目标网格比较；T07含损坏文件和改rank/块恢复；S2-DIAG验证离线周期导数/分解重组，online/output CSV与manifest记录数据时刻、来源与环境|
|2.6 `scripts/run`, `scripts/regress`, `scripts/profile`, `docs/validation-step2.md`|CPU/CUDA/多MPI配置→可复现报告与完整步剖析|T05/06/07及mandatory T09a—e真实双GPU+MPI host staging（身份/哨兵/输运/KHI/全rank回滚）；缺硬件T09 pending且Step2不可标完成；驻留/传输/同步及5次性能统计，实际型号分开，国产/跨节点pending|

所有源码是将来职责分配，当前没有创建solver、下载依赖、编译或求解器测试。Step2可按最小可运行链逐步提交；任何新增常规算法/初值变更须更新唯一规格和ADR，不能在实现中自行双轨漂移。

## 遗留事项与阻塞边界

- 环境执行门槛：CMake、serial HDF5、Kokkos与CUDA toolkit组合须在Step2 bootstrap实际验证；当前没有足以声称“可以立即编译GPU程序”的证据。本轮不执行编码、安装或环境准备；是否进入Step2由主agent独立复验后的状态决定。
- 数值交付门槛：独立KHI参考冻结与S2-BND/BIND/DIAG、T01—T09实际执行；CPU/5880/A6000/双卡/国产各自记录，不互相替代。
- 后续非阻塞：项目正式名称、对外许可/贡献方式、A6000实机位置、国产硬件（Step3）、CT/GLM（Step4）、AMR高阶算子/子循环（Step5）、具体日冕应用（Step6）、复杂EOS/辐射（Step8/9）。无须为这些当前事项停下本阶段设计。
- 原始MAP/参考快照/AMRVAC未改动；最终哈希复核见evidence/final-integrity-check.json。没有把源码中的潜在问题顺手修复，亦无安装/长计算。
