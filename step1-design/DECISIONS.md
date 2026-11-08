# Step 1 关键设计决策

执行者依据任务约束作出的可审查技术选择，2026-10-29；不是用户最终科学评审或发布决定。唯一数值规格在 04，数组合同在 03，测试在 05。

|编号|选择及依据|代价/替代方案|重新评估条件|
|---|---|---|---|
|D01|MAP 块层级/保守同步思想作为继承起点；新 C++ 设备架构独立实现；证据见 01/02|不保持旧 Fortran API/二进制兼容；整体 fork 外部程序会改变身份与维护路线|实际需直接复用大段源码时，先来源/许可审查与路线评估|
|D02|编译时 NDIM=1/2/3，固定 3 动量分量；首版验证 NDIM=2， inactive z extent=1 且无 z ghost|比纯 2D 多一个守恒分量；避免未来 2.5D 变量迁移|引入相对论/多流体时扩展 descriptor|
|D03|场逻辑顺序 (slot,var,k,j,i)，LayoutRight、i 连续；FieldAccessor 封装索引，policy 集中|CPU 按变量/行并行可能有不同最优布局；不保证当前最快；不做 AoSoA 首版|完整时间步实测内存瓶颈，比较候选布局且通过回归后调整|
|D04|固定同形同层 Pack，每 rank 可含多个 Pack；BlockId 不等于 slot，epoch 防过期|迁移/重网格须重建 Pack 与 ExchangePlan|Step 5 需要异形块或多个物理集合|
|D05|Euler 理想气体、primitive MC-PLM、HLLC（Davis bounds）、unsplit MOL SSPRK2，CFL=0.3|HLLC 接触分辨率好；不选纯 HLLE 作为常规通量以免过度扩散 KHI；存在正性失败，整步重试到保守 HLLE|基础测试暴露稳定性/精度问题时用预定证据变更，不任意调阈值|
|D06|EOS policy 返回 p,e,c²/T 可选状态；HLLC 首版标记 IdealGas-only|表格 EOS 不能仅换查询函数；波速与 star-state 有效性须单独验证|Step 8 前采用 general-EOS HLLE 或验证通用 HLLC|
|D07|显式 host staging + blocking completion；CPU 多MPI、单设备逐步实现，Step2完成前必须通过真实双GPU+MPI T09|多同步/传输；拒绝默认 device-aware MPI/异步重叠|真多卡测通且剖析表明通信瓶颈后，transport 局部优化|
|D08|每步两个 RK stage，U_n 保留、stage/candidate 两个状态；边界每阶段重建|3 状态内存多于低存储 RK；允许失败回滚|内存成为瓶颈且可证明回滚/重启仍正确|
|D09|MHD Step 4 首先评估 CT 作为优先候选，保留 Face/Edge 描述；本次不最终选择散度算法|CT 需 EMF、面场通信和粗细同步，不能用 cell descriptor 假装完整支持；GLM 仍为替代|Step 4 先以波/低 beta/AMR 需求决定，不能直接启动 MHD 编码再临时选|
|D10|AMR 初版（Step 5）采用全局时间步，比例 2；阶段加权 FluxRegister 接口|可能浪费粗层步长；子循环将增加时间插值和同步设计|测得层级成本主导且需要子循环后单独 ADR|
|D11|首版 serial HDF5 每 rank 分片 + JSON manifest，VTK 可视化输出；checkpoint 仅output事件子集的完整步边界（解析拒绝独立时刻），保存当前事件处理后的游标|增加 HDF5 构建依赖、分片数量；不用 parallel HDF5|IO 成为瓶颈后测量并行格式，格式版本迁移必须明确|
|D12|C++17、Kokkos 4.5.01 作为首版候选锁定版本，CPU Serial 为最小线、OpenMP 扩展、CUDA 独立配置|本机无 CMake，amax 无发现 CUDA toolkit；尚未构建；厂商分支可能要求回退|Step 2 最初 smoke build 固定源码 checksum/编译器组合；国产端逐版本重验|

2026-10-29 独立审查R1—R5后的规格修订（执行者自检，等待独立复验；08历史不变）：

|编号|选择及依据|代价/替代方案|重新评估条件|
|---|---|---|---|
|D13/R1|03以(src_id,dst_id,axis,src_side,field_set,segment)唯一标识有向面，接收按源key同序；跨全部Pack rank级聚合，最近层/横向global索引/变量顺序固定|debug比对完整descriptor列表；首版不分片，超MPI count拒绝|粗细面/分片/旋转坐标需版本化segment与索引映射|
|D14/R2|03 explicit优先，isolated选进程可见0、shared-visible选local rank；node内物理身份去重，ordinal不充当物理身份|平台层身份探测和allgather；未知/混合可见性要求显式模式，T09禁止共卡|新厂商/设备分区必须重新验证身份与绑定，不把相同ordinal误判共卡|
|D15/R3|enstrophy仅输出HDF5后离线按global cell重组/周期中心差分；在线每步只做interior标量归约|离线验证器全局内存和时间单独记录；不每步整场复制/填ghost|若未来需要在线涡量，另审accepted边界填充、数据有效性和成本|
|D16/R4|06白名单允许合法同级块尺寸/owner/rank改变，物理/数值不变量保持；global_cell_start重组、新ID，origin与restart输入hash分开|重启读文件可能跨旧分片，需覆盖校验；日程只允许保留原事件且增未来，按时间重定位|AMR恢复、物理分支或改变数值方法须新schema/独立run，不能静默续算|
|D17/R5|05 T09a—e真实两GPU两rank host staging为Step2完成前mandatory：身份、哨兵、均匀/平滑/KHI与全rank回滚|需两张可核验物理卡；缺硬件pending阻止Step2整体完成；独立参考仍另受T04门槛|跨节点、设备直传和国产后端各自新增资格，不以T09代替|

KHI 1%参考资格、20/10/5%目标等是预先冻结但未经当前问题运行校准的目标；如失败须保留证据并作有依据的版本变更，不自动放宽。本次未运行任何求解器/CPU/GPU/MPI验证。

未定但非 Step 2 阻塞：正式名称、公开许可/贡献协议（发布前）、A6000 所在实际主机（GPU 验收前）、国产型号/SDK（Step 3 前）、CT 最终路线（Step 4 前）、日冕具体应用（Step 6 前）、表格 EOS/辐射算法（Step 8/9 前）。建议优先用已实测存在的双 RTX 5880 Ada 做 CUDA 开发，实际采用须在 Step 2 环境记录体现；其结果不算 A6000 或国产卡通过。
