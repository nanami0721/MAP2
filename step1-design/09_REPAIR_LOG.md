# Step 1 R1—R5 修订记录

2026-10-29。执行者对 [08_INDEPENDENT_REVIEW.md](08_INDEPENDENT_REVIEW.md) 的局部返工；**本记录是修订后执行者自检，不是独立验收通过**。等待主agent复验，00_STATUS、ROADMAP、STEP1_EXECUTION_PLAN的最终状态由主agent处理。08保留原审查结论与旧证据，不覆盖/重写。

保留 C++17 + MPI + Kokkos、MAP块/保守同步经验继承、二维Euler/MC/HLLC/SSPRK2；本轮仅修改设计与新增规格自检。没有创建Step2求解器、安装依赖、SSH、运行模拟，亦未编辑MAP、MHD-reference、AMRVAC原始资料。

## 逐项修订与关闭条件对应

|审查项|唯一规格的改动位置|如何满足设计关闭条件|本轮轻量自检 / 尚未执行|
|---|---|---|---|
|R1 有向面通信|03“同层MPI交换与同步”（约104—119行）；05 S2-BND与T09a；07实现2.2；D13|定义完整(src_id,dst_id,axis,src_side,field_set,segment)，dst_side取反；收发都按源key，不以目标侧排序。最近层先/横向global索引/var顺序、法向源目标索引明确；所有Pack在rank聚合后每peer一条。表中手算单块self周期、两块周期同peer、普通邻接；debug比完整descriptor/offset|Python规格模型检查3例逐层映射、x/y非均匀坐标哨兵、多Pack key与错误目标侧排序反例。实际CPU/MPI/GPU slab、header拒绝/挂起测试仍pending|
|R2 设备绑定|03生命周期与绑定表（145—156行）；05 S2-BIND、T09；07实现2.0；D14|explicit优先，isolated每进程ordinal0、shared-visible按local rank；auto仅采用无歧义情形。ordinal与节点物理身份分开，节点allgather去重；合法第二rank不以visible_count=1误拒，同卡/未知身份不能冒充双卡|模型覆盖两卡共同可见、各进程单卡不同身份、显式反序/混合映射、同卡、非法ordinal、未知身份和混合可见性拒绝。未查询实机/SDK/Kokkos身份，真实启动全pending|
|R3 enstrophy邻值|03 Diagnostics所有权/接口；05在线/离线CSV与S2-DIAG（67—71行）；06普通输出manifest；07实现2.5；D15|online仅accepted interior标量归约；offline按global_cell_start重组已提交HDF5全部interior，再周期中心差分；邻值均来自同一输出时刻全局场。分别记录CSV schema/时刻/hash/耗时与内存。普通snapshot也提交完整manifest，kind区分checkpoint；不为每步enstrophy全场复制或复用RK ghost|规格模型重组64²、块16/32/64的解析周期速度，验证离散导数Dinf<=1e-12、enstrophy绝对误差<=1e-11。未生成/读取真实HDF5，CPU/GPU、多rank写出及缺块/坏manifest拒绝仍pending|
|R4 改分解重启|06 schema与白名单（49—67行）；04事件调度；05输出列表解析/T07；07恢复走查；D16|允许rank/owner/Pack/合法块尺寸，明确>=g、整除、全域不变；物理/EOS/精度/算法/CFL等不变量逐字段比较。global_cell_start+局部整数位置定位旧cell，旧ID仅源索引，新分块重新生成ID；origin输入hash与restart配置/hash分开。当前事件处理后游标入checkpoint；新未来列表保留旧事件、按时间重定位|模型检查块16/32/64全域cell覆盖与新旧ID不同，拒绝非法尺寸、总网格/EOS/方法/CFL变更；检查当前事件后游标、未来事件添加/延长、删除与过去事件拒绝。未运行真正HDF5恢复、bitwise/续算误差/输出去重测试|
|R5 真实双卡职责|05 T09a—e（98—110行）、硬件/报告规则；06缺口；07实现2.6；D07/D17|同节点不同物理GPU、2rank、host staging；明确单GPU同构建对照、输入/块/时刻与继承T01/T02/T05/T06/T08容差。覆盖逐层哨兵、均匀/平滑、KHI早期、一次candidate失败全rank回滚与持续失败退出；日志核验物理身份和传输。Step2完成前mandatory，缺卡/身份缺失则pending并阻止整体完成|脚本核对T09a—e/mandatory等规格锚点；没有运行T09任一子项。规格补齐不等于真实双卡正确性/性能通过|

## 两项附带澄清

- **checkpoint时刻：**04、05、06统一为output事件子集，解析匹配并规范为output时间；非有限、越界、重复、无匹配或歧义匹配拒绝，首版不另造调度器。`.37`不在输出时拒绝，先显式加入output_times则可接受。输出/检查点同刻保存处理完当前事件后的游标；增加未来事件按时间重新定位。05新增可选output_times列表（与output_dt互斥），避免“允许增加未来输出”却没有输入接口。
- **KHI阈值性质：**05和DECISIONS明确1%参考资格、20/10/5%目标等尚未在当前问题运行校准，是预先声明的待检验目标。先解析/平滑测试，再资格化独立参考；有实证冲突时保留旧结果并提交版本变更，不能自动调宽。

随交叉检查纠正06原“所有shape/ID全局唯一”：现在ID唯一，shape允许重复但须合法且与整数全局位置一致。普通output的HDF5完整提交协议与离线enstrophy输入闭合；恢复器只接受kind=checkpoint且有完整恢复元数据。

## 已执行的自检与证据

执行：`python3 step1-design/evidence/repair-spec-check.py`。脚本与结果均为新增，不覆盖独立审查证据：

- [repair-spec-check.py](evidence/repair-spec-check.py)：纯Python、无外部依赖的小型规格正反例模型与文档锚点检查。
- [repair-spec-check.json](evidence/repair-spec-check.json)：**388项断言通过**，含输入文档/脚本SHA256；明确runtime_validation全部pending。

这些断言运行了纸面协议/映射/导数/事件模型，并检查唯一规格中对应条款存在；不调用尚不存在的求解器解析器、MPI、Kokkos、CUDA或HDF5实现，因此不能证明未来实现正确。读回03—07/DECISIONS并交叉搜索旧条款，07已撤回此前“条件通过”并改为等待独立复验；当前目录无Git仓库，未以git diff结果作证据，采用文档hash留下本轮自检输入。

仍未执行：CPU/GPU kernel与后端正确性、真实MPI通信、真实双GPU host staging与故障注入、HDF5发布/恢复、KHI独立参考及全部数值/性能测试。既有环境查询记录未刷新。以上运行门槛留给Step2；本轮不把任何一项填为pass。
