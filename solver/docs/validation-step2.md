# Step 2 执行报告

2026-10-29。范围：二维、固定同级多块 Euler，C++17 + MPI + Kokkos，FP64，MC-PLM/HLLC/SSPRK2。本报告是执行者技术自检；主 agent 的独立验收另见 `step2-work/01_INDEPENDENT_ACCEPTANCE.md`。未进入 Step 3。

## 已交付实现

主要状态是 Kokkos View，CPU Serial/CUDA 共用 EOS、重构、Riemann、通量和更新函数。三个不别名的 U 状态保留全局回滚能力；没有 CPU 全场推进替代 GPU。规则多块通过稳定 BlockId、整数 global cell 坐标和多 Pack 组织，二维 z 为 inactive（extent=1），固定三个动量。维度 traits、FieldAccessor、Geometry 和 centering descriptor 是扩展边界；本轮仅构建/科学验证 NDIM=2。

边界使用源侧 `(src,dst,axis,src_side,field_set,segment)` key、最近层优先、全 rank 跨 Pack 聚合，每阶段每 peer 一条数据消息。设备 pack → HostSpace staging → MPI Waitall → device unpack；local/self 周期也遵循同一映射。outflow/reflecting、空 rank、wrong-key 预检均实测。

HDF5 为 serial C API、每 rank 分片；所有输出都先提交 shard，最后提交含 SHA256 的 manifest。checkpoint 仅输出事件子集，保存处理完当前事件后的游标。恢复先核验 schema/hash/不变量，再按整数 global_cell_start 无插值重组，可改 rank/块/Pack；新拓扑重建派生量。规范化后的近重复 checkpoint 输入拒绝。重复 run-dir 在写任何旧记录前拒绝。

在线仅 device interior 标量归约；enstrophy 从已提交 HDF5 全局重组后离线周期中心差分。非周期输出拒绝套用周期 enstrophy。VTK .vti/.vtm 的 Float64 字段已实际生成并检查。中文 run_id 的 UTF8 元数据原始字节 roundtrip 已通过。

## 实际平台与锁定依赖

|平台|实际组合|
|---|---|
|本机 CPU|Apple M5 Pro / arm64，Apple Clang 15，OpenMPI 5.0.5，Kokkos Serial|
|amax CUDA|Ubuntu 20.04.6，GCC 9.4，OpenMPI 5.0.8，已有 NVIDIA HPC SDK 25.3 中 CUDA 12.8.93，driver 570.133.07，两张 RTX 5880 Ada 49140 MiB，sm_89|
|依赖|Kokkos 4.5.01 commit 175257a51ff29a0059ec48bcd233ee096b2c0438；HDF5 1.14.6 commit 7bf340440909d468dbb3cf41f0ea0d87f5050cea；CMake 3.31.6；JSON 3.11.3。源码 SHA 见 solver/dependencies.lock|

远端独立根：`/home/nanami/2608_MAP_step2_20261029`。没有 sudo、驱动修改、共享服务变更、付费资源或外部发布。CPU、真实单 GPU、真实双 GPU 分开记录；5880 结果不冒充 A6000 或国产平台结果。

## 数值及组合验证

|测试|执行自检结果|主要证据|
|---|---|---|
|S2-BIND|shared-visible/isolated/explicit 真 GPU 成功；重复身份、非法/负 ordinal、混合可见性无映射均非零拒绝。最后版本还按 PCI parent 去重，拒绝分区别名|amax-cuda-smoke*、bind-*-reject.log；delivery-multi-gpu 的真实 isolated UUID/PCI 日志|
|S2-BND / T09a|逐层整数哨兵 bitwise；self、同 peer 双周期、跨 Pack、多 peer、物理边界、空 rank、wrong-key；角 ghost 保持 NaN|bnd-cpu-*.log、bnd-cuda-*.log、handoff-T09a*、T09-local-replay.json|
|T01|100 accepted steps，Dinf=0，守恒=0，无重构/HLLE 异常回退、无 retry|T01-cpu.json、final-command-basic.json、T09-local-replay.json|
|T02|CPU、CUDA 单/双卡均阶数 1.763686/1.918600；128² rho L1=3.21507e-4；全部配置独立满足误差/守恒/零 retry|T02-cpu/cuda.json、T09c-cuda.json、T06-additional-audit.json|
|T03|CPU/CUDA/旋转 Sod；rho/v/p L1≈.00104638/.00144915/.000545214；16/32 点精确积分差4.87e-17；边界通量预算≤1.39e-16|T03-*.json；主入口 final-command-basic.json|
|T04|参考1024/2048资格通过；正式128/256/512最大诊断误差6.689%/.8742%/.1282%，通过预设20/10/5%；g512=2.81641>0、增长条件及趋势通过，守恒<1.3e-16、0 retry|FROZEN_REFERENCE.json、T04-khi.json、final-command-khi.json|
|T05|规定终点/时刻均比较 U、合法性、守恒和在线 A/Ky；KHI t0/.5/1/2覆盖。Sod CPU–CUDA Dinf6.84e-14；KHI t2额外完整场Dinf4.00e-14|T05-backend-full.json；delivery-command-backend.json|
|T06|全部42个合法总网格/块16/32/64/MPI1/2/4组合，规定时刻 U、在线诊断、守恒/合法、9个可用平滑收敛序列通过；包含空 rank|T06-decomposition.json、T06-additional-audit.json|
|T07|五例 GPU checkpoint→CPU（同/改rank、改块）；另明确补 CPU rank1 checkpoint→CPU ranks2/4、块32→16。读取立即全327680值bitwise，t2差异在阈值内，A/Ky及20未来事件逐次核验。真实GPU→双GPU恢复亦通过|T07-restart-final.json、T07-cpu-to-cpu-final.json、delivery-command-restart.json；restart_verification.json|
|T08 / T09e|真实设备 validation flag 经 MPI 全局拒绝；每rank accepted interior 前后 SHA 相同，dt减半，共同PC+HLLE；与相同dt/模式控制末态bitwise。持续失败9次统一退出2。人工面负压只触发一次成对降阶，未floor|T08-current.json、T09-delivery-audit.json；failure_step_* 与 ROLLBACK_PROOF 原日志|
|S2-DIAG|CPU/GPU共15个rank/块配置；导数Dinf≤6.31e-14，enstrophy误差≤7.11e-15。缺/重复/时刻/哈希损坏拒绝|S2-DIAG-cpu/cuda.json、validation-negative.json|
|T09|完整主入口在两张不同物理5880上实跑，isolated下两rank均ordinal0、UUID和PCI各不同，强制host staging；a—e及定因拒绝全部通过|delivery-multi-gpu.json、T09-delivery-audit.json、T09-local-replay.json|

所有证据相对于项目根的 `step2-work/evidence/`，实际命令、input/code/dependency SHA、backend、时间步/计数在每个 `runs/step2/*` 的 command、summary、CSV、manifest 中。非法配置/损坏恢复、真实 NaN 状态和非有限输入均非零退出。验证器 `metrics_only`/缺证据返回3，不能汇总为整体pass；比较前检查时刻/物理配置/实际后端，manifest同时核对顶层与HDF5原始metadata字节哈希。

独立 AthenaK 参考是 c5a0d7f9155a70149931bf0be5a4ffb673f2532a 的工作副本，原参考保持不变。专用 pgen 独立计算4×4守恒平均和Ky/C/S/W，不导入被测内核。AthenaK PLM 使用其 harmonic limiter，RK2/HLLC；driver只增加0.05精确诊断事件截断。1024/2048的A最大差0.0144584%、Ky0.0270640%、g0.0053918%，先冻结后比较被测。2048耗时284.79s，HST不到6KiB，无4096资格需要。

## 性能与内存

每配置串行预热20步后计100完整步，五次重复；起止 fence、MPI rank-max。CPU在Mac，CUDA在amax，不能把跨主机差异解释成单一GPU加速率。无任意速度验收门槛。

|网格|CPU MPI1|CPU MPI2|CPU MPI4|CUDA 1卡|CUDA 2卡|
|---|---:|---:|---:|---:|---:|
|256²，中位数ms/步|16.293|8.626|4.393|1.287|1.438|
|512²，中位数ms/步|68.652|35.295|18.868|2.766|3.021|

范围/MAD/cell-updates/s及五个原始summary见 performance-summary.csv/json。当前小网格双卡比单卡慢，host staging、同步/归约和启动开销尚未被更大工作量摊薄。未宣称多卡性能达标或国产性价比。

boundary pack、send staging（含local D2D）、receive staging、MPI wait、unpack是 compute_including_boundary 的子项，不能与父项相加。另有独立 Kokkos Tools 全局 fence 剖析：每rank120步约physics kernels .047–.049s、标量归约 .069–.072s；该侵入式运行不混入五次性能基线。初始化、在线诊断、正常输出I/O和端到端另有计时。没有每算子整场D2H；常规推进只传面slab和少量标量，输出/重启及故障诊断才复制interior。

256²/块32/单rank的实际显式账目：Field Views 18,677,760 bytes，geometry 512，device scalar IndexMaps 3,276,800，device transport 1,310,720，flags 24；常驻device payload合计23,265,816 bytes。不能沿用设计旧示例当实际总数。snapshot device峰值1,310,720、rank host vector2,621,440、Pack host mirror峰值1,310,720；transport host1,310,720；构建IndexMap的host临时3,276,800。重启还需global U 2,621,440和coverage65,536，以及读取中的旧shard和本rank重组/校验缓冲；各rank/各网格实际值在 memory_rank_*.json。CUDA/Kokkos/MPI/HDF5内部scratch不冒充上述显式payload；GPU 50ms采样最大观察到450MiB，非严格瞬时峰值。含输出的真实KHI256运行：端到端11.68s，Linux /usr/bin/time观测最大主机RSS 123,932KiB（host-rss-cuda256-time.txt）。

## 复现与源身份

`scripts/bootstrap` 从固定checksum获取/验证Kokkos/HDF5，在项目内准备CMake和serial HDF5；Linux Python3.8验证wheel在项目内解包，本机验证依赖在项目target。`--direct`仅对本次下载绕过失效代理，不改系统代理。干净副本仅提供两份锁定tar缓存，重新bootstrap、CPU debug构建、MPI2 smoke实跑成功，见 clean-*.log。CUDA在amax先 `source scripts/amax-env`，使用已安装SDK。

可执行主入口：build / run / validate / regress / profile。`regress`包含basic/backend/restart/multi-gpu/decomposition/khi；缺checkpoint/连续对照/独立参考/硬件证据为pending非零。多GPU证据原远端绝对路径manifest保留，另有相对路径portable manifest可本地回放。

正式KHI构建身份c99630e7使用**v2筛选算法**，不是最初全文件v1。其精确可恢复集合归档 solver-source-c99630e7.tar.gz；SOURCE_PROVENANCE_C996.json列逐文件SHA及v1=999ec571…、v2=c99630e7…，source_hash_v2.py冻结规则。最后交付构建c4cb6716…删除未编译旧smoke，并补I/O保护、启动身份/PCI父设备拒绝、重启临时View释放前fence、checkpoint规范化判重；EOS/flux/MC/RK/IC/拓扑/边界及diagnostic源10文件与正式KHI归档逐文件相同，见 numerical-source-equivalence-final.json。无需把旧hash改称新hash或重跑昂贵参考。最终源码、脚本、manifest和命令另统一归档。

T06曾在旧bash运行时热更新启动脚本，3例wrapper退出1，旧日志/目录按wrapper-stage保留；后来仅重跑这3例，最终42例execution全executed。首轮profile遇macOS Bash3空数组兼容问题、未运行solver，保留失败日志；修复后10组干净性能全部重跑。历史不完整汇总不计入本报告通过结论。

## 留给后续阶段

跨节点、国产后端、A6000、CPU OpenMP（未配置）未验证。没有动态AMR、MHD/CT/GLM、任意EOS或多物理实现。独立技术验收和用户科学评审分开，整体Step2状态由主agent维护。
