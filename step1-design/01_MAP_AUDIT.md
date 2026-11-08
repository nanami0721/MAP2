# MAP 源码审查

审查基线：本地无 `.git` 的 MAP 快照，逐文件 SHA256 见 [baseline-sha256.json](evidence/baseline-sha256.json)。以下路径相对项目根；行号为本次快照。只读静态审查，未编译、未运行、未修复原程序。重点三维主库，抽查二维对应路径和问题组织。不存在可证明性能优劣的测量。

## 实际调用链

```mermaid
flowchart TD
 main[main: MPI init / read_parameters] --> init[model_initial / base allocation]
 init --> restart[optional load_state]
 restart --> output[block_output / optional save_state]
 output --> amr[amr]
 amr --> rg[regrid -> framework_sync -> load_balance -> neigh_statistics]
 rg --> dt[global finest dt reduction]
 dt --> integ[level descending: integrate leaf blocks]
 integ --> num[tvd_mmc / tvd_lf / weno]
 num --> upd[block_update: restricted parent data]
 upd --> reflux[neigh_reflux / block_reflux]
 reflux --> exch[neigh_exchange / block_exchange x,y,z]
 exch --> share[neigh_shareblock / block_shareblock / boundary fix]
 share --> check[main: check_state / global speeds / next dt]
 check --> output
 output --> fini[MPI finalize at end]
```

## 块与数组

```mermaid
flowchart LR
 root[base sentinel] --> fw[framework_next/last: topology chain]
 root --> local[next/last: local chain]
 fw --> b[block: id / lv / cpu_id / Hilbert]
 b --> tree[parent / child pointer grid]
 b --> nei[neigh -1:1 in each direction]
 b --> arrays[per-block allocatable ro,mx,my,mz,bx,by,bz,en,gx,gy,gz,po]
 arrays --> old[optional initial-state arrays ro0...]
 arrays --> face[boundary flux arrays fx/fy/fz]
```

`MAP/MAP3d/MAP_LIB/block_define.f90:37–70` 的 `type block` 将拓扑、几何、状态、时间和边界通量放在同一对象中。`id` 是层级位置而非紧凑设备 slot。`block_generate.f90:94–158` 按块分配坐标、状态和通量；`block_destroy.f90:23–108` 递归释放子块及数组。新代码继承块层级和邻接概念，不把指针链带入设备内核。

## 行为—证据—影响

|实际行为|源码证据（MAP/MAP3d/MAP_LIB/）|新项目影响|
|---|---|---|
|MPI 初始化、读参数、分配 base、用户初始化、可选恢复|`main.f90:65–161`，`model_initial(base)`，`load_state(base)`|保留用户问题入口；主机配置和设备初始化分开|
|输出在主循环开头，达到输出间隔才检查终止；推进后重新计算速度/时间步|`main.f90:247–383`，`block_output`、`amr`、`check_state`|新设计精确截断输出时间与终止时间，避免继承输出时钟依赖|
|AMR 按级触发细化判据、同步全局框架、再均衡和更新邻居|`amr.f90:57–85`，`regrid`、`framework_sync`、`load_balance`、`neigh_statistics`|MAP 具有动态 AMR/MPI，不是固定网格代码；首版仅实现同层多块，预留重建事务|
|细化创建 child 并重连 Hilbert 链；合并先记录负 gene，实际销毁由框架同步执行|`regrid.f90:157–229`，`block_generate`；`framework_sync.f90:197–287`，`block_destroy`|继承细化/合并与全局一致拓扑思想；不照搬分散指针修改|
|活动三维 AMR 取最细层全局 min_dt，各层下降遍历，叶子才调用数值算子|`amr.f90:84–98,191–205`；`integrate.f90:39,66–98,185–186`|不是按层流体时间子循环；每块 current%dt=min_dt。新 AMR 初步采用全局时间步|
|热传导 subcycle 路线在三维 amr 中被整段注释|`amr.f90:106–180`|不能把注释路线算作活动功能；二维不同，不能全库一概而论|
|数值方法有配置分派和源项|`integrate.f90:64–98` 的 scheme；`tvd_lf.f90:531–640,891–894` resistivity、source_term、HLLD/HLLC/Roe 分派|继承有限体积、重构/Riemann/源项分层经验；新 Euler 算子重新实现，不逐行翻译|
|父级场更新与跨进程传播|`block_update.f90:56–179` 的 MPI 打包、Waitall；后部将子块量限制到父块|AMR 同步层独立于物理算子；仅静态结构确认，不宣称每配置守恒已验证|
|粗细界面以细面通量面积平均减粗通量修正邻近粗单元|`block_reflux.f90:41–89`，其余方向对称；调用在 `amr.f90:220–225`|继承 reflux 原则，新的 RK 通量按权重积累，不能照搬旧时间层假设|
|远程交换显式打包、Isend/Irecv、Waitall；随后本地块边界填充和物理边界|`neigh_exchange.f90:340–445,446–664`；`block_exchange.f90:74–119` 及 y/z 对应段|通信计划与设备缓冲区分离，通用 host staging 为基线|
|按 Hilbert 区段再分配，传 id 和全块状态，等待后在接收方分配/恢复并释放迁出数组|`load_balance.f90:75–158,182–302,320–447`|继承局部性/负载分配经验；迁移采用字段描述枚举，避免手写漏字段|
|按 rank 的 Fortran sequential unformatted 检查点保存全局元数据与每块状态|`save_state.f90:51–153`|不继承格式；新 checkpoint 显式版本、精度、字段位置和参数|
|恢复要求保存 rank 数匹配；重建网格并核对 id/坐标|`load_state.f90:54–78,218–222,282–358`|新格式以 BlockId 保存，允许 Step 2 改变 rank 分解后恢复|
|模块参数含全局可变 i/j/k、时间、MPI 状态与物理开关|`parameters.f90:58–160,185–280`|kernel 下标局部化；配置冻结后传设备值，避免共享可变全局量|

二维抽查：`MAP/MAP2d/MAP_LIB/main.f90:103–126,284–306` 同样建立多块/MPI/AMR；`amr.f90:95–98,209` 也用全局最细 dt，但 `amr.f90:116–193` 存在活动热传导子步，不能将三维“已注释”外推二维；`block_define.f90:37–63` 使用二维数组及二维邻居；本地 `MAP/MAP2d/` 下有多个算例目录，并非可直接作为新二维 Euler 标准初值。

## GPU 相关待测假设与继承边界

逐块 allocatable、树/链指针访问、每块 integrate、重复的大临时数组（`integrate.f90:34`）和源项/物理绑定会妨碍直接设备执行，需按块组批量组织；是否构成实际瓶颈仍待测。保留算法与团组测试经验，不保留 Fortran 全局状态和裸指针执行方式。直接源码复用：本次为零；未来任何改编先登记来源与许可证。发现原码中值得后续核查的数组维度等疑点不构成本次改动原码的授权，也不影响新接口规格。
