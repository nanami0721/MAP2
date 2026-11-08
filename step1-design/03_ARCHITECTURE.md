# 数据、接口与完整时间步

本文件唯一规定索引、字段与所有权；方程/数值见 04，测试见 05。以下是设计合同与伪代码，尚无编译实现。

## 模块边界与数据所有权

```mermaid
flowchart TD
 Config[host Config / Problem] --> Mesh[host MeshTopology / stable BlockId]
 Mesh --> Plan[host ExchangePlan / epoch]
 Mesh --> Pack[Pack / BlockId to slot]
 Pack --> Fields[FieldStore / device Views]
 Config --> Driver[host Driver / fixed RK stages]
 Driver --> Boundary[BoundaryService / Transport]
 Boundary --> Plan
 Boundary --> Fields
 Driver --> Ops[device hydro kernels / EOS policy]
 Ops --> Fields
 Driver --> IO[Diagnostics / IO snapshot]
 Fields --> IO
```

|对象/唯一所有者|内容/生命周期|访问与失效规则|
|---|---|---|
|Config（main）|不可变数值、网格、EOS、单位、输入哈希|host 验证后拷贝小型 POD 到设备；无全局可变循环变量|
|MeshTopology（Mesh）|BlockId:uint64、level、logical[3]、parent/children IDs、neighbor IDs/owner ranks、bounds|host 管理；Step 2 level=0、树为空。BlockId 稳定，不等于 rank/slot|
|Pack（Mesh）|同层同形/相同物理字段集合，slot→BlockId 和反向 host map，epoch|每 rank 可多个 Pack；内核只读紧凑设备几何/邻居表；禁止捕获 host 指针|
|FieldStore（Pack）|U_n、U_s、U_c、W、Fx/Fy/(Fz)、flags、小归约结果|Kokkos View 拥有设备内存；3 个 U 不别名，W/flux 可阶段间复用。销毁由 Pack；kernel 仅借用 view|
|Geometry（Pack）|首版每块 lower[3]、dx[3] 和 N[3]，Cartesian 体积/面积由乘积产生|device POD；未来 metric views 由 Geometry 独占，物理通量不存几何因子|
|ExchangePlan（BoundaryService）|remote/local slab、字段位置、数量/offset、邻居 rank、source/destination BlockId/slot、epoch|只在 MPI 全空闲、device fence 的拓扑事务重建；kernel launch 前验证 epoch|
|Transport（BoundaryService）|device send/recv、HostSpace send/recv、MPI requests 和私有 communicator|只此服务分配/释放；请求结束前 buffers 不复用；不隐式共享 IO mirror|
|Snapshot（IO）|独立 device interior pack buffer、host mirror、只读字段元数据|步边界 fence 后 pack/copy；写完即释放，不保存 FieldStore 指针|
|Diagnostics（Driver）|在线 device 归约临时、host 少量标量、计数和失败位置；离线验证器独占输出重组场|在线只读 accepted interior、不读 ghost；跨 MPI sum/min/max 显式执行。涡量/enstrophy 仅输出后离线计算，见05/06|

重网格/迁移事务：完整步边界→所有请求 Waitall→device fence→从旧 epoch 打包全部持久字段→构建新 topology/Pack→延拓/限制/迁移→重建映射/plan→ghost 填充→epoch++→释放旧 Views。所有 borrowed view/token 仅当前 epoch 有效。Step 2 改块划分由重初始化/重启进行，不实现动态事务。

## 字段、维度与访问

NDIM 编译模板为 1/2/3；Step 2 验证二维，三个动量分量始终存在。字段 descriptor 包含 name、component、Centering(Cell/FaceX/Y/Z/EdgeX/Y/Z)、units、ghost、persistent/checkpoint、time-role、prolong/restrict/boundary policy。注册在 host 构建时解析成整数索引；Euler 热路径 constexpr 槽位，不逐单元字符串查表。新增面/边字段为独立 View，不能强塞进 Cell 容器。

Cell 逻辑访问 `a(slot,var,k,j,i)`，`LayoutRight` 默认 i 连续；只有 `FieldAccessor` 和 policy/type alias 接触布局，算子通过 accessor 读取。内核采用扁平 RangePolicy 映射 i-fast 的 (slot,k,j,i)，单个 launch 处理整个 Pack，物理函数 KOKKOS_INLINE_FUNCTION；首版不使用 team scratch、warp 假设或虚函数。CPU 性能策略在独立 policy 中调整，不分叉方程实现。

活动轴 interior 索引 0..N_d-1，g=2；分配轴 extents=N_d+2g，accessor 加 g。inactive 轴 extent=1、索引=0，无 ghost/通量/导数。Cell allocation 中二维角 ghost 可存在但不填、不读，debug 中写 NaN。U/W 的 interior、face-neighbor slab 有效性由 stage token 表示；初始化只生成 interior。Fx 的 i_face=0..Nx、j=0..Ny-1，Fy 的 j_face=0..Ny、i=0..Nx-1，三维类似；通量单位为每面积每时间，更新时乘面积除体积。两个块共有面使用同一全局正方向，左右状态按 global 坐标排列，不按“外法向”反号。

变量与原始量精确定义仅在 04；本阶段 Cell 的 `nvar=5`、`nprim=5`。字段单位按无量纲基准 rho0,L0,v0：动量 rho0*v0，能量/压力 rho0*v0²，时间 L0/v0。坐标由整数逻辑位置/全局网格尺寸计算；不累加坐标造成分解相关初值。

## 核心接口合同

调用者负责先分配全部 Views；下列 device 函数不分配。除标明的 host 服务，全部在同一 execution-space instance 排队。device→host、MPI 和释放前 fence；内部同实例 kernel 顺序构成依赖，不逐 kernel 无条件 fence。

|接口/输入→输出|读写范围、ghost/位置|执行/完成与失败|
|---|---|---|
|Problem::initialize(geom,config)→U_n|只写 Cell interior；按 05 单元平均采样|device；flags 报初值非法，host 全局归约后停止|
|con_to_prim(U,eos)→W,flags|读 interior + 已有效 face ghost，写对应 W；只 Cell|device；rho/e/p 非法或 NaN 标记，不静默 floor|
|eos.from_rho_e(rho,e)→p,c²,T,status；from_rho_p→e,status|逐状态 POD 输入，e 为比内能；不读 ghost/数组|device 可调用；status=ok/out_of_range/nonfinite/no_convergence；首版 T 可 unavailable|
|reconstruct_face(W,dir,face)→qL/qR|读左右相邻 cell 及各自该方向 ±1（g=2），无角 ghost；返回栈上两个小 POD|device inline；任一重构 rho/p 不合法，整面对左右均用 cell 值并计数|
|riemann(qL,qR,eos,dir)→F,flags|面上 5 分量；接口无几何/host 指针|device inline；04 定义 HLLC 异常时共同 HLLE，不能只改单侧通量|
|compute_flux(W,mode)→Fx/Fy|读 face slabs 的 W，写全部本地方向面；primitive/face state 不长期存数组|device；共享面两端按相同表达式计算；失败 flags 全局检查|
|rk_update(U_n,U_s,F,dt,stage)→U_s 或 U_c|只写 Cell interior，读通量和 04 RK 权重；stage1 输入输出不别名|device；stage1 从 U_n 写 U_s，stage2 从 U_n/U_s 写 U_c|
|Boundary::fill(U,stage,time,epoch)→GhostToken|只读 interior，写 g 层 face ghost；local/remote/physical 三类不重叠|host orchestration + device pack/unpack；所有请求/拷贝完成后返回有效 token|
|dt_reduce(W,geometry)→lambda_max|只读 interior，g 不需要；设备 max 后小标量传 host、MPI_MAX|host 选择 dt；非有限/非正 dt 全局停止；空 rank max=0|
|validate(U)→min rho/p、counts、首个 BlockId/index|只读 interior，无 ghost；设备归约后 MPI 全局合意|失败触发 04 全局回滚，不允许某 rank 单独重试|
|diagnose_online(U)/snapshot(U)|只读 accepted interior；在线积分归约不含空间差分；独立 snapshot pack 后主机镜像|仅完整步边界；在线每步少量标量，不为 enstrophy 填 ghost 或复制全场；离线 diagnose_output 从已提交 HDF5 重组周期全局场；非法输出禁止作为有效 checkpoint，IO 失败全局报告|

## 阶段读写与单进程时序

|点|读|写|ghost 的时间|
|---|---|---|---|
|步开始|accepted U_n|W/interior dt 标量|计算 dt 不需要 ghost|
|stage1 边界与 flux|U_n|U_n face ghost、W、F0|t_n|
|stage1 update/check|U_n,F0|U_s interior|U_s ghost 全无效|
|stage2 边界与 flux|U_s|U_s face ghost、W、F1|t_n+dt|
|stage2 update/check|U_n,U_s,F1|U_c interior|U_c ghost 全无效|
|accept|U_c|swap U_n↔U_c；t+=dt、step++|新 U_n ghost 无效，下步重建|

```mermaid
sequenceDiagram
 participant H as Host Driver
 participant D as Device Pack
 participant B as BoundaryService
 H->>D: validate / primitive interior / lambda max
 D-->>H: fence + scalar copy
 H->>H: MPI max / dt clip
 H->>B: fill U_n at t
 B->>D: local/periodic slab copy
 B-->>H: GhostToken
 H->>D: primitive slabs -> F0 -> U_s
 D-->>H: global stage validity
 H->>B: fill U_s at t+dt
 B->>D: local/periodic slab copy
 B-->>H: GhostToken
 H->>D: primitive slabs -> F1 -> U_c
 D-->>H: global stage validity
 H->>H: accept + clock update
 H->>D: diagnostic reduction / optional interior snapshot
```

未来 FluxRegister 只消费 accepted step 的 `dt/2*(F0+F1)*area`；F0 计算后可积累到临时 register，失败时清空，F1 在 accept 后提交。不在首版分配该数组。MHD 可插入面场/EMF stage，非局部辐射可插入独立 advance/iterate 阶段；无需先造通用任务调度器。

## 同层 MPI 交换与同步

基线只交换面 slab，二维 x 每面 `g*Ny*nvar`，y 每面 `g*Nx*nvar`，三维乘两横向尺寸。MC 只用法向 stencil，不需要角/棱数据；若未来算法需要对角信息，必须扩展 plan 与有效域，不能默认现有 corner 可读。

同 rank 邻居：device kernel 从邻居 interior 写目标 ghost，源不覆盖 interior；周期边界在 topology 中映射到邻居，包括自身。每条有向面片段的唯一 key 为 `K=(src_id,dst_id,axis,src_side,field_set,segment)`：axis=x/y/z 编码0/1/2，src_side=low/high 编码0/1，`dst_side=opposite(src_side)`，field_set 为全局一致的字段集合整数ID（首版Euler=0），首版整面 segment=0。dir 仅表示重构轴，不能代替 src_side。所有 ID 来自 global topology，key 不含 rank/Pack/slot。首版同层 Cartesian 面不存在横向旋转；未来分片/粗细面须版本化扩展 segment 与范围，不能复用歧义键。

跨 rank 先收集**该 rank 全部 Pack**的 outgoing/incoming descriptors，再按 peer 聚合；每阶段每有向 peer 至多一条数据消息，不能每 Pack 独立发送同 tag。发送端按 K 字典序，接收端对 incoming 的**源侧 key K**同序排序，禁止以目标本地侧排序。每片段标量顺序为 `(ell, transverse_indices, var)`：ell=0..g-1（离面最近层先），横向 global cell 整数坐标递增（多横轴按z、y、x中活动轴的字典顺序，最后一轴最快），var=0..4 最快。法向源/目标索引：src low 为 `ell → N_dst+ell`（dst high ghost），src high 为 `N_src-1-ell → -1-ell`（dst low ghost）；横向索引按同一 global cell 一一对应。inactive 轴固定0，不打包角/棱。offset 是以上排序的片段长度前缀和。local/self copy 使用同一映射合同，可直接 kernel gather；读源 interior 与写 ghost 不重叠。

手算 x 轴 N=4、g=2、每行一个分量（其余横行/变量同规则）：

|拓扑|按源侧 low/high 的片段|目标最近到远的 ghost|
|---|---|---|
|单块 A 自周期，A interior=[0,1,2,3]|K(A,A,x,low,0,0):[0,1]；K(A,A,x,high,0,0):[3,2]|A high [4,5]=[0,1]；A low [-1,-2]=[3,2]|
|两块周期 A/B，A=[0,1,2,3]，B=[4,5,6,7]，不同rank、两面同peer|A→B low:[0,1]、high:[3,2]；B→A low:[4,5]、high:[7,6]|B high=[0,1]、low=[3,2]；A high=[4,5]、low=[7,6]；收端仍按源low/high读取|
|普通非周期 A右邻B，外侧物理边界|A high→B low:[3,2]；B low→A high:[4,5]|B low=[3,2]；A high=[4,5]；外侧由physical fill，不进peer消息|

count 用 size_t 计算并检查 <= MPI int count 上限，首版超限拒绝配置（后续分片）。消息使用 Boundary 专有 communicator，tag=stage(0/1)，Waitall 后复用，不依赖 BlockId 装入 tag。debug 在传数据前按 peer 对照 epoch/stage、**完整有序 K 列表、每片段 extents/count/offset、dst_side**及总count；不匹配全局终止，不能只验总count。所有 rank 即使空块也参加全局归约。05 的 S2-BND 坐标哨兵逐层验收此合同。

```mermaid
sequenceDiagram
 participant A as Rank A Host
 participant AD as A Device
 participant M as MPI host buffers
 participant BD as B Device
 participant B as Rank B Host
 A->>M: Irecv(host_recv) from B
 B->>M: Irecv(host_recv) from A
 A->>AD: pack U(stage) -> device_send
 B->>BD: pack U(stage) -> device_send
 AD-->>A: fence pack; deep_copy host_send; fence copy
 BD-->>B: fence pack; deep_copy host_send; fence copy
 A->>M: Isend(host_send)
 B->>M: Isend(host_send)
 A->>M: Waitall sends + recvs
 B->>M: Waitall sends + recvs
 M-->>A: requests complete; host buffers reusable after copy
 M-->>B: requests complete
 A->>AD: deep_copy device_recv <- host_recv; fence; unpack
 B->>BD: deep_copy device_recv <- host_recv; fence; unpack
 AD-->>A: fence unpack; GhostToken
 BD-->>B: fence unpack; GhostToken
```

物理边界仅对无邻居的外域面填充。首版 periodic、outflow(复制最近 interior)、reflecting(镜像层且法向动量反号)；KHI 仅 periodic。local copy/physical fill 与 remote unpack 的写集合必须互斥。所有 FieldStore 源写入完成再 pack，同实例顺序保证；跨实例则显式 fence。Waitall 前不得覆盖 send/recv 或销毁 plan；host_recv→device_recv 拷贝完成前不得复用 host_recv；unpack 完成前不得发后续消费者。

生命周期：MPI_Init_thread(FUNNELED)→MPI_Comm_split_type(SHARED) 获取节点 local rank/size→平台层探测可见设备并执行下列绑定协议→Kokkos initialize(selected visible ordinal)→核对实际 execution device→构建 Mesh/Plan→推进→Waitall→fence→销毁 Views/communicator→Kokkos finalize→MPI finalize。CPU 允许多个 MPI rank，线程数由运行配置选择；不要把 rank 数写死为卡数。

GPU 默认一 rank 一张不同物理卡。`--device-id` 或启动器 `--device-map local_rank:ordinal,...` 皆为**该进程可见空间的 ordinal**，不能直接填节点物理卡编号；同时指定冲突则拒绝。启动参数 binding_mode=auto|explicit|isolated|shared-visible；显式映射优先（auto 中出现映射即 explicit），其后 auto 仅按下列无歧义情形选择。平台层封装厂商可见枚举与 node-local physical identity（优先稳定设备UUID，或经核验唯一PCI bus identity；分区设备需另登记父卡身份，首版不计作两物理卡）。节点内 allgather 所选物理身份及可见身份列表，不能凭 ordinal 区分卡，也不能凭 local rank>=visible_count 拒绝 isolated 模式。身份缺失/无法可靠归一化时，多卡启动资格失败并要求可核验的平台身份/启动映射；不把未知身份报告成已验证双卡。

|模式/优先级|选卡及拒绝规则|两rank例子|
|---|---|---|
|explicit（最高）|每rank提供ordinal，验证0<=ordinal<本进程visible_count；核对选中物理身份全节点唯一；不再用local rank索引|共同可见[G0,G1]，rank0:1/rank1:0→G1/G0，允许；rank1:2→非法拒绝|
|isolated；auto每进程visible_count=1时|各进程ordinal=0；身份唯一才允许；不要求local rank<1|rank0可见[G0]、rank1可见[G1]→0/0合法；都可见[G0]→重复物理卡拒绝|
|shared-visible；auto所有rank可见相同有序身份列表且数量>=local_size时|ordinal=local_rank，并校验物理唯一；local_size大于卡数拒绝|共同[G0,G1]→rank0 ordinal0/G0，rank1 ordinal1/G1|
|auto其余情况|可见列表混合、不一致且不满足全单卡情形时拒绝自动推断；要求explicit或明确模式，仍核对身份|rank0:[G0,G1]、rank1:[G1]→需显式映射|

混合节点可各自判定，但每节点内决策通过allgather一致完成；错误先归约再统一终止，避免某rank独自退出留下死锁。启动报告逐rank记录 hostname/node membership、global/local rank、模式、visible_count/ordinal→physical identity映射、选中身份、实际Kokkos execution/memory space及设备型号。允许用户显式 `--allow-device-sharing` 实验，但重复身份必须醒目标注 shared-device，T09 必须拒绝此配置作为双卡验收；默认不允许共卡。映射表中合法/非法/不明确情形加入 S2-BIND smoke，实机结果当前全部pending。MPI 错误设置 ERRORS_RETURN 后汇报并 MPI_Abort，不能留下其他 rank 等待。设备直传和 overlap 仅为未来 Transport 替换路径，验证前关闭；首次优化仍遵守生产/完成条件。

## 可复核内存预算

定义每 Pack 块数 B，Cell allocation `C=Π_active(N_d+2g)`，interior `I=Π N_d`，面数 `F=Σ_active[(N_d+1)*Π_other N]`；nvar=nprim=5，FP64=8 byte。`S=Σ_remote_faces(5*g*Π_transverse N)` 为一个 rank 的发送 scalar 数，接收同样按 plan 计算（同层对称最大值相同）。只以全 remote 上界预算时 `S<=5*B*2g*Σ_d Π_other N`。

|分配|device bytes|host bytes|存活时间|
|---|---|---|---|
|U_n/U_s/U_c + W|`8*20*B*C`|0|全运行；拒绝步 U_n 不动|
|Fx/Fy/Fz|`8*5*B*F`|0|阶段间覆盖；非永久 F0/F1 双份|
|合法性 flags|`4*B*C`|少量计数|阶段；可归约后复用|
|send/recv|`8*2S`|`8*2S`|Plan epoch 内复用|
|IO interior packing+mirror|`8*5BI`|`8*5BI`|输出期间计入峰值；同步 IO 无重叠双份|
|几何、slot/ID、邻接表|按结构 sizeof 精确报告，设计预留每块 1024 byte|topology/plan 同样按 sizeof 报告|全运行|
|EOS 配置/归约 scratch|每 Pack 至少预留 64 KiB（不是实测 allocator 上界）|标量|Kokkos backend scratch 额外运行记录|

二维 B=64、Nx=Ny=32、g=2：C=1296，I=1024，F=2112，S上界=81920。device 上述显式数组（含 IO，不含 metadata/scratch）=22,941,696 byte≈21.88 MiB，host buffers+IO=3,932,160 byte≈3.75 MiB；加 metadata 64 KiB、scratch 预留并在实际运行测峰值。三维内存不能从此二维数外推；公式覆盖全部主要数组。没有每 cell 额外堆分配、全场 slopes/RHS/face-state 数组；若实现增加任何数组，必须同步修改预算。输出/重启仅 accepted U_n interior，不备份 RK 和 ghost；重建派生量。
