# KHI 与基础验证规格

2026-10-29，Step 1 只验收本规格的完整性；下面所有数值测试状态均为**未运行**。数值算法只有 04 的一套常规组合。所有阈值先写入版本控制再运行被测程序；修改阈值须有新的独立参考、原因和旧结果，禁止看结果后任意放宽。

## 首个 KHI：周期光滑双剪切层

域 `[0,1)×[0,1)`，z 不活动，双周期，无量纲，gamma=5/3。定义

`a=0.025`，`sigma=0.05`，`f(y)=0.5*[1+tanh(cos(2π(y-0.5))/(2πa))]`，
`w(y)=exp(-[cos(2πy)/(2πsigma)]²)`。

`rho=1+f(y)`，`vx=f(y)-0.5`，`vy=0.01*sin(4πx)*w(y)`，`vz=0`，`p=2.5`。

上下边界函数及其全部导数周期一致；两个层中心 y=0.25/0.75，局部 tanh 厚度尺度 a。密度从约 1 到 2、速度从约 -0.5 到 0.5，压力均匀，扰动波数 kx=4π（两个波长/域），无随机数。这是本项目明确给出的光滑周期问题，不冒称某篇文献的逐参数复现。相比拼接 tanh，它避免域边界接缝；相比涡片，它提供可随网格分辨的固定物理厚度。A=0 时平行流是 Euler 精确稳态，作为初始化/边界附加检查。

初始 U 按每 cell 4×4 Gauss–Legendre 对上述 primitive 构建的 U 积分，再除体积；不是先平均 primitive 再转换。每维节点 ±0.8611363115940526、±0.3399810435848563，权重 0.3478548451374538、0.6521451548625461（按对应节点）；映射到 cell，二维积权/4。所有分辨率和独立参考用同一初值定义。全局坐标从整数 global index 生成，不能随 block/rank 累加。

正式基线 Nx=Ny=256，块 32×32，64 块；分辨率序列 128²/256²/512²（厚度不变、块仍32²），CFL=0.3、g=2、FP64。终止 t=2；输出 t=0,0.05,...,2，在线 diagnostics 每个 accepted 步且在输出时刻提供精确采样；enstrophy 仅输出时刻离线计算。early 参考比较到 t=1；t=2 为非线性形态与积分检查，不要求图像逐点等同。块配置16²、64²用于分解回归，不改变总网格。参数 gamma/组合/归一化均由输入持久化；不带磁场或显式物理耗散，网格小尺度变化不能直接称为物理收敛。

输入键（Step 2 用严格 key=value 解析，未知键拒绝，schema_version=1）：

```ini
schema_version=1
problem=khi_periodic_smooth_v1
ndim=2
nx=256
ny=256
block_nx=32
block_ny=32
xmin=0
xmax=1
ymin=0
ymax=1
boundary_x=periodic
boundary_y=periodic
gamma=1.6666666666666667
shear_a=0.025
perturb_sigma=0.05
perturb_amplitude=0.01
perturb_kx=12.566370614359172
cfl=0.3
t_end=2
output_dt=0.05
checkpoint_times=1
# checkpoint_times 必须是输出事件子集；非输出时刻在解析时拒绝
reconstruction=mc_plm
riemann=hllc_ideal
time_integrator=ssprk2
precision=fp64
```

输出列表解析：`output_dt` 与可选 `output_times`（逗号分隔有限时间列表）互斥；output_dt由整数n生成n*dt并含t0/t_end，output_times严格递增、无重复且含0/t_end。重启需追加不均匀未来事件时使用output_times完整列出保留事件和新增事件，按06验证；不新增隐式日程。checkpoint_times使用同一列表语法，可为空；解析完成后按04验证是规范output列表子集。

## 范数、守恒量和诊断

全局重组仅 interior，按 global index 排列。`<h>=Σ_c V_c h_c/Σ V_c`；变量尺度由每项测试预先指定。状态范数 `D1=(1/5)Σ_v <|U_A,v-U_B,v|>/s_v`，`Dinf=max_c,v |ΔU_v|/s_v`。KHI s=(2,1,1,1,4)；均匀/平滑/激波 s=(1,1,1,1,3)。不除以零动量或零初始 transverse velocity。

`Q_v=Σ V U_v`，`C_v=|Q_v(t)-Q_v(0)|/[Σ V |U_v(0)| + s_v*ΣV]`，周期守恒测试 `max_v C_v<=1e-10`，均匀/平滑短测用1e-11。绝对尺度分母保证零分量合法。阈值是 FP64 累积舍入与并行归约的保守预算，远高于约数百至数千步 eps 的量级，但不能容忍非保守大修正。非周期激波不按零净边界守恒误判：比较 `Q(t)-Q(0)+Σaccepted dt/2*Σboundary A(F0+F1)`，同一归一化阈值1e-10。

KHI diagnostics：

- 在线每步 `K_y=<rho*vy²/2>`；离线输出时刻 `enstrophy=< (∂x vy-∂y vx)²/2>`，不从 RK ghost 取值（细网格间比较仅作补充）；
- `C=<vy*w(y)*cos(4πx)>`，`S=<vy*w(y)*sin(4πx)>`，`A_mode=2*sqrt(C²+S²)/<w>`，积分在 cell 中心用该 cell primitive；参考同样定义；
- 在 t=0.20,0.25,...,0.80 对 `ln A_mode` 做普通最小二乘，`g=Σ(t-tbar)(lnA-lnAbar)/Σ(t-tbar)²`；报告残差与拟合区间，不将 g 自动等同某个涡片线性解析率；
- 每步 min rho/p、max CFL rate、accepted dt、质量/3动量/总能量、回退面数、reject/retry 计数、NaN 数。

在线/离线数据合同：在线 `diagnostics_online.csv` 每行含 `schema_version,run_id,nstep,time,sample_kind(accepted_step),output_event_id(非输出为-1),mass,mx,my,mz,total_energy,Ky,C,S,A_mode,min_rho,min_p,lambda_max,accepted_dt,reconstruction_fallback_count,hlle_count,rejected_attempts,retry_count,nan_count`；t0 的dt=0。在线不含 enstrophy，不为诊断每步 deep_copy 全场。计数明确区分本accepted步（含其被拒绝尝试）与 run累计列（后缀 `_total`）；输出事件行复用本步同一时刻标量，不重复计步。输出事件时刻以04的规范事件时间为准。

离线 `diagnostics_output.csv` 每行含 `schema_version,run_id,output_event_id,nstep,time,source_manifest_sha256,metric_version,enstrophy,assembly_status`。验证器先核验输出 manifest 的全部 shard/hash、每个 cell 恰好覆盖一次、时间/nstep完全一致，再按 `/blocks/global_cell_start` 加块内整数索引重组 FP64 U 的全局 interior，转换 v=m/rho。中心差分严格为 `Dx vy(i,j)=[vy((i+1)%Nx,j)-vy((i-1+Nx)%Nx,j)]/(2dx)` 与对应 Dy vx；跨块/跨rank/周期边界邻值全部来自此已完成的全局重组，绝不读 ghost。离线内存至少 `5*Nx*Ny*8` 加速度/导数scratch，由验证器独立测量，不属于每步求解器驻留预算；离线时间另报，不混入 solver compute/每步diagnostics，输出IO时间仍计端到端成本。缺/坏输出应失败而非生成0或沿用上次enstrophy。在线/离线表只按(run_id,event_id,nstep,time)一致join；参考也用相同差分与采样定义。

S2-DIAG 周期导数规格测试：直接给验证器 cell中心非均匀周期速度 `vx=sin(2πy), vy=sin(4πx), rho=1`，其离散涡量精确为 `sin(4πdx)/dx*cos(4πx)-sin(2πdy)/dy*cos(2πy)`，离散 enstrophy 为 `[ (sin(4πdx)/dx)^2+(sin(2πdy)/dy)^2 ]/4`（Nx,Ny>=16）。以64²、块64/32/16、rank1/2/4的HDF5同一场验证重组值和每cell导数Dinf<=1e-12、enstrophy绝对误差<=1e-11；CPU和GPU输出都覆盖，实际运行pending。故意缺块/重复块/时刻不一致必须拒绝。此测试不要求求解器为每步诊断额外通信。

## 独立 KHI 参考与冻结规则

Step 2 在独立目录从审查快照 AthenaK `c5a0d7...` 拷贝工作副本（不修改 MHD-reference），添加该完整初值的专用 problem generator；非相对论理想 hydro、PLM/HLLC、二阶显式、固定网格、双周期、FP64。参考的具体 limiter/积分器配置与实际源码 commit、修改文件 hash、编译环境均归档，不把相近配置冒称同一实现。参考仅作独立积分诊断，不要求与被测方法逐点同解。

先生成 1024² 与 2048² 参考，dt输出=0.05、t_end=1，采用相同4×4平均初始化；参考由独立实现维护，不导入被测 flux/EOS 内核。对 t=0.2..1 的 A_mode 和 K_y，以及 g：相对差 `|d2048-d1024|/max(|d2048|,d_floor)<=1%`，floor 对 A 为1e-5、K_y为1e-8、g为0.1。未达到时做4096²；2048/4096 仍不达1%则参考未合格，停止 KHI 数值最终验收并调查，不能校准到被测程序。此为将来的参考计算计划，本次未运行。

合格最细参考及其时间序列、诊断脚本、环境、输入哈希须在被测 KHI 比较前冻结。参考资格规则和以下目标阈值现已预先声明并冻结；1%参考资格和20%/10%/5%被测目标尚未经本问题实际计算校准，属于待检验目标，不是已验证可达到的事实。先完成解析/平滑基础测试，再资格化独立参考；若实证显示目标或增长条件不合理，保留失败结果、独立参考和原因，通过有依据的版本变更重审，不能脚本自动调宽。不存在待执行者临场决定的容差。参考运行未完成不阻止 Step 2 编码/基础测试，但阻止把 KHI 整体验证标通过。

## 可执行测试矩阵

|ID/输入与时刻|参考与测量|通过条件|失败定位|
|---|---|---|---|
|T01 均匀：域1²，rho=1,p=1,v=(0.3,-0.2,0.1)，gamma=5/3；64²、块16²/32²、固定100步，periodic，CFL0.3|相同 U 初值解析常量|Dinf<=1e-12；max C<=1e-11；0非法/0重构回退/0HLLE异常回退/0retry|先单块；查 ghost/共享面方向，再查阶段和 EOS|
|T02 平滑：域1²，rho=1+0.2sin[2π(x+y)]，p=1，v=(0.7,0.3,0.2)，gamma5/3；32²/64²/128²，块16²，periodic，t=1|精确平流 rho=1+0.2sin[2π(x+y-(vx+vy)t)]；精确 cell-average 振幅乘 sinc(π/Nx)*sinc(π/Ny)，动量/能量由该 rho 与常 p 线性得到；sinc(z)=sin(z)/z|rho L1误差各递减；相邻阶 p_N=log2(E_N/E_2N)>=1.7；128² rho L1<=0.002；max C<=1e-11；0retry；相同输入 GPU 重复|查体积平均初值、MC符号、dt/输出截断；不能用图片验阶|
|T03 Sod：域[0,1]×[0,0.125]，512×8，块32×8，x outflow/y periodic，x<0.5为(1,0,0,0,1)，右(0.125,0,0,0,0.1)，gamma1.4；t=.2|独立 exact Euler Riemann，rho/vx/p 的cell-average；见下文|L1 rho<=.03、vx<=.04、p<=.04（绝对无量纲平均）；所有rho/p>1e-12；0retry；边界通量预算残差<=1e-10；y方向Dinf<=1e-12|沿 x/y 旋转复测；查 star energy、声速、边界、强间断恢复|
|T04 KHI 128²/256²/512²|合格独立参考的 t=.2:.05:1 的 A_mode、K_y 与 g，见上文|以各诊断 floor 归一化，最大相对误差128<=20%、256<=10%、512<=5%；g512>0；A_mode(.8)>1.5A_mode(.2)；512误差<=256+1个百分点，256<=128+1个百分点；守恒<=1e-10；0非法/0retry；记录所有面回退数|查 IC/周期接缝/参考资格/实际数值配置；若参考本身不满足增长条件，按科学规格冲突处理，不能调参后仍沿用v1名|
|T05 后端：T01–03 与 KHI256；CPU Serial 对 CUDA 真实设备，初值相同；基础测试在各自结束点（T01第100步、T02 t=1、T03 t=.2），KHI在t=0/.5/1/2|重组 U；基础按各自结束点比较，KHI还比全诊断；T02都独立满足阶数|t0 Dinf<=1e-13；基础T01–03结束 Dinf<=1e-9、D1<=1e-10；KHI到1 Dinf<=1e-8、D1<=1e-9、A/Ky相对差<=1e-7；t2仅积分量相对差<=1e-4；均满足合法/守恒规则|查实际 execution space、double精度、fast-math、归约顺序；不得以CPU fallback算GPU通过|
|T06 分解：同总网格T01、T02、KHI256；仅选N能整除且block<=N的16²/32²/64²，MPI ranks=1,2,4（CPU）|以rank1/块32为同一实现对照；t0/.5/1|t0 Dinf<=1e-13；到1 Dinf<=1e-9、D1<=1e-10；诊断相对差<=1e-8；无MPI挂起/消息不匹配；所有块只出现一次；另测一个空rank配置|查global index/epoch/pack排序、buffer生命周期、tag、重复/缺失ghost|
|T07 重启：KHI256 t1完整步checkpoint，续至2；连续运行对照；先相同rank，再CPU从1改2/4、块32改16重启|t1读取立即 U逐值和元数据；t2 D1/Dinf与诊断|t1 interior bitwise（HDF5 lossless），t2 Dinf<=1e-9、D1<=1e-10、A/Ky相对<=1e-8；输出事件无重复/遗漏；nstep/time/params完整；损坏/不完整manifest明确拒绝|查持久字段/全局ID/EOS/输出索引/校验和；ghost/RK应重建|
|T08 回退/MPI故障注入（小配置）|故意让一次candidate检查失败/一面重构负压；全rank一致拒绝，然后去掉注入|U_n不变、dt减半、retry模式共同生效、质量/能量无floor注入；超8次全局退出；计数可追溯|查是否局部重试/提前提交register或checkpoint|

S2-BND 边界哨兵为实现2.2的必需前置测试：只初始化 interior 为非均匀、可精确表示的 FP64 整数 `U_v(global_i,global_j)=v*10^9+global_j*10^4+global_i`（本测试Nx,Ny<=256，二维z=0），ghost预写NaN。按03逐个有向面、每层ell、全部横向cell/变量精确相等检查预期周期global坐标；普通邻接与physical outflow/reflecting另按04映射检查，角ghost仍NaN。最小三例：单块4×4自周期(rank1)；总8×4、块4×4双周期，A/B两块分别rank0/1（同一peer两面）及同rank不同Pack；总8×4普通x邻接、x outflow/y periodic。再运行多Pack/多peer和空rank；校验rank聚合每peer一条、全部K/offset；打乱一个接收src_side应被debug descriptor检查拒绝。均匀测试不替代此项。

S2-BIND：03映射表的共同可见、每进程隔离不同卡、误绑同卡、非法ordinal、混合可见需显式映射均须启动smoke覆盖；预期成功记录实际身份，预期拒绝必须全rank非零退出不挂起。模拟枚举测试只覆盖决策逻辑，真实T09另核对物理身份。

### T09 真实双GPU+MPI（Step 2 完成前 mandatory）

同一节点两张**不同物理GPU**，MPI=2、每rank绑定1卡，host staging强制启用（device-aware/overlap关闭）；两个进程各自可见ordinal可均为0，身份必须不同。参考为相同总网格/块尺寸的**同一CUDA构建、单GPU/rank1**，另交叉检查T05的CPU基线。`scripts/regress --suite multi-gpu --ranks 2 --binding-mode isolated|shared-visible|explicit --transport host-staging` 为Step2待实现接口；输入和comparison manifest逐子项固定如下，脚本须按每项产生误差表/退出状态：

|子项|输入/分解/时刻|比较及通过条件|
|---|---|---|
|T09a 边界|S2-BND的双块同peer周期8×4/块4×4，rank0:A/rank1:B；另64²/块16²，block_id递增round-robin owner，强制每rank至少2 Pack|逐层坐标哨兵bitwise；K/offset一致；无未填面ghost/挂起；同rank多Pack聚合仍每peer一条|
|T09b 均匀|T01 64²、块16²，100 accepted steps|各自满足T01；对单GPU在第100步 Dinf<=1e-9、D1<=1e-10（T05基础容差），0retry/0异常回退|
|T09c 平滑|T02 32²/64²/128²、块16²，t=0/1|各自满足T02收敛/守恒；t0 Dinf<=1e-13；t1 Dinf<=1e-9、D1<=1e-10（T05）；0retry|
|T09d KHI|固定KHI256、块32²，t_end=1，输出0:.05:1，checkpoint_times=1；比较t=0/.5/1|采用更严格T06分解容差：t0 Dinf<=1e-13；.5/1 Dinf<=1e-9、D1<=1e-10，在线诊断A/Ky相对差<=1e-8（floor沿KHI定义）；守恒<=1e-10、0非法/0retry；离线enstrophy同定义另报告，不作未声明新容差。独立参考未合格时该子项仅组合一致性通过，T04仍pending|
|T09e 全rank回滚|64²/块16² T02小配置；指定global cell所属rank1，仅一次stage2 candidate validate注入失败，真实设备flag归约经MPI传播；另运行持续失败子例|继承T08：全rank U_n checksum/interior不变、dt减半、共同PC+HLLE重跑、无floor、所有requests结束、计数一致；比较无注入且相同accepted dt/retry通量模式的控制运行Dinf<=1e-9、D1<=1e-10，守恒<=1e-11；持续失败超过8次统一非0退出无挂起；注入步不要求0retry|

T09每个run记录03的逐rank物理身份/ordinal/可见列表、实际device execution space、host staging D2H/H2D字节数和MPI计数、完整工具链与输入hash，验证器确认两个rank确实使用不同物理卡；重复身份、CPU fallback或`--allow-device-sharing`均不得获得双卡pass。故障注入另覆盖wrong-key被预检拒绝、同卡映射启动拒绝，不作为正式KHI成功run。缺第二卡/身份不可核验/T09任一必需子项未运行→T09 pending（或实际失败→fail），Step2整体不得标完成；不能以CPU MPI或单GPU结果代替。当前T09全部未运行；Step1只关闭测试规格缺口。

T06具体兼容集合：T01 N=64用block16/32/64；T02 N=32用block16/32，N=64/128用block16/32/64；KHI N=256用block16/32/64。T01按100步终点比较，T02按t=1，KHI按t=0/.5/1。空rank另用均匀32²、单块32²、CPU MPI=2，拓扑分配让rank1持零块；不因空rank跳过归约。

KHI 达 t2 后必须合法且守恒；不以完整场对参考逐点比较评价非线性混沌。面回退计数不设任意“必须0”，T01 明确0；基础/正式 KHI 的整步 retry 必须0，任何非零均作为数值稳定性调查而非靠重试通过。

Sod 独立解析解具体规则：以 `fL(p*)+fR(p*)+uR-uL=0` 求根，K侧 p>pK 时 `f=(p-pK)*sqrt[A/(p+B)]`，A=2/[(gamma+1)rhoK]、B=(gamma-1)pK/(gamma+1)；否则 `f=2cK/(gamma-1)*[(p/pK)^((gamma-1)/(2gamma))-1]`。正根用带括区二分/ safeguarded Newton，压力相对残差<1e-12且相对 bracket<1e-12；`u*=(uL+uR+fR-fL)/2`。按自相似 x/t 的激波/稀疏扇/contact 分区得到解析 primitive；各 cell 按波前切分后16点Gauss积分，重复32点使L1参考差<1e-8。参考代码不调用被测Riemann函数；固定独立脚本hash。接触/激波单元平均不能拿中心采样替代。

## 性能、硬件覆盖与报告

性能未设置任意加速比门槛。KHI256/512，各配置预热20 accepted steps，再计100 steps，重复5次；起止 device fence，MPI barrier 后 wall time，各rank max 为全步耗时，报告中位数/范围与MAD。分开初始化、compute、pack、D2H/H2D、MPI等待、归约、诊断、IO（额外测开启IO端到端）；避免把排队提交时间当device执行时间。给cell-updates/s、显式数组预算与实际峰值显存、rank/线程/设备绑定。发现每算子整场D2H或每cell分配即为驻留设计失败，必须修正；性能倍数仅报告实测。

硬件覆盖分别记录 CPU Serial、CPU MPI=2/4、CPU OpenMP（若配置启用）、CUDA 单卡、真实双卡、跨节点、国产。amax 实测双 RTX 5880 Ada；A6000 未定位，若用5880交付只标5880通过，A6000保持待验证。真实双卡按T09为Step2完成前必需，可利用现有双5880但尚未运行；单卡多rank不能代替双卡。跨节点和国产保持未完成。

每个测试报告：test ID / input hash / code+dependency hash / raw命令 / OS+CPU+GPU+SDK+MPI+Kokkos /构建flags/实际backend/精度/格点块rank/参考资格与hash/误差表/合法性和回退计数/守恒/通过或失败原因/输出路径。测试脚本exit0只在所有必需条件满足时；missing参考或硬件标 pending，不能跳过后汇总为pass。
