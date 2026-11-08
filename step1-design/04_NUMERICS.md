# 首版 Euler 数值规格

2026-10-29，Step 1 设计冻结。索引/所有权见 03。本规格作为 Step 2 唯一算法输入；不表示已验证数值结果。

## 方程、变量与 EOS

无重力、磁场、黏性、冷却、热传导的无量纲 Euler：`∂t U + Σ_d ∂d F_d(U)=0`。始终 `U=(rho,mx,my,mz,E)`，`q=(rho,vx,vy,vz,p)`；二维 ∂z=0 但 vz/mz 可非零。`m=rho*v`，`E=rho*e+|m|²/(2rho)`。方向 d：`F_rho=m_d`，`F_mj=m_j*v_d + p δjd`，`F_E=(E+p)*v_d`。没有隐藏磁能或源项。

IdealGas(gamma>1) 是设备 POD：`p=(gamma-1)rho*e`，`e=p/[(gamma-1)rho]`，`c²=gamma*p/rho`。对 `rho,e` 查询返回 p,c²,status，`rho,p` 查询返回 e,status；温度只有明确气体常数时返回，否则 unavailable。gamma 仅 EOS 和明确标记 `HllcIdealGas` 的方法约束使用，不能散落 Driver/IO/几何。一般 EOS 后续必须提供热力学导数/声速一致性、可逆域、反演失败；HLLC 本规格只验收理想气体，不能只替换 EOS 查询就宣布表格 EOS 正确。

合法性：所有输入、状态和通量有限，rho>rho_min、p>p_min，rho_min=p_min=1e-12（无量纲绝对诊断阈值，低于首版任一物理态很多数量级）；不把小于阈值的状态抬升为阈值。阈值随未来归一化变更须重新审查。

## 空间离散与重构

Cell U 是体积平均。笛卡尔 cell 体积 V 和面面积 A：`L(U)_c=-Σ_d A_d/V*(F_d,high-F_d,low)`，未分方向分裂，三个方向通量在同一 RK 阶段状态上计算。W 由 cell-average U 转换，光滑情形二阶一致。

对 q 每分量独立 MC slope（差值而非导数）：`a=q_i-q_(i-1)`、`b=q_(i+1)-q_i`，`s_i=minmod(2a,(a+b)/2,2b)`；三个参数严格同号取绝对值最小者，否则 0。面 i+1/2：`qL=q_i+s_i/2`、`qR=q_(i+1)-s_(i+1)/2`。每个方向独立法向 stencil，无 transverse correction，g=2 足够。任何重构侧 rho/p 非法或非有限，该面两侧均回退 cell-centered q，记录面计数；若 cell 本身非法，由阶段检查拒绝，不能靠面回退修复。

不分配 slope/左右态全场数组：compute_flux 的每 face 线程重算两侧 slope 并在局部 POD 中保留。x/y/z 通量使用坐标旋转同一标量算法，避免变量排列不一致。

## HLLC 与保守回退

以下法向速度为 u，横向分量为 v_t，L/R 使用由 reconstructed q + EOS 重建的 U。Davis 包络：`S_L=min(uL-cL,uR-cR)`，`S_R=max(uL+cL,uR+cR)`。

`D=rhoL*(S_L-uL)-rhoR*(S_R-uR)`；
`S_M=[pR-pL+rhoL*uL*(S_L-uL)-rhoR*uR*(S_R-uR)]/D`。

对 K=L/R、S_K=S_L/S_R：

- `rho*_K=rhoK*(S_K-uK)/(S_K-S_M)`；
- `m*_normal=rho*_K*S_M`，`m*_t=rho*_K*v_t,K`；
- `p*_K=pK+rhoK*(S_K-uK)*(S_M-uK)`；
- `E*_K=[(S_K-uK)*E_K - pK*uK + p*_K*S_M]/(S_K-S_M)`。

通量选择：`0<=S_L` 用 FL；`S_L<=0<=S_M` 用 `FL+S_L*(U*_L-UL)`；`S_M<=0<=S_R` 用 `FR+S_R*(U*_R-UR)`；`S_R<=0` 用 FR，等号按上述优先顺序。只有需要 star 区域时才计算并检查 star state。

分母接近零规则：对任何 denominator，若 `abs(D)<=64*eps64*max(sum(abs(组成项)),1e-300)` 则不做除法，回退；检查 S_L<=S_M<=S_R、star rho/p 与由 E* 恢复的内能合法性，以及有限性。回退为同一界面上的 HLLE：设 `a=min(S_L,0)`、`b=max(S_R,0)`，`F_HLLE=(b*FL-a*FR+a*b*(UR-UL))/(b-a)`；b-a 也按相同相对阈值检查，无效则标记阶段失败。全上风时直接 FL/FR，不算 star 回退。每个共享面双方以相同 global 方向与输入/顺序计算；回退面不能仅改一个单元的通量。

MC/HLLC 对任意状态不提供正性定理；本设计采取“重构降阶 + 全局整步重试”而非静默 floor。任何 stage1 或 candidate interior 非法：所有 rank 通过 MPI OR 决定拒绝整步，丢弃 U_s/U_c 和临时通量寄存，U_n 不变；`dt=dt/2`，整个步两个阶段统一强制 piecewise-constant + HLLE；每次失败再减半，最多 8 次 retry，仍失败则保存失败诊断并全局终止。原模式/重试模式、失败 stage、rho/p minima、BlockId/index、重构回退/HLLE 面数和 rejected step 数均输出；accepted retry 之后下一步回原模式。只有失败状态诊断可保存，不能覆盖正常 checkpoint。

首版标准测试不应依赖 retry 才通过；05 要求它们的 accepted step 无重试。回退路径另做人工注入单元测试，在 Step 2 测其守恒和全 rank 一致性。

## SSPRK2、dt 与调度

`U_s=U_n+dt*L(U_n)`；`U_c=0.5*U_n+0.5*(U_s+dt*L(U_s))`。两个 stage 的 ghost 分别对应 t_n 和 t_n+dt；04 中 L 每次都从该阶段状态重新 fill/转换/重构。U_n 在整步不写 interior；stage1 写 U_s，stage2 写 U_c，合法后 swap(U_n,U_c)。ghost 永远是派生数据。并无 Hancock predictor、方向分裂或隐藏半步源项。

步开始从 accepted interior 求 `lambda_c=Σ_active (abs(v_d)+c)/dx_d`，device max，host scalar，MPI_MAX。`dt_cfl=0.3/max(lambda)`；lambda=0 仅真空波速零退化配置，不允许首版气体测试出现；若出现拒绝配置。空 rank 贡献 0。

输出时间固定列表并含 t_end；首版 checkpoint_times 必须是 output 事件子集，解析时按 `32 eps64 max(1,abs(event))` 匹配并规范为对应 output 时间（有两个匹配则拒绝），不新增独立 checkpoint 调度器。非有限、越界、重复、无对应 output 的 checkpoint 输入一律拒绝；例如 output=.40 而 checkpoint=.37 为非法，必须先把 .37 显式加入 output 列表。dt 取 `min(dt_cfl,t_end-t,next_output-t)`。每步最多到达一个下一事件，若事件与 t 之差 <=`32 eps64 max(1,abs(t))`，先处理当前事件并推进事件指针，禁止零 dt 循环。接受后先以 accepted_dt 更新 `t_new=t_old+accepted_dt`。每次 retry 减半后必须重算 `reaches_event = abs((event-t_old)-accepted_dt)<=32 eps64 max(1,abs(event))`，只有实际到达事件才将 t_new 对齐 event 并推进事件指针；原来截断到事件但 retry 后只走半步时不触发该事件。拒绝尝试不推进时钟/输出索引，无重复输出。t_end 先输出/诊断再退出。checkpoint 保存原输出列表、已处理事件前缀和 next_output_index；重启未改日程时直接验证并恢复原索引，若获准增加未来事件则按06规则重定位，不能把旧索引直接用于新列表。时间步日志含 CFL 原值、实际 dt 和截断原因。

跨块通量各端独立算但全局坐标与运算顺序一致；FP64 backend 舍入容差按 05，不能用 floor 或 fast-math 获得一致性。将来 AMR 全局 dt 的最细单元 lambda 纳入同一归约，RK 面通量 register 权重各 1/2，拒绝步不得提交。

## 边界与不采用的路线

周期边界通过邻居映射精确拷贝 g 层；outflow 复制最近 interior，不额外强制入流为零；reflecting 用镜像单元，法向 m 反号，其他量不变。首版测试具体边界见 05；禁止把 ghost 插值当作物理初值参考。

本版不做 PPM/WENO、CTU/Hancock、Roe、双能量、任意 EOS HLLC、黏性正则、动态 AMR、多物理源项和时间子循环。HLLC 的接触保持适合 KHI、MC+SSPRK2 简洁且有明确二阶测试；HLLE 仅作为故障回退，不同时维护多个常规求解器组合。

算法依据：有限体积与 HLLC 使用 Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed. (2009)，接触波 HLLC 形式；SSPRK2 使用 Shu–Osher 两阶段凸组合；MC 使用 van Leer 单调中心限幅思路。以上公式完整给定、按公开算法独立实现，不声称复制书中或参考库代码。Step 2 实现须记录算法/来源模板并以独立解析测试验证公式。
