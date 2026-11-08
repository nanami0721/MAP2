# Step 3 理想 MHD 设计 v2（按内部审查条件执行）

2026-10-30。此文明确可实施候选路线与失败界限；实现前由主 agent 内部审查。主线仍为Euler。旧Step1的MHD Step4编号按ROADMAP映射至当前Step3。

## 1 路线选择与数值方法

选择**面磁场 CT + 二阶 MC 重构 + HLLE MHD 通量 + HLL upwind CT（UCT）角电场 + SSPRK2**。CT 是 Step1 D09 的优先候选：它使离散divB由同一面通量/边环量的curl抵消，在固定网格和未来AMR磁通/EMF同步上语义清楚。代价是新增面/边字段、对角ghost、共享边唯一值以及额外通信。GLM的cell字段与通信更简单，但引入清洁速度/阻尼参数、非零散度误差及能量口径选择；当前目标强调低beta与未来AMR，首版不同时实现两条路线。

HLLE作为首版常规MHD Riemann solver，保留Euler的HLLC路径。它能覆盖全部MHD波，鲁棒但接触/Alfvén波比HLLD耗散大；本阶段以明确波收敛、环输运和KHI质量门槛约束这个权衡，不声明达到HLLD等分辨率质量。若环/波门槛失败，需改进算法而非更改阈值。首版不使用中心算术flux-CT，以免把散度小误认为环输运正确。HLL UCT的方向耗散采用各向快波上界，具有一致的一维退化。

以mu0=1无量纲化。U=(rho,mx,my,mz,E,Bz)，另外持久Bx在FaceX、By在FaceY。cellBx=(BxL+BxR)/2、cellBy=(ByD+ByU)/2，仅作派生量。E=p/(gamma-1)+m²/(2rho)+B²/2。原始态q=(rho,vx,vy,vz,p,Bx,By,Bz)。方向d的通量：F_rho=m_d；F_mj=m_j v_d+(p+B²/2)delta_jd-Bj Bd；F_E=(E+p+B²/2)v_d-Bd(v·B)；F_Bj=v_d Bj-vj Bd（j!=d），F_Bd=0。

快波 `cf_d²=.5*(a²+b²+sqrt(max(0,(a²+b²)²-4 a² Bd²/rho)))`，a²=gamma p/rho，b²=B²/rho。HLLE取SL=min(vdL-cfL,vdR-cfR,0)，SR=max(vdL+cfL,vdR+cfR,0)，F=(SR FL-SL FR+SL SR(UR-UL))/(SR-SL)。重构后法向B强制使用对应唯一面场；能量用重构p、v和该B重新计算。退化SL=SR时取物理通量/有限Rusanov极限并检查，非有限立即拒步。

MC分别限制primitive的两个方向斜率。face通量仅需正常方向重构。角EMF由四象限的双方向重构态q_c±.5sx±.5sy构造，非法角态退回对应cell原始态并计数。角点法向磁分量使用相邻面场沿切向的MC重构，避免四象限独立法向B；每个角只有Bx下/上、By左/右两对值。四象限按**来源cell的真实几何方位**记为SW/SE/NW/NE，E_z=vy Bx-vx By。定义 ax+=max(0,max_q(vx+cf_x))、ax-=max(0,max_q(-vx+cf_x))，ay±同理，sx=ax++ax-，sy=ay++ay-。采用 Londrillo & Del Zanna (2004) Eq.(56) 的 HLL-UCT，在本项目来源象限/符号下写为：

`Ez=(ax+ ay+ E_SW + ax- ay+ E_SE + ax+ ay- E_NW + ax- ay- E_NE)/(sx sy) + ax+ax-/sx*(By_R-By_L) - ay+ay-/sy*(Bx_U-Bx_D)`。

此处正波速选择上游负坐标来源，不能直接照搬文献以重构方向命名的N/E标签。x一维极限中SW=NW=L、SE=NE=R，Bx_U=Bx_D，于是 `Ez=(ax+ E_L+ax- E_R)/sx+ax+ax-/sx*(By_R-By_L)=-HLLE_Fx(By)`，y极限类似 `Ez=HLLE_Fy(Bx)`。这与**同一左右态和同一快波上下界**的face HLLE一致，包含一侧波速为0的完全上风情形。冻结代数测试比较上述实际函数输出，覆盖非对称、超声速、相反速度、x/y方向，误差<5e-14相对尺度。sx/sy为0时使用无传播方向的等权一致极限，避免0/0；物理rho/p正性下通常cf>0。全域一阶重试时所有斜率0，HLL-UCT保留上风耗散。

步长 `dt=cfl/max_cells((|vx|+cf_x)/dx+(|vy|+cf_y)/dy)`，保留0<cfl<=.95输入，默认.3。SSPRK2对cell U和face B共同执行：S1=Sn+dt L(Sn)；Sc=.5Sn+.5(S1+dt L(S1))。所有curl/flux使用同stage输入与dt。Bx_t=-(Ez_top-Ez_bottom)/dy；By_t=(Ez_right-Ez_left)/dx；Bz使用cell守恒通量。CT不额外改E，阶段更新后重新由面场派生cellB恢复p；禁止默认磁能一致性修正，因为它改变守恒E。

## 2 字段、索引、所有权与通信

Euler数据容器保持原义，通过显式physics配置分派MHD算子。MHD cell持久6量与Euler5量不得用硬编码5隐式混用。面字段采用独立Kokkos View与accessor：Bx interior [ny,nx+1]、By [ny+1,nx]；各含2层ghost；EdgeZ EMF interior [ny+1,nx+1]（本阶段z无导数，不伪造EdgeX/Y更新）。Sn/S1/Sc各有cell、Bx、By，所有主要数组常驻默认execution space；primitive、双方向斜率、通量、EMF为常驻scratch。FaceZ描述预留但二维Bz是Cell持久量，元数据明确这个区别。

用全局逻辑坐标(centering,component,gx,gy)定义共享点身份。periodic端点先规范化到[0,N)；每个共享face/edge由包含该点的全局最小BlockId拥有；所有副本复制owner值。局部与跨rank走同一descriptor排序、HostSpace staging；消息key包括field、centering、src/dst、区域、state/stage和epoch，计数溢出预检。不能用对称均值掩盖共享场差。面主值初始化后、每个stage更新后owner同步；角EMF生成后owner同步，再执行curl。共享cell face通量采用相同输入会确定一致，调试阶段检查同一共享面通量；必要时同样owner同步其数值，确保守恒。

新exchange plan由目标索引映射到真实源owner，直接覆盖两层cell/face全ghost矩形（含角）；因此对角块和rank明确参与。不是沿用Euler只face slab计划；无需依赖一次x后一次y传递而造成阶段次序差。源读取只来自已完成同步的interior/shared primary，ghost不作源。每stage仅打包boundary/ghost目标索引对应的源数据，禁止全域field gather/allgather；只读Block/descriptor元数据可复制。全场host汇集仅允许输出/重启和明确的回滚证据采样，不属于正常stage。物理outflow的**ghost**按法向最近合法值延拓，角索引同时clamp；物理normal interior face始终由curl演化，ghost clamp或owner同步都不得把它当ghost/边界常值覆写。同步映射该面为其自身合法owner。边界第一层cell的divB单独纳入检查；周期先规范化。MHD reflecting首版显式拒绝（Euler已有反射仍支持），避免未经证明的磁壁条件；后续再单独定义壁面法向/切向场与EMF。

每stage顺序：(1)接受/中间face主值owner同步；(2)cell+face halo完整交换；(3)派生cellB与primitive并检查；(4)两方向MC、face HLLE flux、corner UCT；(5)共享flux/EMF owner同步；(6)cell divergence与face curl阶段更新；(7)更新面主值owner同步并派生cellB；(8)全rank阶段正性/有限/divB检查；(9)成功stage2才交换全部三类Sn/Sc句柄。MPI同步通过独立comm并fence保证打包/拷贝完成；不假设GPU-aware MPI。空Pack/rank仍参加collective，零长度发送安全。

## 3 能量、低beta、正性与回滚

压力从唯一守恒E减动能和面平均B磁能恢复。FP64首版不增加双能量状态、不静默floor、不改变E保底。计算时先以rho、v计算K，再M，使用明确固定减法顺序；记录 `chi=(K+M)/max(e_int,1e-300)` 作为条件性指标。能够编码的低beta/大动能由M07冻结测试证明；内部热能小于FP64舍入时无法恢复原始压力，输入/阶段检查失败并准确记录，不宣称任意低beta可用。双能量若未来引入，需要新的守恒/熵变量、shock切换与能量修正预算，不能混入此次成功口径。

rho,p必须有限且>1e-12。重构非法→局部PC（计数）；stage非法/磁场非有限→全局拒步，全部重算，dt/2、全域PC-HLLE+UCT；最多8重试，与现有合同一致。Sn所有interior保持只读，候选所有状态在失败后丢弃，下一次从Sn重算。scratch可覆盖但没有影响接受态的隐藏更新。回滚证明覆盖cell6量和**两个持久面字段，包括重复面主副本**；inject stage1/2改坏候选Bx/By/Bz并检测，不能只注入一个不改变场的flag。失败不增加已接受的通量预算和输出事件索引。瞬时注入重试与同半步控制比较；持续注入以真实非法状态达到上限并输出失败文件。

## 4 输出、重启与诊断

MHD新schema明确physics=ideal_mhd、dimension=2, vector_components=3、mu0=1、centering、各dataset形状与能量公式。HDF5保存cell U6、原始BxFace[block,ny,nx+1]、ByFace[block,ny+1,nx]；另输出派生cellB、p供检查，派生字段不得充当checkpoint的权威磁场。元数据含solver=hlle、ct=hll_uct、ghost_depth、owner规则、CFL定义、源/依赖SHA、事件/时间/步数/重试/来源链。保留原hash manifest与原子publish合同；只有已接受状态能提交。VTK包含三磁场分量、p、E，并明确cellB派生。

重启先校验文件hash/schema/物理参数/时间事件/面形状/重复面一致/finite/divB。通过global coordinates重分发持久cell与face，支持合法block/rank/Pack变更；不依赖旧block ID顺序，不平均不一致重复面。恢复后halo重新生成；EMF等scratch不持久，所有影响后续演化的状态均来自已恢复的U/B和restart时间控制。缺磁字段或centering错一律拒绝，不能将旧Euler checkpoint当MHD继续。

在线MHD诊断包括全部cell守恒积分与物理边界通量预算、磁通、磁能、min rho/p、max chi、divB L1/Linf、face/edge一致性、重构/PC/HLLE数、拒步/重试、能量修正数（固定0）。D=(BxR-BxL)/dx+(ByU-ByD)/dy。统一归一化与门槛在执行计划冻结；离线读取原始面场独立重算。divB不使用cell中心差分替代。对角ghost由哨兵和四角波算例检查。

## 5 性能、来源与未来AMR边界

新增MHD算子只使用Kokkos4.5稳定RangePolicy/View/reduce/atomic；无CUDA API、warp假设或设备库。每Pack每算子批量launch；状态不在算子间传host，只有staging表面/角/共享点、标量检查、输出与显式回滚证明传host。记录实际View容量、host staging、ghost通信字节、kernel与MPI计时；性能计时保留mandatory检查和同步成本。GPU实机为amax的两张5880 Ada，必须保存UUID、占用与编译工具链，不能称A6000/国产通过。

未来AMR接口按几何积分量保留：面磁通Phi=Bface*area、边电场时间环量I=integral Ez dl dt；CT更新本阶段使用面积/边长等价表达，stage权重为1/2、1/2。未来coarse/fine需divergence-preserving prolongation/restriction与EMF reflux；本阶段只冻结标识/centering/方向和权重接口，不宣称已实现粗细同步。cell通量预算与磁通/边环量接口分开，不将Cell slab当Face/Edge描述。

参考材料只读。算法来自守恒理想MHD、HLLE与CT/UCT公开数学定义，候选独立实现。最终来源记录给出具体资料、查看路径、许可证与实际借鉴范围；不拷贝参考求解器源代码，不凭公开可读默认可改编。实施与测试命令在独立project-scripts提供，完整交付见根执行计划。

## v2 审查修订

根据主agent设计审查：用与HLLE一致的HLL-UCT替代v1混合LLF路线；明确象限权重及一维代数验算；物理outflow面主值永不clamp；全stage仅边界索引通信；增加x/y/斜向波、明确OT平均与环误差口径。v1仅为设计，没有运行结果，所有新阈值在MHD实现前冻结。
