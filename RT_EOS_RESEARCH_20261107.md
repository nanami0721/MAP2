**太阳 MHD 求解器的辐射转移与 EOS 调研**

调研日期：2026 年 11 月 7 日。对象：本项目 C++ + MPI + Kokkos 新求解器、太阳及恒星大气辐射 MHD 方法，以及本地参考源码。这里的实现判断来自源码检查；本次没有编译或运行参考代码，也没有修改求解器、MAP 或参考源码。

核心建议是：以**一般 EOS 接口、包含电离能的 LTE 热力学表、多频组静态辐射转移**作为光球及近表面对流的开发主线；保留氢 Saha 解析模型作为可独立核验的基准。面向动态色球时，再引入散射、非 LTE 辐射损失和非平衡电离。若首个科学目标是日珥、日冕雨或耀斑，则必须提前评估外部照射与非平衡过程，不能把光球 LTE 方案直接当作完整物理模型。

**1 哪些主流代码包含辐射转移**

需要区分三类能力：把局地光学薄损失加入能量方程；求解具有空间非局地性的辐射输运并反馈流体；从给定大气快照合成光谱。只有第一类不能称为已经具备一般辐射转移；第三类也不代表已与 MHD 时间推进自洽耦合。

| 代码 | 辐射处理及主要用途 | 源码可获得性和本次证据 |
|---|---|---|
| MURaM | 太阳光球磁对流的多频组、短特征线 RT；日冕扩展含薄冷却。2022 色球扩展另含多组散射及非平衡氢电离 | [NCAR 官方仓库](https://github.com/NCAR/MURaM_main)公开，Apache-2.0；README 说明以日冕扩展为基础。本地有核心子集，但 RT 目录只有头文件和 Makefile，不能声称已审读完整 RT 内核，也不能把论文中全部色球扩展自动归给此仓库 |
| Bifrost | 从对流区到日冕；多频组散射 RT，色球损失近似、日冕薄冷却；有非平衡电离配置 | [官方文档](https://ita-solar.github.io/Bifrost/Start_here/)公开；本次访问其指向的 ITA-Solar/Bifrost 核心仓库返回 404。应记为“匿名未取得核心源码”，不等同于证明它永久闭源。公开模拟数据、helita 也不是核心求解器 |
| Pencil Code | 可选的射线输运、辐射加热和电离 EOS；适合算法及理想化辐射流体问题研究 | [官方仓库](https://github.com/pencil-code/pencil-code)公开，本地有可读源码，许可证目录含 GPL v2 文本。当前 `radiation_ray.f90` 可检查；其他非灰模块中有文件位于 `obsolete`，不能据目录名认定所有历史模块都是当前生产能力 |
| MANCHA3D | LTE opacity binning、线性短特征线、表格 EOS，兼顾太阳磁对流和非理想 MHD | [代码论文](https://arxiv.org/abs/2312.04179)描述了算法；[仓库 README](https://gitlab.com/Mancha3D/mancha/-/raw/master/README)说明核心源码加密、需向团队申请密钥。本地 EOS 文件首部确为 GITCRYPT，未审读其核心算法 |
| CO5BOLD | 太阳及恒星表面对流，也有 MHD；局部盒与整星配置采用不同 RT 模块 | 正确写法是 **CO5BOLD 或 CO⁵BOLD**。公开[官方手册](https://www.astro.uu.se/~bf/co5bold/1_Introduction.html)区分 MSrad、LHDrad、SHORTrad，前两者为长特征线，后者为短特征线。本次未确认可匿名取得且附明确开放许可证的完整核心源码，需向团队核实 |
| Stagger | 恒星表面对流和辐射 MHD；opacity binning、长特征线、改进 Feautrier 解法 | [2024 代码论文](https://arxiv.org/html/2405.02483v1)可读。本次未确认完整核心代码的公开分发和许可；Stagger-grid 数据与读取工具不等同于求解器 |
| MPI-AMRVAC | 已有 RHD/RMHD 的 FLD；本地版本另有二维灰 LTE 短特征线模块 | 公开开源。两条 RT 路线必须分开：[FLD 的 RMHD 论文](https://doi.org/10.1051/0004-6361/202452208)与[开发版 SC 文档](https://dev.amrvac.org/md_doc_2radiative__transfer.html)。本地源码均存在，详见下文 |
| Athena++ | 显式及隐式、随时间演化的离散角度强度输运；有多频组扩展 | [官方 RT 文档](https://github.com/PrincetonUniversity/athena/wiki/Non-relativistic-Radiation-Transport)及本地 `src/nr_radiation/` 可核对；BSD-3-Clause。它不是只提供 FLD，也不是太阳光球 SC 路线的同义实现 |
| AthenaK | Kokkos 上的辐射 MHD，是设备数据布局和输运内核的重要参考 | [官方仓库](https://github.com/IAS-Astrophysics/athenak)公开，BSD-3-Clause。本地版本的 radiation 构造函数明确要求 GR；不能把它当成可直接启用的太阳非相对论 RT 模块 |

更广泛的天体物理还包括 RAMSES-RT、Enzo/Moray、FLASH、PLUTO/gPLUTO 的特定辐射模块或分支。例如本地 RAMSES 文档列出 M1 多群光子输运及电离化学；这些值得补充比较，但本次没有逐一验证其与每种 MHD/EOS/AMR 配置的组合兼容性，不把“同一代码有两个模块”当作“任意组合已验证”。

因此，“大部分不是开源”的印象需要更新。MURaM 的 NCAR 版、Pencil、MPI-AMRVAC、Athena++、AthenaK 均有公开核心源码；Bifrost、MANCHA3D、CO5BOLD、Stagger 则应逐项记录访问方式和许可证，而非笼统分类。直接复用前还要检查具体文件及 EOS、opacity 数据表的许可。

另一个值得关注的公开项目是 [DexRT](https://github.com/Goobley/DexRT)：它是非 LTE 辐射求解器，不是完整 MHD code。[发布记录](https://github.com/Goobley/DexRT/releases)明确列出 v0.4.0 迁移到 Kokkos、v0.5.0 增加 3D。它采用 radiance cascades，适合研究复杂薄厚混合结构的辐射场和谱线形成。其 Kokkos 接口与本项目相关，但完整 MHD 耦合、跨节点扩展及国产设备后端仍需单独验证。

**2 主流辐射转移方法应如何具体分类**

一个完整方案至少要说明：求解静态还是时间依赖输运、如何离散频率、如何离散方向、如何积分沿射线的方程、是否迭代散射/能级布居，以及如何耦合能量和并行通信。短/长特征线只回答其中一个层次。

**2.1 太阳光球的常用组合**

光球动态模拟通常使用静态、离散角度、少量频率组的输运来计算总辐射加热。静态指在每个流体时刻忽略光传播延迟，不是大气不随时间变化，也不是假设气体与辐射同温。完整谱线合成通常另外处理。[Leenaarts 2020](https://doi.org/10.1007/s41116-020-0024-x)给出了各大气层的物理划分。

频率压缩的典型方法是 **opacity binning / multi-group**：用参考大气计算各频率的形成高度或达到光学深度 1 的位置，把相似输运性质的频率归组；必要时同时按波长区间细分。它不同于随便把频谱等分成几个区间。各组需要相应的积分源函数和有效吸收/散射系数。组数应通过加热率和平均大气结构的收敛确定，不能仅以“采用某代码相同的组数”为依据。现代分组误差与构造策略可看 [Perdomo García et al. 2023](https://doi.org/10.1051/0004-6361/202346341)。

方向积分常用 Gauss–Legendre × 方位角离散、Radau 或 Carlson 型求积。应检查权重归一化、各向同性场的低阶矩和坐标方向偏差。二维空间问题仍可以、也通常需要对三维方向球面积分，不能把空间二维直接等同于只有平面内几条光线。

**2.2 可直接实现的线性短特征线**

对无散射、已知源函数的单频/单组问题，沿上游点 u 到当前点 o：

\[
I_o=I_u e^{-\Delta\tau}+\int_0^{\Delta\tau}S(t)e^{-(\Delta\tau-t)}dt.
\]

令源函数在光学深度上分段线性，则

\[
I_o=I_u e^{-D}+\psi_u S_u+\psi_o S_o,\qquad D=\Delta\tau,
\]

\[
\psi_u=\frac{1-(1+D)e^{-D}}{D},\qquad
\psi_o=1-\frac{1-e^{-D}}{D}.
\]

具体实现依次是：求射线与上游面的交点；插值得到交点强度、消光系数和源函数；积分消光系数求 D；计算指数权重并更新强度；累积角度矩。小 D 时使用级数或稳定的 `expm1` 表达式，避免相减消失。这里的空间上游插值与沿光学深度的源函数插值是两件事，应分别选择和测试。

本地 AMRVAC 的 `mod_rt_sc_kernel.t` 中 `ka_coeffs` 与 `sc_sweep_block` 就是这个具体实现：上游面线性插值、梯形消光积分、线性源函数的指数形式解、小光学厚度展开。MANCHA3D 论文 §2.3 也明确描述了线性源函数及二维线性/三维双线性上游插值。这是可理解、可验证的第一版基线，不是所有 SC 算法的精度上限。

**2.3 单调高阶 SC 以及散射迭代**

SC 的重复上游插值会造成横向数值扩散；普通高阶多项式又可能产生过冲及负强度。成熟改进包括受限抛物线、单调二次/三次 Bézier、单调三次 Hermite 等。高阶方法要分别检查强度、源函数和消光系数的保正及光学厚极限，不能只看形式阶数。

[Hayek et al. 2010](https://arxiv.org/abs/1007.2760)给出了很具体的 Bifrost 路线：SC 形式解、受限 Bézier 源函数/消光插值、单调上游插值和 Gauss–Seidel 加速的散射迭代；其附录是实现参考。它同时说明线性 SC 在厚介质中的局限。不同插值产生的搜索光束展宽可以成为独立验证项目。

对于相干、各向同性散射，示意源函数为

\[
S_\nu=\epsilon_\nu B_\nu+(1-\epsilon_\nu)J_\nu,
\]

此时一次 sweep 只是在给定 S 下做形式解，还要迭代使 S 与 J 自洽。ALI 是用近似 Lambda 算子加速这种迭代；Gauss–Seidel、SOR、Ng 加速等改变迭代方式。多能级非 LTE 常用 MALI 类预条件化或非线性多重网格。它们与“短/长特征线”不是互斥分类：前者处理耦合迭代，后者处理形式解。

MURaM 的 [2022 色球扩展](https://arxiv.org/abs/2204.03126)采用多组散射、线性 SC 形式解及对角近似算子的 ALI，并引入非平衡氢电离和色球损失近似。因此“Bifrost 与 MURaM 都用 SC”并不能说明它们的插值和迭代实现相同。

**2.4 长特征线和改进 Feautrier**

长特征线沿较完整的射线求解，减少每个网格单元都重插值上游强度所带来的扩散，但仍可能需要流体网格与射线网格之间的映射。对正反方向强度的平均 u，Feautrier 方法把一阶输运改写为二阶边值问题，典型形式是

\[
\frac{d^2u}{d\tau^2}=u-S.
\]

离散后可用三对角消元/回代；厚介质中可改解 u−S，提高小净加热的计算精度。[CO5BOLD 2012 论文 §3.6](https://arxiv.org/abs/1110.6844)描述局部盒的改进 Feautrier 长射线和整星配置的其他输运方案；[Stagger 2024 §VII](https://arxiv.org/html/2405.02483v1)明确采用改进 Feautrier 长特征线与 opacity binning。主要工程权衡是长射线的跨分区依赖及两次遍历，并非“长特征线已过时”。

Pencil 的参考价值另在并行分解。本地 `radiation_ray.f90` 包含 `Qintrinsic → Qcommunicate → Qrevision`：先求本区域的本征贡献，再传播边界影响，最后加衰减修正。核心利用线性输运中“局部贡献＋边界强度乘透射率”的可组合结构；本征计算还使用源函数的一、二阶导数。其方法来源是 [Heinemann et al. 2006](https://arxiv.org/abs/astro-ph/0503510)，值得在设计 MPI 扫掠时与 KBA 波前比较。

**2.5 矩方法和时间依赖强度输运**

| 方法 | 实际求解量及闭合 | 主要优势与限制 |
|---|---|---|
| 扩散／FLD | 辐射能量 E；F=−cλ∇E/(ρκ)，λ 为通量限制器 | 厚介质适用，变量少；FLD 限制自由流通量，但通量方向仍由能量梯度给出，难以保持多束光和阴影。它不是太阳多频组射线 RT 的通用替代 |
| M1 两矩 | E 与 F，通过局地 M1 闭合给出辐射压张量 P | 与有限体积和 GPU 计算形态相近，可输运定向辐射；多束相交时可能人为合并，不能恢复任意角分布 |
| VET | 演化矩，另用形式解估计可变 Eddington 张量 | 角信息更充分，但需要额外非局地求解；不是完全局地闭合 |
| 离散方向的时间依赖有限体积 | 直接演化每个频率组和方向的 I | 无 M1 那种矩闭合误差，但有角离散误差及更高存储成本；隐式方法还需全局迭代 |
| Monte Carlo | 随机光子包、统计能量和动量交换 | 几何和散射处理灵活；噪声、厚区代价和动力学反馈误差需控制，不是常见太阳光球逐步加热基线 |

AMRVAC FLD 的基本算法见 [Moens et al. 2022](https://doi.org/10.1051/0004-6361/202141023)，磁流体扩展见 [Narechania et al. 2025](https://doi.org/10.1051/0004-6361/202452208)。Athena++ 的 [Jiang 2021](https://arxiv.org/abs/2102.02212)直接隐式推进离散角度强度；[Jiang 2022](https://doi.org/10.3847/1538-4365/ac9231)进一步处理多频组。RAMSES 的 M1 入口可从本地 `doc/wiki/RHD.md` 及其引用的 [RAMSES-RT 论文](https://arxiv.org/abs/1304.7126)查起。

**2.6 辐射加热、厚介质和时间推进**

用通常的比强度单位定义 J 时，纯吸收的 LTE 气体净加热为

\[
Q_{\rm rad}=4\pi\rho\int\kappa_{\nu,\rm abs}(J_\nu-B_\nu)\,d\nu
=-\nabla\cdot\mathbf F_{\rm rad}
\]

（静态输运条件）。相干弹性散射不应直接按真吸收计入热交换。AMRVAC 的 SC 内部使用能量密度式归一化，公式写作 cχ(J−B)；移植时不能把两套归一化的 c、4π 混用。

厚介质里 J≈B，直接相减容易失去净加热精度；很薄的介质里对通量求散度也可能噪声较大。实际方案可使用两种表达式的适当组合、改进 Feautrier，或有验证依据的扩散匹配。**把线性 SC 的加热改成 −div F 并不自动证明正确的扩散极限**，仍要用制造解和厚极限测试。

静态 RT 不受显式光速 CFL 限制，但气体的辐射热弛豫仍可能比 MHD 时间步短。应评估热源子循环、半隐式/隐式耦合或受控的算子分裂。每步强行裁剪加热量可以防止崩溃，却会改变能量交换；收敛检查需要看裁剪频率、净辐射能量及热弛豫，而不能只看温度保持为正。

**3 EOS 应包含什么，怎样评价解析 Saha**

RT 数学上并不要求 Saha EOS：理想气体配给定不透明度也能验证输运。但真实太阳大气中，EOS 决定温度、电子数密度、热容量和电离能，进而影响 opacity、辐射加热及波速。需要将物理完整性、数值求解方式和运行成本分开评价。

**3.1 按目标区域选择热力学物理**

| 目标区域或用途 | 合理起点 | 必须关注的扩展 |
|---|---|---|
| RT 算法基准 | 常 γ 理想气体＋解析 opacity；纯氢平衡电离可作下一层基准 | 先验证输运和能量闭合，不能用该基准宣称太阳大气逼真 |
| 光球及近表面对流 | 平衡、表格化 EOS；H/He 电离能 | 按最低温度和密度决定 H₂ 解离、激发、H⁻、金属电子贡献；按深度决定非理想修正 |
| 冷光球、黑子、冷恒星 | 更完整的分子及电离平衡 EOS | 分子内能、金属供电子以及相关连续/线 opacity |
| 动态色球 | 非平衡氢电离＋背景物种热力学；必要时非平衡 He | 布居随流体输运、刚性反应率、辐射场及电离能一致耦合 |
| 日珥、日冕雨和耀斑冷凝物 | 按密度、时间尺度与外部照射选择模型 | 不能由低温直接推断 LTE；外部 EUV/谱线照射和光致电离可能重要 |
| 热日冕 | H/He 完全电离的气体 EOS 可作基线 | 金属非平衡电离可能改变冷却和诊断，即使对总压强影响小 |

H⁻ 和少量金属可能对压力贡献很小，却会显著影响可见光 opacity 或电子数密度。这意味着“EOS 压力误差小”不能代替“辐射微物理足够准确”。[Vitas & Khomenko 2015](https://doi.org/10.5194/angeo-33-703-2015)提供太阳近表面对流中的 EOS 比较，但其特定算例结论不应外推到所有色球、耀斑和黑子问题。

EOS 与 opacity 应共享元素丰度、组分假设、单位和能量零点；不同来源表格也可以组合，但必须量化不一致的影响。Rosseland 平均适于厚扩散加权，不能当成对薄区吸收与发射都普遍正确的平均系数。加入多频组时，需同时规划表格生成与版本追踪。

**3.2 AMRVAC 的解析方法究竟是什么**

核查对象是 `/Users/nanami/codes/amrvac`，HEAD 为 `9b88501a53ed08b30b5063daf018e30cf32e6231`；检查时仅有未跟踪的 `AGENTS.md`、`todo.md`。以下判断针对该本地源码，不自动涵盖所有发行版。

`src/eos/mod_eos_lte_saha.t` 使用基态氢 Saha 平衡，氦保持中性。令 nH 为氢核数密度、y 为电离氢比例，在该模型中也等于 ne/nH，有

\[
\frac{y^2}{1-y}=\frac{X(T)}{n_H},\qquad
X(T)=C T^{3/2}\exp[-\chi_H/(k_BT)],
\]

\[
y=\frac{2X}{X+\sqrt{X^2+4n_HX}}.
\]

这是二次方程正根的稳定改写，避免高电离时相近大数相减。因此“解析”成立的条件是 **nH 和 T 已知，并采用这里的简化物种集合**。这是经典代数结构，不是一般多元素 Saha 系统的新型闭式解。

源码 `saha_state_from_nH_p` 和 `saha_T_bisection` 在给定压强或内能时仍对温度二分，均设最大 30 次迭代和相对区间阈值。内能表达式含平动项，只有 `ionE` 开启时才加 yχH。它不是“从 MHD 守恒量到全部 EOS 量完全无迭代”。按当前默认参数，`ionE` 为假；移植部分电离物理时必须显式确定是否保留电离能。

本地 Athena++ 的 `src/eos/general/hydrogen.cpp` 也有相同类型的氢电离解析根，反求温度使用 Brent–Dekker。这进一步说明解析氢根是成熟基准模型，而非 AMRVAC 独有的新物理；[Coleman 2020](https://arxiv.org/abs/1909.05274)是一般 EOS 接入 Godunov 求解器的直接参考。二分、Brent、带括区间 Newton 谁更快，需要在同一状态集、误差阈值及 GPU 上测量。

因此，评价是：**解析氢 Saha 很适合第一版验证和参考求解器；用于完整太阳辐射 MHD 时，升级物种、能量闭合和非平衡物理，比寻找更复杂的解析根更重要。** 同样的物理模型可以离线高精度迭代、在线查表；查表并不比在线求根“物理更低级”。

**3.3 本地 AMRVAC 的三条 LTE 路线**

| 路线 | 源码观察 | 对新代码的价值 |
|---|---|---|
| `analytic` | 氢解析电离度＋温度二分；中性氦；可建 Γ₁ 表 | 易核验基准，适合表格误差对照 |
| `state` | 在密度和内能相关坐标上查状态表；生成脚本求 H/He 耦合 Saha 平衡 | 生产表格路线的直接参考，需检查独立插值的闭合误差 |
| `entropy` | 当前实际实现为 T、p、ne/nH、逆映射、Γ₁ 等各自的双三次 Hermite 表 | 带导数表和离线预计算值得参考；名称不能代替热力学一致性验证 |

这里有一个需要保留的源码与文档差异：`doc/eos.md:63` 写成“从一个 tabulated entropy potential 重建每个量”，但 `mod_eos_lte_entropy.t:328` 起的入口分别读取 `Tfwd`、`pfwd`、`neOnH`，Γ₁ 也读取单独的 `g1p`。表格生成脚本说明节点来自 H+He Saha，检查节点 Maxwell 关系和抽样往返误差。**它不等同于在每个查询点统一对同一势函数求导，因此不能仅凭文档断言插值单元内部严格满足全部 Maxwell 关系。** 本次没有运行生成器或重测误差，也没有修改这些文件。

**3.4 新求解器所需的 EOS 接口**

建议以比内能 e 为接口变量之一，提供

\[
(\rho,e,\mathrm{composition})\longrightarrow
(p,T,n_e,c_s^2,c_v,\text{所需导数与状态码}),
\]

以及从 (ρ,p)、(ρ,T) 返回同一能量定义下状态的接口。这里 e 不含动能和磁能，但应包含所选模型的电离、解离和激发内能。不同表的能量零点要显式记录，不能默认所有模型的 e 都有相同下限。

一般 EOS 的绝热声速应由热力学导数得到。在 e 为单位质量内能、组分处于所选闭合条件下时，

\[
c_s^2=\left(\frac{\partial p}{\partial\rho}\right)_e+
\left(\frac{\partial p}{\partial e}\right)_\rho\frac{p}{\rho^2},
\qquad \Gamma_1=\frac{\rho c_s^2}{p}.
\]

Γ₁ 通常不等于 1+p/(ρe)，也不能通过只改变平均分子量而保留处处 γ=5/3 来得到。非平衡组分作为演化变量时，双曲流体步通常需要与冻结组分一致的声速，而反应松弛另行处理；应明确所用导数的物理条件。

表格可选择两条路线：从统一热力学势求导，或对多个状态量/导数分别插值并约束、测量一致性误差。统一势能更清楚地约束热力学关系，但高阶导数、单调性和反解仍需设计；分别制表查询更直接，但不能宣称严格一致。应比较压力/温度/声速误差、正热容量、往返误差、激波与绝热演化结果，再比较吞吐量。

一般 EOS 还必须进入 Riemann 波速估计、守恒/原始量转换、状态合法性、边界和重启。当前生产路径是 `solver/src/nd/`，不是旧的 `src/mhd/`：`state.hpp:31` 使用 p/(γ−1)，`:36` 使用 γp/ρ，`:113` 使用常 γ 验证 HLLC 星区，`:216` 使用常 γ 恢复压强。这些都需要统一调用 EOS，单独扩充 `eos/ideal_gas.hpp` 不足以完成接入。

**3.5 为什么动态色球不能只升级 Saha**

LTE、非 LTE 统计平衡、非平衡电离是不同层次。非 LTE 统计平衡允许布居受非局地辐射控制，但忽略布居的时间变化；非平衡电离则需要保留时间项及输运，例如

\[
\partial_t n_i+\nabla\cdot(n_i\mathbf v)
=\sum_{j\ne i}(n_jP_{ji}-n_iP_{ij}).
\]

此时相同 ρ、e 未必对应相同电离度，EOS 还依赖布居/组分。反应率包含碰撞及辐射过程，常形成刚性系统。增加反应网络时，要保证电荷、元素数和能量闭合，避免在总内能与附加源项中重复扣除电离能。

可行的分级是：光球多组 RT；色球采用经过适用范围检查的非 LTE 损失/加热近似；对主导热容量的氢显式演化非平衡布居，后续扩展 He。色球损失近似的经典来源是 [Carlsson & Leenaarts 2012](https://arxiv.org/abs/1202.2996)。这类近似不等于任意耀斑条件下的完整谱线输运。

**4 本地代码对本项目的具体参考职责**

| 本地文件 | 已确认内容 | 建议用途 |
|---|---|---|
| [新代码状态核心](/Users/nanami/workspace/2608_MAP/solver/src/nd/state.hpp:20) | 当前生产路径的常 γ 闭合 | 一般 EOS 接入点清单 |
| [AMRVAC Saha](/Users/nanami/codes/amrvac/src/eos/mod_eos_lte_saha.t:58) | 氢解析根和温度二分 | 简化 EOS 的独立基准 |
| [AMRVAC Hermite EOS](/Users/nanami/codes/amrvac/src/eos/mod_eos_lte_entropy.t:328) | 分别查询各状态量及逆映射 | 表布局、设备查询前的设计参考 |
| [AMRVAC 表生成器](/Users/nanami/codes/amrvac/src/tables/eos_tables/entropy128/generate_entropy_tables.py:1) | H+He、节点导数、一致性与往返检查定义 | 离线生成与误差量化思路 |
| [AMRVAC SC 内核](/Users/nanami/codes/amrvac/src/physics/mod_rt_sc_kernel.t:339) | 指数权重、上游插值、块内扫掠 | 第一版线性 SC 数值基准 |
| [AMRVAC SC 文档](/Users/nanami/codes/amrvac/doc/radiative_transfer.md:1) | 二维、灰 LTE、无散射；RT 带内统一 AMR 层级；KBA 波前及流水 | 主机 MPI 通信参考；不能直接声称任意 3D AMR 可用。这里的 band 是空间高度带，不是频率组 |
| [Pencil RT](/Users/nanami/workspace/2608_MAP/MHD-reference/snapshots/Pencil/src/radiation_ray.f90:892) | 本征解、边界通信、衰减修正 | 与波前调度比较的并行策略 |
| [MURaM EOS 初始化](/Users/nanami/workspace/2608_MAP/MHD-reference/subsets/MURaM-core/src/eos_init.C:1) | 热力学/电子密度等表及 OpenACC 设备管理 | 常驻设备的表格组织；本地 RT 子集不完整 |
| [Athena++ 氢 EOS](/Users/nanami/workspace/2608_MAP/MHD-reference/snapshots/Athena++/src/eos/general/hydrogen.cpp:35) | 解析电离根、Brent–Dekker 反解、声速 | C++ EOS 数值参考 |
| [AthenaK radiation](/Users/nanami/workspace/2608_MAP/MHD-reference/snapshots/AthenaK/src/radiation/radiation.cpp:46) | 本地版本要求 GR | Kokkos 辐射数组与内核参考，不直接移植物理框架 |

快照固定点：MURaM 子集 `c5edc583fd7f2bc17c493853c33184fba01385ab`；Pencil `4a4ed755c0d873aaeb1075b393da211e121c719b`；Athena++ `053bc738d5c85dac717326b4338b34c7db4e715d`；AthenaK `c5a0d7f9155a70149931bf0be5a4ffb673f2532a`；MANCHA3D 加密包 `1a0ce1077c05c6dc60d1d4f6dd1a3332ccb11dc2`。来源为项目 `MHD-reference/metadata/` 获取记录。老 MAP 仅抽查了 Ellerman_Bombs 的导热文件，其中温度仍用常 γ 关系恢复；该抽查不构成对整个 MAP 的功能审计。

**5 建议开发次序和决定方案的验证**

1. 统一一般 EOS 接口，保留理想气体回归。引入纯氢解析 Saha 基准，并从一开始检查 CPU 与实际 GPU；验证声速、能量零点、往返误差和电离区激波。
2. 建立 H/He 含电离能的 LTE 表格后端，逐步加入科学目标所需的分子与电子供体。EOS 表用 Kokkos View 常驻设备，同一子步在一致状态上计算并缓存 T、ne 等，状态更新后及时失效。
3. 实现灰色、纯吸收、静态 RT 原型，但从接口上保留频率组和方向两个维度。比较线性 SC 与单调高阶 SC，验证常源函数解析解、斜射光束、扩散极限、体积加热和边界通量的一致性。
4. 早期加入 MPI：块内有上游因果依赖，不能把所有单元无条件并行更新。可使用波前面内并行、跨方向/频组并行和块批处理；通信保留主机 staging。测试周期边界闭合、不同分区结果和多卡设备驻留。
5. 再接多频组 opacity 和真实平衡大气，比较组数、角度数和空间分辨率。计算域若要用 AMR，要另行设计粗细界面和 RT 网格映射；AMRVAC 目前把 RT 带固定在同一层级的做法是参考限制，不能当作一般 AMR 解法。
6. 针对色球研究目标，增加散射和非平衡电离，并与公开基准、独立辐射代码或可信的 1D 计算交叉验证。DexRT 可先用于快照验证与备选形式解研究，其非 LTE 能力不自动等于已完成动力学耦合。

性能评价应使用同等物理误差下的每步/总运行成本，分别统计 EOS、opacity 查询、局地形式解、散射迭代、通信和同步；记录峰值显存及角度/频组数组大小。EOS 查表是否胜过在线求根、SC 是否胜过其他输运方案，均由实测决定。A6000 上的结果只能代表该配置；候选国产平台需早期验证，不据 Kokkos 接口推定兼容或 FP64 性价比。

**6 值得继续精读或请你提供全文的文献**

下列“已核查”表示本次读到了相应内容，不表示逐式推导及全部补充材料都已复核。公开全文已能读取的文章无需你重复下载；真正能推进下一步的是指定版本的正式全文、补充表和算法附件。

| 优先级 | 文献与入口 | 本次核查深度 | 下一次精读要回答的问题 |
|---|---|---|---|
| A | Hayek et al. 2010, *Radiative transfer with scattering for domain-decomposed 3D MHD simulations of cool stellar atmospheres*, A&A 517 A49，[全文](https://arxiv.org/abs/1007.2760) | 已查形式解、插值和并行/散射相关段落与附录 | Bézier 系数、近似算子及边界迭代如何组合，怎样转为 GPU 批处理 |
| A | Perdomo García et al. 2023, *Opacity for realistic 3D MHD simulations of cool stellar atmospheres*, A&A 675 A160，[DOI](https://doi.org/10.1051/0004-6361/202346341)，[arXiv](https://arxiv.org/abs/2306.03744) | 已核对题录与摘要，未精读全文 | 频组构造、参考大气敏感性、组内加权与误差指标；建议优先提供正式全文及可用 opacity 表说明 |
| A | Coleman 2020, *An Extension of the Athena++ Framework for General Equations of State*，[全文入口](https://arxiv.org/abs/1909.05274) | 已核对题录并检查本地氢 EOS；论文尚待系统精读 | 一般 EOS 的波速估计、Riemann 测试与失效状态；适合我们有限体积框架 |
| A | Przybylski et al. 2022, *Chromospheric extension of the MURaM code*, A&A 664 A91，[全文](https://arxiv.org/abs/2204.03126) | 已查物理范围及散射求解相关段落 | 非平衡 H、背景 EOS、电子密度、辐射损失怎样保持一致 |
| A | Vitas & Khomenko 2015, *Equation of state for solar near-surface convection*, Ann. Geophys. 33, 703–709，[正式全文入口](https://doi.org/10.5194/angeo-33-703-2015) | 已核对摘要与适用范围 | 哪些物种对我们目标参数区重要；EOS 与 opacity 如何匹配 |
| B | Heinemann et al. 2006, *Radiative transfer in decomposed domains*, A&A 448, 731–737，[全文入口](https://arxiv.org/abs/astro-ph/0503510) | 已核对题录并检查 Pencil 对应例程 | 分区组合与周期边界可否优于逐角波前，适用前提是什么 |
| B | Freytag et al. 2012, *Simulations of stellar convection with CO5BOLD*, JCP 231, 919–959，[全文](https://arxiv.org/abs/1110.6844) | 已查 RT 方法段落与手册 | 改进 Feautrier 的厚极限、热量回映射和边界处理 |
| B | Modestov et al. 2024, *Mancha3D Code: Multipurpose Advanced Nonideal MHD Code for High-Resolution Simulations in Astrophysics*, Solar Physics 299, 23，[DOI](https://doi.org/10.1007/s11207-024-02267-1)，[预印本](https://arxiv.org/abs/2312.04179) | 已查预印本 RT/EOS 段落 | 正式版本是否有方法更新；真正检查实现仍需授权后的可读源码 |
| B | Osborne & Sannikov 2025, *Radiance cascades: a novel high-resolution formal solution for multidimensional non-LTE radiative transfer*，[论文](https://doi.org/10.1093/rasti/rzae062)与[代码](https://github.com/Goobley/DexRT) | 已核查论文简介、仓库与发布记录；未审读内核 | 对复杂薄厚混合结构的角精度收益，如何与时变 MHD、MPI 耦合 |
| B | Jiang 2021，[隐式离散方向输运](https://arxiv.org/abs/2102.02212)；Jiang 2022，[多频组扩展](https://doi.org/10.3847/1538-4365/ac9231) | 已核对摘要、官方模块文档和本地目录 | 若转向时间依赖 radiation-MHD，隐式代价与一般 EOS 源项怎样处理 |

作为全局导读，推荐 [Leenaarts 2020](https://doi.org/10.1007/s41116-020-0024-x)；色球损失具体近似看 [Carlsson & Leenaarts 2012](https://arxiv.org/abs/1202.2996)。本地已有 Vögler 2003、Vögler et al. 2005 的 MURaM PDF，位于 `/Users/nanami/Documents/Literature/数值代码/MuRAM/`，本次仅确认文件存在，未重新通读。

若下一轮只安排少量精读，建议先做 **Hayek 2010＋Perdomo García 2023＋Coleman 2020**：它们分别落实输运内核、opacity 数据和一般 EOS 接入。若首先针对动态色球，则将 **Przybylski 2022** 提到同一优先级。
