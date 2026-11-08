# 固定15元素非理想LTE EOS：冻结模型与CPU验收范围

2026-11-08。名义物理定义、预算与域规则已按PRODUCTION_SPEC_DECISION批准。正式C2势表已完成全包络数值与原生无辐射FreeEOS比较、4338必需状态、源节点双侧、CPU耦合及故障/重启验收。最终候选源码fd17accfc5db12b87670d57bbd743df7b730965836cff746b63075ac200a0dee，表SHA14750da6e522b03bd94288c83240948582efd83258654d56219973c4da27eace。CPU候选已具备交接条件，主线合入由父代理独立验收后执行；NVIDIA与国产平台尚未验收。

## 1 物种、单位、能量与来源

元素为H He C N O Ne Na Mg Al Si S Ar Ca Fe Ni，丰度、质量与电离阈值取冻结`solar-mixture-0p1-v1.json`（SHA6e0b521c…556519），按原15元素集合保持归一化；不作元素删除。包含各元素全部电离级、其显式低能级与Rydberg高态、H-/H2/H2+和自由电子。当前nmax40模型共有22950个重粒子微状态。无辐射物质量，cgs：rho[g/cm3]、p/F密度[erg/cm3]、e/f[erg/g]、T[K]、n[cm^-3]。

能量零点为全部H核处于H2基态，其他元素中性基态。H原子基态D0/2、H+为D0/2+chi_H、H-为D0/2-affinity、H2+为D0+chi_H-Dplus；D0=4.478007eV、Dplus=2.650639eV、affinity=.754195eV。非H离子采用累计电离阈值。宏观质量以固定原子量定义，电离级重粒子平动质量使用同一元素原子质量（不逐级扣电子质量）；电子质量另入其量子统计。这是当前化学图像质量约定，不改丰度来拟合Model S。

原子低能级直接从已冻结NIST ASD5.12的逐电离级CSV读取，Fe/Ni也使用显式NIST能级，**不消费旧Halenka固定0.1eV列**。数据逐文件SHA、各级记录数/丢弃数/核心g/接续阈值见pilot manifest的`atomic_data_audit`与`source_files`。剔除无明确J或Term、歧义J、无正统计权、越过原子电离阈值、重复条目。所有级均检查中性/离子基态存在。

原文依据为已归档HM1988 (`hummer-mihalas-1988.pdf`, doi10.1086/166600)，FreeEOS官方solution/coulomb notes用于独立比较与自由能/屏蔽核查。数值源沿用合法归档的NIST数据事实和分子表；未复制FreeEOS生产实现。参考FreeEOS3为单独GPL库，未链接本项目生产求解器。

## 2 实际自由能与约束

令i为重粒子微状态，n_i=N_i/V，电子密度ne。统一广延势：

F/V = sum_i n_i{E_i+kT[ln(n_i lambda_i^3/g_i/U_mol,i)-1]} + F_e/V + F_n/V + F_bi/V + F_DH/V。

lambda_i=h/sqrt(2pi m_i kT)。原子微态U_mol=1；H2/H2+各自作为带温度内部配分函数的一个化学物种，使用现有Popovas–Jørgensen及Stancil温度表、导数和命名端点延拓；H-仅一个g=1的束缚态。该势在每种元素核数和总电荷中性约束下求驻定解，所有平衡物种共享电子化学势。

求解器解析消去各非H元素归一化量，并解析解含H2/H2+的H核二次方程；数值未知量为电子密度与7个相互作用矩的对数（8维阻尼Newton）。这仍是完整网络的化学势约束，不是冻结金属背景。保存核/电荷残差、对数矩闭合、宏观电离/分子反应残差和活跃微态化学势残差。

极弱布居的日志可能包含约1e9的占据指数，FP64逐项消减会使其原始mu残差到1e-9量级；原始最大值保留。另报告n_i/Nnuc>1e-25的微态残差和基于logsum的全部宏观电离/分子反应残差，后者完整4338状态最大1.45e-11；不通过把极弱态设为理想态处理。

## 3 低态与高态无重叠接续

每个电离级j的核心电荷Za=j+1，电离阈值chi_j。类氢级n0=2，其他级n0=6。Rydberg系数R采用有限质量R_inf/(1+me/M)；类氢级用chi_j/Za²以保持其离子阈值一致。接续能量E_split=chi_j-R Za²/n0²；保留E<E_split的NIST低态，高态n=n0..nmax：

E_n=chi_j-R Za²/n²，g_n=2 g_core n²。

g_core来自下一电离级NIST基态，裸核取1。高态是基态核心氢样近似，不包含激发核心Rydberg系列；复杂Fe/Ni的相应系统误差仍需参考和数据变体约束。这是数值nmax上界，真实占据由下述密度相关势平滑衰减；不得把nmax当固定束缚能物理截断。已完成覆盖完整轨迹最大误差、低密度高温及分子极端的27状态40→80→160敏感性，见第11节。

## 4 中性二元构型势

原型直接采用HM Eq3.1–3.4的低密度第二virial形式：

F_n/V=(kT/2)sum_(i,l neutral) n_i n_l (4pi/3)(r_i+r_l)^3
       =(4pi/3)kT(alpha0 alpha3+3alpha1 alpha2)，alpha_k=sum_neutral n_i r_i^k。

它给出mu_n,i/kT=(4pi/3)(r_i³ alpha0+3r_i² alpha1+3r_i alpha2+alpha3)。当前只有中性**原子**的r非零。低态用n_eff=sqrt(R Za²/(chi-E))；角动量平均氢样期望半径r/a0=(5 n_eff²+1)/(4 Za)。这是对氢样<r>=a0[3n²-l(l+1)]/(2Za)按简并度平均后，再推广到有效n的明确近似；复杂原子不等同于实测碰撞半径。

`radius_factor`只乘这个中性r，**不改变charged微场R或K**。已跑0.8/1.2变体，不把它冒称所有微场/半径误差都已检查。

## 5 束缚态—正离子可积构造与HM区别

B=sum_positive ions n_j z_j^(3/2)，C=sum_atomic bound states n_i R_i³，

F_bi/V=(4pi/3)kT B C。

实际R_i由HM Eq4.16的均匀场+最近邻近似构造，令binding=chi-E，chi_Ha=binding/(27.211386245988eV)：

R_i³/a0³=8 Za^(3/2)/(K_i^(3/2) chi_Ha³)。

原型K(n_eff)=1(n_eff<=3)，否则
K=16/(3 n_eff) [n_eff/(n_eff+1)]² (n_eff²+7n_eff/6)/(n_eff²+n_eff+1/2)。

**非氢样低态用n_eff代入K是原型的推广，HM Eq4.24对非氢样态仍讨论principal n，因此不是逐字等同的HM变体。** 原子配置principal n映射与K变体敏感性已完成，见第11节；名义K(n_eff)是明确冻结的近似。高Rydberg态n_eff=n，H/He低态n_eff<=3多为K=1。Za为剥离一个电子后的正核心电荷，不是元素核电荷Z。

这个F给出的化学势为
mu_bi,i/kT=(4pi/3)[R_i³ B + z_i^(3/2) C]（后一项只对正离子）。

HM Eq4.16单向占据律只对应第一项。可积模型包含反向perturber反馈：裸核R=0仍通过z^(3/2)C获得化学势；带电束缚态同时贡献B与C；中性原子只贡献C。它不是完整Holtsmark微场分布，也没有HM不同线性化所作的近似；其化学势交叉导数互易性、势二阶导数和实际参考差异分别验证。该区别不隐去，不因参考吻合而称为原版HM EOS。

## 6 H-、H2、H2+实际参与规则与冻结近似

| 物种 | 化学/平动/内能 | 中性alpha矩 | bound-C矩 | 正离子B矩 | Coulomb z² |
|---|---|---|---|---|---|
| 中性原子各能级 | 全部 | 按r | 按R³ | 0 | 0 |
| 正离子束缚态 | 全部 | 0 | 按R³ | 按z^(3/2) | 按z² |
| 裸核 | 全部 | 0 | 0 | 按z^(3/2) | 按z² |
| H- | 包含，g1/亲和能 | 0 | 0 | 0 | 1 |
| H2 | 包含完整现有U(T)与解离能 | 0 | 0 | 0 | 0 |
| H2+ | 包含完整现有U(T)与解离能 | 0 | 0 | 1 | 1 |
| 电子 | 下节势 | 0 | 0 | 0 | 通过ne theta |

H-/分子的零r、零C是已命名并通过敏感性检查的构型近似，不表示物种没有有限尺寸。H-核心中性，不能把Za=0硬代入正核心氢样R。有限尺寸代理采用H2/H2+半径3a0、H-结合尾长度，用于几何适用域与敏感性诊断，不宣称是测得硬球半径或严格误差界。全部27个代表状态的代理对cv影响最大1.55e-6；删除H2可使分子极端cv差78.2%，所以保留分子化学。

## 7 电子量子virial与一致屏蔽

D=ne lambda_e³/2，a=2^(-5/2)。当前研究使用理想FD势的二阶量子virial展开：
F_e/V=ne kT[lnD-1+aD]，mu_e,id/kT=lnD+2aD，p_e=ne kT(1+aD)。

这不是全任意简并FD。其一致等温响应theta=(∂lnne/∂eta)_T=1/(1+2aD)。与实际D处的精确fugacity级数分别对照mu、p和theta；完整轨迹D<=4.61e-4，因此当前展开参数小，未来超出该范围必须改全FD或掩膜，不能默认为全矩形已验证。

## 8 Coulomb统一DH势与双计约束

S=sum_i z_i² n_i + ne theta，kappa²=4pi q_e² S/(kT)，F_DH/V=-kT kappa³/(12pi)。

mu_C,i/kT=-delta z_i²/2；mu_C,e/kT=-delta theta²/2，delta=q_e² kappa/(kT)。电子项含d(ne theta)/dne=theta²，不把屏蔽theta当常数。压力使用sum n mu_C-F_C，内能从同一势T导数获得（含theta的温度导数）。

反应j→j+1+e的Coulomb化学势差为-delta(2j+1+theta²)kT/2，经典极限为-(j+1)delta kT。原子电离阈值输入保持原值，**没有另加一次Debye降低**。微场态溶解F_bi描述束缚态破坏的均匀场NN近似，DH描述自由带电粒子屏蔽；二者分项保留。二者并不构成从统一量子N体势严格推导的精确模型，采用范围由弱耦合控制与独立参考限制。

本模型不使用DH→OCP延拓。正式域取全部带电重粒子（含H-）的Gamma_eff<=10^(-0.4)，电子D<=.01且精确电子级数误差受控；中性及分子/H-代理packing分别<=.01。主掩膜的屏蔽分子S=sum(z²n)+ne*theta，分母计Nc+ne*theta。仅正离子备选诊断在分子与分母中同时排除H-；这一诊断修正不改变势或主掩膜。全17680节点Gamma最大.387794、D最大.00128352、最小加权Hessian特征值.835604，均通过冻结域规则。

## 9 热力学与Hessian

p=-F_V、s=-F_T/M、e=f+Ts。构型势在固定布居下正比T，故其显式内能为0，压力等于其势密度；它仍通过平衡组分响应改变内能和cv。DH/FD的p,e,mu均独立从势导出。显式微态势重写为含占据概率的配分函数时，HM Eq2.19的余项为F_conf-sum N_i mu_conf,i=-F_conf，因为这里构型势在N中为二次齐次；代码没有同时叠加一次修正配分函数。5锚点Euler数值恒等式误差<=1.64e-14。

平衡导数通过全微态Hessian H=D+UKUᵀ与元素/电荷约束的KKT系统求组分响应，然后对同一离平衡势的p/e进行链式微分。不是冻结布居导数。独立验证包括重新平衡差分、f导出p/s、微态mu方向差分、Decimal40直接势曲率。低秩诊断旧版未缩放Gram平方根在CHARGED_OFF的零K巨大C列出现伪负值；新QR实现剔除零贡献方向并列归一化，保留原假负证据，另以全算子Rayleigh和mu差分确认。

## 10 正式生产表与CPU验收

65×272节点覆盖rho=1e-18..1e-4、T=1500..1e7；17680个节点全部成功，17344个单元全部有效。每单元四个2×2 Gauss离轴点与中心共86720点，另6654个源节点侧/包络边界点，直接模型插值误差全部在批准预算内。86720点另用原生无辐射FreeEOS option11逐点比较，全部通过独立物理预算。96个冷致密默认初值失败经确定性理想种群初值重试恢复，最终仍求解同一完整非理想势；首次失败与重试均保留。

kind3使用C2 biquintic f和C1 bicubic log-ne；受保护rho,e与rho,p反演，包含有效区间、孔洞及单位缩放。制造势回归已进入普通table_interpolation_test。最终CPU Release/Debug×六D/V共12构建/72单元通过，45正常流体/MPI例、16故障注入、跨布局重启与身份损坏拒绝通过；更细激波/接触、绝热工作路径和成本见EXECUTION_REPORT及最终receipt。这里只确认该CPU模型/数值域，不把它解释为非LTE或尚未执行的GPU验收。

## 11 当前正式参考与新增证据

正式参考统一使用FreeEOS3 EOS1原生无辐射ifmodified11。早期“先含辐射再相减”的稀薄高T物质cv含显著消减误差，旧结果保留作历史；修正后的完整4338最大差为p.234654%、e.777860%、ne2.60023%、cv1.49074%、cs².379037%、Gamma1.350754%。

27独立选择状态包括完整轨迹最大cv/cs²/ne差、最低rho/最高T/最大H2与额外rho1e-15 T1e6、rho1e-17 T1e7。nmax40→80最大ne差1.73e-8、cv4.68e-9；80→160最大ne1.22e-9、cv9.10e-10。charged R±20%单独测试cv最大变化.274%/.193%；K=1变体cv.0857%；NIST配置principal-K替代27状态cv2.10e-7，其16未映射态在45点总权重<=6.06e-10。H-/分子有限尺寸代理(非测得半径或严格误差界)27状态cv最大变化1.55e-6；删H2使最分子状态cv差78.2%，不能省略分子化学。

分子lnU仅C1；真实直接势不声称全域C2。生产导数使用不跨源节点的合法单边/中心stencil，1500K/极近下界和1e7K固定回归已通过，避免将数值stencil错误当物理无效域。

## 12 交付身份、规格路径与许可范围

生产原子/微物理bundle为solar-nonideal-microphysics-v3.json（SHA0a37b33ff48fe67bc9caabcebcf2f23fc16a7a3f115ed6264d6cacac5588047d）；丰度bundle为solar-nonideal-composition-v1.json（SHAb0e8de4a6551560987ba8bf1e4208f8c6724f8b4274986f6f6d00bf48c5a5150）。bundle中formal_spec_snapshot的spec/PRODUCTION_SPEC_DECISION_frozen_v1.md以仓库根为基准，精确SHA594c096e757e818ab6bffe45e2db44b2ff961f5430525f5b7f8980bfb2197c80。raw原子路径则以solver目录为基准，由生成器逐文件核查。

丰度数值取自MURaM，保留Apache2.0许可与出处；NIST逐级能级/阈值及分子文献数值事实保留来源与SHA。新势/求解器由本项目独立实现，没有复制或链接FreeEOS GPL实现；FreeEOS只位于研究参考环境。HM1988/FreeEOS等完整论文PDF不属于生产数据再分发包。旧后端保留的Halenka数据不被新模型消费，新Fe/Ni采用显式NIST能级。已有第三方软件及原始数据的通知仍适用于相应文件，不能把文献可阅读等同于软件或整篇PDF可任意再分发。
