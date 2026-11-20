# 阶段 3 动态终点独立验收记录

2026-11-20。候选提交 1ce2e00c8ef9ca640ef1224dc3a3d0ff308d9edb，solver SHA256 为 e4db4ad14b290d35fedf8488d0b112e3354deef716c53de8421470322ccd37e9。AMAX 使用 CPU Serial、Open MPI 5.0.8 和 HDF5 1.14.6。正式物理方案沿用 FP64。此页按实际完成项追加。

## 终点验收结论

冻结源码 e4db4ad1… 的 96/96 项时间参考全部通过主线程独立验收。48 项开辐射、48 项关闭辐射，合计 22,694 个接受步、零回退、13,398,656 次单元步。Mac 从传回的输入、逐步时间序列、事件检查点及辐射原场复核 29,004 个 RK 阶段。6 个算例的 12 个原单步超限逐项保留，并经方案 A 认证，所有累计原门均通过，累计舍入附加额度为零。[96 项独立验收及双方收据 SHA](AMAX_DYNAMIC_96_INDEPENDENT_ACCEPTANCE.json)。

两个先导均已在独立作业中从中点重启。对全程、带中点事件的全程及实际续跑三组终点，主线程分别核对 34 个（Euler）和 32 个（MHD）HDF5 数值数据集；原场逐字节相同，累计预算相同。原补测输入漏列输出事件、中点用乘法得到的时钟与逐步时钟相差 ULP，以及旧检查器混用不同输出格式的失败均保留；最终重启使用连续轨迹中实际记录的中点。[原场重启对比](amax-time-reference-20261120/PARENT_RESTART_BYTE_COMPARISON.json)。

另行修正的 d3691533… 热更新分支，其 12 个真实穿越轨迹和 6 个时间精度算例完成，原正常验收 15/18。对仍失败的三个热算例，主线程从新原场按精确有理数重建 3×64×16 个单元步，预测和最终状态都正确舍入；累计能量残差分别达到冻结限值的 6.562、1.300 和 3.277 倍。该分支与资格表尚未晋级。五次安静性能计时入口已准备，未签发生产性能结果。[额外热资格报告](thermal-only-butcher-fix-r1/FINAL_HANDOFF.md)；[累计门的数值证据](thermal-only-butcher-fix-r1/CUMULATIVE_CONSTRAINT_EVIDENCE.md)。

## 独立构建

Mac 重新构建六种 Release 及 D3V3 Debug，各配置通过永久数值测试。AMAX 的十二配置 Debug/Release、146 次原生测试、21 个 Python 测试脚本及 MPI 2/4 冒烟通过。[Mac 构建收据](dynamic-endpoints-parent-1ce2e00-r0-builds.json)；[AMAX 部署与构建记录](amax-cpu-deployment-20261120/DEPLOYMENT_HANDOFF.md)。

## AMAX 两个先导

两项均保存两个 RK 阶段原场。Mac 从传回的输入、实际运行清单、带 SHA256 的检查点和每个接受步的 dt 独立核对终点，两项均为零回退。太阳表当前使用资格模式，实际 HDF5 的 SHA256 为 1eab184170718ad0654ae043595c5fb320be5f589c20f15dc8413dd5fef579ec。[时间与检查点核查](AMAX_PILOT_TIME_REFERENCES_PARENT.json)。

| 算例 | 物理终点 | 接受步数 | 主线程独立核查 |
|---|---:|---:|---|
| 周期 MHD 平移，UCT-contact，常数不透明度，128×4 | 3 s | 687 | 1374 阶段的原场通过。第 543、545、546 步保留原 FP64 单步超限。各步的 512 个单元，预测值与最终值均经独立有理数重建确认正确舍入。[逐单元复算](AMAX_PILOT_OPTION_A_EXACT_PARENT.json) |
| 辐照加热流，Euler，太阳 EOS 与 Rosseland 平均不透明度，128 单元 | 0.1 s | 77 | 对原场独立复算，最大单步代数误差 5.87×10⁻¹³，累计物理能量缺口 2.42×10⁻⁵。[原场复算](AMAX_SOLAR_PILOT_RAW_ENERGY_PARENT.json) |

太阳算例的 Linux 原始记录保存了 Linux 绝对路径。Mac 上直接执行候选标准检查器的首次尝试因 EOS 文件定位失败而保留 FAIL；上表的能量复算直接读取带哈希的原场。Mac 随后用检查器已有的 --eos-table 重定位参数指定 SHA256 相同的 EOS 表，154 个原始阶段全部通过。AMAX 原环境中的两项标准检查和固定终点检查也均通过。[Mac 重定位验证](AMAX_SOLAR_PILOT_RELOCATED_VALIDATION_PARENT.json)。

## Mac 复跑与物理能量加密

Mac 另行运行常数不透明度 Euler 加热流（0.1 s，8 步）与太阳 Planck 平均不透明度的 MHD 加热流（0.1 s，214 步）。两者通过正常原场验证及逐步固定 dt 检查。独立复算累计物理能量缺口分别为 7.46×10⁻¹⁰ 和 1.97×10⁻³。[Euler 能账](dynamic-endpoints-mac-pilot-r0/independent-energy.json)；[太阳 MHD 能账](dynamic-endpoints-mac-solar-r0/independent-energy.json)。

对冻结的灰热弛豫能量测试，D1 和 D2 均重新跑完 N16/32/64/128。初态、终态和累计量三个物理缺口均逐级下降，N128 累计缺口分别为 6.22×10⁻⁶ 和 1.282×10⁻³，均通过 1% 门槛。[八个算例的能量序列](dynamic-endpoints-mac-energy-r0/REVIEW.json)。

## 验收范围

上列结果单独记录。全套 96 项需要实际到达各自规定终点、时间步核查、原场验证及跨布局重启等证据。资格模式用于取得太阳表的耦合证据；终点通过数量、生产入口资格与整个阶段的最终合入分别记账。

## 阶段性复核

已传回的首批 81 个完整终点，共 13,213 个接受步。Mac 对每个算例复核了冻结输入 SHA、实际 Linux 二进制身份、事件检查点 SHA、逐步 dt 与终点，并用原检查器复算原场，其中辐射开启的算例共有 10,042 个 RK 阶段。81 项均通过。[逐项结果目录](amax-time-references-mac-raw-audits-r0/)。

两个先导也在 Mac 使用相同物理输入独立运行。Rosseland 加热流与 MHD 平移终点守恒变量的最大尺度化架构差分别为 1.55×10⁻¹⁵ 和 1.32×10⁻¹⁵。MHD 的最大辐射诊断差为 Qface 的 1.03×10⁻⁹ erg cm⁻³ s⁻¹。该项是两个架构间的实际差值；同一二进制的 MPI 分区与重启另按冻结标准检查。[跨架构逐字段比较](mac-amax-paired-pilots-r0/)。

另有表晋级专项的旧 thermal_only 更新失败。Mac 从 Planck 节点算例 64 步的实测原场作有理数重建，个别步有 12 个单元的最终能量不同于精确 RK 目标的最近 FP64 值。累计残差 −0.009184696 超过 0.001463542 的原限值。保留原失败，隔离修正单独验收。[独立舍入与累计复算](candidate-extra-gates-r0/THERMAL_PLANCK_PARENT_RECONSTRUCTION.json)。

## Flex 双节点复验

LSF 作业 20728430 使用 c53n14 与 c41n01。主线程从实际 rank 启动记录核对 MPI2 在各主机各 1 rank、MPI4 各 2 ranks 及各主机内不重叠的核绑定。六次双节点运行（两种物理模型、2/4 ranks，并各一次 4-rank 跨布局重启）均已发布终点。按阶段 3 的 10⁻⁹ 分区标准，独立重组的所有守恒场、磁面场与 10 项辐射诊断均通过。最大差值为 MHD 跨布局重启的 Qface，按 max(1,参考场分量峰值) 归一为 4.05749×10⁻¹¹。三项 MHD 运行均未通过额外设置的 10⁻¹² 全字段检查；原 LSF 严检返回非零及全部原场保留。[逐字段分区与重启结果](FLEX_TWO_HOST_ENDPOINTS_PARENT.json)。

主线程另在 Mac 对 MPI4 两种模型的第一个 RHS，独立组装 24 个方向各自的 128 节点周期 SC 系统并求解。相对源函数强度尺度的最大差，MHD 为 1.10×10⁻¹²，热模式为 3.60×10⁻¹³。TCP 指定了实际路由接口，仅作跨节点功能验证。[MHD 稠密参考](FLEX_MHD_DENSE_PARENT.json)；[热模式稠密参考](FLEX_THERMAL_DENSE_PARENT.json)。

## 2026-11-20 实验记录：三个弱冷却算例的 FP64 累计误差

三个算例均为一维、16 个单元、64 个接受步。thermal_only 固定密度、动量和磁场，按 SSPRK2 用辐射加热率推进物质能量。前两例从 5984.4337 K 向较冷边界（5981.4282 K）弛豫，跨过 5984.4277 K 的不透明度表节点。第三例从 4635.50395 K 向 4630.86613 K 边界弛豫，跨过 4635.49931 K 的 Planck 平均不透明度极值。

隔离修正版（求解器源码 SHA256 为 `d3691533955d49fd72b8d4f45577ea30bc0b0072918762616b10be6d094eced0`）用 Butcher 形式组合两阶段增量。主线程从每步原场重建精确 RK 目标，逐单元按最近偶数规则舍入到 FP64，与实际接受态比较。三个算例的 3 × 64 × 16 个比较全部一致。另六项时间精度测试的观测阶为 2.0009–2.0015。[执行报告](thermal-only-butcher-fix-r1/FINAL_HANDOFF.md)

下列累计残差取绝对值，按一维单位横截面积计，单位为 erg cm⁻²。原限值为累计辐射绝对交换尺度的 10⁻¹⁰。

| 算例 | 累计残差 | 原限值 | 超限倍数 | 逐步重建 |
|---|---:|---:|---:|---|
| Planck 节点 | 0.00960306 | 0.00146354 | 6.56 | [64 步原场复算](thermal-only-butcher-fix-r1/raw-evidence/PARENT-thermal-planck.json) |
| Rosseland 节点 | 0.00255698 | 0.00196719 | 1.30 | [64 步原场复算](thermal-only-butcher-fix-r1/raw-evidence/PARENT-thermal-rosseland.json) |
| Planck 极值 | 0.12182843 | 0.03717196 | 3.28 | [64 步原场复算](thermal-only-butcher-fix-r1/raw-evidence/PARENT-near_extremum-planck.json) |

Planck 节点例累计冷却约 1.46354×10⁷ erg cm⁻²，占初始物质能量的 1.94×10⁻⁷。其累计残差占初始物质能量的 1.27×10⁻¹⁶。对三个算例，逐单元累加实际有符号舍入差能解释累计残差，换算至 cgs 后两种重建的差约为 10⁻⁹ 至 2.4×10⁻⁸ erg cm⁻²。[累计误差的独立重建](thermal-only-butcher-fix-r1/CUMULATIVE_CONSTRAINT_EVIDENCE.md)

**验收状态**　三个算例在原累计判据下均为 FAIL，单步最近舍入检查通过。建议保留 FP64，仅对这三个具名算例增加离线检查，扣除独立重建的实际有符号舍入差后，对未解释残差执行原限值，并用注入错误验证检查器能检出更新偏差。此处只记录建议。动态物理能量缺口仍单独按随网格加密下降、最细网格不超过 1% 验收。

本次修正另发现 max_steps 停步与中间输出事件重合时，同一接受态可重复写入辐射审计。该问题需单独修复，并复验输出与重启。[重复写入的复现记录](thermal-only-butcher-fix-r1/MAX_STEPS_OUTPUT_DUPLICATE_REPRODUCTION.md)
