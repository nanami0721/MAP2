# CPU 平衡 EOS 扩展与使用

2026-11-08。本轮生产后端为 `solar_free_energy_table`，源码身份 `fd17accfc5db12b87670d57bbd743df7b730965836cff746b63075ac200a0dee`。CPU 独立验收、主线入口复验与原始证据见项目根目录 `eos-cpu-extension-review/INDEPENDENT_ACCEPTANCE_REPORT.md`。

## 物理闭合

采用固定丰度、单流体、单温度的化学平衡物质。元素为 H、He、C、N、O、Ne、Na、Mg、Al、Si、S、Ar、Ca、Fe、Ni，各原子覆盖中性至裸核，氢另含 H⁻、H₂、H₂⁺。组分在每个密度和温度下满足元素守恒、电荷中性及共同化学势条件。

比 Helmholtz 自由能来自统一的广延势

\[
F=F_{\rm heavy,id}+F_e+F_{\rm neutral}+F_{\rm bound-ion}+F_{\rm DH}.
\]

- 重粒子项包含平动、显式原子激发、电离以及分子的解离和转动振动。
- 电子项采用二阶量子 virial 展开，压力、化学势和屏蔽响应由同一势导出。
- 中性原子采用低密度二体构型势。
- 束缚态与正离子采用可积的双线性相互作用势，包含布居和扰动离子双方的化学势响应。
- 库仑项采用 Debye–Hückel 自由能，屏蔽包含电子响应及全部带电重粒子。

能量零点为全部氢核处于 H₂ 基态，其余元素处于中性原子基态。该物质内能包含电离和解离能，流体总能量还包括动能及磁能。物质热力学量采用与 EOS 表一致的能量零点，辐射源项的后续接入沿用这一约定。

NIST ASD 5.12 的显式低能级与基态核心 Rydberg 高态连续接续，名义上限 nmax=40，并有 80/160 对照。Fe/Ni 在这个后端采用显式 NIST 能级。H₂和 H₂⁺沿用冻结的 Popovas–Jørgensen、Stancil 数据。组成、原始文件 SHA256、状态数组、模型参数、数据许可和来源随数据包保存。生产实现为本项目的自由能模型，外部 FreeEOS 3 GPL 库用于独立参考验证。详细公式与近似见 [模型定义](EOS_NONIDEAL_MODEL_DEFINITION.md)，冻结规格见 [规格快照](../../spec/PRODUCTION_SPEC_DECISION_frozen_v1.md)。

## 物理范围

制表范围为

\[
10^{-18}\leq\rho\leq10^{-4}\ {\rm g\,cm^{-3}},\qquad
1500\leq T\leq10^7\ {\rm K}.
\]

本表 17,680 节点均通过冻结的物理域条件，17,344 单元的内部抽样、源数据节点两侧及独立留出检查通过数值预算。Model S、Falc82 和扰动邻域共 4,338 状态全部覆盖，原先 Model S 近表层至 −2 Mm 的 EOS 接纳缺口已经由该扩展模型闭合。完整大气的动力学分层、边界能量与耦合演化继续按阶段 A 实施。

有效域条件包括电子简并指标 D≤0.01，电子展开对精确 fugacity 参考的压力、屏蔽相对误差及 μ/kT 绝对误差≤1e−6，弱耦合分支 Γ_eff≤10^(−0.4)，中性及分子／负离子尺寸代理占据指标≤0.01，以及正热容量、正压缩率、约束 Hessian 和求解残差。Γ_eff 的定义与参考分支来源在冻结规格中给出。

复杂原子的基态核心高态近似、有效量子数微场参数、名义分子／H⁻构型半径为零均有敏感性记录。尺寸代理用于本轮适用域控制，其数值范围应随新的状态轨迹重新核查。强简并、强耦合及更丰富的分子网络属于后续模型扩展。动态色球采用瞬时平衡参考，日冕谱线与损失函数需要与碰撞电离或非平衡布居相容的模型。

相对 FreeEOS 3 EOS1 原生无辐射参考，17,680 节点和 86,720 单元内采样的最大模型差约为压力 0.664%、内能 1.18%、电子密度 3.07%、热容量 2.32%、声速平方 0.576%。两套模型的原子、分子和占据近似各有定义，以上为交叉模型比较量。表对自身直接模型的数值预算为 p/e/ne≤0.1%、cv/cs²≤0.3%。

早期使用含辐射结果再相减的参考在稀薄高温区出现导数消减误差。正式结果改用 FreeEOS 内部无辐射选项。4,338 轨迹点的 cv 最大模型差更正为 1.491%，cs² 为 0.379%，历史输出在验收目录保留。

## 在线算法与内存

离线求解在对数变量中使用带阻尼的 Newton，解析消去元素归一化和氢核二次方程，保留电子密度与相互作用矩的耦合求解。平衡导数由带元素和电荷约束的 Hessian 响应计算。

在线在 (lnρ, lnT) 上用共享节点导数的 C² 双五次 Hermite 势插值。令 x=lnρ、y=lnT，可得

\[
p=\rho f_x,\quad e=f-f_y,\quad s=-f_y/T,
\]
\[
c_v=(f_y-f_{yy})/T,\quad
c_s^2=f_x+f_{xx}+\frac{f_{xy}^2}{f_y-f_{yy}}.
\]

在线 `GeneralThermo` 返回 p/e/T/ne/cs²/cv 和所需导数，熵可从离线势或独立检查器计算。电子密度单独采用 C¹ 的 ln(ne) 双三次插值。原始分子配分函数为 C¹，表对其二阶导数的近似在源节点两侧单独验收。

ρ/e 与 ρ/p 反演先定位有效区间，再使用 Newton 与二分保护，按目标残差验收。内部残差目标 2e−13，表端点舍入容差 1e−11，公开验收残差≤1e−10。无效输入、越界和迭代耗尽返回状态码，由流体全局回滚处理。

表为 65×272 节点，磁盘 1,900,896 B，实际 owning Kokkos Views 为 1,859,864 B/rank。每节点保存九个势导数和四个电子导数，另含坐标、掩膜与反演区间。查询成本由表表示决定，在线查询无需逐元素平衡迭代。一次本机 CPU 测量的全返回包前向查询约 10.38 M/s，ρ/e 与 ρ/p 混合反演约 0.563 M/s，采样迭代 p50/p90/p99/max 为 3/4/5/8。独立更广留出集出现最多 19 次迭代，全部通过残差预算。性能记录对应实际本机环境与样本集。

## 构建、运行与重启

从项目根目录使用正常入口

```sh
scripts/build --preset cpu-serial-release --ndim 2 --ncomp 3
scripts/run --preset cpu-serial-release --ndim 2 --ncomp 3 --ranks 2 \
  --input solver/inputs/eos/solar_free_energy/solar-2d-uct_hll-mpi2.ini \
  --run-dir runs/my-free-energy
scripts/validate --suite diagnostics --run-dir runs/my-free-energy
scripts/run --preset cpu-serial-release --ndim 2 --ncomp 3 --ranks 4 \
  --input solver/inputs/eos/solar_free_energy/solar-2d-uct_hll-mpi4.ini \
  --restart runs/my-free-energy/event_0001/manifest.json \
  --run-dir runs/my-free-energy-restart
```

使用新的输出目录。EOS 物理输入显式给出 cgs 的密度、长度和速度单位，磁场单位为 sqrt(4πρ₀)v₀。相对表路径以输入文件目录为基准，重启按表格、微物理、组成、单位和能量零点身份匹配。检查点采用 schema 4，schema 3 以旧理想气体语义读取。

当前运行表 SHA256 为 `14750da6e522b03bd94288c83240948582efd83258654d56219973c4da27eace`。微物理包为 `0a37b33ff48fe67bc9caabcebcf2f23fc16a7a3f115ed6264d6cacac5588047d`，组成包为 `b0e8de4a6551560987ba8bf1e4208f8c6724f8b4274986f6d00bf48c5a5150`。

## 从原始数据重建

离线生成依赖 Python、NumPy 和 h5py，正式命令为

```sh
PYTHONPATH="$PWD/build/step2/validation-python" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 solver/tools/eos/generate_free_energy.py \
  --rho-nodes 65 --T-nodes 257 --workers 8 \
  --output /tmp/solar-free-energy-rebuilt.h5

PYTHONPATH="$PWD/build/step2/validation-python" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 solver/tools/eos/validate_free_energy.py \
  /tmp/solar-free-energy-rebuilt.h5 \
  --workers 8 --output /tmp/solar-free-energy-rebuilt-validation
```

生成器加入分子源节点后，实际温度轴有 272 点。保存逐点原始平衡结果、生成计划、掩膜原因和实际环境。生成产物先处于候选状态，再根据全单元、独立参考和 CPU 流体验收记录取得资格。新生成文件的元数据和 SHA256 随实际生成环境记录，用对应身份进行独立查询和重启测试。

`formal_spec_snapshot` 相对仓库根目录解析。旧 `solar_lte_table` 的数据重建说明保存在 [第一轮数据说明](../data/eos/README.md)，其固定截断、物理筛选和既有检查点身份分别保留。先前元素消融结论对应第一轮物理模型，本轮维持完整 15 元素组成。

## 后续阶段

CPU 平衡 EOS 交付支持一般 EOS Euler/MHD、两种 CT、六 D/V、MPI 和重启。辐射、重力、热传导和非平衡电离依照完整大气路线继续扩展。NVIDIA 阶段按实际设备检查表驻留、核函数、通信、单／多卡及成本，国产平台随后单独验收。
