# 静态灰 LTE 短特征线 CPU 使用与验收

2026-11-08。阶段 1 已按用户确认的线性基线通过独立验收并合入，源码身份为 `481f5aec877010935ffbd300fa6291a6789c0829f1403871d9e4897e296d6778`。入口为独立程序 `map_rt`，公共计算模块为 `src/rt/rt.hpp`。

## 物理和执行范围

在给定静态介质中求解频率积分的灰 LTE 纯吸收方程

\[
\boldsymbol n\cdot\nabla I=\chi(B-I),\qquad
B=\sigma_{\rm SB}T^4/\pi.
\]

输入 T 使用 K，χ 使用 cm⁻¹，坐标使用 cm。σ_SB=5.670374419e−5。I/B 的单位为 erg cm⁻² s⁻¹ sr⁻¹，F 为 erg cm⁻² s⁻¹，Q 为 erg cm⁻³ s⁻¹。

\[
J=\sum_m w_m I_m/(4\pi),\quad
\boldsymbol F=\sum_m w_m\boldsymbol n_m I_m,\quad
Q_{\rm abs}=4\pi\chi(J-B).
\]

权重总和为 4π，Qabs 正值表示加热。本阶段返回静态辐射诊断。空间支持一至三维、单块均匀笛卡尔网格、一个 MPI rank 和给定入射边界。二维和一维保留三维方向球面积分及三个通量分量。

源函数采用光学深度上的线性表示，上游强度在二维／三维分别采用线性／双线性凸插值。局地积分使用 `expm1` 与小光学厚度级数，零吸收精确传递入射强度。各方向按上游依赖排列波前，通过 Kokkos 执行扫描和辐射矩计算。

## 正常构建与运行

从项目根目录执行

```sh
scripts/build --preset cpu-serial-release --ndim 2 --ncomp 3
scripts/run-rt --preset cpu-serial-release --ndim 2 --ncomp 3 \
  --input solver/inputs/rt/manufactured-2d.json \
  --run-dir runs/my-static-rt
scripts/validate-rt --run-dir runs/my-static-rt
```

一维、三维分别使用 `manufactured-1d.json` 和 `manufactured-3d.json`，配合相应 D/V 构建。支持的六种组合为 1D1V、1D2V、1D3V、2D2V、2D3V、3D3V。相同 D 的 RT 数值计算与 V 独立。

`run-rt --mpirun` 使用显式 `mpirun -n 1`。输出目录采用新的路径，已有目录会被拒绝。程序记录实际源码、二进制、依赖、配置、介质和边界数据身份。

附带示例采用每活动方向 8 个单元，用于运行入口和原场检查。正式空间精度验收采用 N16/32/64，三维能量检查另含 N128。`validate-rt` 核查原场一致性并报告已命名解析算例的误差，完整精度与收敛判定由冻结资格计划执行。

## 介质、边界与方向顺序

每个活动轴依次存储左物理边界、N 个单元中心、右物理边界，非活动轴长度为 1。HDF5 输入 T/chi 形状为 `[1,nz,ny,nx]`，boundary 为 `[nangle,1,nz,ny,nx]`，数组中 x 最快。JSON 的 `shape` 给出内部单元数，`medium_h5` 相对输入 JSON 所在目录解析。

boundary 的角度索引必须与所选求积的方向顺序一致。切换规则时，方向相关入射边界数组必须按新节点重新生成；不能只改 rule 并复用原先方向相关的 boundary，即使两规则都是 24 方向。

默认规则是 `LSE_S4`。输入 `quadrature.rule` 可选择 `LSE_S4`、`Carlson_A4`、`GL` 或 `custom`；旧 `A4` 作为弃用别名继续使用 LSE_S4 原节点，并在运行入口警告。两套 24 方向规则的节点、矩及 JSON 选择示例见 [模块说明](../src/rt/README.md#angular-rule-selection)。`summary.json.quadrature` 记录实际 `rule`、`requested_rule`、`count` 与 GL `polar`。旧资格与性能数字均指 LSE_S4，不适用于新增 Carlson_A4。

- **LSE_S4 / Carlson_A4** 按大分量所在轴 x、y、z 依次排列。每轴内按 mask=0…7 排列符号，bit0/1/2 分别控制 x/y/z，为 1 取正号，为 0 取负号。
- **GL** 极轴为 x。极角余弦 μ 从正到负排列，内层方位角 j=0…2N−1，φ=2π(j+1/2)/(2N)，方向为 `(μ,sqrt(1−μ²)cosφ,sqrt(1−μ²)sinφ)`。NumPy `leggauss` 返回的 μ 序列需反转以匹配内置顺序。
- **custom** 使用 HDF5 中 `angles[nangle,3]` 和 `weights[nangle]` 的原始顺序。方向为三维单位向量，权重为正且总和为 4π。

内置规则的匹配生成函数为 `solver/tools/rt/reference.py` 中的 `angles()`。给定场的外部生成器也可通过 custom 明确提供方向。每条射线只读取实际入射面上的 boundary 值，其余槽位可填零，全部输入槽位均需有限且非负。棱角位置按该方向提供唯一的入射值。

几何、View 归属、生命周期和底层调用约定见 [公共接口说明](../src/rt/README.md)。

## 输出与误差解释

`rt.h5` 保存全部方向强度、J、三分量 F、Qabs、Qdiv、T、χ、B、方向、权重及坐标。`summary.json` 采用 `map.rt.output.v1` 标识，并在所有输出及校验完成后作为成功记录发布。

Qdiv 使用内部面插值得到的通量和真实物理边界通量。其体积积分与边界通量满足离散求和关系。Qabs 的全局能量残差独立报告为

\[
R_E=\frac{|\int Q_{\rm abs}\,dV+\oint\boldsymbol F\cdot d\boldsymbol A|}
{\int|Q_{\rm abs}|\,dV+\oint|\boldsymbol F\cdot d\boldsymbol A|}.
\]

用户确认的平滑制造解标准为一维收敛阶≥1.8、二维／三维≥0.9，最细尺度归一化误差≤1e−3，能量残差≤1%。独立实测一维约 1.94–1.98 阶，二维约 1.27–1.41 阶，三维约 1.05–1.17 阶。三维 N64 能量残差 1.1497%，N128 为 0.5596%。原始失败与加密结果均保存。

空间误差与角度误差分别验收。在冻结的连续角度平板测试中，旧名 A4（现明确为 LSE_S4）的 J/Bstar 最大误差约 0.03018，GL32 为 1.6315e−4。GL32 通过角度精度门槛，LSE_S4 作为低成本基线保留其测得误差。后续科学算例按角度收敛结果选择求积。

线性上游插值产生横向数值扩散。受限高阶插值安排在阶段 4，多块／MPI／周期闭合安排在阶段 2，EOS、真实 opacity 与物质能量耦合安排在阶段 3。

## 完整资格测试与证据

```sh
python3 solver/tools/rt/qualify.py --plan /tmp/rt-stage1-plan.json
python3 solver/tools/rt/qualify.py \
  --run /tmp/rt-stage1-plan.json --evidence /tmp/rt-stage1-qualification
```

计划与输出目录采用新路径。资格程序读取冻结的分维度阶数和误差阈值，完成六配置 Debug／Release 构建、单测、物理算例、失败测试、实际 MPI 1/2 行为和不同 V 的一致性检查。Python 依赖沿用工程中的 NumPy/h5py。

执行方完成 12 构建、84 单测、74 正式 RT 算例及 65 个物理验收项。主线程独立重建 7 组配置并完成 49 次单测、30 组留出、10 组制造解加密、六配置数值一致性、20 项失败／MPI 检查，以及 86 组执行方原场复算。合入后六配置正常入口和旧 EOS/MHD 检查点续算已复验。

五次 32³ 旧名 A4（LSE_S4）测量的扫描中位时间约 0.0170 s，吞吐约 55.3 M 扩展网格点方向更新/s，持久 Kokkos View 数据约 17.9 MB。原始环境与分项时间随结果保存。

[主线程独立验收](../../rt-stage1-review/INDEPENDENT_ACCEPTANCE_REPORT.md) · [执行报告](../../rt-stage1-work/EXECUTION_REPORT.md) · [冻结计划](../../rt-stage1-work/FINAL_FROZEN_PLAN.json)
