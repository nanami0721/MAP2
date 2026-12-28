# MAP 深层热对流启动算例

`pilot-driven.ini` 与 `pilot-unforced.ini` 只相差 `deep_forcing`。前者启用体加热和冷却，后者用同一个速度扰动冷启动并关闭两项源。公开示例采用 24×24×12 网格，均推进到无量纲时间 0.04，适合核对配置和收支。判断自激需更长的共同演化窗口。

## 运行

在已安装 MAP 依赖的开发树根目录，使用 3D3V 构建。外置依赖可指定 `MAP_DEPENDENCY_ROOT` 和 `CMAKE`。分析脚本需要 NumPy、h5py。以下示例为 CPU 单进程，输出目录须为空或尚未创建。

```bash
scripts/build --preset cpu-serial-release --ndim 3 --ncomp 3
bin=build/step2/cpu-serial-release-3d3v
out=$(mktemp -d)
for mode in driven unforced; do
    "$bin/map_solver" --input "solver/inputs/deep/pilot-$mode.ini" \
        --run-dir "$out/$mode" --diagnostics every-step --no-vtk
done
python3 scripts/deep_convection_analysis.py "$out/driven" \
    --compare "$out/unforced" > "$out/check.json"
"$bin/nd_deep_wall_test"
mpirun -np 4 "$bin/nd_deep_wall_test" --fine
```

CUDA 资格构建采用 `cuda-solar-release`，在 `map_solver` 禁用 FMA 融合。实际设备和 MPI 绑定要按平台选择。加长成对算例时，两份输入须同步改动 `t_end`、`output_times` 和 `checkpoint_times`，保留零时刻原场。输出时刻会截断时间步。重启指定 `--restart <checkpoint目录>/manifest.json`，目标用新目录，保留原物理配置和方法。普通重启不能切换热源。

## 模型和参数

取底部压强标高、密度、压强为 1，速度单位为 `sqrt(p_b/rho_b)`。重力沿负 z，大小为 1，势能零点在底面。理想气体 γ = 5/3，绝热多方指数 1.5。水平周期，z 从 0 到 2.2。上下壁不可穿透且切向无应力。底部保留水平磁场，法向场与切向电场为零。顶部切向场为零，竖直磁通可被水平运动输运。冷启动时磁场严格为零，无旋转、辐射或额外边界热通量。Euler 对照使用 `physics=euler`、`riemann=hllc_davis` 并去掉 `ct`。

| 参数 | 解析器默认值 | 含义 |
| --- | --- | --- |
| `deep_mstar` | 0.03 | v★ = M★，F★ = M★³。实际 Mach 用局地声速计算 |
| `deep_dcool` | 0.30 | 冷却宽度，单位为底部压强标高 |
| `deep_forcing` | `off` | `heat`、`cool`、`both` 或 `off`。只向总能量方程加一次净源 |
| `deep_perturbation` | `none` | `velocity` 为固定水平 Fourier 模乘垂直正弦平方包络，`bubble` 为盒心半径 0.30 的等压熵泡 |
| `deep_amplitude` | 随模式而定 | `velocity` 为全盒竖直速度 RMS/v★，默认 0.001。`bubble` 必须给非零的中心 δs/cp，可正可负。`none` 时为零 |

## 输出含义

- `deep_forcing.csv` 逐层给出体平均加热率和带负号的冷却率，沿 z 的积分分别为 +F★、−F★（启用时）。`F_target` 是从底面到该面的净源累积。启动期需扣除面下储能的变化，才能与数值总能流比较。
- `deep_history.jsonl` 按诊断频率记录已接受状态。层内质量、势能和含势能总能量都是积分。面流和冷热累计账已乘水平面积并做时间积分。面流正方向向上，能流包含面势能乘质量流。层剖面是水平平均量。
- `deep_budget.json` 同时给出本段及跨重启累计账。深层原场与检查点采用 schema 6。开启 `--diagnostics every-step` 可逐步核账，历史文件会随步数增长。
- 记层内密度加权均值为波浪号，w 和 h 分别为竖直速度及比焓。`vertical_fluctuation_kinetic_energy_density` 为 ⟨ρ(w−w̃)²⟩/2，`fluctuation_enthalpy_flux` 为 ⟨ρ(w−w̃)(h−h̃)⟩。后者是格心输运诊断，守恒验算用阶段数值面流。
- `--compare` 复查初态与热源开关，列出两组时间戳完全相同的样本。步长可能不同，分窗统计时需对齐物理时刻并按时间加权。判断对流还要用原场核对低熵、高密度下沉流，排除整层运动。
