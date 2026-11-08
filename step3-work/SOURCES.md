# Step 3 来源记录（实施前）

基线：项目当前自行编写的 `solver/`，科学源码 SHA256 `aed6d1bd80696092cbb3f3a2b467f0016c41270c4b440642dd80b5a8bbe1cdac`。复制到隔离候选；保留依赖锁与现有许可证文件。没有使用旧MAP或其他参考求解器作为新求解器源码底座。

数学来源：理想 MHD 守恒方程、Harten–Lax–van Leer / Einfeldt 两波通量；Evans & Hawley constrained transport；Londrillo & Del Zanna (2004), Journal of Computational Physics 195, 17–48, [arXiv:astro-ph/0310183](https://arxiv.org/abs/astro-ph/0310183)，§3.2 Eq.(54)–(56) HLL通量与四象限 HLL-UCT 公式。按本项目字段/索引/数据流独立实现，不复制公开论文或参考程序代码。2026-10-30已通过arXiv论文PDF核对§3.2 Eq.(54)–(56)（PDF页14–15，零基页13–14）：Eq.(55)为左右重构态快波上下界，Eq.(56)为角EMF与切向面磁场jump耗散。本项目重新按来源cell的真实SW/SE/NW/NE坐标定义权重和E符号，并用一维HLLE数值退化测试验证；不直接复制文献以重构方向命名的象限标签。

只读查看：`MHD-reference/snapshots/AthenaK/src/mhd/mhd_ct.cpp` 的头部与二维 Faraday 符号说明，用于交叉核对 `E=-(v×B)`、Bx负dy/By正dx与SSPRK权重。该快照 `LICENSE` 为3-clause BSD；此次未改编或复制其源代码。其corner算法与本候选HLL-UCT不等同，不能把AthenaK验证当本候选验证。

Step1 `DECISIONS.md` D09、`03_ARCHITECTURE.md`、`04_NUMERICS.md`、`07_ACCEPTANCE_HANDOFF.md` 与当前ROADMAP提供本项目接口和验收约束。全部只读。

依赖沿用Kokkos4.5.01、MPI、HDF5与nlohmann/json；实际版本、源码/依赖/二进制SHA、链接库与运行设备将进入新的身份manifest。CPU/CUDA通过不能推断国产后端、跨节点或其他Kokkos版本已经通过。

额外只读定位Idefix `src/fluid/constrainedTransport/calcCornerEmf.hpp`的分派和头部，确认其UCT-HLL是独立路线；许可证为CeCILL2.1。没有采用其CalcRiemannAverage源实现，也未复制/改编该程序代码。本候选实际公式依据为上述论文Eq.(54)–(56)，非Idefix实现。
