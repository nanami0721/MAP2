# 阶段 3 CPU 灰辐射耦合交付记录

2026-11-20。主线包含灰 LTE 纯吸收短特征线、共享面通量、厚薄加热匹配、EOS 温度反演、C1 对数双三次 Planck／Rosseland 不透明度与物质能量推进。运行太阳表需要显式设置 `opacity_qualification=1`。阶段 3 本次交付采用用户选定的缩减范围。

| 证据 | 实际适用范围 |
|---|---|
| [AMAX 96 个动态终点](../rt-stage3-review/AMAX_DYNAMIC_96_INDEPENDENT_ACCEPTANCE.json) | 旧源码 e4db4ad，22,694 个接受步、零重试，48 个开启辐射的算例共核查 29,004 个 RK 阶段。 |
| [Flex 双节点](../rt-stage3-review/FLEX_TWO_HOST_ENDPOINTS_PARENT.json) | 同一旧源码，六组 MPI 分区及跨布局重启满足正式的 10⁻⁹ 门槛。额外的 10⁻¹² 检查有三组 MHD 超限。 |
| [热更新舍入](../rt-stage3-review/thermal-only-butcher-fix-r1/CUMULATIVE_CONSTRAINT_EVIDENCE.md) | 源码 d369153 的三个弱冷却算例单步符合最近偶数舍入，累计残差仍为原限值的 6.56、1.30、3.28 倍。累计判据与原始 FAIL 均保留。 |
| [停步重启](../rt-stage3-review/final-publication/restart.json) | 本轮源码 53a9d16b，Mac CPU Serial D1V1 Release。四项正常入口测试覆盖完整轨迹、事件重合、事件间停步和 MPI 2→1 续算。 |
| [不透明度表身份](../rt-stage3-review/final-table/README.md) | 已核对离线原表和资格运行表的全部数值数据。提供 EOS、资格表、许可证和校验器；生产 accepted-SHA 记录尚未签发。 |

## 停步和重启复验

原缺陷发生在第 10 个接受步，t=0.001 同时命中输出事件和 max_steps。驱动现为每个接受步刷新一次辐射输出，事件和停步快照共用这次诊断。保留两个原有输出入口和独占审计文件检查。第 10 步发布一次 accepted 审计，步账目恰好包含 1–10 步。逐块读取两个快照，各数值字段完全一致。第 9 步单独停步也通过。由第 10 步快照从两个 MPI 进程改为一个，继续至第 20 步，原场、10 项辐射诊断及累计能量账与连续运行一致。

从工程根目录可运行以下回归；参数指定一个新的空闲输出路径。Mac 使用 Command Line Tools 时可设置 `DEVELOPER_DIR=/Library/Developer/CommandLineTools`。

```sh
scripts/build --preset cpu-serial-release --ndim 1 --ncomp 1
PYTHONPATH=build/step2/validation-python python3 rt-stage3-review/final-publication/reproduce.py runs/stage3-publication
```

本轮依用户决定跳过最终同源码科学与并行全矩阵。既有终点、时间精度和跨节点证据分别保留其实际源码身份。默认生产加载继续要求绑定表与独立报告的 accepted-SHA 记录。

## AMAX CPU 性能

两个冻结模板各独占物理核 2 串行运行五次。环境为 Kokkos Serial、D2V3 Release、单 MPI rank、32×32 周期网格，模拟物理时间 0.1 s。每次均核对输入、二进制、终点和核绑定。主线程从十份原始 run_summary 复算以下中位数。[逐次性能记录](../rt-stage3-review/final-performance/PERFORMANCE.json) · [主线程复算](../rt-stage3-review/final-performance/PARENT_RECOMPUTATION.json)

| 热演化模板 | 接受步数 | 重试 | 主循环中位时间 | 进程峰值内存中位数 |
|---|---:|---:|---:|---:|
| 理想气体与常数不透明度 | 3 | 0 | 0.228112 s | 29.55 MiB |
| 太阳 EOS 与 Planck 资格表 | 51 | 0 | 4.946408 s | 32.23 MiB |

总耗时包含两个算例各自的物理步数；两者的 CT、密度归一化和物理输入也有差异，因此这些耗时不能单独量出查表开销。性能模式关闭逐步审计。专用入口 `scripts/validate --suite performance` 检查实际输出原场、终点、累计账目、输入审计模式和时钟。两个模板另有开启阶段审计的预跑和中点重启。初次用普通诊断检查静默输出时因缺少逐步账目返回失败，该记录已保留；普通诊断继续要求其原有证据。
