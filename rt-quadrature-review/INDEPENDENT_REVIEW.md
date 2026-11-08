# 角度求积选项独立验收

2026-11-08 完成名称纠正和可选规则的定向 CPU 验收。执行者为 GPT-6.1 Sol、Medium 子 agent，主线程完成源码审查、独立构建和正常入口复算。

## 接口与兼容性

- `LSE_S4` 为默认规则，使用原 A4 的节点、顺序与权重。
- `Carlson_A4` 使用 `a=1/3`、`b=sqrt(7)/3` 的三排列及八种符号，共 24 方向，权重为 `4*pi/24`。
- 旧 `A4` 请求映射到 `LSE_S4`，弃用提示通过可执行程序与 `scripts/run-rt` 显示。
- `summary.json.quadrature` 保存请求名称、规范名称、方向数及 GL 极角节点数。历史 v1 输出兼容读取。
- 方向相关入射边界数组需要依据所选节点生成。切换规则时按新的方向重新生成这些数组。

源码 SHA256 为 `575e29b5e6443443e2e7384db0eeaf60675698501b28418ead90e7a230e53689`。

## 主线程检查

1. 比较归档候选与当前 RT 核心、入口和检查器，确认节点选择、名称映射、元数据与警告透传的实现。
2. 在独立目录构建 CPU Debug D1V3 和 D3V3 的 `map_rt` 与 `rt_test`。命令、源码和二进制身份见 [构建记录](builds.json)。
3. 通过正常 `scripts/run-rt` 和 `scripts/validate-rt` 分别运行默认、LSE_S4、A4、Carlson_A4、GL 和 custom，共 12 组。
4. 独立生成角度及介质输入。一维均匀真空入射平板按每方向解析解复算，三维采用 Planck 平衡。最大强度尺度误差为 `9.784631244821532e-16`。
5. 检查请求名称和实际规则、方向节点、权重及警告。默认、A4 和使用相同节点的 custom 与 LSE_S4 的全部 HDF5 数据集逐位一致。
6. 用阶段 1 归档二进制重跑同一 A4 输入，其全部原始场与当前二进制逐位一致。当前检查器成功读取该历史输出。
7. 未知规则请求明确失败，失败运行仅发布错误记录。
8. 主线程通过省略 preset、D/V 和 binary 参数的默认 `scripts/run-rt` 入口运行二维 Carlson_A4 制造解，并使用正常检查器复验。默认 D2V3 Debug 二进制使用本次源码。执行方同时重建正常 D2V3 Release 并完成相同入口检查。

原始输出和逐项记录见 [独立结果](independent_results.json)、[兼容及失败检查](supplemental_results.json)，复算程序为 [independent_review.py](independent_review.py)。子 agent 的正常 Release 构建、永久回归及过滤资格测试见 [执行报告](EXECUTION_REPORT.md)。

默认二维入口复验结果见 [检查输出](validate-d2-default-launcher.json)。本地 MPI 在受限执行环境中输出共享内存与监听端口警告，单 rank 程序完成并成功发布输出，检查器返回通过。

本次验收覆盖角度规则选择、解析形式解、角度矩和正常输入输出兼容性。阶段 1 完整收敛、MPI 能力限制及 EOS/MHD 历史资格记录继续按原记录的源码身份解释。新增 Carlson_A4 的科学算例精度按具体介质进行角度收敛评价。
