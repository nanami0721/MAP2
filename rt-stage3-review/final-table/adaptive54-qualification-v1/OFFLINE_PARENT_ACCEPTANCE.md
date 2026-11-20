# 阶段 3 灰不透明度表离线验收

2026-11-20。主线程确认 adaptive54 表在冻结模型、有效域和误差预算内通过离线数值验收。候选提交为 1ce2e00，实际 HDF5 的 SHA256 为 8e978b6131b3d717fde1066d81e88b781f9588bda454183047ee355b3edfdd86。

11,912 个有效单元各覆盖 4 个参考点。30,324 点参与过细化，另有 17,324 个新点。组合样本中，Planck 和 Rosseland 平均不透明度的最大相对误差为 8.7462×10⁻⁵，导数最大误差占容许值的 49.684%。独立留出的 1,024 点分别为 6.1132×10⁻⁵ 和 48.741%。另核对 32 个独立积分及差分记录，每点保存 9 次积分。

本轮逐一校验执行收据中的文件 SHA256，独立复算新增样本原始状态及实际 HDF5 插值。证据为 C1_ADAPTIVE54_SUPPLEMENT17324_FULL_RAW_PARENT.json 和 C1_FRESH17324_FINAL_SCORES_PARENT.json。三组频率积分截断预算复算见 C1_FINAL_FULL_TAIL_PARENT.json、C1_FINAL_PARENT1024_TAIL_PARENT.json、C1_FINAL_SUPPLEMENT17324_TAIL_PARENT.json。节点、接缝与盲测见 C1_ADAPTIVE54_NODES_PARENT.json、C1_ADAPTIVE54_POLYNOMIALS_PARENT.json 和 C1_ADAPTIVE54_BLIND1024_SCORES_PARENT.json。此前粗表的导数超限记录保留。

96 项动态算例已有候选时间步，24 个太阳不透明度参数探测使用资格模式。其中 6 个加热流算例经过固定步长校准。正式终点、时间误差、能量加密、MPI、重启与故障、性能和最终构建仍需在同一源码及运行表身份下验收。正式加载前需绑定实际运行 HDF5 的身份和物理数据记录。主线仍为 f0db571。
