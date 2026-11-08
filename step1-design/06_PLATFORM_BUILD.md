# 平台、依赖、构建及输出规格

2026-10-29。证据：[local-environment.txt](evidence/local-environment.txt)、[amax-environment.txt](evidence/amax-environment.txt)。本阶段只读查询，无安装、无 solver build、无实际 GPU kernel 或模拟测试。

## 已观察环境

|项目|本机|ssh amax|
|---|---|---|
|OS/CPU|macOS27.0.1 build26A434，arm64；system_profiler Apple M5 Pro、18核、64GB|Ubuntu20.04.6，Linux5.4.0-42，x86_64，双AMD EPYC7763，256逻辑CPU，8NUMA|
|GPU|未用于本路线CUDA；无NVIDIA实测|**两张RTX5880 Ada Generation**，每张49140MiB，driver570.133.07|
|C++|Apple clang15.0.0|g++9.4.0|
|MPI|/usr/local/openmpi，OpenMPI5.0.5，wrapper调用Apple clang|/opt/openmpi-5.0.8，OpenMPI5.0.8，wrapper调用g++；默认PATH未含此目录|
|CMake/Ninja|当前PATH和/opt/homebrew/bin未发现|当前PATH未发现CMake；未发现ninja证据|
|CUDA toolkit|无|nvcc不在默认PATH，/usr/local/cuda*未发现；**驱动不等于toolkit**|
|HDF5|h5cc未发现|h5cc未发现；不等于磁盘上绝对没有库|
|Kokkos|未构建、未运行|未构建、未运行|

sysctl CPU查询曾被沙箱拒绝；随后 system_profiler 给出芯片信息。首个普通 ssh 被沙箱拦截，获自动审核允许的只读升级后成功，不是远端连接失败。终端复合查询退出码2来自最后缺失目录查询，前面的成功硬件/MPI输出仍可用。仅收集非敏感硬件/工具版本，不保存序列号或凭证。

用户之前报告 A6000，而 amax 当前实测型号不同。建议 Step 2 优先在现有5880上开发CUDA并按型号标记；不能把5880结果叫A6000结果，也不能外推国产FP64性价比。A6000实机定位是该型号验收前的待办；不阻止CPU/5880路线设计。任何工具链安装/环境更改另在Step2明确操作，本次不执行。

## 固定依赖与构建契约（设计，非已运行preset）

C++17，CMake>=3.23，MPI标准接口（OpenMPI为当前可用实现），Kokkos **4.5.01 候选固定版本**，HDF5 **1.14.6候选串行C API**；使用朴素View/RangePolicy/parallel_for/reduce/deep_copy/fence/数学函数，避免新实验API。版本组合尚未从上游下载或编译；Step2第一次smoke构建前须核对候选release/tag可得性并固定源tar SHA256+commit到 dependencies.lock，失败时提交明确的版本ADR，不用浮动master。本地AthenaK缺Kokkos submodule不能代替这个验证。

两套配置接口统一使用 `cmake -S solver -B build/<preset> --preset <preset>`；实际 CMakePresets 与 scripts 由Step2实现：

|preset|设置/工具|资格条件|
|---|---|---|
|cpu-serial-debug|C++17，Kokkos Serial，MPI ON，FP64，-O0/-g，Kokkos bounds/debug，serial HDF5|本机Clang/MPI，先补CMake/HDF5/Kokkos可用环境后构建；不假装已安装|
|cpu-serial-release|同数值核心，-O3，NDEBUG，禁止fast-math；CPU最小线|T01–03通过后用于验证基线|
|cpu-openmp-release|支持OpenMP的编译器+Kokkos OpenMP；MPI ON|Apple Clang未配置libomp则保持pending，可先amax GCC；单独线程/NUMA绑定|
|cuda-debug/release|同源码，Kokkos CUDA+Serial，nvcc_wrapper作为C++ compiler，实测5880 Ada使用sm_89；A6000 Ampere需独立sm_86配置|需实际CUDA toolkit支持Ada（>=11.8），推荐先核对12.x与GCC9.4及驱动570支持矩阵再锁定；未发现toolkit不代表当前可构建|

后端专用编译设置仅在 cmake/platform/*.cmake 或配置层。物理模块不出现 cudaMalloc/cudaMemcpy、CUDA execution type、warp宽度或vendor宏；传输策略用Kokkos HostSpace与所选MemorySpace明确拷贝。无UVM依赖。GCC/Clang/SDK所有版本均在每次报告记录；源码可移植不表示现有ARM二进制能放到x86运行。

国产预备表（没有伪造可运行preset）：海光DCU/DTK可能使用HIP路线，但具体设备、SDK、编译器、Kokkos分支均待实测；沐曦MACA、摩尔线程MUSA同样待提供方确认Kokkos分支/API覆盖与C++17能力。Step3先检查double数学、View布局/归约、memory space、host staging和MPI host缓冲。分支不支持候选上游Kokkos版本时允许依赖适配层回退，不修改方程；设备直传依赖不满足则保留staging。没有任何国产后端被标为已编译/已正确/已性能达标。

## 目录与命令接口

新源码计划 `solver/{CMakeLists.txt,CMakePresets.json,src/{core,mesh,field,boundary,eos,hydro,driver,io,problems},tests,inputs,cmake,docs}`；依赖lock与来源登记放solver根。构建在项目 `build/step2/<config>/`，运行 `runs/step2/<UTC-run-id>/`，参考求解在 `validation-reference/<version>/`；不在MAP、MHD-reference、AMRVAC中构建运行。大规模输出可按后续实际存储移到外盘并写manifest。参考快照保持只读。

Step2实现的命令合同：`scripts/build --preset cpu-serial-debug`；`scripts/run --preset ... --input inputs/khi256.ini --ranks 1 --run-dir ...`；`scripts/validate --suite basic|khi|backend|restart|multi-gpu --run-dir ...`。build失败非0；validate缺参考/缺硬件返回专门pending状态并给清单，不能返回整体pass。命令当前只是接口规格，没有脚本可执行。

## 输出、checkpoint 与恢复 schema v1

可视化：每rank串行HDF5分片为科学原始数据，另输出VTK ImageData每块.vti + .vtm索引（可读字段rho/v/p/E，FP64，cell中心），CSV在线全局diagnostics与独立离线输出诊断（05定义字段/时刻）；VTK由现有U镜像逐块/逐字段流式计算primitive并序列化，不再分配整场primitive镜像；HDF5/压缩器内部scratch在实际峰值测量中单列，首版关闭压缩。异步IO与parallel-HDF5后置。HDF5 C API在主机IO层，设备状态经03的interior packing显式拷贝后写。

每个HDF5 shard：`/blocks/id:uint64[B]`、`level:int32[B]`、`logical:int64[B,3]`、`lower,upper,dx:float64[B,3]`、`shape:int32[B,3]`、`global_cell_start:int64[B,3]`（level0相对全域低端0-based整数cell起点，inactive轴=0）；`/fields/U:float64[B,5,Nz,Ny,Nx]`只interior，cell字段名、分量、centering、单位属性；文件定义为IEEE_F64LE/H5T_STD_U64LE等标准磁盘类型，读写用native memory types转换，禁止写原始C++ struct bytes。版本、全局网格 `global_shape:int64[3]`（inactive=1）、全域bounds、NDIM、active axes、变量顺序、EOS gamma、algorithm IDs、problem/version和完整初值参数、归一化rho0/L0/v0、边界、t/nstep、last accepted dt、next_output_index、输出时间列表、checkpoint_times、已处理事件前缀、retry统计、代码/依赖/输入hash和实际执行后端都存metadata。三维 Nz=1 在二维，所有BlockId全局唯一；shape可重复但必须与块范围、global_cell_start和全局网格一致且合法。

checkpoint_times 必须属于output事件列表；解析时按04规则匹配、规范化并拒绝非法值（包含非输出时刻），首版不支持独立checkpoint事件。每个输出事件先完成本事件诊断/snapshot的数据准备并标记事件已处理，推进 next_output_index；若该事件也需checkpoint，保存的游标/已处理前缀必须是**处理完当前事件后的值**。发布失败全局停止，不以未发布文件继续恢复。checkpoint仅完整accepted步边界、MPI请求清空后写 U_n（包含所有持久字段，首版5个）；不保存W、ghost、F、RK中间态和指针/slot。普通输出snapshot与checkpoint共用以下完整提交服务，manifest带 `kind=snapshot|checkpoint`、output_event_id、time/nstep；每个output事件（不限于checkpoint）均发布完整manifest，离线enstrophy只接受已提交manifest及其全部shard。checkpoint事件可用同一份interior shard，kind=checkpoint即同时是该output快照；普通snapshot不自动承诺可重启元数据完整性。每rank先写 `.tmp` shard、关闭flush、计算SHA256；全rank报告成功→rank0写含全部shard路径、尺寸、hash、全局block数和metadata哈希的manifest.tmp→原子rename shards和manifest（manifest最后）；任一步失败不发布manifest。文件系统rename语义不满足时需加完整commit标记并验证；缺manifest一律不是完整输出/有效检查点；snapshot可供离线诊断，但恢复器只接受kind=checkpoint且含完整恢复元数据的manifest。

恢复先核验manifest/schema/hash、字段/单位/EOS/尺寸/NDIM与输入相容，未知schema或缺字段拒绝。配置分为下列两类，不要求允许变更后的整个输入hash与原输入相同：

|类别|合同|
|---|---|
|物理/数值不变量|global_shape、全域bounds、NDIM/active axes、全部边界、problem/version及初值参数、归一化/单位、EOS/gamma、变量顺序/精度、重构/Riemann/积分器/CFL/合法性阈值与retry策略必须相同；level=0固定网格不变|
|可变分解/执行参数白名单|MPI rank数、owner分配、同级 block_nx/block_ny（以及未来活动z尺寸）、Pack分组、设备绑定/执行后端、日志/新输出目录；块每活动轴为整数且 >=g=2、<=global_shape、精确整除总网格，inactive轴=1；块尺寸不改变全域cell数/坐标|
|可变未来日程白名单|可延长t_end（不能缩短）、保留全部原output/checkpoint事件并增加严格晚于checkpoint时刻的新output/checkpoint事件；所有checkpoint仍是新output列表子集；删除/改写原未来事件、增加过去/当前事件均拒绝。不允许通过改变output_dt隐式改写已有事件，改用05的output_times完整显式列表追加|

原运行 `origin_input_sha256` 和原规范配置/输出列表原样保存；每次重启另存 `restart_input_sha256`、规范后的本次配置/差异、parent_checkpoint_manifest_sha256与restart_id，后续checkpoint保留来源链。数值不变量逐字段比较，文件/输入hash仅作溯源，不能将“hash不同”一律拒绝或一律放行。

磁盘旧BlockId只用于源shard索引/审计；用 `global_cell_start + (i,j,k)` 得到每个旧cell的全局整数位置，校验其范围和全域恰好覆盖一次（无重叠/缺口，global_cell_start与level/logical/shape一致）。新合法块划分下按 global cell 交集无插值地读取旧cell到新块；重新生成确定性 level0 拓扑ID `new_id=bx+nbx*(by+nby*bz)`（块坐标从0起），再分owner/Pack/slot。ID在同一拓扑内稳定；改块尺寸属于新topology epoch，禁止把源ID当新ID，显式记录source/new topology hash和ID映射关联。重建 W、ghost、Geometry和ExchangePlan，首次消费者前完成fill；不恢复slot/RK/旧ghost。首版不做AMR层级重划分。

checkpoint保存旧输出列表/已处理前缀、当前t/nstep与事件后的 next_output_index。未改日程时校验 `next_output_index` 正好指向第一个严格晚于t的原事件；改未来列表时先验证旧已处理前缀逐值不变，再按04时间容差在新规范列表上求第一个严格晚于t的事件并保存新index，不能机械套用旧index。checkpoint的当前事件已经处理，不重写；已完成事件仅保留来源记录，重启目录用restart_id区分，不覆盖原输出；保留的未来事件与新事件各处理一次。t_end为最后输出，延长时原t_end仍保留为普通未来事件。

允许案例：相同配置恢复；KHI256 block32从CPU rank1改2/4；KHI256在t=1从block32改16且rank1改2/4；t=1之后添加1.025输出及其checkpoint、t_end从2延长3并保留原0:.05:2事件。拒绝案例：block_nx=30（不整除256）/block=1（<g）/block>256、总网格256→512、gamma变化、MC→其他重构或CFL变化、改变单位/边界/初值、删除1.5原输出、增加t=1或.975事件、checkpoint=1.037但无同刻output。以上均在启动恢复验证阶段拒绝，不运行半个时间步后才发现。T07对允许分解案例和所有拒绝类别分别检查。

## 当前缺口与最迟关闭时间

CMake/HDF5/Kokkos未配、amax CUDA toolkit未定位：Step2首个build任务关闭，构建/运行结论仍未测。A6000主机：该型号验收前；真实双5880按05 T09为Step2完成前mandatory；缺硬件则pending并阻止Step2整体完成。跨节点和国产验证按后续资源逐项关闭，不能被静态源码审查替代。正式许可证在对外分发前决定，不阻塞独立实现的内部编码；若开始直接复用须先核对该文件条款。
