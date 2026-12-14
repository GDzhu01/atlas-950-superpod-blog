# 基于 vLLM Ascend 在 Atlas 950 SuperPoD 上部署 DeepSeek-V4.1-Flash

> 我们在 64 卡 Atlas 950 SuperPoD 配置上，对 vLLM Ascend 运行 DeepSeek-V4.1-Flash 的 Decode 性能进行了实测评估。128K/1K 基准测试覆盖了六个 Batch Size；同时，我们也测试了 Decode 从 DEP8 扩展至 DEP64 的表现，并深入剖析了支撑这些结果背后的框架优化、MegaMoE 算子优化以及硬件架构设计。

## Atlas 950 SuperPoD 上的 Decode 性能

图 1 展示了 Atlas 950 SuperPoD 在 DEP64 配置下的实测 Decode 性能点，每个数据点对应一种单 NPU Batch Size。

![图 1. vLLM Ascend（W4A4 路径）在 128K/1K 负载下的实测结果，以及 DeepInfer 官方数据点作为参考](./fig01-decode-zh.png)

*图 1. vLLM Ascend（W4A4 路径）在 128K/1K 负载下的实测结果，以及 DeepInfer 官方数据点作为参考。*

| 单卡 BS | vLLM Ascend<br>(tok/s/user) | vLLM Ascend<br>(tok/s/NPU) | DeepInfer<br>(tok/s/user) | DeepInfer<br>(tok/s/NPU) |
|---:|---:|---:|---:|---:|
| 8 | 319.88 | 2,559.02 | 332 | 2,660 |
| 16 | 276.31 | 4,420.92 | 295 | 4,730 |
| 32 | 206.40 | 6,604.65 | 213 | 6,810 |
| 64 | 132.96 | 8,509.57 | 131 | 8,390 |
| 128 | 77.84 | 9,964.15 | 71.3 | 9,130 |
| 256 | 43.21 | 11,062.70 | 38.8 | 9,940 |

*注：DeepInfer 数值为从官方 Decode 曲线图 [1] 中读取的近似坐标。*

### 测试配置

本次 DeepSeek-V4.1-Flash Decode 基准测试基于 **vLLM Ascend** 运行，跨 8 个节点共 64 张 NPU，采用 **DEP64** 配置，即 **DP64 + EP64 + TP1**。目标模型包含 384 个路由专家，每个 Rank 额外配置 1 个冗余专家副本，因此每张 NPU 部署 7 个物理专家。128K/1K 负载采用 **131,072 tokens** 的逻辑输入长度（使用 Mock KV）和每请求 **1,024 tokens** 的输出长度。DSpark 每步生成 3 个草稿 token，模拟接受长度（synthetic acceptance length）为 3.25。

六个 Batch Size 均在所有 64 个 Rank 达到目标 Batch Size 且无排队的稳态区间下统计。本文以单 NPU 每秒生成 token 数（output tok/s/NPU）衡量输出吞吐，并将其除以单 NPU Batch Size 得到等效单用户生成速度（tok/s/user）。

## 通过更大的专家并行（Wide EP）扩展 Decode 性能

在**单 NPU 32 并发请求的 128K 输入 Wide EP 基准测试**中，**vLLM Ascend** 的输出吞吐从 DEP8 时的 **3,409.63** 提升至 DEP64 时的 **6,604.65 output tok/s/NPU**（在测试配置范围内提升 **+93.7%**）。同一范围内，平均单步 Decode 耗时从 **30.13 ms 降至 15.80 ms**。全部四种配置均采用强制均衡路由（forced balanced routing）、每 NPU 1 个冗余目标专家，以及 3 个草稿 token、模拟接受长度 3.25 的 DSpark 配置。

![图 2. EP8 至 EP64 的平均 Decode 单步耗时拆解](./fig02-wide-ep-zh.png)

*图 2. EP8 至 EP64 的平均 Decode 单步耗时拆解，柱状图上方标注对应的单 NPU 输出吞吐。*

| 配置 | 总并发 | 单卡专家数 | Engram | 输出吞吐<br>(tok/s/NPU) | 单步耗时<br>(ms) | MegaMoE<br>(ms) |
|---|---:|---:|---|---:|---:|---:|
| DEP8 | 256 | 49 | CPU | 3,409.63 | 30.13 | 18.16 |
| DEP16 | 512 | 25 | HBM | 4,738.41 | 21.46 | 10.45 |
| DEP32 | 1,024 | 13 | HBM | 5,988.60 | 17.32 | 6.69 |
| DEP64 | 2,048 | 7 | HBM | 6,604.65 | 15.80 | 5.06 |

### 更大 EP 的耗时收益来自哪里

更大的 EP 通信组将目标模型的 384 个路由专家切分到更多设备上。在每张 NPU 保留 1 个冗余专家的前提下，本地专家数从 **EP8 时的 49 个**依次降至 **EP16 的 25 个**、**EP32 的 13 个**以及 **EP64 的 7 个**；目标模型 MegaMoE 的单步耗时随之从 **18.16 ms** 降至 **5.06 ms**。

EP8 配置下 Engram 采用 CPU offload，而从 EP16 到 EP64，Engram 均常驻 HBM。在这三组 HBM 配置中，EP64 相比 EP16 的单 NPU 吞吐高出 **39.4%**，平均单步耗时缩短 **5.66 ms**。其中目标模型 MegaMoE 耗时减少 **5.39 ms**，占净单步耗时降幅的约 **95%**；目标模型其余部分的耗时则基本稳定在 8 ms 左右（**EP16 为 8.17 ms**，**EP64 为 8.22 ms**）。

### DEP64 带来了什么

从 DEP32 扩展到 DEP64，在相同单 NPU Batch Size 下，系统总并发请求数翻倍（从 **1,024 增至 2,048**），单 NPU 输出吞吐提升 **10.29%**，平均单步耗时从 **17.32 ms 降至 15.80 ms**。相比 EP16 到 EP32 观测到的 **26.4%** 增幅，这一阶段的边际吞吐增益有所收窄。到 EP64 时，目标模型 MegaMoE 耗时已降至 **5.06 ms/step**，而目标模型其余部分占 **8.22 ms/step**，进一步压缩 MoE 在整个 Decode 单步中可撬动的优化空间变小。

## 面向 Decode 的框架优化

### 降低 Attention 元数据开销

我们按 Batch 仅计算一次请求边界与逻辑窗口位置，并在多个 KV Cache Group 之间共享。对于兼容的 Cache Group，我们将原本一连串零碎小算子替换为两个批量融合 Kernel——一个负责 Slot Mapping，另一个负责滑动窗口索引（sliding-window indices）；同时在同一计算图 shape 的多次重放之间，直接复用预分配缓冲区的内存视图。

这些元数据优化显著降低了 Host 侧停顿，在**每 DP Rank 8 个请求**的场景下将 Decode 单步耗时中位数缩短了 **20%**，在高吞吐场景下单步节省超过 **400 µs**。

此外，我们还将 Indexer 元数据准备过程捕获到 Decode 计算图内的独立流（stream）中：一旦 Batch 输入就绪即启动执行，与主流上靠前的模型层并行执行；当后续前向传播中 Indexer 需要使用这些结果时，再通过图内依赖完成流同步。

![图 3. 兼容的 KV Cache Group 共享元数据并合并为两个批量 Kernel](./fig03-attention-metadata.png)

*图 3. 兼容的 KV Cache Group 共享元数据并合并为两个批量 Kernel；Indexer 元数据准备与靠前的模型层并行执行，并在 Indexer 使用结果前通过图依赖完成同步。*

### CPU 线程绑核助力 Wide-EP Decode

Decode 单步越短，Host 侧准备并下发下一个 Batch 的时间窗口就越紧张。在 Wide EP 场景下，只要任意一个 Rank 下发滞后，其他 Rank 就会在下一轮专家通信处被迫等待。为此，我们将每个 Rank 的 EngineCore 和 Worker 绑定到其对应 NPU 本地 NUMA 节点上的专属 CPU 资源池。将这些线程限定在同一资源池内，既能避免跨核迁移、降低算子下发抖动，也能通过为每个 Rank 分配独立资源池，减少单机内多 Rank 之间的 CPU 争抢。

在单个 Rank 内部，我们进一步将调度与算子下发同运行时维护（housekeeping）线程隔离开来。在小 Batch 典型配置下，EngineCore 与 Worker 共享 **5 个逻辑 CPU**，专门负责请求调度、Batch 准备与算子下发；而 Worker 的 ACL、资源释放（release）以及运行时回收（runtime recycle）线程则分别绑定在该资源池之外的独立逻辑 CPU 上。

![图 4. 每个 Rank 拥有独立的 CPU 资源池](./fig04-cpu-affinity.png)

*图 4. 每个 Rank 拥有独立的 CPU 资源池。局部放大视图展示了小 Batch 场景的绑核布局：EngineCore 与 Worker 共享 5 个逻辑 CPU，另有 3 个逻辑 CPU 专用于运行时维护线程。*

### Attention 输出投影的细粒度 TP

纯 DP Decode 会在每个 Rank 上完整复制 Attention 输出投影权重。vLLM Ascend 支持在 DP 子组内对该投影进行切分，同时保持各 Rank 对自身请求的归属不变。对于两阶段 DSA 输出投影，`wo_a` 按 Attention 输出分组切分，`wo_b` 按对应的输入通道切分，从而减少单张 NPU 需要存储和读取的投影权重体积 [2]。

执行时，先通过一次 **All-to-All** 将各组激活发送到持有对应权重分片的 Rank；每个 Rank 用本地 `wo_a` 和 `wo_b` 分片对子组内所有 Rank 的 token 完成计算；随后通过 **Reduce-Scatter** 对局部投影结果求和，并将每个 token 的完整输出返回给原始 Rank。DSA 路径采用按 Decode 计算图尺寸预分配的固定容量交换缓冲区。

![图 5. DSA 输出投影的细粒度 TP](./fig05-oproj-tp.png)

*图 5. 每个 Rank 为两个 Batch 计算其分配到的 Attention 输出分组投影，再收回属于自身 token 的完整投影结果。*

### LM Head 的细粒度 TP

LM Head 负责将最终隐状态映射为词表 Logits。vLLM Ascend 支持在 DP 子组内沿**词表维度**切分 LM Head 权重，使每个 Rank 仅存储和读取自身负责的词表分片。Runner 会先将隐状态行填充（pad）至固定容量，通过 **All-Gather** 在子组内共享；随后各 Rank 通过本地 GEMM 计算汇聚后的隐状态在自身词表分片上的 Logits；最后通过 **All-to-All** 将 Logits 分片返回给各自请求的归属 Rank，由其拼装完整词表 Logits 并完成采样 [3]。

该切分通过 `finegrained_tp_config.lmhead_tensor_parallel_size` 配置。LM Head 细粒度 TP 同时支持 Eager 与图模式执行，适用于独立 MoE 服务与 PD 分离 Decode，也可与标准 TP 组合使用——组合模式下，最后再执行一次 TP All-Gather 即可为每个归属 Rank 补齐完整词表。

![图 6. LM Head 的细粒度 TP](./fig06-lmhead-tp.png)

*图 6. 本示例对应标准 TP=1。每个 Rank 用本地词表分片计算两个 Batch 的对应 Logits，并收回属于自身请求的完整词表 Logits。*

## 深入底层 · 基于 W4A4 优化 MegaMoE

Wide EP 扩展测试清楚地说明了优化 MegaMoE 的价值：即便扩展到 EP64，在单 NPU 32 并发请求下，目标模型 MegaMoE 仍占 15.80 ms 平均单步耗时的 5.06 ms。我们针对路由专家路径上的三个关键环节进行了优化：从 MegaMHC 到 Dispatch 的衔接、两次专家矩阵乘之间的激活处理，以及专家输出返回至 token 归属 Rank 的通信与归约过程。

### MegaMHC 到路由专家的直接衔接

MegaMHC 将归一化后的激活量化为两路输出。面向路由专家分支，它直接把紧凑打包的 MXFP4 E2M1 激活值与缩放因子（scales）写入 MegaMoE 通信缓冲区。Dispatch 直接从源 Rank 拉取该量化表示，Gate/Up 分组矩阵乘（GMM1）则在 Cube 核（AIC）上以打包 W4 权重及对应缩放因子执行 FP4 × FP4 计算。

共享专家则在源 Rank 本地运行，使用 MXFP8 激活与独立的一组缩放因子。这样既保留了共享专家的 A8W8 精度路径，又让路由专家得以全面切换到 W4A4。

### 融合 GMM1 与 GMM2 之间的计算

路由分支的后处理（epilogue）在 Vector 核（AIV）上完成融合执行：依次施加 SwiGLU 激活、乘以路由权重，并将结果重新量化为 MXFP4。随后的 Down 投影（GMM2）直接读取并计算打包后的 FP4 数值与 E8M0 缩放因子，使两次路由专家矩阵乘均运行在 FP4 × FP4 路径上。最终，Combine 将路由专家输出返回到 token 原本所在的 Rank，并与本地共享专家的输出相加。

![图 7. 融合后的 MegaMoE 路由专家与共享专家数据通路](./fig07-megamoe-fused.png)

*图 7. MegaMHC 为路由分支写出 MXFP4，为本地共享分支写出 MXFP8；路由后处理直接打包生成 GMM2 输入，最终由 Combine 返回结果。*

### 基于 URMA 直接返回专家输出

**URMA（Unified Remote Memory Access，统一远程内存访问）**可在 UnifiedBus 之上提供远程内存访问能力 [4]。在 MegaMoE Combine 阶段，专家所在 Rank 直接从全局内存读取已完成的 GMM2 输出分块（tile），绕过发送端的 Unified Buffer 中转拷贝，直接写入 token 归属 Rank 的接收缓冲区。每个 tile 计算完成即立刻提交发送，使通信与后续 tile 的计算得以重叠；算子内部统一负责完成检测与缓冲区复用。

### Data-as-Flag 完成检测

接收端 Rank 会预先用保留的 **BF16 哨兵值（sentinel）**初始化每个接收槽位。当 URMA 写入的数据到达时，数据本身会直接覆写该哨兵值。Vector 核在单次遍历接收数据的过程中，同时完成就绪检测与已到达专家输出的累加；一旦某个 token 选中的全部专家结果均已返回，即提交该 token 的路由结果，并叠加本地共享专家输出。快路径通过双缓冲接收槽位最多可同时跟踪 16 个候选 token，从而允许部分路由尚未到达的 token 等待，而其他已就绪的 token 率先完成提交。

![图 8. MegaMoE Combine 流程](./fig08-megamoe-urma.png)

*图 8. 每个完成的专家输出 tile 直接写入目标槽位；在 token 归属 Rank 上，Data-as-Flag 同步检测到达状态并在 token 就绪后完成专家输出归约。*

### 同输入规模下的 EP64 算子实测

EP64 算子基准测试以相同单 Rank Batch Size 下的 W4A8 路径作为基线。实测 MegaMoE 加速比从 **Batch 128 时的 1.065×** 提升至 **Batch 1,024 时的 1.276×**。

![图 9. 同输入规模下 MegaMoE W4A4 相对 W4A8 基线的算子加速比](./fig09-megamoe-zh.png)

*图 9. 同输入规模下 MegaMoE W4A4 相对 W4A8 基线（虚线）的算子加速比。*

## 走进 Atlas 950 SuperPoD

Atlas 950 SuperPoD 采用 Ascend 950DT NPU、Kunpeng 950 宿主机处理器以及华为 UnifiedBus 互联架构。根据华为公开规格，**单个计算柜包含 64 张 Ascend 950DT NPU 与 16 颗宿主机 CPU** [5][6]。

### Ascend 950DT 的计算与显存

| 公开规格项 | 64 NPU 计算柜 |
|---|---:|
| Ascend 950DT NPU 数量 | 64 |
| HBM 容量 | 单 NPU 96 GB（单柜 64 × 96 GB） |
| HBM 峰值带宽 | 单 NPU 4.0 TB/s |
| FP16 / BF16 理论峰值算力 | 单柜 31.1 PFLOPS |
| MXFP8 / HiF8 理论峰值算力 | 单柜 58.8 PFLOPS |
| MXFP4 理论峰值算力 | 单柜 114.1 PFLOPS |

华为以机柜维度公布峰值算力；将单柜 FP16/BF16 算力均分至 64 张 NPU，约合**单 NPU 486 TFLOPS** [6]。

第三代达芬奇（Da Vinci）AI Core 将擅长矩阵运算的 Cube 核与擅长激活、缩放、量化等计算的 Vector 核紧耦合在一起。直接数据交互与片上共享内存使两类核心能够以更少的数据搬运传递中间结果。Cube 核原生支持 MXFP8 与 MXFP4：在前述 MegaMoE 路径中，Cube 核执行两次专家矩阵乘，Vector 核执行融合的 SwiGLU、路由加权与重量化后处理，打包后的 MXFP4 结果直接送入第二次矩阵乘。

### 64 NPU 计算柜内的 UnifiedBus 拓扑

每个 Ascend 950DT NPU 通过 I/O Die 对外提供共 15 条 112 GB/s 带宽链路用于 NPU 之间高速互联，**单 NPU UnifiedBus 双向带宽最高可达 1.68 TB/s**。在单个 64 NPU 计算柜内，**单刀片上的 8 张 NPU 采用直连全互联（Full-mesh）**，任意 NPU 可直达其余 7 张对等 NPU；**跨 8 块刀片则通过 Clos 交换网络互联**（图 10）[6]。

![图 10. Atlas 950 SuperPoD 机柜级架构与 UnifiedBus 拓扑示意图](./fig10-hardware-zh.png)

*图 10. Atlas 950 SuperPoD 机柜级架构与 UnifiedBus 拓扑示意图。*

更大的 EP 规模会同时改变专家部署方式与通信模式。在 EP64 下，每个 Rank 承载 **7 个物理专家**，路由激活会被分发（Dispatch）到持有目标专家的 Rank；完成专家矩阵乘后，Combine 再将输出返回至原始 Rank。机柜内互联网络为这类流量同时提供了直连与交换路径。EP64 的实测表现体现了 Dispatch 与 Combine 通信开销和每 Rank 专家数减少带来的计算收益之间的综合平衡。

## 展望

感谢 DeepSeek 团队开源并分享 DeepSeek-V4.1-Flash 模型及其优化算子，为本文工作奠定了基础；同时感谢其发布 DeepInfer 并公布相关性能数据，为我们提供了极具价值的学习与对比参考。

下一步，我们将针对不同负载，在算子、调度等系统层面进一步优化性能。

---

## 参考链接

1. DeepInfer 官方 Decode 性能曲线图：`https://github.com/deepseek-ai/DeepInfer/blob/main/doc/images/decode_pareto_ascend.png`
2. vLLM Ascend Fine-Grained TP 指南：`https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/Fine_grained_TP.html#working-principle`
3. vLLM Ascend LM Head 实现：`https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/vocab_parallel_embedding.py`
4. openEuler URMA 技术特性文档：`https://docs.openeuler.org/en/docs/24.03_LTS_SP3/server/releasenotes/key_features.html`
5. 华为 Atlas 950 SuperPoD 发布公告：`https://www.huawei.com/en/news/2026/3/mwc-superpod-ai`
6. Atlas 950 SuperPoD 产品规格：`https://www.hiascend.com/en-sg/hardware/cluster`
