# DeepInfer 均衡、缓存与投机验证

这是对 DeepInfer 的分析。网关和路由大多只有描述和部分数据，EPLB 开源；下面仍按原文保留判断，段落后补公开材料里的核对。

## 均衡策略

DeepInfer 路由包含 entrypoint 做网关，对 prefill、decode、vision encoder 都有独立的 balance 策略（dplb），内部还有 EPLB 策略。目前这部分只有 EPLB 部分开源，网关和路由部分只有描述和部分数据（但是还是很有参考意义）。EPD 分离目前是集群常用方法，在此之上 DS 还做了个 3FS 的外挂 KV cache 存储系统。

3FS（Fire-Flyer File System）是 DeepSeek 开源的高性能分布式文件系统，主要服务于 AI 训练和推理。它把多台存储服务器上的 SSD，通过高速 RDMA 网络组织成一个共享存储系统。[GitHub](https://github.com/deepseek-ai/3FS)

你可以把它理解成：整个计算集群共同使用的一块大型高速「共享硬盘」。

它主要提供这些能力：

- 大容量：汇集多台机器的 SSD 空间。
- 高吞吐：大量计算节点可以并行读取和写入。
- 统一访问：计算节点可以访问同一套文件和目录。
- 可靠存储：由系统处理数据一致性和存储节点故障。

它可以保存训练数据、模型 checkpoint，以及推理产生的 KV Cache。放到刚才的 DeepInfer 场景中，3FS 就是外部 KV Cache 的底层存储：KV Cache 服务负责判断命中了哪些前缀，3FS 负责把对应数据存好、读出来。

- 3FS 系统中每台机器有 20 块 30.73 TB SSD，单台接近 600 TB；要求读 40 GB/s，写 5 GB/s。
- 按 PCIe 4.0 时代估算，20 块理论上读能到 150 GB/s、写 82 GB/s。
- KV cache 所有用户的存储，SSD 一直接收较高的读写流量。

补充：部署问答把存储服务器写成同样的 20 × 30.73 TB，并要求单机至少读 40 GB/s、写 5 GB/s，容量至少能留 24 小时数据。3FS 上用 10+2 纠删码，一组 11 个存储节点，读到任意 10 份就能还原 [9]。开源 3FS 的设计目标里明确包含推理 KV Cache [10]。PCIe 4.0 的 150 / 82 GB/s 是按盘口理论带宽加总的估算。

## Prefill

Prefill 是 compute bound，使用小 EP。Decode 用 Wide-EP，没开 TP（TP 用峰值吞吐换延迟，延迟卡点时可以不开）。文档说不开 CP，实际代码里 `world = dp × cp`。对于 PP，V4.1 跨层共用 KV cache，模型训成每一层都不一样，天生也对 PP 不友好（虽然也能用就是了）。

从结果看，Prefill 只要能用满本卡算力，EP4 扩到 EP8 不改善总吞吐。实际开的 EP4，decode 给的 EP64。

补充：问答写的是 Prefill 用 EP2–8 / DP2–8，取 HBM 装得下的最小规模；Decode 用 EP64–128 / DP64–128；VE 单卡即可；TP 和 CP 目前不用 [9]。开源引擎参数里确实有 `cp_size`，调度按 `cp_align = cp_size * 2` 对齐 [11]。文档「不用 CP」和代码保留 CP 开关，可以同时成立：生产默认不开，代码路径还在。

Prefill 侧不做 cache aware，因为已经有了前缀的全局池化，不用一直追着一张卡发送。那 Prefill load balance 这部分就只用考虑请求的压力——指标应该是要计算的 token 长度，即 worker 上请求的 total tokens − hit tokens = compute tokens 作为指标。那么按照这个思路，前缀命中不在 Prefill Load Balancer 里做。Entrypoint 对 kvcache-store 做哈希链前缀匹配，知道需要计算的 token 长度，再给 prefill load balancer 下发。任意 prefill 机器都能命中任意前缀，DP 组之间按剩余算力配额拉活。组内把请求交给当前配额负载最低的 rank。

单 GPU 上的二次成本模型 $\mathrm{cost}(q, c)$ 里，$q$ 是这一步 prefill 要新算的 token 数，$c$ 是已经算过的前缀长度，chunk 大小是拿这个已知命中长度去解还剩多少时间预算。这个模型可以由离线 profiling 构建。（这里个人认为很有价值，之前也发现这个部分非常重要，在特定场景需要对推理后端能力建模以精细化请求调度。）

在这个能力的基础上能够做到按时间预算组 batch，不固定 chunk size，调度队列 FIFO，不带有优先级，一个 batch 能放入就放入，放不进去就切 chunk。但是实际查阅代码并不是按照时间预算，实际实现为 tokens 长度，限制主要在 `max-num-batched-tokens` 和 `max-num-seq`。

基于配置项：

- `--max-num-batched-tokens`：每步 batch 的 token 总预算（如 examples 里 32768）→ 决定 chunk 上限
- `--chunked_prefill=True`（`arg_utils.py:42`）：允许把单请求切多步；False 则 prompt 必须一步装下（截断到 `max_num_batched_tokens`）
- `--cp N`：chunk 必须取整到 $2N$ 倍数

对于一个请求：

1. 取初始长度：`seqlen_q` = prompt 总长度 − 已计算/已缓存的 token 数。
2. batch 剩余预算：如果放不下，就把 `seqlen_q` 截到剩余预算。`cp_size > 1` 时，计算可用预算要按 $2 \times cp_size$ 向下取整；这不要求最终的 `seqlen_q` 一定是该数的倍数。
3. checkpoint 限制：如果本次切片会跨过下一个 `chunk_checkpoint`，就先截在该 checkpoint。
4. 避开图片内部：如果当前切点落在图片 token 中间，尝试扩到整张图之后；扩完超出 batch 预算时，就退到整张图之前，把图片留给下一 chunk。
5. 决定能否调度：若切片比请求剩余 prompt 短，而 `chunked_prefill=False`，本轮不调度该请求；若最终 `seqlen_q < max(lookahead_tokens, 1)`，也不调度。
6. 计入 batch：通过检查后，才把它加入本轮。`cp_size > 1` 时，batch 已用预算按 $2 \times cp_size$ 向上取整计入；请求实际计算的仍是 `seqlen_q` 个 token。

相关配置就三个：

- `--max-num-batched-tokens`：每步 batch 的 token 总预算（如 examples 里 32768）→ 决定 chunk 上限
- `--chunked_prefill=True`（`arg_utils.py:42`）：允许把单请求切多步；False 则 prompt 必须一步装下（截断到 `max_num_batched_tokens`）
- `--cp N`：chunk 必须取整到 $2N$ 倍数

补充：问答描述的是生产调度。每步有纳秒级时间预算 `compute_quota_limit`，用拟合的二次模型 $\mathrm{cost}(q, c)$ 反解 $q$，同时不超过 32768 token 预算，预算再经 DP 组内 AllReduce MIN 收紧 [9]。开源仓库的 `csrc/engine/scheduler.hpp` 按 token 预算切 chunk，能对上原文第 1–6 步：剩余预算按 `cp_align` 向下取整，计入时向上取整，checkpoint 和图片边界会改切点 [11]。`compute_quota_limit` 和二次求解没有出现在这份开源代码里。读文档时把「时间预算」当成生产描述，把「token 预算」当成当前开源实现。原文里 `arg_utils.py:42` 的行号以当时查阅的版本为准。

还有比较工程化的是 Prefill 按上下文长度分 4 个桶：$<16\mathrm{K}$、$16$–$64\mathrm{K}$、$64$–$256\mathrm{K}$、$\ge 256\mathrm{K}$。分桶的原因：

1. attention 和上下文长度不是线性关系，同样 1K token，500K 上下文的比 10K 的慢；不同长度下 attention 和 MoE 的比例不同。
2. 所有机器共享 3FS，上下文增长时请求在桶之间迁移，不降低命中率。
3. 引擎也会按负载在桶之间迁移（都是 prefill worker），每个桶有自己的单 batch 算力配额上限。

引擎按算力配额主动领取请求，各档的 Prefill engine 数量动态调整。跨 DP 组，engine 按剩余算力配额领取请求；组内再将请求分给当前配额负载最低的 DP rank。引擎按照待处理的请求和自己剩余的预算拉取 request（引擎使用消息队列主动拉取？这和之前路由主动下发就有很大区别了，都是我的猜测。）

补充：问答确认 Prefill 是拉、Decode 是推。Prefill engine 用当前步剩余时间决定何时拉新请求，把取请求和准备与当前步计算重叠；Decode 请求一旦排上就留在该引擎直到生成结束，所以由 Decode Load Balancer 按全局的请求数和 KV 总长来派发 [9]。

## Decode

Decode 是 memory bound，EP 用通信换带宽，每卡留出更多显存，撑更大的 batch、放更多冗余专家。

Decode load balancer 同时看两种负载。一个 rank 上的请求数影响每步处理的 batch 大小；这些请求的 KV 总长度影响 attention 和 KV 读取压力。只按请求数选，可能把长上下文堆到一起；只按 KV 长度选，又可能让某张卡承担过多并发。DeepInfer 文档说借鉴 DualPath 的组内算法。

对于本轮可能分配的待处理请求集合 $R$：

结果就是偏差可接受时优先平衡请求数；偏差过大时优先照顾 KV 负载。短请求去高 KV 卡、长请求去低 KV 卡。（不过具体实现还没公开，只能通过 DualPath 去管中窥豹。）

补充：DualPath 组内算法先算阈值

$$
Z = 1.05 \times \frac{\sum_{r \in R} \mathrm{len}_r + \sum_{e \in E} \mathrm{tok}_e}{|E|}
$$

在剩余 HBM 够用的引擎里，若存在 $\mathrm{tok}_e + \mathrm{len}(r) \le Z$ 的引擎，就在其中选请求数最少的；否则选 token 数最少的，避免 HBM 被打满 [12]。短请求几乎处处都落在 $Z$ 以内，于是由请求数决定，容易补到「并发低但 KV 长」的卡；长请求只装得进 KV 较短的卡，装不进时再按 token 数选。问答里的启发式和这条规则一致 [9]。

## Encoder

Encoder 单卡部署，卡的形态都可以跟 prefill 和 decode 不一致，按照最小负载分发即可。

补充：问答写的是按机器粒度路由。Prefill 机器随机选一台「每 GPU 一个 vision encoder」的机器，再把图片交给该机上当前 image patch 数最少的 GPU。patch 数由 $(width / patch\_size) \times (height / patch\_size)$ 直接算出 [9]。

## EPLB

EPLB 的核心是降低每一步负载最高的那张卡的负载。在 worker 数量和专家槽位固定的条件下，EPLB 通过调整专家分布，使观测窗口内各步最大负载的总和尽可能小，从而减少其他卡的等待时间，提升整体执行效率。

在 DeepSeek 的实现中，以冗余专家配合重排实现了在线 EPLB：

- 重排：按观测到的专家负载重新分配到各卡，不增加显存。分静态（启动时指定）和动态（在线）。
- 冗余：一个专家的权重 copy 后放在多张卡上，decode 时会多读权重。冗余越多收益越小，需要 trade off。

Prefill 每卡冗余 4 个专家，窗口 100 步，每 1000 步重排一次。中间 900 步的统计会被覆盖，只看最近 100 步。

Decode 每卡冗余 1 个专家，窗口 1000 步，每 10000 步重排一次。

重排时同步搬权重：同一个 NVLink 域内走 NVLink，跨域走 NCCL 的 `batch_isend_irecv` 点对点。重排频率对 P 和 D 都大约十分钟一次。

补充：问答的 Prefill / Decode 窗口和重排间隔与上文一致，并给出实测 `moe_lb`（最慢 rank / 平均）Prefill 1.074（EP4DP4）/ 1.045（EP2DP2），Decode 1.090。冗余数会向上取整，使专家总数能被 `ep_size` 整除；EP64 时每卡大约 7 个专家，不含共享专家 [9]。开源算法在 [deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB)：小 EP 可用分层放置，大 EP 用全局放置 [13]。

### 1. 在线统计：记录最近 $N$ 步的专家负载

EPLB 的在线统计记录每个专家在每一步收到了多少 token，保留最近 $N$ 步的记录，供 EPLB 调整专家分布。

流程：MoE 分发并计数 → 写入本卡 $N$ 步环形窗口 → 满足重排条件时跨卡汇总 → 调整专家布局。

- 分发时计数。普通 MoE 路径把 `expert_count` 传给 DeepEP dispatch；Mega MoE 路径也把同一个计数张量传给对应算子。
- 每卡保存历史。`expert_count` 按层记录本卡各物理专家槽位收到的 token 数，包括冗余副本。参与重排统计的步骤会把本步计数复制到本卡的环形窗口，覆盖最旧记录；完成重排更新和独立的负载监控统计后，再清零当前计数器。窗口大小 $N$ 可配置，源码默认 100。
- 触发重排时跨卡汇总。先按当前映射，将本卡各物理副本的历史计数归并到对应的逻辑专家；再对 EP 组执行 all_reduce，得到各逻辑专家最近 $N$ 步的全组负载，供副本分配和 GPU 放置使用。

### 2. 冗余副本：冗余给最热专家

- 估算每份副本的负载。根据「专家收到的 token 数 ÷ 副本数」估算每个专家的负载（包括副本）。
- 逐个尝试增加副本。对窗口中的每一步，先找出当前负载最高的专家。假设给它增加一份副本，重新计算这一步的最大副本负载，并更新「副本给该专家」这一候选方案的评分。
- 确定冗余专家。沿 step 维度汇总 values，选择总分最低的专家，得到 `redundancy_indices`。随后更新该专家的副本数和物理槽位映射，循环评估下一份冗余副本，直到冗余专家额外名额用完。
- 专家按负载装箱。热专家副本和冷专家组合放在一张卡上。

### 3. 运行时选择副本：按本地规则分散 token

选中专家后，从该专家的多个副本中选择一个（$K = i \bmod c$）。

其中，$c$ 是专家的副本数，$i$ 是 token 在来源 GPU 当前批次中的序号，rank 是来源 GPU 的 EP rank。

例如，专家有两个副本，在一个 batch 中有 4 个 0 号位置的 token 都选中了它，那么 GPU 0、2 选择副本 0，GPU 1、3 选择副本 1。加入 rank 偏移，可以打乱让分发尽可能到专家所有副本。

补充：例子用了 rank，公式只写了 $i \bmod c$。按例子，实际选择是

$$
K = (i + \mathrm{rank}) \bmod c
$$

$i=0$、$c=2$ 时，rank 0、2 得到 0，rank 1、3 得到 1。

### 测试 EPLB（from vllm project share）

端到端快约 2%，收益几乎全来自重排（DeepInfer EPLB ablation: EP8 · 2×4 GB300 · SWE-smith prompts · c512）。

重排后的单步加速：

- prefill step：+4.1% / +5.3% / +5.9% / +5.8%（对应各配置）
- decode step：−1.0% / +2.4% / +2.6% / +2.2% / +1.2%

负载均衡度（`moe_lb` = 最忙 rank / 平均）：1.489 → 1.494 → 1.255 → 1.203 → 1.187 → 1.176（1.0 = 完全均衡）

测试中每 800 步重排一次（200 步窗口），每次停顿约 1s。消融实验仅冗余不重排没有收益（端到端重排 1.8%，冗余 0%），重排 prefill 收益大于 decode（端到端 5% 和 2%）。

## SWA bounded replay

### 存储系统

V4.1 的两种 KV 分开存：

| | Block KV (CSA) | SWA KV |
|--|----------------|--------|
| 内容 | top-k + 压缩后的 KV | 最近 128 个 token 的滑动窗口 |
| 显存分配 | 按 128 个 token（压缩前）分页，每个请求一张 block table | 每个请求一个固定槽位（StateBlock） |
| 持久化 | 3FS | 本机内存，只在 128 的整数倍位置存快照 |
| 跨机命中 | 任何机器直接读 | Entrypoint 记录快照在哪台机器，走 400G VLAN 拉回来 |

KV block 换入 GPU 时有四种搬法，区别在固定开销和会不会影响前向调度：

1. Copy engine 逐个拷贝：每块调一次 `cudaMemcpyAsync`，每次是一个独立的 DMA 操作，不占 SM。
2. Copy engine 批量拷贝：`cudaMemcpyBatchAsync`（CUDA 12.8 之后），一次调用交一批拷贝给 copy engine，不占 SM，但 batch 大小要控制，CPU 提交也有开销。
3. SM gather：写个 kernel 用 SM 直接读 host 内存写到显存，要占 SM，而且和前向 kernel 在同一个 GPU 队列里。
4. GDR：网卡做 RDMA write，从 shm 直接写到显存，不占 SM，换入线程也不调 CUDA API。

DeepSeek 选的是 GDR。主要原因是 64K token 对应 512 个 block；每层合计约 11.1 MiB，但是 block 是分散的 512 段，每段都要找到各自的源地址和目标地址，在 CUDA copy engine 上效果不好，因此生产换入路径采用 GDR，让 RDMA 网卡搬运，以避免占用 SM 并充分利用 PCIe 带宽。（不过这里没开源，不知道具体实现。）

命中长度看 block KV，SWA 快照缺失时重算最后 128 个 token。

[看看这个](https://vllm.ai/blog-assets/interactive_pages/dsv41-swa-replay.html)

- 先查 block KV，得到 $L_1$：128 的倍数，最多到 $L - 134$，公开示例把实际保留尾段设为 140。
- 重算只为重建 SWA，block KV 复用、不覆盖。
- 重算时注意力窗口截断在这 128 个 token 内（bounded replay），得到的是近似的 SWA。
- SWA 丢了代价是常数，和上下文多长无关。

Encoder SWA KV 不放入长期缓存，放进分布式 host 内存池；每台机器拿出约 10% host DRAM，TTL 只有分钟级。Encoder 的 global KV 命中而 SWA 失效时，走 bounded replay。Decoder SWA KV 从 prompt 尾部 128 窗口重建，供后续 decode 使用，不用于前缀持久缓存。

补充：问答把命中规则写死了。先查 block KV 得到 $L_1$，再查 $[L_1-128, L_1]$ 里有没有 SWA；有则命中 $L_1$，没有则退到 $L_1-128$。输入长度 $L$ 的最大命中不超过 $L-134$（128 窗口 + 6 token 投机回溯）[9]。从位置 $s$ 重放时，位置 $i$ 的 query 只看 $\max(s, i-127)$ 到 $i$，所以重建出来的 SWA 是近似的。Decoder 侧每个 prefill 只在 decoder 层重算 prompt 最后 128 个 token，结果只给 decode 用，不进前缀缓存 [9]。vLLM 的交互页把同一件事画成：前缀命中恢复的是 global KV，SWA KV 要另建；`--swa-bounded-replay` 对 DeepSeek-V4.1 默认打开 [14]。

## DSpark 置信度变长验证

DSpark 按接受率决定每个请求验证几个 token：

- Confidence head 预测每个 draft token 的接受率
- 大 batch 下固定投 5 个去验证代价高
- 按接受率和离线 profile 的吞吐曲线，动态决定每个请求验证几个
- 每步验证的 token 数从 5 降到 3.2–4.4，平均接受长度基本不变（3.29 vs 3.20）

第一级：确定验证 token 数量（`total_q`）。

因为 decode 在 replay 时，耗时是阶梯分布，因此需要尽可能凑满一步的 token 数量。按照前一步的信息把所有请求的所有 draft 位按期望收益从高到低排队，先每个 request 保底 1 个 token 的基础上逐个往 batch 里加 draft 的验证 token，每加一个都算一次「当前总期望收益 ÷ 当前预测耗时」，取吞吐最高的点停止。这里收益曲线是有高点的，因此可以有效排除低收益的 token。

第二级：`total_q` 定了，怎么分给每个请求。

使用前一步的信息把 (请求, 位置) 按置信度全局排序，前 $\mathrm{total\_q} - \mathrm{num\_seqs}$ 名入选，每个请求验证长度 = 1 + draft 中高置信度的 tokens。

效果就是：置信度高的请求验 5 个，置信度普遍低的请求只验 2–3 个。

补充：DSpark 论文把这件事写成 confidence head 加硬件感知的前缀调度。每个 draft 位置给出条件接受概率，前缀存活概率是这些概率的连乘；调度按期望接受 token 数除以该步耗时，选择验证长度 [15]。问答给出的生产数字与原文一致：验证长度 5.00 → 3.2–4.4，平均接受长度 3.29 vs 3.20；在约每 rank 60 条并发的工作点上，相对固定验证 5 个，吞吐大约 +4–7% [9]。异步调度时，CPU 只定总预算，每个请求验几个由 GPU 上的 kernel 按当前置信度重算 [9]。

回到 [现场笔记目录](README.md)。

## 参考文献

[9] DeepSeek. DeepSeek V4.1 Flash Inference Deployment Q&A. https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md

[10] DeepSeek. Fire-Flyer File System (3FS). https://github.com/deepseek-ai/3FS

[11] DeepSeek. DeepInfer scheduler. https://github.com/deepseek-ai/DeepInfer/blob/main/csrc/engine/scheduler.hpp

[12] DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference. arXiv:2602.21548. https://arxiv.org/abs/2602.21548

[13] DeepSeek. Expert Parallelism Load Balancer (EPLB). https://github.com/deepseek-ai/EPLB

[14] vLLM. Rebuilding the SWA KV after a prefix hit. https://vllm.ai/blog-assets/interactive_pages/dsv41-swa-replay.html

[15] DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation. arXiv:2607.05147. https://arxiv.org/abs/2607.05147
