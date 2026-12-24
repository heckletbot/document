# 推理优化现场

推理优化按五步走：

| 阶段 | 核心问题 | 主要产物 |
|------|----------|----------|
| 场景建模 | 优化什么场景、服务什么目标？ | 模型、硬件、负载、SLO、部署方式 |
| 建立基线 | 当前性能到底怎么样？ | 可复现配置与性能基线 |
| 分层诊断 | 时间消耗在哪里，为什么慢？ | 瓶颈位置、Bound 类型和证据 |
| 单点优化 | 哪个改动最可能解决当前瓶颈？ | 可证伪假设与最小改动 |
| 回归验证 | 改动是否真的有效且无副作用？ | 保留、回退或进入下一轮 |

前两点比较好理解。场景建模主要是跟需求侧对齐，明白模型结构（Dense/MoE、开源精度、需要的上下文）、硬件、客户的 SLO 需求、部署形态（PD / 混部）。建立基线需要产出 profiling、基线性能、基线精度。

这五步和 [系统分析](../README.md) 的定场景 → 基线 → 路径 → Bound → 杠杆是同一条线。下面按现场会碰到的诊断面展开。

## 分层诊断

### 端到端请求分析

主要是做打点看每个阶段的时间，比如 3.5 之前对 TTFT 的分析。

**API Server 层**

- `api_request`：API 请求入口（收到 Chat Completion 请求）
- `id_mapped_from_<raw_id>`：请求 ID 映射（raw UUID → chatcmpl-xxx）
- `render_chat`：渲染聊天请求（参数校验 + 触发多模态渲染）
- `tokenization` / `tokenization_async`：文本分词（Prompt → Token IDs，同步/异步）
- `api_server_dispatch`：API Server → Engine 边界（API 层处理结束，转交引擎）
- `first_token_api_yield`：API 层首次 yield Token（返回调用方）

**多模态数据加载**

- `http_download` / `http_download_async`：HTTP 下载图片（同步/异步）
- `image_decode` / `image_decode_async`：图片解码（Bytes → Tensor）
- `hf_multimodal_processor`：HF 多模态处理器（图像/视频预处理 → 模型输入）

**Engine 前端**

- `engine_generate`：引擎生成入口（`AsyncLLM.generate`）
- `input_processing`：输入处理（`AsyncLLM.add_request`，请求参数封装）
- `engine_core_dispatch`：引擎核心派发（`AsyncLLM._add_request`，发送到 EngineCore）
- `engine_core_add_request`：EngineCore 接收请求并入队
- `engine_core_step_start` / `engine_core_step_end`：EngineCore 调度步（Batch 级，每轮调度）

**Scheduler（调度器）**

- `scheduler_add_request`：调度器接收请求
- `scheduler_enqueue_waiting`：请求进入 Waiting 队列，等待 Prefill
- `scheduler_pickup_from_waiting`：请求从 Waiting 队列取出，被选中执行 Prefill
- `scheduler_scheduled`：调度完成，请求被实际排入 Batch
- `scheduler_encoder_scheduled`：多模态 Encoder 输入被排入 Batch

**Model Runner（Worker 模型执行）**

- `worker_model_exec_start` / `worker_model_exec_end`：模型执行整体起止
- `worker_forward_pass_start` / `worker_forward_pass_end`：单次前向传播起止
- `model_runner_mm_encoder_start` / `model_runner_mm_encoder_end`：ModelRunner 内多模态 Encoder 执行（Batch 级）
- `encoder_runner_vit_start` / `encoder_runner_vit_end`：ViT 视觉编码器前向（Batch 级）

**Sampling（采样）**

- `sample_tokens`：采样入口（Logits → Token）
- `sample_core`：核心采样逻辑
- `grammar_bitmask`：结构化输出语法位掩码（JSON/Regex 约束）
- `sampler_forward`：Sampler 前向（Penalties + Top-k/Top-p 整体处理）
- `sampler_apply_logits_processors`：应用 Logits Processor，包括各类惩罚
- `sampler_sample_topk_topp`：执行 Top-k/Top-p 采样
- `ascend_topk_topp_sample`：Ascend NPU 原生 Top-k/Top-p 采样算子

**Bookkeeping 与输出**

- `bookkeeping_sync`：CPU 同步与 Token 回写，包括写 KV Cache、更新请求状态
- `first_token_output`：OutputProcessor 检测到首个 Token 输出（TTFT 关键点）

**分布式 KV 传输**

- `mooncake_kv_load_start`：开始从 Prefill 节点加载 KV Cache（PD 分离场景）
- `mooncake_kv_load_end`：KV Cache 加载完成

TTFT 可以按这些点拆：进 API、预处理、分词、入队等待、Prefill 前向、采样、首 token 回传。PD 分离时再看 `mooncake_kv_load_*` 有没有挡在 Decode 开工前。路径上的阶段对照见 [请求路径](../process/03-request-path.md)。

### 框架启动项与调度

先确认能开的优化项都打开了，然后根据上面的打点信息和 profiling 信息，分析队列、P/D 比例、Continuous Batching、Prefix/KV 命中等。

经常用的优化项有：

- `--async-scheduling` 异步调度
- `--enable-chunked-prefill` chunk prefill
- `--long-prefill-token-threshold` 限制长 Prefill 单次占用，减少队头阻塞
- `--enable-prefix-caching` 公共前缀复用
- `--compilation-config` 图编译

va 上还有：

- CPU 绑核：`export CPU_AFFINITY_CONF=1`
- Context Parallel / DCP：分摊长上下文 Prefill 或 Decode KV
- Fine-grained TP：分别设置 LMHead、OProj、Embedding、MLP 的 TP
- Fused MC2：融合 MoE Dispatch、FFN、Combine 和通信
- FlashComm1：减少 MoE 重复计算和通信
- Shared Expert DP：共享专家采用 DP，降低 TP 通信
- Multistream Shared Expert：共享专家计算与其他计算并行
- `VLLM_ASCEND_ENABLE_NZ`：数据转 NZ 格式
- EPLB：根据专家热度动态平衡专家部署
- `export TASK_QUEUE_ENABLE=2` 开启二级流水。一级流水：框架逻辑、算子参数准备 → Task Queue；二级流水：aclnn 调用、Runtime 下发 → NPU 执行
- `export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` 可扩展 segment，用于减少缓存碎片，降低 OOM 概率
- `export HCCL_OP_EXPANSION_MODE=AIV` HCCL 通信走 AIV，不然走的 AI CPU

还有其他开关可以直接读 va 的 Additional Configuration 和 environment variables。

补充：vLLM-Ascend 文档写明，`TASK_QUEUE_ENABLE=2` 不能和 NPU graph capture（ACLGraph）一起用，开图时改成 `1` 或 `0` [6]。`HCCL_OP_EXPANSION_MODE=AIV` 把通信算法展开到 Vector Core；不设时常见落点是 AI CPU [6]。新版本里不少开关已经迁到 `--additional-config`，环境变量可能不再生效，以当前版本文档为准 [7]。

### 队列

队列排队但是 device 利用率不足的情况，看是否有 scheduler bound。例如长短请求混在一个队列中，一个超长 Prompt 占用大量 Token Budget 和 KV Block，后面的短请求因为剩余预算不足，无法被加入当前 Batch，短请求在 waiting 中不断堆积，NPU 可能因等待调度、内存分配或阶段同步而出现空闲。

对应清单里的「排队与 Scheduler」和「Batch / Continuous Batching」，见 [对照清单](../checklist.md)。

### PD 配比

核心思路是：先通过 1P1D 找到 Decode 满足 TPOT SLO 的最大并发，再根据该负载下 P、D 的能力差距推导配比，最后验证相邻配置。结果看单卡吞吐。

1. **固定测试条件**

固定模型、输入/输出长度、DP、TP 及调度参数。例如 P、D 均采用 DP1 TP8，测试并发为 1/4/8/16/32。

2. **使用 1P1D 找到 SLO 边界**

随着并发提升，32 并发时 TPOT 到达 SLO 边界，因此选择并发 32 作为 P/D 配比分析的目标负载。

Decode 能力计算：

$$
\mathrm{D\ QPS} = \frac{\text{并发数}}{\mathrm{TPOT} \times \text{输出长度} \times \text{卡数}}
$$

本次测试中：

$$
\mathrm{D\ QPS} = \frac{32}{0.016 \times 1000 \times 8} \approx 0.25
$$

Prefill 能力使用 TTFT 近似计算：

$$
\mathrm{P\ QPS} = \frac{1}{\mathrm{TTFT} \times \text{卡数}}
$$

并发 32 时：

$$
\mathrm{P\ QPS} = \frac{1}{2.269 \times 8} \approx 0.055
$$

因此：

$$
\frac{\mathrm{D\ QPS}}{\mathrm{P\ QPS}} \approx \frac{0.25}{0.055} \approx 4.5
$$

初步判断需要约 4 个 Prefill 实例匹配 1 个 Decode 实例，即候选配比为 4P1D。

3. **验证 3P1D 和 4P1D**

3P1D，并发 32 时：

$$
\mathrm{TTFT} = 641\,\mathrm{ms},\quad \mathrm{TPOT} = 16\,\mathrm{ms},\quad \mathrm{P\ QPS} = \frac{1}{0.641 \times 8} \approx 0.195,\quad \mathrm{D\ QPS} \approx 0.25
$$

3P1D 已经满足 TTFT 和 TPOT SLO，但 P、D 能力仍存在一定差距。

4P1D，并发 32 时：

$$
\mathrm{TTFT} = 573\,\mathrm{ms},\quad \mathrm{TPOT} = 16\,\mathrm{ms},\quad \mathrm{P\ QPS} \approx 0.218,\quad \mathrm{D\ QPS} \approx 0.25
$$

4P1D 下 P、D 能力更加接近，测试结果与理论估算基本一致。

4. **配比结论**

- 3P1D 已经满足并发 32 下的 SLO，资源效率更高。
- 4P1D 的 P/D 能力更加均衡，TTFT 余量更大。
- 资源优先可选择 3P1D，稳定性和突发流量余量优先可选择 4P1D。

5. **TP 缩减验证**

配比定下来之后，再看能不能把 TP 降下来。单卡 KV 变大、AllReduce 变轻时，同样 SLO 下单卡吞吐可能更高。仓库里 Qwen3.5-122B 从 TP8 收到 TP4 的例子见 [parallelism-learning/03-vllm.md](../../parallelism-learning/03-vllm.md)。

补充：这里的 P QPS 用 $1/(\mathrm{TTFT}\times\text{卡数})$，把 TTFT 近似成单请求 Prefill 占用。并发升高后 Prefill 会排队，TTFT 里含等待，这个近似会偏保守。D QPS 用 $\mathrm{TPOT}\times\text{输出长度}$ 估一条请求占住 Decode 的时间。两边都除以卡数，得到的是单卡能力，配比按实例数来读。

### 并行和通信

先通过 Profiling 判断通信是否成为瓶颈，重点观察 AllReduce、AllGather、ReduceScatter、AllToAll 和 KV Transfer 的耗时占比、Rank 间差异，以及通信与计算是否实现重叠。

根据模型规模、并发和节点拓扑选择并行方式，避免通信占比上升无法和计算掩盖导致性能下降。

例如 Fused MC2、FlashComm1、FlashComm2、Shared Expert DP、Multistream Shared Expert、layer 的 KV Transfer Overlap 都是值得关注的点。

现在直接把 profiling 丢给 Agent 更方便。

### 内核优化

先从 Profiling 中找出耗时最高、调用次数最多的算子，再判断瓶颈属于计算、访存还是 Launch 开销，优先优化端到端占比高的部分。需要加好的 HPC 基础和能力。

- ACLGraph：通过 `FULL_DECODE_ONLY` 或 Piecewise Graph 减少 Decode 阶段的算子下发开销。
- 融合算子：融合 RMSNorm、Quant、SwiGLU、Residual Add 等连续操作，减少 Kernel Launch 和中间数据读写。
- 消除冗余算子：减少重复 Transpose、Cast、Reshape、Zero-like 和同步操作。

调优上一般交给写算子的专家：

- Attention：关注 Flash Attention、Paged Attention、MLA、GatedDeltaNet 等算子效率。
- GEMM/MoE：关注小 Shape GEMM、Grouped GEMM、AGMM、Dispatch/Combine 和专家负载。
- Sampling：优化 Top-k/Top-p、Penalty、Logprob 和投机解码验证算子。
- 量化算子：使用 W8A8/W4A8、动态量化及融合反量化，减少计算量和访存。
- 数据布局：通过 Weight NZ、KV NZ 或预转置缓存，减少运行时格式转换。

融合模式和验收见 [fusion](../fusion/README.md)。

## 其他

此外还有内存问题、精度问题比较难搞。内存目前只遇到两种：一种是 OOM，一种是长稳运行有泄露、内存使用一直增加。精度问题是精度数据集测试掉点。

这类问题一般都是引入优化点导致的，最好在每天加入优化点后测一下精度，内存一直增加一般隔几天晚上挂个长稳。尽量在优化中同步发现问题。

### 精度分析

先开确定性计算 [8]：

```bash
export HCCL_DETERMINISTIC=true
export CLOSE_MATMUL_K_SHIFT=1
```

有个工具可用，但是难用的一批：

https://clouddevops.huawei.com/domains/48585/wiki/6809/WIKI2025121501293

### 内存分析

只能全量搜索时，把图关掉，然后用下面的工具可以方便查看 OOM 位置。

结果可视化网站：https://docs.pytorch.org/memory_viz

`_compute_kv_cache_bytes` 是 `npu_worker.py` 下控制 `dummy_run` 前的代码，这里控制要生成多少 KV cache。定位到这里存在 OOM，用 memory snapshot 工具分析。将代码插入到 forward 之前和之后。

```python
torch_npu.npu.memory._record_memory_history(
    enabled="all",
    context="all",
    stacks="all",
    max_entries=9223372036854775807,
    device=None,
)
```

- `enabled`（`None` / `"state"` / `"all"`，可选），默认为 `"all"`。`None` 禁用记录内存历史；`"state"` 保留当前分配内存的信息；`"all"` 另外保留所有 alloc/free 调用的历史记录。
- `context`（`None` / `"state"` / `"alloc"` / `"all"`，可选），默认为 `"all"`。`None` 不记录任何回溯；`"state"` 记录当前分配内存的回溯；`"alloc"` 另外保留 alloc 调用的回溯；`"all"` 另外保留 free 调用的回溯。
- `stacks`（`"python"` / `"all"`，可选），默认为 `"all"`。`"python"` 包括 Python、FrameScript 和 traceback 中的回溯；`"all"` 另外包括 C++ 框架。
- `max_entries`（int，可选）：在记录的历史记录中保留最多 `max_entries` 的 alloc/free 事件。

P 节点 OOM 了，可以看到分配内存随时间的情况。切换 Allocator state history 可以看到哪一行引起了 OOM。D 节点没爆内存，走到最后的分支。

原文配图未随笔记附上。看图时按这个顺序：先看时间轴上分配是否持续爬升，再切到 Allocator state history，对上触发 OOM 的那一行。

## 工程师和智能体

工程师承担三项关键职责：

1. 定义优化目标和系统约束
2. 构建智能体可直接使用的反馈环境
3. 审查涉及系统架构、异步并发和生产风险的关键变更

在此框架下，智能体提出假设、实施变更并运行实验，然后利用反馈来保留、修改或放弃其当前方法。正确性、稳定性和端到端性能共同构成最终的验收标准。

下一篇：[DeepInfer 均衡与缓存](04-deepinfer-balance.md)。

## 参考文献

[6] vLLM Ascend. Performance optimization and tuning. https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/performance_and_debug/optimization_and_tuning.md

[7] vLLM Ascend. Additional Configuration. https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/configuration/additional_config.md

[8] 华为 3MS. 确定性计算相关说明. https://3ms.huawei.com/km/blogs/details/21281257
