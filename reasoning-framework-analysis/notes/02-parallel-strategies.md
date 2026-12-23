# 并行策略

推理上常用的有数据并行 DP、流水并行 PP、张量并行 TP、专家并行 EP、序列并行 SP、上下文并行 CP。

ZeRO / FSDP 主要是训练用的就不管了。

## DP，data parallelism

概念：每张卡（或每个 TP 组）持有同一份权重，独立 attention 权重和 KV cache，每个 DP 组服务不同请求，前向互不通信。

效果：吞吐按 rank 数近似线性扩增，实现非常简单。

入口 `vllm/v1/engine/utils.py` 的 `launch_core_engines`：

```text
1. 读 ParallelConfig
     dp_size              = --data-parallel-size
     local_engine_count   = --data-parallel-size-local（单机默认 = dp_size）
     dp_rank / start_index= --data-parallel-rank / --data-parallel-start-rank

2. DP>1 且在线服务且本进程是 rank0
     → 起 DPCoordinator
     → 填 ZMQ 地址：coordinator_input / coordinator_output / frontend_stats_publish_address

3. 建 handshake ROUTER socket（IPC 或 TCP）

4. CoreEngineProcManager 按 local_engine_count fork 子进程
     每个子进程 target = EngineCoreProc.run_engine_core
     kwargs: dp_rank=global_index, local_dp_rank=local_index

5. wait_for_engine_startup
     每个 EngineCore 连上 handshake，报到 READY
     前端把 input/output ZMQ 地址发回去
     EngineCore 再去连这些 socket，进入 busy loop
```

`vllm/v1/engine/core.py`：

```python
# EngineCoreProc.run_engine_core
parallel_config.data_parallel_index = dp_rank
if data_parallel and vllm_config.model_config.is_moe:
    parallel_config.data_parallel_rank = dp_rank
    engine_core = DPEngineCoreProc(...)      # moe 建 DP process group
else:
    parallel_config.reconfigure_for_independent_dp_rank()
    engine_core = EngineCoreProc(...)        # dense DP=1，完全独立
engine_core.run_busy_loop()
```

MoE 走 `DPEngineCoreProc._init_data_parallel`：

```python
dp_group, dp_store = parallel_config.stateless_init_dp_group(return_store=True)
self.dp_group, self.dp_store = dp_group, dp_store
```

这才有跨 DP rank 的 Gloo/NCCL 组进行通信。

还有个路由的事情：

在 va 中 dp 目前两种对外接口，一个是聚合好的 port，一个是每个 dp 单独 port。聚合后对外统一 port 这个方法下面有个负载均衡策略：

```python
if request.data_parallel_rank is not None:
    eng_index = request.data_parallel_rank          # 指明 rank 就走对应 rank
else:
    min_score, eng_index = inf, 0
    for i in range(num_engines):
        idx = (eng_start_index + i) % num_engines  # 避免多个 API Server 在负载相同时全部选择 DP0。当多个 Engine
                                                   # 分数相同时，代码会选择遍历过程中遇到的第一个。
        waiting, running = current_counts[idx]
        score = waiting * 4 + running              # 这里实现的负载均衡
        if score < min_score:
            min_score, eng_index = score, idx
    current_counts[eng_index][0] += client_count   # 本地先加上，等下次 coordinator 刷新
chosen = core_engines[eng_index]
reqs_in_flight[request_id] = chosen                # 用户 abort 也发给对应 dp
```

Coordinator 大约每 100ms 用各 EngineCore 上报的 `SchedulerStats` 刷新这份表。

MoE 模型开 EP 时需要强制同步。

EP 的 All-to-All 算子要求参与同一个 EP 通信组的 Rank 按照相同顺序进入通信算子。空闲 rank 必须跑 `execute_dummy_batch()`。方法在 `DPEngineCoreProc.run_busy_loop`：

```text
每步：
  1. 处理 ZMQ 输入（ADD / START_DP_WAVE / abort）
  2. _process_engine_step()；若本 rank 没可跑的请求
        → execute_dummy_batch()          # 空 batch 也走一遍 MoE 通信
  3. 在 Wave 第 1 步及每 dp_sync_interval 步同步 DP 状态 ParallelConfig.sync_dp_state(dp_group)
  4. 新请求来了，Coordinator 广播 START_DP_WAVE，唤醒空闲 rank
```

## TP，tensor parallelism

概念：切分同一层的权重矩阵，每张卡只持有矩阵的一列块或一行块。核心是将权重矩阵分布到 $p$ 个设备，每个设备只执行部分 GEMM。原理是矩阵乘法的拆分计算，分为行拆分和列拆分。

效果：单卡内存不够时分到多卡，数学上计算等价，用通信换内存，扩充算力降低时延。

行切分：

```text
W 按输出维切开，每卡拿一块列

X 每张卡都有完整一份
Y_i = X @ W_i          每卡得到输出的一段
默认不通信；要完整 Y 时再 AllGather
```

vLLM 中对应 `ColumnParallelLinear`。默认每个 Rank 保留自己的输出分片，只有设置 `gather_output=True` 才执行 AllGather。

列切分：

```text
W 按输入维切开，X 也按最后一维切开

Y_i = X_i @ W_i        每卡得到一份部分和，形状已是完整输出
AllReduce 把部分和加起来
```

vLLM 中对应 `RowParallelLinear`。

在 Attention 中：

| 阶段 | 完整 Shape | 单个 TP Rank Shape | 算子 |
|------|------------|--------------------|------|
| 输入 | $[T,H]$ | $[T,H]$ | RMSNorm |
| Q 投影 | $[T,N_q,D]$ | $[T,N_q/p,D]$ | Column Parallel GEMM |
| K 投影 | $[T,N_{kv},D]$ | $[T,N_{kv,\mathrm{local}},D]$ | Column Parallel GEMM |
| V 投影 | $[T,N_{kv},D]$ | $[T,N_{kv,\mathrm{local}},D]$ | Column Parallel GEMM |
| 位置编码 | Q、K Shape 不变 | 本地执行 | RoPE/QK Norm |
| Attention | $[T,N_q,D]$ | $[T,N_q/p,D]$ | Paged/Flash Attention |
| Head 合并 | $[T,H]$ | $[T,H/p]$ | View/Reshape |
| O 投影 | $[T,H]$ | 每卡产生 $[T,H]$ 部分和 | Row Parallel GEMM |
| 输出 | $[T,H]$ | 每卡完整 $[T,H]$ | AllReduce |

在 MLP 中：

| 阶段 | 单个 Rank 输入 | 单个 Rank 输出 | 算子 |
|------|----------------|----------------|------|
| Gate + Up | $[T,H]$ | $[T,2I/p]$ | MergedColumnParallelLinear |
| 切分 Gate/Up | $[T,2I/p]$ | 两个 $[T,I/p]$ | Split |
| 激活 | 两个 $[T,I/p]$ | $[T,I/p]$ | SiluAndMul |
| Down | $[T,I/p]$ | $[T,H]$ 部分和 | RowParallelLinear |
| 聚合 | $[T,H]$ 部分和 | $[T,H]$ | AllReduce |

LM Head 切分。

Vocab Parallel Embedding。

vLLM 的 `VocabParallelEmbedding.forward()` 每个 Rank 都收到相同的 Token IDs，但只处理属于自己词表范围的 Token：

1. 判断 Token 是否属于当前 Rank。
2. 非本地 Token 输出置零。
3. 执行本地 Embedding Lookup。
4. 对所有 Rank 执行 AllReduce SUM。

Parallel LM Head。

普通采样需要聚合完整 $[T,V]$ Logits；开 TP 后减少计算量。vLLM 中对应 `ParallelLMHead`。

## EP，expert parallelism

概念：把 MoE 里的 $M$ 个专家均分到 $N$ 张卡上，所有卡按专家切分 MoE 权重。MoE 模型专家权重是大头，但是每次激活权重小，各个专家互相独立（独立的 MLP 网络）。

效果：单卡内存不够时分到多卡，数学上计算等价，用通信换内存。Prefill 时扩充算力降低 TTFT 时延。

实现：

```text
TP=2 DP=4，共 8 卡，EP=8

Attention：4 个 DP 组，每组内 TP=2 切 QKV/O
Experts：8 张卡分 256 个 expert，每卡 32 个（无冗余时）

Token 路由：
  本卡 hidden + topk_ids
       │ AllToAll / dispatch（按 expert 通信）
       ▼
  持有该 expert 的卡做 GEMM
       │ AllToAll / ReduceScatter / combine
       ▼
  token 回到原卡，和 Attention 输出对齐
```

之前 omni 通信算子有 alltoall、reducescatter-allgather 和 dispatch-combine 三套实现。

### 1. Prefill：显式 AllToAll

按 $[T,H]$ 输入、每 token 选择 $k$ 个专家来读：

```python
y = torch_npu.npu_moe_finalize_routing(
    ..., scales=topk_weights, expanded_src_to_dst_row=expanded_row_idx, ...
)  # 恢复 token 顺序并汇总 top-k 结果
```

特别留意 `gather_tokens()` 利用交换后的专家计数构造 `input_splits` 和 `output_splits`，从而依据实际路由结果做变长 AllToAll。`calc_tokens()` 中的 `npu_moe_re_routing` 负责把收到的数据整理为本地专家的输入，随后两个 `npu_grouped_matmul` 完成专家 MLP。

文件还提供 `alltoall_prefill_microbatch()`。开启 `enable_prefill_micro_batch` 且本地 token 数大于 4 时，它把输入分为两块，将若干 `all_to_all_single` 设为 `async_op=True`，再在使用结果前 `wait()`；目的在于让两块数据的通信与计算有机会交错。

### 2. Prefill 默认路径：AllGather + ReduceScatter

代码先收集各 rank 的 token 数，再对 `x` 和 `router_logits` 执行 `all_gather_v`。之后每张卡对收集到的 token 做 top-k，但只计算 `expert_range` 内的本地专家；`valid_mask` 将非本地专家对应的权重置零。最后 `reduce_scatter_v` 把各卡对同一 token 的部分贡献求和，并把输出切回原先的 token 分布。

- AllGather 路径：先让各卡取得整批输入，再计算自己拥有的专家。
- AllToAll 路径：先依据路由结果展开、打包，只把所需的 token 项送往专家卡。

### 3. Decode：融合 dispatch/combine 算子

```python
# npu_grouped_matmul(w13) → npu_swiglu → npu_grouped_matmul(w2)

output = torch_npu.npu_moe_distribute_combine_v2(
    expand_x=expert_outputs,
    expert_ids=topk_ids,
    assist_info_for_combine=expand_idx,
    ep_send_counts=ep_recv_counts,
    expert_scales=topk_weights.to(torch.float32),
    group_ep=layer.moe_all_to_all_group_name,
    ...
)
```

`dispatch_v2` 返回的 `expand_idx`、接收计数等信息交给 `combine_v2`，用于找回来源并合成输出；`expert_scales` 把 top-k 权重也交给 combine。分发和合成封装进两个专用 NPU 算子，这与 Prefill 路径中自行调用 PyTorch `all_to_all_single`、再调用 `npu_moe_finalize_routing` 的组织方式不同。

不过对 vLLM 来说，AllToAll 描述的是 token 在专家所在卡之间交换的整体语义；AllGather + ReduceScatter 是实现这一语义的一种通信后端；dispatch + combine 是一次 MoE 计算的两个阶段。vLLM 0.29.0 将 `allgather_reducescatter` 设为默认后端，同时提供 DeepEP 等后端。

```text
FusedMoE modular kernel
        ├─ prepare_finalize.prepare()  ← dispatch
        ├─ fused_experts.apply()        ← 本卡专家 GEMM
        └─ prepare_finalize.finalize() ← 加权、归并与 combine
        │
        ▼
MoERunner 完成必要的 TP/共享专家输出归约
```

`distributed/device_communicators/all2all.py`：

```python
class AgRsAll2AllManager:
    def dispatch(self, hidden_states, topk_weights, topk_ids, ...):
        group = self._get_comm_group(...)
        sizes = self._get_sizes(...)

        # 沿 token 维收集；也收集 top-k 路由信息
        hidden_states, topk_weights, topk_ids = group.all_gatherv(
            [hidden_states, topk_weights, topk_ids],
            dim=0,
            sizes=sizes,
            ...
        )
```

DeepEP 后端由 `all2all.py` 中对应的 Manager 创建、缓存 `deep_ep.Buffer`；具体 dispatch/combine 在 prepare_finalize 类中调用。

#### 1. deepep_high_throughput：面向吞吐

```python
class DeepEPHTPrepareAndFinalize:
    def _do_dispatch(self, tokens, rank_topk_ids,
                     rank_topk_weights, ...):
        # 计算每个 rank、每个专家需要接收多少 token
        layout = self.buffer.get_dispatch_layout(
            topk_idx=rank_topk_ids,
            num_experts=num_experts,
            ...
        )
```

dispatch 返回的 handle 会被 combine 复用，以便将专家结果关联回原路由。其 prepare 输出是普通连续 token 布局；vLLM 文档将该后端列为适合 Prefill 吞吐场景。异步接口也可供 DBO 等重叠机制使用。

#### 2. deepep_low_latency：低延迟路径

```python
# LL：预先限定每 rank 的最大 token 数，接收缓冲区按专家组织
expert_x, expert_counts, handle, _, recv_hook = (
    buffer.low_latency_dispatch(
        x, topk_ids, max_tokens_per_rank, num_experts,
        return_recv_hook=True,
    )
)
recv_hook()  # 真正要用 expert_x 时再确认接收完成，通信发起与等待分开
expert_y = experts(expert_x, expert_counts)
```

```python
class DeepEPLLPrepareAndFinalize:
    def finalize(self, output, fused_expert_output, ...):
        ...
```

这条路径的专家输入采用 batched experts 布局：可以理解为 `[本地专家数, 每专家预留的最大 token 数, hidden]`，并配有各专家实际有效 token 数。与 HT 路径不同，其代码明确将 `topk_weights` 交给 `low_latency_combine`，加权归并发生在 combine kernel 中。

## PP，pipeline parallelism

概念：按层把模型切到多卡，层内不切，只在 stage 边界传递计算的激活值。

```text
PP=2

Stage0：前半层  --Send hidden-->  Stage1：后半层 + 采样
Stage0  <----- Broadcast token --  Stage1
```

效果：对通信要求低，阶段之间是点对点 Send / Recv。

缺点是 batch 小的时候空泡问题会很明显，比如 decode 的时候。目前推理有量化手段，卡的显存越高越大，部署基本不用 PP 切分做。

实现：vLLM 通过 `--pipeline-parallel-size P` 指定流水线阶段数。纯 PP 时，每张卡负责一段连续的 Transformer 层；也可以组合 TP，例如 TP=4、PP=2 时，两组各 4 张卡分别负责前、后两段层，组内仍会进行张量切分。

加载模型时：确定当前 stage 负责哪些层。

```python
# vllm/distributed/utils.py
def get_pp_indices(num_hidden_layers, pp_rank, pp_size):
    partitions = ...  # 默认尽量均衡；也可由 VLLM_PP_LAYER_PARTITION 指定
    start_layer = sum(partitions[:pp_rank])
    end_layer = start_layer + partitions[pp_rank]
    return start_layer, end_layer

# vllm/model_executor/models/utils.py
def make_layers(num_hidden_layers, layer_fn, prefix):
    pp = get_pp_group()
    ...
```

`PPMissingLayer` 是占位符；当前 GPU 只创建和加载 $[start, end)$ 范围内的真实 Transformer 层。

模型前向：首段接收 token，其他段接收上一段的激活。

```python
class Qwen3MoeForCausalLM(nn.Module):
    def __init__(self, vllm_config, ...):
        # 包装完整的 Qwen3-MoE Transformer。
        # PP 的层划分发生在 Qwen3MoeModel 内部。
        self.model = Qwen3MoeModel(vllm_config=...)

        # 输出头用于把末层 hidden states 投影为词表 logits。
        # 是否在当前 stage 调用 compute_logits，由 Model Runner 判断。
        self.lm_head = ParallelLMHead(...)

class Qwen3MoeModel(nn.Module):
    def __init__(self, vllm_config, ...):
        self.start_layer, self.end_layer, self.layers = make_layers(
            layer_fn=lambda prefix: Qwen3MoeDecoderLayer(...),
            ...
        )
```

上面保留了实际的 `make_layers → forward → IntermediateTensors` 主线；不同模型在边界传递的字段可能不同。

Worker 通信：从前一个 stage 收，向后一个 stage 发。

```python
intermediate_tensors = AsyncIntermediateTensors(
    tensor_dict,
    comm_handles=handles,
    comm_postprocess=postprocess,
)

output = self.model_runner.execute_model(
    scheduler_output, intermediate_tensors
)
```

这里的 `irecv_tensor_dict` / `isend_tensor_dict` 是相邻 PP stage 的通信入口。`AsyncIntermediateTensors` 在真正读取收到的张量时等待通信完成；发送端在下一次复用缓冲区前等待未完成的发送。

Model Runner：只有最后一个 stage 计算输出并采样。

下面对应 0.29.0 的 Model Runner V2 路径：

```python
# vllm/v1/worker/gpu/model_runner.py
class GPUModelRunner:
    def execute_model(self, scheduler_output, intermediate_tensors=None, ...):
        model_inputs = self.prepare_inputs(scheduler_output)

        if not self.is_first_pp_rank:
            model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None
            model_inputs["intermediate_tensors"] = intermediate_tensors
```

一次 decode 的路径可以概括为：每个 stage 执行自己的层 → 传递 `IntermediateTensors` → 最后一个 stage 采样 → 将 token 回传，供下一轮 decode 使用。V2 的 `PPHandler` 使用单独的通信组和 CUDA stream 广播采样结果；如果配置回退到旧 Model Runner，具体回传路径会有所不同。

## 序列并行 SP & 上下文并行 CP

没咋接触过有缘再写吧。

## 补充

训练里的 DP 每步都要 AllReduce 梯度；推理里的稠密 DP 前向不通信，请求在入口分流。MoE 开 EP 之后，DP rank 才进入同一个专家通信组，空闲 rank 要陪跑 dummy batch [4]。进程、选路和 dummy 的逐步稿见 [parallelism-learning/02-strategies.md](../../parallelism-learning/02-strategies.md)。

原文把「行切分」对到 `ColumnParallelLinear`，「列切分」对到 `RowParallelLinear`。vLLM 的类名按权重怎么切：`ColumnParallelLinear` 切输出维，每卡留下输出分片；`RowParallelLinear` 切输入维，每卡得到部分和再 AllReduce。Attention 和 MLP 两张表与这个类名一致。列并行接行并行时，中间可以不通信，这是 MLP 常用的接法 [2]。

GQA 时 $N_{kv}$ 小于 TP 数，KV 头会在组内复制，表里的 $N_{kv,\mathrm{local}}$ 不一定等于 $N_{kv}/p$。

EP 的三套实现是同一语义的不同后端。vLLM 默认 `allgather_reducescatter`；DeepEP 的 HT 面向 Prefill 吞吐，LL 面向 Decode 低延迟。昇腾 omni 路径上，Prefill 可以显式 AllToAll，Decode 走 `dispatch_v2` / `combine_v2`。

SP 和 CP 的通信模式见昇腾系列第三篇：Attention 侧按序列切，常见 AllGather K/V 或 ring Send/Recv；Megatron 式 SP 把 TP 的 AllReduce 改写成 ReduceScatter + AllGather [3]。推理里的落地见 [parallelism-learning/02-strategies.md](../../parallelism-learning/02-strategies.md) 的 SP、CP 两节。

下一篇：[推理优化现场](03-optimization-practice.md)。

## 参考文献

[2] 华为昇腾社区. 深度学习的分布式训练与集合通信（二）. 2024. https://www.hiascend.com/zh/developer/techArticles/20241122-1

[3] 华为昇腾社区. 深度学习的分布式训练与集合通信（三）. 2025. https://www.hiascend.com/developer/techArticles/20250207-1

[4] vLLM. Data Parallel Deployment. https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html

[5] vLLM. Expert Parallel Deployment. https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html
