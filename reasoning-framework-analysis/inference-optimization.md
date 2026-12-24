# 集合通信算子

首先讲一下常用的集合通信算子，主要分为点对点通信和集合通信算子

| 通信分类 | 操作 | 含义 | 用途 |
| --- | --- | --- | --- |
| 一对一 | Send | 一个 Rank 主动向指定 Rank 发送数据 | PP 中发送激活值、P/D 分离中发送 KV Cache |
| 一对一 | Recv | 一个 Rank 从指定 Rank 接收数据 | PP 中接收激活值、Decode 节点接收 KV Cache |
| 一对多 | Broadcast | Root 将同一份完整数据发送给所有 Rank | 同步模型参数、配置或随机种子 |
| 一对多 | Scatter | Root 将数据切成多个分片，分别发送给不同 Rank | 分发输入、参数或计算任务 |
| 多对一 | Gather | 多个 Rank 将数据发送给 Root，由 Root 拼接完整数据 | 汇总不同 Rank 的分片输出 |
| 多对一 | Reduce | 多个 Rank 的数据经过求和等运算，结果只保存在 Root | 汇总梯度、损失或统计指标 |
| 多对多 | AllGather | 收集所有 Rank 的分片，使每个 Rank 都得到完整数据 | FSDP 参数恢复、TP 数据拼接 |
| 多对多 | AllReduce | 聚合所有 Rank 的数据，使每个 Rank 都得到完整聚合结果 | DDP 梯度同步、TP 结果求和 |
| 多对多 | ReduceScatter | 先聚合所有 Rank 的数据，再将结果切分给不同 Rank | FSDP、ZeRO 的梯度聚合与分片 |
| 多对多 | AllToAll | 每个 Rank 将数据切分后，与所有其他 Rank 交换 | MoE/EP 中分发 Token 并回传 Expert 结果 |

Reduce 要先收其他 Rank 的数据，再做求和 / max 等规约，Root 上只留一份结果。Gather 是拼接，不做运算。

Scatter 把一份数据切成互不相同的分片再发给各 Rank；Broadcast 每张卡拿到的是同一份完整数据。

ReduceScatter 不是「先 Reduce 再 Scatter」两次独立通信。 实际实现里各 Rank 边交换分片、边执行规约，通信量约为 AllReduce 的 1/N。

AllReduce 也是边传边规约。 常用 Ring 或 Tree：Ring AllReduce 等价于一次 ReduceScatter 再接一次 AllGather。每个 Rank 最终都拿到完整聚合结果。

昇腾的开发者博客：

https://www.hiascend.com/zh/developer/techArticles/20241111-1

https://www.hiascend.com/zh/developer/techArticles/20241122-1

https://www.hiascend.com/developer/techArticles/20250207-1

# 并行策略

推理上常用的有数据并行DP、流水并行PP、张量并行TP、专家并行EP、序列并行SP、上下文并行CP。

ZeRO / FSDP主要是训练用的就不管了

## DP，data parallelism

概念：每张卡（或每个 TP 组）持有同一份权重，独立 attenion权重和 KV cache，每个DP组服务不同请求，前向互不通信。

效果：吞吐按 rank 数近似线性扩增，实现非常简单。

入口 vllm/v1/engine/utils.py 的 launch_core_engines：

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

vllm/v1/engine/core.py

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

MoE 走 DPEngineCoreProc._init_data_parallel：

```python
dp_group, dp_store = parallel_config.stateless_init_dp_group(return_store=True)
self.dp_group, self.dp_store = dp_group, dp_store
```

这才有跨 DP rank 的 Gloo/NCCL 组进行通信。

还有个路由的事情：

在va中dp目前两种对外接口 一个是聚合好的port 一个是每个dp单独port。聚合后对外统一port这个方法下面有个负载均衡策略

```python
if request.data_parallel_rank is not None:
    eng_index = request.data_parallel_rank          # 指明rank就走对应rank
else:
    min_score, eng_index = inf, 0
    for i in range(num_engines):
        idx = (eng_start_index + i) % num_engines  # 避免多个API Server在负载相同时全部选择DP0。当多个Engine
                                                   #分数相同时，代码会选择遍历过程中遇到的第一个。
        waiting, running = current_counts[idx]
        score = waiting * 4 + running              # 这里实现的负载均衡
        if score < min_score:
            min_score, eng_index = score, idx
    current_counts[eng_index][0] += client_count   # 本地先加上，等下次 coordinator 刷新
chosen = core_engines[eng_index]
reqs_in_flight[request_id] = chosen                # 用户abort也发给对应dp
```

Coordinator 大约每 100ms 用各 EngineCore 上报的 SchedulerStats 刷新这份表。

MoE 模型开EP时需要强制同步

EP的All-to-All算子要求参与同一个EP通信组的Rank按照相同顺序进入通信算子。空闲 rank 必须跑 execute_dummy_batch()。方法在 DPEngineCoreProc.run_busy_loop：

```text
每步：
  1. 处理 ZMQ 输入（ADD / START_DP_WAVE / abort）
  2. _process_engine_step()；若本 rank 没可跑的请求
        → execute_dummy_batch()          # 空 batch 也走一遍 MoE 通信
  3. 在Wave第1步及每dp_sync_interval步同步DP状态 ParallelConfig.sync_dp_state(dp_group)
  4. 新请求来了，Coordinator 广播 START_DP_WAVE，唤醒空闲 rank
```

## TP，tensor parallelism

概念：切分同一层的权重矩阵，每张卡只持有矩阵的一列块或一行块。核心是将权重矩阵分布到 p 个设备，每个设备只执行部分 GEMM。原理是矩阵乘法的拆分计算，分为行拆分和列拆分。

效果：单卡内存不够时分到多卡数学上计算等价，用通信换内存，扩充算力降低时延。

行切分

vLLM 中对应 ColumnParallelLinear。默认每个 Rank 保留自己的输出分片，只有设置 gather_output=True 才执行 AllGather。

列切分

vLLM 中对应 RowParallelLinear

在Attention中

| 阶段 | 完整 Shape | 单个 TP Rank Shape | 算子 |
| --- | --- | --- | --- |
| 输入 | [T,H] | [T,H] | RMSNorm |
| Q 投影 | [T,Nq,D] | [T,Nq/p,D] | Column Parallel GEMM |
| K 投影 | [T,Nkv,D] | [T,Nkv_local,D] | Column Parallel GEMM |
| V 投影 | [T,Nkv,D] | [T,Nkv_local,D] | Column Parallel GEMM |
| 位置编码 | Q、K Shape 不变 | 本地执行 | RoPE/QK Norm |
| Attention | [T,Nq,D] | [T,Nq/p,D] | Paged/Flash Attention |
| Head 合并 | [T,H] | [T,H/p] | View/Reshape |
| O 投影 | [T,H] | 每卡产生 [T,H] 部分和 | Row Parallel GEMM |
| 输出 | [T,H] | 每卡完整 [T,H] | AllReduce |

在MLP中

| 阶段 | 单个 Rank 输入 | 单个 Rank 输出 | 算子 |
| --- | --- | --- | --- |
| Gate + Up | [T,H] | [T,2I/p] | MergedColumnParallelLinear |
| 切分 Gate/Up | [T,2I/p] | 两个 [T,I/p] | Split |
| 激活 | 两个 [T,I/p] | [T,I/p] | SiluAndMul |
| Down | [T,I/p] | [T,H] 部分和 | RowParallelLinear |
| 聚合 | [T,H] 部分和 | [T,H] | AllReduce |

LM Head切分

Vocab Parallel Embedding

vLLM 的 VocabParallelEmbedding.forward()每个 Rank 都收到相同的 Token IDs，但只处理属于自己词表范围的 Token：

判断 Token 是否属于当前 Rank。

非本地 Token 输出置零。

执行本地 Embedding Lookup。

对所有 Rank 执行 AllReduce SUM。

Parallel LM Head

普通采样需要聚合完整 [T,V] Logits；开tp后减少计算量。vLLM 中对应 ParallelLMHead。

## EP，expert parallelism

概念：把moe里的M个专家均分到N张卡上，所有卡按专家切分moe权重。Moe模型专家权重是大头，但是每次激活权重小，各个专家互相独立（独立的MLP网络）。

效果：单卡内存不够时分到多卡数学上计算等价，用通信换内存。prefill时扩充算力降低ttft时延。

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

之前omni通信算子有alltoall、reducescatter-allgather 和 dispatch-combine 三套实现

1. Prefill：显式 AllToAll ，按 [T,H] 输入、每 token 选择 k 个专家来读：

```python
y = torch_npu.npu_moe_finalize_routing(
    ..., scales=topk_weights, expanded_src_to_dst_row=expanded_row_idx, ...
)  # 恢复 token 顺序并汇总 top-k 结果
```

特别留意 gather_tokens()利用交换后的专家计数构造 input_splits 和 output_splits。从而依据实际路由结果做变长 AllToAll。calc_tokens()中的 npu_moe_re_routing 负责把收到的数据整理为本地专家的输入，随后两个 npu_grouped_matmul 完成专家 MLP。

文件还提供 alltoall_prefill_microbatch()。开启 enable_prefill_micro_batch 且本地 token 数大于 4 时，它把输入分为两块，将若干 all_to_all_single 设为 async_op=True，再在使用结果前 wait()；目的在于让两块数据的通信与计算有机会交错。

2. Prefill 默认路径：AllGather + ReduceScatter

代码先收集各 rank 的 token 数，再对 x 和 router_logits 执行 all_gather_v。之后每张卡对收集到的 token 做 top-k，但只计算 expert_range 内的本地专家；valid_mask 将非本地专家对应的权重置零。最后 reduce_scatter_v 把各卡对同一 token 的部分贡献求和，并把输出切回原先的 token 分布。

AllGather 路径：先让各卡取得整批输入，再计算自己拥有的专家。
AllToAll 路径：先依据路由结果展开、打包，只把所需的 token 项送往专家卡。

3. Decode：融合 dispatch/combine 算子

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

dispatch_v2 返回的 expand_idx、接收计数等信息交给 combine_v2，用于找回来源并合成输出；expert_scales 把 top-k 权重也交给 combine。分发和合成封装进两个专用 NPU 算子，这与 Prefill 路径中自行调用 PyTorch all_to_all_single、再调用 npu_moe_finalize_routing 的组织方式不同。

不过对vllm来说，AllToAll 描述的是 token 在专家所在卡之间交换的整体语义；AllGather + ReduceScatter 是实现这一语义的一种通信后端；dispatch + combine 是一次 MoE 计算的两个阶段。vLLM 0.29.0 将 allgather_reducescatter 设为默认后端，同时提供 DeepEP 等后端。

```text
FusedMoE modular kernel
        ├─ prepare_finalize.prepare()  ← dispatch
        ├─ fused_experts.apply()        ← 本卡专家 GEMM
        └─ prepare_finalize.finalize() ← 加权、归并与 combine
        │
        ▼
MoERunner 完成必要的 TP/共享专家输出归约
```

distributed/device_communicators/all2all.py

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
```

DeepEP 后端由 all2all.py 中对应的 Manager 创建、缓存 deep_ep.Buffer；具体 dispatch/combine 在 prepare_finalize 类中调用。

1.deepep_high_throughput：面向吞吐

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

2 deepep_low_latency：低延迟路径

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
    def finalize(self, output, fused_expert_output,
```

这条路径的专家输入采用 batched experts 布局：可以理解为 [本地专家数, 每专家预留的最大 token 数, hidden]，并配有各专家实际有效 token 数。与 HT 路径不同，其代码明确将 topk_weights 交给 low_latency_combine，加权归并发生在 combine kernel 中。

## pp，pipline parallelism

概念：按层把模型切到多卡，层内不切，只在 stage 边界传递计算的激活值。

效果：对通信要求低，阶段之间是点对点 Send / Recv。

缺点是batch小的时候空泡问题会很明显，比如decode的时候，目前推理有量化手段，卡的显存越高越大，部署基本不用pp切分做。

实现：vLLM 通过 --pipeline-parallel-size P 指定流水线阶段数。纯 PP 时，每张卡负责一段连续的 Transformer 层；也可以组合 TP，例如 TP=4、PP=2 时，两组各 4 张卡分别负责前、后两段层，组内仍会进行张量切分。

加载模型时：确定当前 stage 负责哪些层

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
```

PPMissingLayer 是占位符；当前 GPU 只创建和加载 [start, end) 范围内的真实 Transformer 层。

模型前向：首段接收 token，其他段接收上一段的激活

```python
class Qwen3MoeForCausalLM(nn.Module):
    def __init__(self, vllm_config, ...):
        # 包装完整的 Qwen3-MoE Transformer。
        # PP 的层划分发生在 Qwen3MoeModel 内部。
        self.model = Qwen3MoeModel(vllm_config=...)

        # 输出头用于把末层 hidden states 投影为词表 logits。
        # 是否在当前 stage 调用 compute_logits，由 Model Runner 判断。
        self.lm_head = ParallelLMHead(...)
```

```python
class Qwen3MoeModel(nn.Module):
    def __init__(self, vllm_config, ...):
        self.start_layer, self.end_layer, self.layers = make_layers(
            layer_fn=lambda prefix: Qwen3MoeDecoderLayer(
```

上面保留了实际的 make_layers → forward → IntermediateTensors 主线；不同模型在边界传递的字段可能不同。

Worker 通信：从前一个 stage 收，向后一个 stage 发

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

这里的 irecv_tensor_dict / isend_tensor_dict 是相邻 PP stage 的通信入口。AsyncIntermediateTensors 在真正读取收到的张量时等待通信完成；发送端在下一次复用缓冲区前等待未完成的发送。

Model Runner：只有最后一个 stage 计算输出并采样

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

一次 decode 的路径可以概括为：每个 stage 执行自己的层 → 传递 IntermediateTensors → 最后一个 stage 采样 → 将 token 回传，供下一轮 decode 使用。V2 的 PPHandler 使用单独的通信组和 CUDA stream 广播采样结果；如果配置回退到旧 Model Runner，具体回传路径会有所不同。

## 序列并行SP & 上下文并行CP

没咋接触过有缘再写吧

# 推理优化

| 阶段 | 核心问题 | 主要产物 |
| --- | --- | --- |
| 场景建模 | 优化什么场景、服务什么目标？ | 模型、硬件、负载、SLO、部署方式 |
| 建立基线 | 当前性能到底怎么样？ | 可复现配置与性能基线 |
| 分层诊断 | 时间消耗在哪里，为什么慢？ | 瓶颈位置、Bound 类型和证据 |
| 单点优化 | 哪个改动最可能解决当前瓶颈？ | 可证伪假设与最小改动 |
| 回归验证 | 改动是否真的有效且无副作用？ | 保留、回退或进入下一轮 |

前两点比较好理解，场景建模主要是跟需求侧对齐，明白模型结构（Dense/MoE、开源精度、需要的上下文）、硬件、客户的SLO需求、部署形态（pd\混部）。建立基线需要产出profilng、基线性能、基线精度。

## 分层诊断

### 端到端请求分析

主要是做打点看每个阶段的时间，比如3.5之前对ttft的分析

API Server 层

api_request：API 请求入口（收到 Chat Completion 请求）

id_mapped_from_<raw_id>：请求 ID 映射（raw UUID → chatcmpl-xxx）

render_chat：渲染聊天请求（参数校验 + 触发多模态渲染）

tokenization / tokenization_async：文本分词（Prompt → Token IDs，同步/异步）

api_server_dispatch：API Server → Engine 边界（API 层处理结束，转交引擎）

first_token_api_yield：API 层首次 yield Token（返回调用方）

多模态数据加载

http_download / http_download_async：HTTP 下载图片（同步/异步）

image_decode / image_decode_async：图片解码（Bytes → Tensor）

hf_multimodal_processor：HF 多模态处理器（图像/视频预处理 → 模型输入）

Engine 前端

engine_generate：引擎生成入口（AsyncLLM.generate）

input_processing：输入处理（AsyncLLM.add_request，请求参数封装）

engine_core_dispatch：引擎核心派发（AsyncLLM._add_request，发送到 EngineCore）

engine_core_add_request：EngineCore 接收请求并入队

engine_core_step_start / engine_core_step_end：EngineCore 调度步（Batch 级，每轮调度）

Scheduler（调度器）

scheduler_add_request：调度器接收请求

scheduler_enqueue_waiting：请求进入 Waiting 队列，等待 Prefill

scheduler_pickup_from_waiting：请求从 Waiting 队列取出，被选中执行 Prefill

scheduler_scheduled：调度完成，请求被实际排入 Batch

scheduler_encoder_scheduled：多模态 Encoder 输入被排入 Batch

Model Runner（Worker 模型执行）

worker_model_exec_start / worker_model_exec_end：模型执行整体起止

worker_forward_pass_start / worker_forward_pass_end：单次前向传播起止

model_runner_mm_encoder_start / model_runner_mm_encoder_end：ModelRunner 内多模态 Encoder 执行（Batch 级）

encoder_runner_vit_start / encoder_runner_vit_end：ViT 视觉编码器前向（Batch 级）

Sampling（采样）

sample_tokens：采样入口（Logits → Token）

sample_core：核心采样逻辑

grammar_bitmask：结构化输出语法位掩码（JSON/Regex 约束）

sampler_forward：Sampler 前向（Penalties + Top-k/Top-p 整体处理）

sampler_apply_logits_processors：应用 Logits Processor，包括各类惩罚

sampler_sample_topk_topp：执行 Top-k/Top-p 采样

ascend_topk_topp_sample：Ascend NPU 原生 Top-k/Top-p 采样算子

Bookkeeping 与输出

bookkeeping_sync：CPU 同步与 Token 回写，包括写 KV Cache、更新请求状态

first_token_output：OutputProcessor 检测到首个 Token 输出（TTFT 关键点）

分布式 KV 传输

mooncake_kv_load_start：开始从 Prefill 节点加载 KV Cache（PD 分离场景）

mooncake_kv_load_end：KV Cache 加载完成

### 框架启动项与调度

先确认能开的优化项都打开了，然后根据上面的打点信息和profiling信息，分析队列、P/D 比例、Continuous Batching、Prefix/KV 命中等。

经常用的优化项有

--async-scheduling 异步调度

--enable-chunked-prefill   chunk prefill

--long-prefill-token-threshold   限制长 Prefill 单次占用，减少队头阻塞

--enable-prefix-caching  公共前缀复用

--compilation-config  图编译

va上还有

CPU绑核    export CPU_AFFINITY_CONF=1

Context Parallel / DCP：分摊长上下文 Prefill 或 Decode KV

Fine-grained TP：分别设置 LMHead、OProj、Embedding、MLP 的 TP

Fused MC2：融合 MoE Dispatch、FFN、Combine 和通信

FlashComm1：减少 MoE 重复计算和通信

Shared Expert DP：共享专家采用 DP，降低 TP 通信

Multistream Shared Expert：共享专家计算与其他计算并行

VLLM_ASCEND_ENABLE_NZ：数据转NZ格式

EPLB：根据专家热度动态平衡专家部署

export TASK_QUEUE_ENABLE=2  开启二级流水   一级流水：框架逻辑、算子参数准备 → Task Queue  二级流水：aclnn调用、Runtime下发 → NPU执行
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True   可扩展segment，用于减少缓存碎片，降低OOM概率
export HCCL_OP_EXPANSION_MODE=AIV   hccl通信走AIV，不然走的AIcpu

还有其他 开关可以直接读va的Additional Configuration 和 environment variables

### 队列

队列排队但是device利用率不足的情况，看是否有scheduler bound，例如长短请求混在一个队列中，一个超长 Prompt 占用大量 Token Budget 和 KV Block，后面的短请求因为剩余预算不足，无法被加入当前 Batch，短请求在 waiting 中不断堆积，NPU 可能因等待调度、内存分配或阶段同步而出现空闲。

### pd配比

核心思路是：先通过 1P1D 找到 Decode 满足 TPOT SLO 的最大并发，再根据该负载下 P、D 的能力差距推导配比，最后验证相邻配置。结果看单卡吞吐。

1. 固定测试条件

固定模型、输入/输出长度、DP、TP 及调度参数。例如 P、D 均采用 DP1 TP8，测试并发为 1/4/8/16/32。

2. 使用1P1D找到SLO边界

随着并发提升，32并发时TPOT到达SLO边界，因此选择并发32作为P/D配比分析的目标负载。

Decode能力计算：

D QPS = 并发数 / (TPOT × 输出长度 × 卡数)
本次测试中：

D QPS = 32 / (0.016 × 1000 × 8) ≈ 0.25
Prefill能力使用TTFT近似计算：

P QPS = 1 / (TTFT × 卡数)
并发32时：

P QPS = 1 / (2.269 × 8) ≈ 0.055
因此：

D QPS / P QPS ≈ 0.25 / 0.055 ≈ 4.5
初步判断需要约4个Prefill实例匹配1个Decode实例，即候选配比为4P1D。

3. 验证3P1D和4P1D

3P1D

并发32时：

TTFT = 641 ms   TPOT = 16 ms   P QPS = 1 / (0.641 × 8) ≈ 0.195   D QPS ≈ 0.25

3P1D已经满足TTFT和TPOT SLO，但P、D能力仍存在一定差距。

4P1D

并发32时：

TTFT = 573 ms   TPOT = 16 ms    P QPS ≈ 0.218    D QPS ≈ 0.25

4P1D下P、D能力更加接近，测试结果与理论估算基本一致。

4. 配比结论

3P1D已经满足并发32下的SLO，资源效率更高；
4P1D的P/D能力更加均衡，TTFT余量更大；
资源优先可选择3P1D，稳定性和突发流量余量优先可选择4P1D。

5. TP缩减验证

### 并行和通信

先通过 Profiling 判断通信是否成为瓶颈，重点观察 AllReduce、AllGather、ReduceScatter、AllToAll 和 KV Transfer 的耗时占比、Rank 间差异，以及通信与计算是否实现重叠。

根据模型规模、并发和节点拓扑选择并行方式，避免通信占比上升无法和计算掩盖导致性能下降。

例如Fused MC2、FlashComm1、FlashComm2、Shared Expert DP、Multistream Shared Expert、layer 的KV Transfer Overlap 都是值得关注的点。

现在直接把profilinig丢给Agent更方便。

### 内核优化

先从 Profiling 中找出耗时最高、调用次数最多的算子，再判断瓶颈属于计算、访存还是 Launch 开销，优先优化端到端占比高的部分。需要加好的HPC基础和能力。

ACLGraph：通过 FULL_DECODE_ONLY 或 Piecewise Graph 减少 Decode 阶段的算子下发开销。
融合算子：融合 RMSNorm、Quant、SwiGLU、Residual Add 等连续操作，减少 Kernel Launch 和中间数据读写。
消除冗余算子：减少重复 Transpose、Cast、Reshape、Zero-like 和同步操作。
调优上一般交给写算子的专家

Attention：关注 Flash Attention、Paged Attention、MLA、GatedDeltaNet 等算子效率。
GEMM/MoE：关注小 Shape GEMM、Grouped GEMM、AGMM、Dispatch/Combine 和专家负载。
Sampling：优化 Top-k/Top-p、Penalty、Logprob 和投机解码验证算子。
量化算子：使用 W8A8/W4A8、动态量化及融合反量化，减少计算量和访存。
数据布局：通过 Weight NZ、KV NZ 或预转置缓存，减少运行时格式转换。

## 其他

此外还有内存问题、精度问题比较难搞，内存目前只遇到两种一种是OOM一种是长稳运行有泄露内存使用一直增加，精度问题是精度数据集测试掉点。

这类问题一般都是引入优化点导致的，最好在每天加入优化点后测一下精度，内存一直增加一般隔几天晚上挂个长稳。尽量在优化中同步发现问题。

### 精度分析

先开确定性计算https://3ms.huawei.com/km/blogs/details/21281257

export HCCL_DETERMINISTIC=true

export CLOSE_MATMUL_K_SHIFT=1

有个工具可用，但是难用的一批

https://clouddevops.huawei.com/domains/48585/wiki/6809/WIKI2025121501293

### 内存分析

只能全量搜索时，把图关掉，然后用下面的工具可以方便查看oom位置。

结果可视化网站 https://docs.pytorch.org/memory_viz

_compute_kv_cache_bytes是npu_worker.py下控制dummy_run前的代码，这里控制要生成多少kv cache。定位到这里存在oom 用memory snapshot工具分析。将代码插入到forward之前和之后。

```python
torch_npu.npu.memory._record_memory_history(enabled='all', context='all', stacks='all', max_entries=9223372036854775807, device=None)
```

enabled：（【None, "state", "all"】，可选），默认为“all”。
 None，禁用记录内存历史记录。
 "state"，保留当前分配内存的信息。
 "all"，另外保留所有alloc/free调用的历史记录。
context（【None,"state","alloc","all"】，可选），默认为“all”。
 None，不记录任何回溯。
 "state"，记录当前分配内存的回溯。
 "alloc"，另外保留alloc调用的回溯。
 "all"，另外保留free调用的回溯。
stacks（【"python", "all"】，可选），默认为"all"。
 "python"，包括Python,FrameScript和traceback中的回溯
 "all"，另外包括C++框架
max_entries（int，可选）
在记录的历史记录中保留最多max_entries的alloc/free事件。

p节点oom了，可以看到分配内存随时间的情况

切换Allocator state history可以看到哪一行引起了oom

D节点没爆内存，走到最后的分支

工程师承担三项关键职责：

定义优化目标和系统约束

构建智能体可直接使用的反馈环境

审查涉及系统架构、异步并发和生产风险的关键变更。

在此框架下，智能体提出假设、实施变更并运行实验，然后利用反馈来保留、修改或放弃其当前方法。正确性、稳定性和端到端性能共同构成最终的验收标准。

# 均衡策略

deepinfery路由包含entrypoint做网关，对prefill、decode、vison encoder都有独立的balance策略（dplb），内部还有EPLB策略。目前这部分只有EPLB部分开源，网关和路由部分只有描述和部分数据（但是还是很有参考意义）。EPD分离目前是集群常用方法，在此之上ds还做了个3fs的外挂kvcache存储系统。

3FS（Fire-Flyer File System）是 DeepSeek 开源的高性能分布式文件系统，主要服务于 AI 训练和推理。 它把多台存储服务器上的 SSD，通过高速 RDMA 网络组织成一个共享存储系统。[GitHub](https://github.com/deepseek-ai/3FS)

你可以把它理解成：整个计算集群共同使用的一块大型高速“共享硬盘”。

它主要提供这些能力：

- 大容量：汇集多台机器的 SSD 空间。
- 高吞吐：大量计算节点可以并行读取和写入。
- 统一访问：计算节点可以访问同一套文件和目录。
- 可靠存储：由系统处理数据一致性和存储节点故障。

它可以保存训练数据、模型 checkpoint，以及推理产生的 KV Cache。放到刚才的 DeepInfer 场景中，3FS 就是外部 KV Cache 的底层存储：KV Cache 服务负责判断命中了哪些前缀，3FS 负责把对应数据存好、读出来。

- 3fs系统中每台机器有 20 块 30.73 TB SSD，单台接近 600 TB；要求读 40 GB/s，写 5 GB/s。
- 按 PCIe 4.0 时代估算，20 块理论上读能到 150 GB/s、写 82 GB/s。
- KV cache 所有用户的存储，SSD 一直接收较高的读写流量。

## prefill

Prefill是compute bound使用小 EP，Decode 用 Wide-EP，没开 TP （TP 用峰值吞吐换延迟，延迟卡点时可以不开）。文档说不开CP，实际代码里world = dp × cp。对于PP，V4.1 跨层共用 KV cache，模型训成每一层都不一样，天生也对 PP 不友好（虽然也能用就是了）。

从结果看，Prefill 只要能用满本卡算力，EP4 扩到 EP8 不改善总吞吐。实际开的ep4，decode给的ep64。

prefill侧不做cache aware，因为已经有了前缀的全局池化，不用一直追着一张卡发送，那prefill load balance这部分就只用考虑请求的压力--->指标应该是要计算的token长度，即 worker上请求的 total tokens - hit tokens = compute tokens 作为指标。那么按照这个思路，前缀命中不在 Prefill Load Balancer 里做。Entrypoint 对 kvcache-store 做哈希链前缀匹配，知道需要计算的token长度，再给prefill load balancer下发。任意 prefill 机器都能命中任意前缀，DP 组之间按剩余算力配额拉活。组内把请求交给当前配额负载最低的 rank。

单 GPU 上的二次成本模型 cost(q, c) 里，q 是这一步 prefill 要新算的 token ，数c 就是已经算过的前缀长度，chunk 大小是拿这个已知命中长度去解还剩多少时间预算。这个模型可以由离线profiling构建。（这里我个人认为很有价值，之前我也发现这个部分非常重要，在特定场景需要对推理后端能力建模以精细化请求调度）

在这个能力的基础上能够做到按时间预算组 batch，不固定 chunk size，调度队列FIFO，不带有优先级，一个batch能放入就放入，放不进去就切chunk。但是我实际查阅代码并不是按照时间预算，实际实现为tokens长度，限制主要在max-num-batched-tokens和max-num-seq。

基于配置项

--max-num-batched-tokens：每步 batch 的 token 总预算（如 examples 里 32768）→ 决定 chunk 上限
--chunked_prefill=True（arg_utils.py:42）：允许把单请求切多步；False 则 prompt 必须一步装下（截断到 max_num_batched_tokens，:112）
--cp N：chunk 必须取整到 2N 倍数

对于一个请求

取初始长度：seqlen_q = prompt 总长度 − 已计算/已缓存的 token 数。

batch 剩余预算：如果放不下，就把 seqlen_q 截到剩余预算。cp_size > 1 时，计算可用预算要按 2 × cp_size 向下取整；这不要求最终的 seqlen_q 一定是该数的倍数。

checkpoint 限制：如果本次切片会跨过下一个 chunk_checkpoint，就先截在该 checkpoint。

避开图片内部：如果当前切点落在图片 token 中间，尝试扩到整张图之后；扩完超出 batch 预算时，就退到整张图之前，把图片留给下一 chunk。

决定能否调度：若切片比请求剩余 prompt 短，而 chunked_prefill=False，本轮不调度该请求；若最终 seqlen_q < max(lookahead_tokens, 1)，也不调度。

计入 batch：通过检查后，才把它加入本轮。cp_size > 1 时，batch 已用预算按 2 × cp_size 向上取整计入；请求实际计算的仍是 seqlen_q 个 token。

相关配置就三个
--max-num-batched-tokens：每步 batch 的 token 总预算（如 examples 里 32768）→ 决定 chunk 上限
-- chunked_prefill=True（arg_utils.py:42）：允许把单请求切多步；False 则 prompt 必须一步装下（截断到 max_num_batched_tokens，:112）
--cp N：chunk 必须取整到 2N 倍数

还有比较工程化的是Prefill按上下文长度分 4 个桶 <16K、16-64K、64-256K、≥256K。分桶的原因：

1. attention 和上下文长度不是线性关系，同样 1K token，500K 上下文的比 10K 的慢；不同长度下 attention 和 MoE 的比例不同。
2. 所有机器共享 3FS，上下文增长时请求在桶之间迁移，不降低命中率
3. 引擎也会按负载在桶之间迁移（都是 prefill worker），每个桶有自己的单 batch 算力配额上限

引擎按算力配额主动领取请求，各档的 Prefill engine 数量动态调整。跨 DP 组，engine 按剩余算力配额领取请求；组内再将请求分给当前配额负载最低的 DP rank。引擎按照待处理的请求和自己剩余的预算拉取request（引擎使用消息队列主动拉取？这和之前路由主动下发就有很大区别了，都是我的猜测。）

## decode

Decode 是 memory bound，EP 用通信换带宽，每卡留出更多显存，撑更大的 batch、放更多冗余专家。

decode load balancer同时看两种负载。一个 rank 上的请求数影响每步处理的 batch 大小；这些请求的 KV 总长度影响 attention 和 KV 读取压力。只按请求数选，可能把长上下文堆到一起；只按 KV 长度选，又可能让某张卡承担过多并发。DeepInfer文档说借鉴DualPath的组内算法。

对于本轮可能分配的待处理请求集合 R

结果就是偏差可接受时优先平衡请求数；偏差过大时优先照顾 KV 负载。短请求去高 KV 卡、长请求去低 KV 卡。（不过具体实现还没公开，只能通过DualPath去管中窥豹）

## encoder

Encoder 单卡部署，卡的形态都可以跟prefill和decode不一致，按照最小负载分发即可。

## EPLB

EPLB 的核心是降低每一步负载最高的那张卡的负载。在 worker 数量和专家槽位固定的条件下，EPLB 通过调整专家分布，使观测窗口内各步最大负载的总和尽可能小，从而减少其他卡的等待时间，提升整体执行效率。

在deepseek的实现中，以冗余专家配合重排实现了在线EPLB

- 重排：按观测到的专家负载重新分配到各卡，不增加显存。分静态（启动时指定）和动态（在线）。
- 冗余：一个专家的权重copy后放在多张卡上，decode 时会多读权重。冗余越多收益越小，需要trade off。

Prefill 每卡冗余 4 个专家，窗口 100 步，每 1000 步重排一次。中间 900 步的统计会被覆盖，只看最近 100 步。

Decode 每卡冗余 1 个专家，窗口 1000 步，每 10000 步重排一次。

重排时同步搬权重：同一个 NVLink 域内走 NVLink，跨域走 NCCL的batch_isend_irecv 点对点。重排频率对p和d都大约十分钟一次

1. 在线统计：记录最近 N 步的专家负载

EPLB的在线统计记录每个专家在每一步收到了多少 token，保留最近 N 步的记录，供 EPLB 调整专家分布。

流程：MoE 分发并计数 → 写入本卡 N 步环形窗口 → 满足重排条件时跨卡汇总 → 调整专家布局。

- 分发时计数。 普通 MoE 路径把 expert_count 传给 DeepEP dispatch；Mega MoE 路径也把同一个计数张量传给对应算子。
- 每卡保存历史。 expert_count 按层记录本卡各物理专家槽位收到的 token 数，包括冗余副本。参与重排统计的步骤会把本步计数复制到本卡的环形窗口，覆盖最旧记录；完成重排更新和独立的负载监控统计后，再清零当前计数器。窗口大小 N 可配置，源码默认 100。
- 触发重排时跨卡汇总。 先按当前映射，将本卡各物理副本的历史计数归并到对应的逻辑专家；再对 EP 组执行 all_reduce，得到各逻辑专家最近 N 步的全组负载，供副本分配和 GPU 放置使用。

2. 冗余副本：冗余给最热专家

- 估算每份副本的负载。 根据“专家收到的 token 数 ÷ 副本数”估算每个专家的负载（包括副本）。
- 逐个尝试增加副本。对窗口中的每一步，先找出当前负载最高的专家。假设给它增加一份副本，重新计算这一步的最大副本负载，并更新“副本给该专家”这一候选方案的评分
- 确定冗余专家。 沿step维度汇总 values，选择总分最低的专家，得到 redundancy_indices。随后更新该专家的副本数和物理槽位映射，循环评估下一份冗余副本，直到冗余专家额外名额用完。
- 专家按负载装箱。热专家副本和冷专家组合放在一张卡上。

3. 运行时选择副本：按本地规则分散 token

选中专家后，从该专家的多个副本中选择一个（K= i mod c）

其中，c 是专家的副本数，i 是 token 在来源 GPU 当前批次中的序号，rank是来源 GPU 的 EP rank。

例如，专家有两个副本，在一个batch中有 4 个0号位置的token 都选中了它，那么 GPU 0、2 选择副本 0，GPU 1、3 选择副本 1。加入 rank 偏移，可以打乱让分发尽可能到专家所有副本。

测试EPLB（from vllm project share）

端到端快约 2%，收益几乎全来自重排（DeepInfer EPLB ablation: EP8 · 2×4 GB300 · SWE-smith prompts · c512）

重排后的单步加速：

- prefill step：+4.1% / +5.3% / +5.9% / +5.8%（对应各配置）
- decode step：-1.0% / +2.4% / +2.6% / +2.2% / +1.2%

负载均衡度（moe_lb = 最忙 rank / 平均）：1.489 → 1.494 → 1.255 → 1.203 → 1.187 → 1.176（1.0 = 完全均衡）

测试中每 800 步重排一次（200 步窗口），每次停顿约 1s，消融实验仅冗余不重排收益没收益（端到端重排1.8%，冗余0%），重排prefill收益大于decode（端到端5%和2%）

## SWA bounded replay

### 存储系统

V4.1 的两种 KV 分开存

|  | Block KV (CSA) | SWA KV |
| --- | --- | --- |
| 内容 | top-k + 压缩后的 KV | 最近 128 个 token 的滑动窗口 |
| 显存分配 | 按 128 个 token（压缩前）分页，每个请求一张 block table | 每个请求一个固定槽位（StateBlock） |
| 持久化 | 3FS | 本机内存，只在 128 的整数倍位置存快照 |
| 跨机命中 | 任何机器直接读 | Entrypoint 记录快照在哪台机器，走 400G VLAN 拉回来 |

KV block换入GPU时有四种搬法，区别在固定开销和会不会影响前向调度

1. Copy engine 逐个拷贝：每块调一次 cudaMemcpyAsync，每次是一个独立的 DMA 操作，不占 SM
2. Copy engine 批量拷贝：cudaMemcpyBatchAsync（CUDA 12.8 之后），一次调用交一批拷贝给 copy engine，不占 SM，但 batch 大小要控制，CPU 提交也有开销
3. SM gather：写个 kernel 用 SM 直接读 host 内存写到显存，要占 SM，而且和前向 kernel 在同一个 GPU 队列里
4. GDR：网卡做 RDMA write，从 shm 直接写到显存，不占 SM，换入线程也不调 CUDA API。

DeepSeek 选的是 GDR主要原因是 64K token 对应 512 个 block；每层合计约 11.1 MiB，但是block是分散的512段每段都要找到各自的源地址和目标地址，在 CUDA copy engine 上效果不好，因此生产换入路径采用 GDR，让 RDMA 网卡搬运，以避免占用 SM 并充分利用 PCIe 带宽。（不过这里没开源，不知道具体实现）

命中长度看 block KV，SWA 快照缺失时重算最后 128 个 token

[看看这个](https://vllm.ai/blog-assets/interactive_pages/dsv41-swa-replay.html)

- 先查 block KV，得到 L1：128 的倍数，最多到 L - 134，公开示例把实际保留尾段设为 140。
- 重算只为重建 SWA，block KV 复用、不覆盖
- 重算时注意力窗口截断在这 128 个 token 内（bounded replay），得到的是近似的 SWA
- SWA 丢了代价是常数，和上下文多长无关

Encoder SWA KV 不放入长期缓存，放进分布式 host 内存池；每台机器拿出约 10% host DRAM，TTL 只有分钟级。Encoder 的 global KV 命中而 SWA 失效时，走 bounded replay。Decoder SWA KV从 prompt 尾部 128 窗口重建，供后续 decode 使用，不用于前缀持久缓存。

## Dspark置信度变长验证

DSpark按接受率决定每个请求验证几个 token

- Confidence head 预测每个 draft token 的接受率
- 大 batch 下固定投 5 个去验证代价高
- 按接受率和离线 profile 的吞吐曲线，动态决定每个请求验证几个
- 每步验证的 token 数从 5 降到 3.2-4.4，平均接受长度基本不变 (3.29 vs 3.20)

第一级：确定验证 token数量（total_q）
因为decode在replay时，耗时是阶梯分布，因此需要尽可能凑满一步的token数量。按照前一步的信息把所有请求的所有 draft 位按期望收益从高到低排队，先每个request保底1个token的基础上逐个往 batch 里加draft的验证token，每加一个都算一次"当前总期望收益÷当前预测耗时"，取吞吐最高的点停止。这里收益曲线是有高点的，因此可以有效排除低收益的token。
第二级：total_q 定了，怎么分给每个请求
使用前一步的信息把 (请求, 位置) 按置信度全局排序，前 total_q − num_seqs 名入选，每个请求验证长度 = 1 + draft中高置信度的tokens
效果就是：置信度高的请求验 5 个，置信度普遍低的请求只验 2-3 个。
