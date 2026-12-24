---
title: vLLM Model Runner：V1 和 V2
description: 对照 Model Runner V1 和 V2 的 persistent batch、异步调度、sampler 和其他特性。
date: 2026-12-23
tags:
  - vLLM
draft: true
---

# vLLM Model Runner：V1 和 V2

这一份是 [框架学习](../README.md) 里的 Model Runner 部分。名词用代码里的英文，说明用中文。函数短就贴原码，长就写它做哪几步，并链到 [vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。代码块里的中文注释是加上的，上游源码里没有。

Scheduler 分给这次 forward 的 block id，由 [KV cache](../kv-cache/README.md) 那一侧的 `KVCacheManager` 分配。

Model runner V2 把长期状态和本步输入分开，让设备直接消费设备上的结果，并用独立快照和缓冲池分开 CPU 与 GPU 的内存访问。目标是降低每一步执行的管理成本：CPU 下发一次，GPU 执行，结果回到 CPU。

提问稿仍在原来的 [vllm-mrv2-learning-plan/prompts](../../vllm-mrv2-learning-plan/README.md)。

| 节 | 内容 |
|------|------|
| [V1 和 V2 差在哪](#v1-和-v2-差在哪) | 两层解耦、官方九条主张、三处差别，以及什么配置走 V2 |
| [Persistent batch 和 input preparation](#persistent-batch-和-input-preparation) | Persistent batch：`condense` 与 `idx_mapping`，block table 怎么写到 GPU，以及 `input_ids` 怎么填 |
| [Async scheduling](#async-scheduling) | 异步调度：batch queue 优先排下一批，V1 的 `synchronize`，V2 的 `UvaBufferPool`，以及 V1 采样前仍可能等待 D2H |
| [Sampler](#sampler) | Sampler：参数放进 slot，V1 和 V2 的 7 处不同，为什么换成 Triton，以及 Triton 算子表 |
| [V2 其他特性](#v2-其他特性) | V2 其他特性：GPU 上准备输入和 UVA、模块拆分、`dummy_run`、`CudaGraphManager`、融合多步 draft 解码 |

## V1 和 V2 差在哪

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

V1 的 `GPUModelRunner` 在 [`gpu_model_runner.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py)。V2 的同名类在 [`vllm/v1/worker/gpu/`](https://github.com/vllm-project/vllm/tree/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu)。Worker 在 [`_make_model_runner`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_worker.py#L567-L583) 里二选一。官方设计说明是 [`docs/design/model_runner_v2.md`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/docs/design/model_runner_v2.md)。

### 两层解耦

Engine 从 V0 到 V1，把 Scheduler 和 Worker 的责任拆开：Scheduler 是控制面，Worker 是数据面。每个 EngineCore 有一个 Scheduler，管理一组 Worker。

Model runner 从 V1 到 V2，再把 request 下发这一段在 CPU 和 GPU 之间拆开。目标是降低 GPU 执行对 CPU 中间处理和同步等待的依赖，让 CPU 编排和 GPU 执行重叠。一步推理收成：CPU 下发一次，GPU 执行，结果回到 CPU。

设计上把长期状态和本步输入分开，对应 persistent batch。设备直接消费设备上的结果。独立快照和缓冲池把 CPU 写的内存和 GPU 读的内存分开，去掉访存竞争。最终要降的是每一步执行的管理成本。

官方设计说明把这些拆成九条主张：

| # | 主张 | 针对 V1 的什么 |
|---|------|----------------|
| 1 | Persistent batch 重做 | 持久状态 tensor 直接当本步输入，请求进出要整表重排，还要另存 `CachedRequestState` |
| 2 | Async-first | 异步调度是后补的，核心循环里仍有 CPU 同步 |
| 3 | 去掉 async barrier | 用屏障保护复用的 pinned buffer，容易漏、组织僵硬、重叠变少 |
| 4 | `StagedWriteTensor` | block table 这类大 tensor 每步整段 H2D |
| 5 | GPU 上准备输入、处理输出 | Python 拼 `input_ids` / `positions` 是 CPU 瓶颈；投机解码时 CPU 还不知道某些值 |
| 6 | Triton sampler | 每步重建 `SamplingMetadata`；投机解码要把参数复制成 logits 行数；logprobs 先物化整张词表 |
| 7 | 模块化 | `gpu_model_runner.py` 单文件过大 |
| 8 | `dummy_run` 不再包办所有假跑 | profiling、compile、CUDA graph、warmup、DP 空转挤在一个函数里，容易和 `execute_model` 漂移 |
| 9 | 显式管理 CUDA graph | V1 的图藏在 wrapper 里，难推理、难扩展 |

下面三张表是其中最核心的三处差别。

| | V1 | V2 | 说明 |
|--|----|----|------|
| Persistent batch | 这些 tensor 就是这一 step 的 model input。Request 结束要 `condense()` 把后面的 row 往前挪 | 每个 request 一个固定 slot。这一 step 的 input 用 `idx_mapping` gather 出来 | [Persistent batch](#persistent-batch-和-input-preparation) |
| Async scheduling | `synchronize_input_prep()` 等上一 step 的 H2D 结束，CPU 才能改同一块 pinned memory。`_to_list()` 在 sample 之后立刻 `synchronize` | CPU 写的 tensor 不 pin。每 step 拷到 pool 里的另一个 buffer，GPU 读那一份。`AsyncOutput.get_output()` 才 `synchronize` | [Async scheduling](#async-scheduling) |
| Sampler | `SamplingMetadata` 每 step 重建。Speculative decoding 里 `expand_batch_to_tokens` 把 temperature 复制成和 logits 行数一样长 | Temperature 留在 request 的 slot 上。`gumbel_block_argmax` 用 `expanded_idx_mapping` 查 | [Sampler](#sampler) |

### 哪个配置走 V2

[`use_v2_model_runner`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/config/vllm.py#L703-L740) 按这个顺序返回：

1. 配了 HiSparse：返回 V2。`VLLM_USE_V2_MODEL_RUNNER=0` 会抛 `ValueError`。
2. 配了 watermark：返回 V2。设成 `0` 只打一条日志。
3. 环境变量有值：用这个值。
4. 没有 Triton：V1。
5. [`_get_v2_model_runner_unsupported_features`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/config/vllm.py#L3011-L3045) 非空：V1。里面是 `external_launcher` 且 pipeline parallel > 1、speculative method 为 `suffix` 或 `custom_class`、EAGLE 的 parallel drafting、异构词表的 draft model，以及打开 micro-batch 时并进来的 DBO 项。
6. 其余：V2。

调用方如果已经认定要用 V2，同一份清单改走 `_validate_v2_model_runner()`，命中就抛异常。

[`_get_v1_model_runner_unsupported_features`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/config/vllm.py#L3047-L3093) 是 V1 拒绝的配置：PCP、pipeline parallel 加 async scheduling、DSpark、adaptive verification、draft `lm_head` 量化、sliding 和 full attention 混用的 DFlash、带 candidate head 的 DFlash、diffusion、batch-sharded sampling。注释写明 candidate head 在 V1 上会走 `DFlashProposer`，效果退化成 DFlash1。同函数注释也写明 MRV1 已 deprecated，pipeline parallel 加 async scheduling 这个组合不修，直接禁用。

## Persistent batch 和 input preparation

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

Persistent batch 用于跨 step 保存和复用请求状态，减少重复构建输入的开销。

V1 直接将这些持久化 tensor 用作当前 step 的模型输入，因此它们的行必须保持紧凑，并与本轮 batch 的请求顺序一致；请求加入、退出或顺序变化时，往往需要搬动和重排数据。

V2 将状态存储与输入组织分开：每个活跃请求在 `RequestState` 中占用固定槽位，每一步再通过 `idx_mapping`，按本轮 batch 的顺序提取所需数据，组装成 `InputBatch`。这样，batch 顺序可以变化，请求状态的存储位置无需跟着调整。

### 为什么 V1 要 `condense`

Attention 读的就是 persistent batch 里 block table 的前 `num_reqs` 行。中间一个 request 结束，这一行空了，后面的 request 还停在原下标，和 model input 对不上。所以要把后面的 row 往前挪。

[`remove_request`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L523-L532) 的 docstring 要求调用后必须再调 `condense()`。[`condense`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L698-L730) 做的事：从高位找非空 request，填进低位的空槽。跟着搬的有：

- [`swap_states`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L580-L587)：交换两个下标上的 token 前缀
- 同一次 `condense` 里把 `generators[旧下标]` 改挂到新下标（[第 809–811 行](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L809-L811)）
- [`BlockTable.move_row`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/block_table.py#L137-L146)：在 numpy 上把一行 block id 拷到目标 row，源 row 清零

Row 会被别的 request 盖掉，所以 V1 另存一份 [`CachedRequestState`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L35-L74)。

### 四个请求走一遍

`max_num_reqs = 4`。A、B、C、D 都在 batch 里，这一 step B 结束，还要跑 A、C、D。三步都是同样长度的 decode，没有 draft token。

V1 的 `add_request` 从低位空槽往上填，所以开始时行号就是加入顺序。V2 的 `free_indices` 初始是 `[0, 1, 2, 3]`，`pop()` 从尾部拿，所以 A 拿到 slot 3，B 拿到 2，C 拿到 1，D 拿到 0。

| 请求 | V1 开始 | V1 `condense` 之后 | V2 slot | V2 这一 step gather |
|------|---------|-------------------|---------|---------------------|
| A | 行 0 | 行 0 | slot 3 | batch 0 ← slot 3 |
| B | 行 1 | 删除 | slot 2 还回 `free_indices` | 不在这一 step |
| C | 行 2 | 行 2 | slot 1 | batch 1 ← slot 1 |
| D | 行 3 | 行 1 | slot 0 | batch 2 ← slot 0 |

V1 这一 step 读到的三行是 A、D、C。D 从行 3 搬到行 1，token、temperature、`Generator`、block table 跟着行号走。V2 的 slot 不动，batch 顺序只写在 `idx_mapping = [3, 1, 0]` 里。

```mermaid
flowchart TD
  sched["scheduler: B finished, 这一 step 跑 A C D"]
  sched --> v1r["V1 remove_request"]
  sched --> v2r["V2 remove_request"]
  v1r --> hole["行 1 = None"]
  hole --> cond["condense: D 从行 3 搬到行 1"]
  cond --> mv["move_row, Generator 改下标"]
  mv --> prep["index_select token_ids_cpu 的前 3 行"]
  prep --> gpu["copy_to_gpu, attention 读 gpu 前 3 行"]
  v2r --> free["free_indices.append, A C D 的 slot 不动"]
  free --> sort["sort_batch_req_ids 得到 A, C, D"]
  sort --> idx["idx_mapping = 3, 1, 0"]
  idx --> ker["kernel: slot = idx_mapping 的 batch 行"]
```

#### V1：挖洞，再把行搬紧

[`remove_request`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L523-L541) 只把这一行标空：

```python
def remove_request(self, req_id: str) -> int | None:
    """This method must always be followed by a call to condense()."""
    req_index = self.req_id_to_index.pop(req_id, None)
    if req_index is None:
        return None
    self.batch_update_builder.removed_append(req_index)
    self._req_ids[req_index] = None
    self.block_table.clear_row(req_index)
```

[`_update_states`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L1191-L1487) 对 finished 和这一 step 没排上的请求都调它，新请求先填低位空槽，最后 `self.input_batch.condense()`。

这个例子里 `num_reqs` 还剩 3，空槽是行 1，`last_req_index` 算出来是 3。[`condense`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L722-L811) 把 D 搬下去：

```python
last_req_index = num_reqs + len(empty_req_indices) - 1
empty_index = self.batch_update_builder.peek_removed()
req_id = self._req_ids[last_req_index]
self._req_ids[empty_index] = req_id
self._req_ids[last_req_index] = None
self.req_id_to_index[req_id] = empty_index
self.token_ids_cpu[empty_index, :num_tokens] = self.token_ids_cpu[
    last_req_index, :num_tokens
]
self.block_table.move_row(last_req_index, empty_index)
generator = self.generators.pop(last_req_index, None)
if generator is not None:
    self.generators[empty_index] = generator
```

[`move_row`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/block_table.py#L137-L146) 在 numpy 上把一整行 block id 拷到目标行，源行清零。

搬完后，[`_prepare_inputs`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L1930-L1975) 用行号 `0 .. num_reqs-1` 当模型输入。`req_indices` 是把每个请求的行号按这一 step 的 token 数重复，再去 `token_ids_cpu` 里取：

```python
num_reqs = self.input_batch.num_reqs
self.input_batch.block_table.commit_block_table(num_reqs)
req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)
token_indices = positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
torch.index_select(
    self.input_batch.token_ids_cpu_tensor.flatten(),
    0,
    token_indices_tensor,
    out=self.input_ids.cpu[:total_num_scheduled_tokens],
)
```

[`commit_block_table`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/block_table.py#L181-L190) 把前 `num_reqs` 行拷上 GPU。Attention 读 `gpu[:num_reqs]`。行没压紧的话，中间的空行会进模型。

#### V2：slot 不动，`idx_mapping` 指出这一 step 读哪一行

[`add_request` / `remove_request`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/states.py#L91-L134)：

```python
req_idx = self.free_indices.pop()
self.req_id_to_index[req_id] = req_idx
self.index_to_req_id[req_idx] = req_id

req_idx = self.req_id_to_index.pop(req_id, None)
self.index_to_req_id.pop(req_idx, None)
self.free_indices.append(req_idx)
```

没有 `condense`，也没有 `CachedRequestState`。Preempt 和正常结束走同一条删除。[`finish_requests`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1165-L1176) 把 `preempted_req_ids` 并进 `finished_req_ids`。再次调度时重新 `add_request`，拿到的是当时 `free_indices` 里的空 slot，可以不是上次那个。

这一 step 的顺序在 [`gather_batch_req_state`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1302-L1312) 里排。它排 req id，不改 `RequestState`：

```python
req_ids = sort_batch_req_ids(
    num_tokens_per_req, draft_tokens, self.decode_query_len
)
idx_mapping_np = np.fromiter(
    map(self.req_states.req_id_to_index.__getitem__, req_ids),
    dtype=np.intp,
    count=num_reqs,
)
```

[`sort_batch_req_ids`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L2456-L2468) 把带 draft token 的放前面，再把 query 长度等于 `decode_query_len` 的放前面，最后按 token 数。这个例子里 A、C、D 的 key 相同，顺序保持 scheduler 给出的 A、C、D，所以 `idx_mapping` 是 `[3, 1, 0]`。

`idx_mapping[batch 下标] = slot`。后面的 block table 和 `input_ids` 都用它从 slot 取数据。

### Attention 的信息怎么写到 GPU

V1 的 persistent batch 前 n 行就是 attention 要读的行，所以每 step 把这 n 行整段拷上 GPU，不管这一 step 实际改了什么。

```mermaid
flowchart LR
  cpu["CPU 上 block table 的前 n 行"] --> h2d["copy_to_gpu"]
  h2d --> attn["attention 读 gpu 的前 n 行"]
```

[`CpuGpuBuffer.copy_to_gpu`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/utils.py#L139-L143) 和 block table 的提交：

```python
def copy_to_gpu(self, n: int | None = None) -> torch.Tensor:
    cpu, gpu = self.cpu, self.gpu
    if n is not None:
        cpu, gpu = cpu[:n], gpu[:n]
    return gpu.copy_(cpu.pin_memory() if PIN_MEMORY else cpu, non_blocking=True)

def commit_block_table(self, num_reqs: int) -> None:
    self.block_table.copy_to_gpu(num_reqs)

def get_device_tensor(self, num_reqs: int) -> torch.Tensor:
    return self.block_table.gpu[:num_reqs]
```

V2 在 GPU 上长期保存每个请求的 block table，每个请求占用固定的一行。新增 KV block 时，只更新该请求新增的 block 编号。执行当前 step 前，再由 GPU 按本轮 batch 的请求顺序，整理出一份供 Attention 使用的 block table。长期保存的表不跟着 batch 顺序反复调整，CPU 只提交发生变化的部分。

这里仍然要从 CPU 向 GPU 提交数据。V2 用增量更新和批量异步拷贝，减少 CPU–GPU 数据传输，并在 GPU 端完成 block table 的重排。没改的 slot 不动。

```mermaid
flowchart LR
  newb["这一 step 新加的 block id"] --> stage["stage_write 记到 slot 上"]
  stage --> apply["apply_write 写进持久 GPU tensor"]
  apply --> gather["gather: batch 行拷 idx_mapping 指向的 slot"]
  gather --> attn["attention 读 gather 出来的表"]
```

当请求新增 KV block 时，[`append_block_ids`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/block_table.py#L111-L130) 会调用 `stage_write`，先在 CPU 上记录“更新哪个请求、从哪一列开始、写入哪些 block 编号”，此时还不会修改 GPU 上的表。

随后，[`apply_staged_writes`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/block_table.py#L132-L144) 将这些更新集中提交到 GPU，写入对应的持久 block table。只有一个 KV cache group 时，直接调用 `apply_write`；存在多个 group 时，通过 `FusedStagedWriter` 将多个表的更新合并到一次 kernel 执行中，减少 kernel 启动次数。`apply_write` 把暂存的行号、起点、内容打成三段，拷上 GPU，再写回持久 tensor（[`buffer_utils.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L196-L211)）。细节见 [Async scheduling](#async-scheduling) 的 staged write。

执行 Attention 前，[`_gather_block_tables_kernel`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/block_table.py#L251-L276) 再按本轮 batch 的请求顺序，从持久表中提取数据，生成 Attention 使用的输入表。`req_idx` 表示请求在持久表中的固定行号，`batch_idx` 表示它在本轮输入表中的行号。上面的例子里，本轮顺序为 `[A, C, D]`，对应固定 slot 为 `[3, 1, 0]`，就依次将持久表的第 3、1、0 行复制到输入表的第 0、1、2 行。整个过程在 GPU 上完成，复制的只是 block 编号，实际 KV 数据的位置保持不变。

`_gather_block_tables_kernel` 里，`batch_idx` 是输出行，`req_idx` 是 slot：

```python
dst_row_ptr = dst_block_table_ptr + batch_idx * stride
req_idx = tl.load(batch_idx_to_req_idx + batch_idx)
src_row_ptr = src_block_table_ptr + req_idx * stride
block_ids = tl.load(src_row_ptr + offset, mask=offset < num_blocks)
tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)
```

### 长度信息

V2 将 `prompt_len`、`prefill_len` 等长度信息保存在 CPU 上。每个 step 开始前，先把这些信息复制到一块供 GPU 读取的缓冲区中，作为本轮的状态快照。GPU 执行当前 step 时，CPU 就能继续修改自己保存的状态，为下一步做准备，两者不会同时读写同一份数据。

这些缓冲区采用轮换使用的方式。GPU 正在读取缓冲区 A 时，CPU 将下一步的状态写入缓冲区 B；A 被再次使用前，必须保证 GPU 已经读完。缓冲池至少准备两块缓冲区；在该版本的 V2 异步调度配置下，数量为 `pp_size + 1`，用于容纳同时在途的多个 batch。

`prompt_len`、`prefill_len` 是 [`UvaBackedTensor`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L109-L124)：CPU 那份 `pin_memory=False`，每 step `copy_to_uva` 进 pool 的下一块 pinned buffer，GPU 读那一块。Pool 的槽数是 `max_concurrent_batches`，再和 2 取最大；V2 打开 async scheduling 时这个值等于 `pp_size + 1`（[`vllm.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/config/vllm.py#L578-L588)、[`buffer_utils.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L24-L26)）。`prompt_len` 是用户 prompt 的 token 数，`prefill_len` 是送进 model runner 的 token 数，preempt 恢复时可以带上已经生成、需要重算的 token，所以 `prefill_len >= prompt_len`。

在支持 UVA（Unified Virtual Addressing，统一虚拟寻址）的情况下，上面的快照仍位于 CPU 的锁页内存中，GPU 可以直接访问，无需先复制到显存。保存 token ID 的大表 `all_token_ids` 默认也采用这种方式，以节省显存并避免每步整表拷贝（[`states.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/states.py#L37-L51)）；GPU 读取 CPU 内存本身仍然存在数据传输开销。

### 这一 step 的 `input_ids` 从哪来

V1 和 V2 都可以直接复用 GPU 上的采样结果。两者的主要区别在于：V1 更多依赖 CPU 组织输入和计算位置映射，V2 则通过固定请求 slot，将更多输入组织工作交给 GPU kernel 完成。

#### V1：CPU 拼 token，异步时再在 GPU 上回填

V1 在 [`_prepare_inputs`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L1915-L1975) 中，根据当前 batch 的请求顺序，从 CPU 保存的 token 表中提取本轮输入。拼的位置就是上面的 `index_select`。

同步调度时，[`_prepare_input_ids`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L1731-L1868) 再把 `input_ids.cpu` 拷上 GPU。

开启异步调度后，上一轮生成的 token 可能仍保留在 GPU 上。CPU 历史里对应位置先写成占位 `-1`。`_prepare_input_ids` 用 [`_compute_prev_positions`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L1716-L1729) 算出当前行对应上一轮的哪一行，再把这些 token 直接写入 GPU 输入缓冲区。V1 的异步路径把 GPU 上的采样结果直接写进本步输入。CPU 仍需要维护前后两轮的请求位置关系，并构造复制或 scatter 所需的索引。

```mermaid
flowchart TD
  rows["token_ids_cpu 的前 num_reqs 行"] --> sel["按行号 index_select"]
  sel --> cpu["input_ids.cpu"]
  cpu --> sync{"异步调度且上一轮 token 还在 GPU?"}
  sync -->|否| h2d["copy_to_gpu"]
  sync -->|是| map["_compute_prev_positions"]
  map --> scatter["GPU 上 copy_ 或 scatter_ prev_sampled_token_ids"]
  h2d --> ids["input_ids.gpu"]
  scatter --> ids
```

Batch 没变、也没重排时，直接 `copy_` 一段：

```python
self.input_ids.gpu[:num_common_tokens].copy_(
    self.input_batch.prev_sampled_token_ids[:num_common_tokens, 0],
    non_blocking=True,
)
```

顺序变了，就按 CPU 算好的下标 `scatter_`：

```python
self.input_ids.gpu.scatter_(
    dim=0,
    index=sampled_tokens_index_tensor,
    src=self.input_batch.prev_sampled_token_ids[
        prev_common_req_indices_tensor, 0
    ],
)
```

采样之后，如果下一步的 penalties、bad words 或自定义 processor 需要 CPU 上的真实历史 token，V1 仍会调用 [`update_async_output_token_ids`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L1038-L1062)：等 D2H 完成，再用真实 token 替换占位值。这条等待发生在采样前。拼 `input_ids` 走 GPU 回填，采样参数走 CPU 历史。见 [Async scheduling](#async-scheduling)。

#### V2：`idx_mapping` 查出 slot，kernel 填 token

V2 先把本轮请求顺序对应的 `idx_mapping` 传到 GPU。GPU kernel 再通过该映射找到每个请求的固定 slot，根据请求所处阶段填充 `input_ids`。CPU 不在这条路径上拼 token。

```mermaid
flowchart TD
  map["idx_mapping 的 batch 行 = slot"]
  map --> pf{"num_computed 还小于 prefill_len?"}
  pf -->|是| all["从 all_token_ids 这个 slot 的 num_computed 处取出 query"]
  pf -->|否| last["写入 last_sampled_tokens 这个 slot，以及 draft_tokens 这个 slot"]
  all --> ids["input_ids"]
  last --> ids
```

Prefill 阶段，从请求保存的 token 序列中，读取本轮尚需计算的部分。[`_prepare_prefill_inputs_kernel`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L286-L302)。`num_computed >= prefill_len` 就直接返回，这条请求交给 decode 那段：

```python
batch_idx = tl.program_id(0)
req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
request_ptr = all_token_ids_ptr + req_state_idx * all_token_ids_stride
# 从该请求保存的 token 序列里，取出本轮还要算的部分
tokens = tl.load(request_ptr + num_computed + block, mask=mask)

# 写入本轮 input_ids 中属于该请求的区域。
tl.store(
    input_ids_ptr + query_start + block,
    tokens,
    mask=mask,
)
```

这里的 `all_token_ids` 默认可以保存在 UVA 映射的 CPU 内存中，由 GPU kernel 直接读取。GPU 上组织输入时，源数据仍可以留在这块 CPU 内存里。

Decode 阶段，直接读取该 slot 对应的上一轮采样 token，以及投机解码的 draft token。[`_combine_sampled_and_draft_tokens_kernel`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L421-L464)。`seq_len <= prefill_len` 说明还在 prefill，这里不写。否则把该 slot 上一步 sample 出的 token 写到这条 logits 的起点，draft token 写到末尾：

```python
req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
if seq_len <= prefill_len:
    return
last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
tl.store(input_ids_ptr + logits_start, last_token_id)

# 将 draft token 放到该请求本轮输入区域的末尾。
tl.store(
    input_ids_ptr + query_end - num_draft_tokens + block,
    draft_tokens,
    mask=block < num_draft_tokens,
)
```

`last_sampled_tokens` 和 `draft_tokens` 都保存在 GPU 上，这条输入准备路径可以直接使用它们，无需 CPU 先读回 token 内容。完整 kernel 见 [V2 其他特性](#v2-其他特性)。

`query_start_loc` 的前缀和仍在 [`prepare_inputs`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1438-L1448) 里用 numpy 算。选 CUDA graph 在这些 kernel 之前，CPU 需要这个前缀和。

## Async scheduling

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。代码块里的中文注释是加上的，上游源码里没有。

异步调度的核心是：上一批还在 GPU 上执行时，CPU 就开始准备和提交下一批，不必每提交一批都等待结果。

`step_with_batch_queue` 通过队列管理这些“已提交、尚未取回结果”的批次：

- 队列还有空位：调度并提交新批次，暂时不等结果。
- 队列已满，或者没有新批次可提交：调用 `future.result()`，取回最早提交的批次结果；如果还没完成，就在这里等待。

为了让这个流程持续推进，Worker 还需要解决两个问题：

- 输入缓冲区不能被提前覆盖。上一批 GPU 仍在读取的数据，要等它用完后才能改写；下一批可以使用另一块缓冲区。
- 结果回传不能阻塞执行线程。将结果从 GPU 拷回 CPU（D2H）的等待交给输出线程，让 Worker 主线程继续处理下一批。

这里重叠的主要是 CPU 的准备工作、GPU 的计算和结果回传。

`step_with_batch_queue` 里队列没满就 `schedule`，再 `execute_model(non_block=True)`，然后 `return None`。这一步不取模型输出。队列满了才 `future.result()`，那时才等到上一批的结果。

```mermaid
flowchart TD
  sched["scheduler.schedule 下一批"] --> exec["execute_model，non_block=True"]
  exec --> full{"batch queue 满了?"}
  full -->|没满| ret["return None，不取输出"]
  ret --> sched
  full -->|满了| wait["future.result，这时才 get_output"]
  wait --> update["scheduler.update_from_output"]
```

### 队列没满就先排下一批

[`step_with_batch_queue`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/engine/core.py#L698-L773)：

```python
def step_with_batch_queue(self):
    """Schedule and execute batches with the batch queue.
    1. Try to schedule a new batch if the batch queue is not full.
    If a new batch is scheduled, directly return an empty engine core
    output. In other words, fulfilling the batch queue has a higher priority
    than getting model outputs.
    # 队列没满时，填队列比取模型输出优先。
    2. If there is no new scheduled batch, meaning that the batch queue
    is full or no other requests can be scheduled, we block until the first
    batch in the job queue is finished.
    3. Update the scheduler from the output.
    """
    batch_queue = self.batch_queue
    assert batch_queue is not None
    assert len(batch_queue) < self.batch_queue_size

    model_executed = False
    deferred_scheduler_output = None
    if self.scheduler.has_requests():
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        with self.log_error_detail(scheduler_output):
            exec_future = self.model_executor.execute_model(
                scheduler_output, non_block=True
            )
        # 把这一批交给 worker 后不等结果。
        if not self.is_mm_encoder_only:
            model_executed = scheduler_output.total_num_scheduled_tokens > 0

        if self.is_pooling_model or not model_executed:
            future = cast(Future[ModelRunnerOutput], exec_future)
        else:
            if not scheduler_output.pending_structured_output_tokens:
                grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
                future = self.model_executor.sample_tokens(
                    grammar_output, non_block=True
                )
            else:
                # 还要等上一批的 token 才能 sample。这批先不放进队列。
                deferred_scheduler_output = scheduler_output

        if not deferred_scheduler_output:
            batch_queue.appendleft((future, scheduler_output, exec_future))
            if len(batch_queue) < self.batch_queue_size and (
                model_executed or self.scheduler.has_requests()
            ):
                # 队列还没满，直接返回。这里不调用 future.result()。
                return None, model_executed

    # 队列满了，或者没有请求可排。
    future, scheduler_output, exec_model_fut = batch_queue.pop()
    model_output = future.result()
    # 这里才进到 get_output()，等到上一批的结果。
```

队列长度就是同时能在飞的批次数。[`core.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/engine/core.py#L220) 把 `batch_queue_size` 设成 `max_concurrent_batches`。[`vllm.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/config/vllm.py#L578-L588)：

```python
self.batch_queue_size = vllm_config.max_concurrent_batches

def max_concurrent_batches(self) -> int:
    pp_size = self.parallel_config.pipeline_parallel_size
    if self.scheduler_config.async_scheduling:
        if self.use_v2_model_runner:
            return pp_size + 1
            # async scheduling 且走 V2。pp_size == 1 时就是 2，能重叠两批。
        if pp_size <= 1:
            return 2
            # 同一配置下 V1 只有 pp_size <= 1 才是 2。
    return pp_size
```

[`GPUModelRunner.__init__`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L242) 把这个数交给 pool。[`set_default_max_concurrency`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L24-L26) 再和 2 取最大。async scheduling 且 V2 时 `pp_size + 1` 已经不小于 2，所以 pool 的槽数就等于 `batch_queue_size`。

```python
set_default_max_concurrency(vllm_config.max_concurrent_batches)

def set_default_max_concurrency(n: int) -> None:
    global _DEFAULT_MAX_CONCURRENCY
    _DEFAULT_MAX_CONCURRENCY = max(2, n)
    # 槽数至少 2。V2 开 async 时 n = pp_size + 1，和队列长度相同。
```

这个数是在飞的批次数，不是这一步里有多少个 request。

### V1 还是要等

下一批已经排进来了，worker 里改 persistent batch 之前先停住。[`execute_model`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L3969-L3974) 用 `synchronize_input_prep` 包住 `_update_states`。[`synchronize_input_prep`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L3601-L3613)：

```python
with self.synchronize_input_prep():
    # Update persistent batch states.
    deferred_state_corrections_fn = self._update_states(scheduler_output)

@contextmanager
def synchronize_input_prep(self):
    if self.prepare_inputs_event is None:
        yield
        return
    # 上一批的 H2D 是异步的，CPU 和 GPU 共用这块 pinned tensor。
    # V1：先确认上一批不再读取复用的 CPU 缓冲区。
    self.prepare_inputs_event.synchronize()
    # 下一批已经进了 worker。改 persistent batch 之前，主线程在这里等上一批的拷贝结束。
    # 如果事件已经完成，synchronize() 就直接返回。
    try:
        yield
        # yield 后面才跑 _update_states，改的就是上一批还在读的那块内存。
    finally:
        self.prepare_inputs_event.record()
```

V1 的 `CpuGpuBuffer` 只有一块 pinned 的 `cpu`。`copy_to_gpu` 用 `non_blocking=True` 从这块往 GPU 拷。下一批要写同一块时，上一批的拷贝可能还没结束，所以必须先 `synchronize()`。

输出也停在主线程上。[`_to_list`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L7149-L7162)：

```python
def _to_list(self, sampled_token_ids):
    pinned = self.sampled_token_ids_pinned_cpu[: sampled_token_ids.shape[0]]
    pinned.copy_(sampled_token_ids, non_blocking=True)
    self.transfer_event.record()
    self.transfer_event.synchronize()
    # sample 一结束就在 worker 主线程上等。execute_model 还不返回，下一批进不来。
    return pinned.tolist()
```

### V2 的 pool

V2 将 CPU 可修改的原始状态与 GPU 正在读取的快照分开：

```python
# V2：CPU 更新自己的原始状态。
self.prompt_len.np[req_idx] = prompt_len

# 提交时复制到缓冲池的下一块，供 GPU 读取。
self.prompt_len.copy_to_uva()

# 下一批继续修改 CPU 原始状态，不覆盖上一批快照。
# 旧缓冲区重新使用前，仍须保证之前的 GPU 读取已经结束。
```

CPU 这边以前只有一块 pinned 内存。V2 的 `UvaBufferPool` 按在飞的批次数分槽。CPU 仍有一份不 pin 的 `cpu`，每一步都改它。`copy_to_uva` 再把这份内容拷进 pool 的下一块。GPU 通过 UVA 读的是 pool 里的那一块，不是 `cpu`。下一批写下一块，上一批还在读的那块不会被盖掉，所以这里没有 `synchronize_input_prep`。

[`buffer_utils.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L85-L129)：

```python
def copy_to_uva(self, x):
    # Round robin to the next buffer.
    self._curr = (self._curr + 1) % self.max_concurrency
    # 每次换 pool 里的下一块。槽数等于 batch_queue_size。
    buf = self._uva_bufs[self._curr]
    n = len(x)
    if n > buf.cpu.shape[0]:
        capacity = 1 << (n - 1).bit_length()
        buf = self._buffer_cls((capacity, *buf.cpu.shape[1:]), self.dtype)
        self._uva_bufs[self._curr] = buf
    # CPU-to-CPU copy
    dst = buf.cpu if isinstance(x, torch.Tensor) else buf.np
    dst[:n] = x
    # 写进这一块 pinned 内存。源是不 pin 的那份 cpu。
    return buf.uva(n)
    # 返回这块内存的设备指针。GPU 接下来读它，不是去读 self.cpu。

class UvaBackedTensor:
    def __init__(...):
        # Source of truth
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu", pin_memory=False)
        self.np = self.cpu.numpy()
        # 不 pin。CPU 接着改的是这份。
        self.pool = UvaBufferPool(size, dtype, max_concurrency)
        self.gpu = self.pool.copy_to_uva(self.np)

    def copy_to_uva(self, n=None):
        # CPU-to-CPU copy
        self.gpu = self.pool.copy_to_uva(self.np[:n] if n is not None else self.np)
        return self.gpu
        # 下一批再调用时 _curr 已经加一，self.gpu 指向另一块。
```

`prompt_len`、`prefill_len` 走这条路。GPU 上没有再分配一块来接收它们。`self.gpu` 是 `cudaHostGetDevicePointer` 得到的设备指针，底下还是 pool 里那块主机内存。kernel 读它时走 PCIe，数据不进显存。

队列没满才会再塞一批，槽数又和队列长度一样。轮转回到某一块时，最老的那一批已经 `get_output()` 过了，没有 kernel 还在读它。

两批叠在一起：

```mermaid
flowchart LR
  subgraph n [第 N 批]
    a["CPU 改 cpu"] --> b["copy_to_uva 进 slot 0"]
    b --> c["GPU 读 slot 0，sample"]
    c --> d["copy_stream 上 D2H，主线程返回"]
  end
  subgraph n1 [第 N+1 批，队列没满就启动]
    e["CPU 改同一份 cpu"] --> f["copy_to_uva 进 slot 1"]
    f --> g["GPU 读 slot 1"]
  end
  d --> h["另一条线程 get_output 才 synchronize"]
```

block table 用的 `StagedWriteTensor` 是另一条路，GPU 上有一块一直留着的 tensor。CPU 只把这一 step 新加的 block id 记下来，`apply_write` 用 kernel 写进对应行。细节在 [Persistent batch](#persistent-batch-和-input-preparation)。

### D2H 不在主线程等

[`AsyncOutput.__init__`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/async_utils.py#L137-L174) 把拷贝发到 `copy_stream`，`record` 之后就返回。[`get_output`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/async_utils.py#L173-L180) 才 `synchronize()`。

```python
with stream(copy_stream, main_stream):
    copy_stream.wait_stream(main_stream)
    # 等 main stream 上的 sample 写完这些 tensor，再在 copy_stream 上拷。
    self.sampled_token_ids = async_copy_to_np(sampler_output.sampled_token_ids)
    self.num_sampled_tokens_np = async_copy_to_np(num_sampled_tokens)
    self.copy_event.record(copy_stream)
    # 主线程到这里就返回，不 synchronize。

def get_output(self):
    self.copy_event.synchronize()
    # 谁来取结果，谁才在这里等 D2H。
    sampled_token_ids = self.sampled_token_ids.tolist()
```

async scheduling 时，这次等待在另一条线程上。[`handle_output`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/executor/multiproc_executor.py#L991-L1035) 只入队。`async_output_busy_loop` 里调用 `enqueue_output`，那里才 `get_output()`。worker 主线程回去执行 engine 已经排进来的下一批。

```python
def enqueue_output(self, output):
    if isinstance(output, AsyncModelRunnerOutput):
        output = output.get_output()
        # synchronize() 发生在这次调用里。

def handle_output(self, output):
    if self.use_async_scheduling:
        self.async_output_queue.put(output)
        # 主线程只入队，不调用 get_output()。
    else:
        self.enqueue_output(output)

def async_output_busy_loop(self):
    while True:
        output = self.async_output_queue.get()
        self.enqueue_output(output)
        # 这条线程取结果。主线程可以去跑下一批。
```

下一批拼 `input_ids` 也不用等这次 D2H。上一步 sample 出的 token 在 GPU 的 `last_sampled_tokens` 里，kernel 按 slot 读。见 [Persistent batch](#persistent-batch-和-input-preparation)。

V1 拼 `input_ids` 时，异步路径也可以在 GPU 上把 `prev_sampled_token_ids` 写进 `input_ids.gpu`，同样不必先把 token 拷回 CPU。见 [Persistent batch](#persistent-batch-和-input-preparation)。

V1 的部分采样逻辑会重新等待输出。下一轮采样如果需要 CPU 上的历史 token，例如使用部分 penalties、bad words 或自定义处理器，就会调用 `update_async_output_token_ids()`：

```python
# V1：需要真实历史 token 时，等待上一轮回传完成。
self.async_copy_ready_event.synchronize()
sampled_token_ids = self.sampled_token_ids_cpu.tolist()
# 再用真实 token 替换 CPU 历史中的占位值。
```

输出线程异步等待之后，Worker 的后续采样仍可能要等这份数据。调用点在 [`_sample`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L3433-L3441)，实现在 [`update_async_output_token_ids`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L1038-L1062)。

V2 将内置 penalties、bad words 等逻辑放到 GPU kernel 中，读取 GPU 上的统计状态或 GPU 可访问的 token 数据，减少为了这些处理而等待 CPU 历史更新的情况。见 [Sampler](#sampler)。

### 对照

V2 将请求的持久状态与本批输入分开。请求状态留在固定 slot，本批通过 `idx_mapping` 取出需要的数据；block table 等大状态只提交增量更新。

| 对比项 | V1 | V2 |
|--------|----|----|
| 输入缓冲区复用 | 修改复用的 CPU 缓冲区前，通过事件同步确保安全 | 将 CPU 原始状态与提交给 GPU 的快照分开，相关缓冲区轮换使用 |
| 请求状态与本批输入 | 两者布局耦合，需要在 CPU 上压紧、重排行 | 请求占固定 slot，本批输入按映射在 GPU 上整理 |
| 部分采样处理 | 依赖 CPU 上的真实历史 token，可能重新等待 D2H | 内置 penalties、bad words 等通过 GPU kernel 处理，减少这类 CPU 依赖 |
| Block table 更新 | 将当前批次对应的表行传到 GPU | 持久表留在 GPU，只传输更新内容 |
| 开启异步调度后的队列容量 | PP=1 时为 2；PP>1 时为 PP | 为 PP+1 |

### Staged write tensor

#### V1

V1 的 block table 有两份，一份在 CPU，一份在 GPU。CPU 那份用 numpy 改。每一步把 CPU 上前 `num_reqs` 行整段复制到 GPU，attention 读 GPU 上的这前 n 行。这一步只改了几个格子，没改的行也会再拷一遍。

[`commit_block_table`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/block_table.py#L181-L190) 和 [`copy_to_gpu`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/utils.py#L139-L143)：

```python
def commit_block_table(self, num_reqs: int) -> None:
    self.block_table.copy_to_gpu(num_reqs)
    # 这一步只追加了几个 block id，仍然把前 num_reqs 行整段拷上 GPU。

def get_device_tensor(self, num_reqs: int) -> torch.Tensor:
    return self.block_table.gpu[:num_reqs]
    # attention 读 GPU 上的这前 n 行。

def copy_to_gpu(self, n=None):
    cpu, gpu = self.cpu, self.gpu
    if n is not None:
        cpu, gpu = cpu[:n], gpu[:n]
    return gpu.copy_(cpu.pin_memory() if PIN_MEMORY else cpu, non_blocking=True)
    # cpu 是 CPU 上的整张表，gpu 是 GPU 上的整张表。这里拷的是前 n 行。
```

```mermaid
flowchart LR
  cpu["CPU 上的 block table"] --> copy["每步拷前 num_reqs 行"]
  copy --> gpu["GPU 上的 block table"]
  gpu --> attn["attention 读前 n 行"]
```

#### V2

V2 的 block table 只放在 GPU 上，CPU 不留整张表。这一步新加的 block id 先记在四个 Python list 里，再由一个 kernel 写进 GPU 那张表的对应位置。旧的 block id 还在原处，不会被整表覆盖。这个函数里没有 `synchronize()`。

[`StagedWriteTensor`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L156-L227)。block table 创建时 `uva_instead_of_gpu=False`，所以这张表在 GPU 上：

```python
self.gpu = torch.zeros(size, dtype=dtype, device=device)
# GPU 上的 block table。创建之后一直用这一张。

def stage_write(self, index, start, x):
    if not x:
        return
    self._staged_write_indices.append(index)
    self._staged_write_starts.append(start)
    self._staged_write_contents.extend(x)
    self._staged_write_cu_lens.append(len(self._staged_write_contents))
    # 先记在 CPU 的 list 里。index 是第几行，start 是从这一行的第几列开始写，x 是要写进去的 block id。
```

`stage_write(2, 3, [3, 1, 2])` 再 `stage_write(0, 1, [-1, -2, -5])` 之后，四个 list 是：

| list | 内容 | 含义 |
|------|------|------|
| `_staged_write_indices` | `[2, 0]` | 写第 2 行、第 0 行 |
| `_staged_write_starts` | `[3, 1]` | 从第 3 列、第 1 列开始 |
| `_staged_write_contents` | `[3, 1, 2, -1, -2, -5]` | 要写的 block id，两笔接在一起 |
| `_staged_write_cu_lens` | `[3, 6]` | 第一笔是 `contents[0:3]`，第二笔是 `contents[3:6]` |

```python
def apply_write(self):
    n = len(self._staged_write_indices)
    if n == 0:
        return
    indices_uva = self.write_indices.copy_to_uva(self._staged_write_indices)
    starts_uva = self.write_starts.copy_to_uva(self._staged_write_starts)
    cu_lens_uva = self.write_cu_lens.copy_to_uva(self._staged_write_cu_lens)
    # 行号、起始列、累计长度放到 pool 的下一块，kernel 从这里读。
    write_contents = async_tensor_h2d(
        self._staged_write_contents, device=self.device, dtype=self.dtype
    )
    # 只有这些新的 block id 被拷上 GPU。
    _apply_write_kernel[(n,)](
        self.gpu, self.gpu.stride(0),
        indices_uva, starts_uva, write_contents, cu_lens_uva,
        None, BLOCK_SIZE=1024, MULTI_GROUP=False,
    )
    # n 是笔数。一个 program 写一笔，写完四个 list 就清空。
    self.clear_staged_writes()
```

[`_apply_write_kernel`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L312-L335) 算出这一笔在表里的位置，把 block id 写进去：

```python
pid = tl.program_id(0)
row_idx = tl.load(write_indices_ptr + pid)
start_idx = tl.load(write_starts_ptr + pid)
cu_start = tl.load(write_cu_lens_ptr + pid - 1) if pid > 0 else 0
cu_end = tl.load(write_cu_lens_ptr + pid)
row_ptr = output_ptr + row_idx * row_stride + start_idx
content = tl.load(write_contents_ptr + cu_start + block, mask=mask)
tl.store(row_ptr + block, content, mask=mask)
# program 0 往第 2 行第 3 列写 3,1,2。program 1 往第 0 行第 1 列写 -1,-2,-5。
```

block table 在 [`append_block_ids`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/block_table.py#L111-L144) 里调用 `stage_write`。`start` 是这个 slot 上已经有多少个 block，所以只追加新的。一个 KV group 时调用 `apply_write()`。多个 group 时 `FusedStagedWriter` 把它们合成一次 kernel。`num_computed_tokens` 用 `stage_write_elem(index, x)`，从第 0 列写一个数，后面同样是 `apply_write`。

```mermaid
flowchart LR
  table["GPU 上的 block table，旧的 block id 还在"]
  newb["这一步新加的 block id"] --> lists["四个 list：行号、起始列、内容、累计长度"]
  lists --> pack["接成四段连续 buffer"]
  pack --> h2d["内容拷上 GPU；行号和起始列放进 UVA pool"]
  h2d --> ker["一个 kernel 写进表里对应的位置"]
  ker --> table
```

#### 区别

V1 每一步都把前 `num_reqs` 行从 CPU 整段拷到 GPU。V2 的表留在 GPU 上，这一步只把新加的 block id 传过去，一次 kernel 写进对应的格子。CPU 不等这次写完。

## Sampler

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

V1 的入口是 [`v1/sample/sampler.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/sampler.py)，V2 的入口是 [`v1/worker/gpu/sample/sampler.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/sampler.py)。两边处理 logits 的步骤和顺序大体一样，都是：白名单、bias、min_tokens、penalties、bad words、temperature、min_p、top-k/top-p，最后采样。不一样的是参数怎么存、每一步怎么做。因为入参提前放入 slot，具体实现从 CPU + PyTorch 算子换成 Triton 算子。

这一篇先说前提（参数放在 slot 里），然后讲 7 处不同，接着说为什么换成 Triton，最后列出 V2 用到的 Triton 算子。

### 前提：参数放在 slot 里

V1 的参数在 `SamplingMetadata` 里，按"这一步 batch 的第几行"排。batch 里有请求加入、结束，或者 `condense` 搬了行，就要在 CPU 上重新拼一遍再拷到 GPU。

V2 的参数在请求加入时写进它的 slot，之后每一步不再动（[`sample/states.py` L22-L26](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/states.py#L22-L26)）：

```python
# 每个参数一张表，一行一个 slot，大小 max_num_reqs
self.temperature = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
self.top_k = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
self.top_p = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
self.min_p = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
self.seeds = UvaBackedTensor(max_num_reqs, dtype=torch.int64)
```

每一步 CPU 只给出 `expanded_idx_mapping`：每一行 logits 属于哪个 slot。不开 spec decode 时它就等于 `idx_mapping`；开了 spec decode，一个请求有 1 + k 行 logits，就展开成多项：

```
idx_mapping          = [3, 1]           # 按请求
expanded_idx_mapping = [3, 3, 3, 1]     # 按 logits 行：请求 3 有 2 个 draft，占 3 行
```

所有 kernel 开头都是同一个套路，先查 slot 再读参数（[`sample/gumbel.py` L21-L44](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/gumbel.py#L21-L44)）：

```python
@triton.jit
def _temperature_kernel(logits_ptr, logits_stride, expanded_idx_mapping_ptr, temperature_ptr, vocab_size, BLOCK_SIZE):
    token_idx = tl.program_id(0).to(tl.int64)                       # 第几行 logits
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)   # 这一行属于哪个 slot
    temperature = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
    if temperature == 0.0 or temperature == 1.0:
        # Early return to avoid loading logits.
        return
    ...
    logits = logits / temperature
```

这套机制和 [Persistent batch](#persistent-batch-和-input-preparation)、[V2 其他特性](#v2-其他特性) 里准备输入用的是同一个：同一个 slot 号，同一个 `idx_mapping`，只是查的表不同。

```mermaid
flowchart TD
    subgraph V1
        A1["batch 变化 → CPU 重建 SamplingMetadata（按 batch 行）"] --> B1["torch 算子 + Python 循环<br/>白名单 / bad words / bias / min_tokens / penalties"]
        B1 --> C1["argmax（greedy）"]
        C1 --> D1["temperature → min_p → top-k/top-p → Generator 噪声 → 随机采样"]
        D1 --> E1["torch.where 合并 greedy 和随机结果"]
    end
    subgraph V2
        A2["请求加入 → 参数写进 slot（只写一次）"] --> B2["_bias_kernel → _penalties_kernel → _bad_words_kernel → _thinking_budget_kernel"]
        B2 --> C2["_temperature_kernel → _min_p_kernel → top-k/top-p"]
        C2 --> D2["_gumbel_sample_kernel<br/>temp=0 直接 argmax，否则哈希噪声 + argmax"]
        D2 --> E2["_get_num_sampled_and_rejected_kernel → _post_update_kernel"]
    end
```

### 7 处不同

#### 1. 随机数：不再用 `torch.Generator`，改成哈希

V1 设了 seed 的请求，每个有自己的 `torch.Generator`，要用 Python 循环一个一个生成噪声（[`ops/topk_topp_sampler.py` L601-L613](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/ops/topk_topp_sampler.py#L601-L613)）：

```python
q = empty_exponential_noise_like(probs, use_fp64_gumbel)
if len(generators) != probs.shape[0]:
    q.exponential_()                                # 没设 seed 的请求一次生成
if generators:
    # TODO(woosuk): This can be slow because we handle each request
    # one by one. Optimize this.
    for i, generator in generators.items():         # 设了 seed 的逐个生成
        q[i].exponential_(generator=generator)
return sample_with_exponential_noise(probs, q)
```

`torch.Generator` 有内部状态，每用一次就往前走一步。`generators` 的 key 还是 batch 行号，`condense` 搬行时要跟着改。

V2 所有请求都有 seed，没设的在加入时随机给一个（[`sample/states.py` L54-L58](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/states.py#L54-L58)）：

```python
seed = sampling_params.seed
self.seeds_set[req_idx] = seed is not None
if seed is None:
    seed = np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX)
self.seeds.np[req_idx] = seed
```

噪声由 `hash(seed, 位置, token id)` 算出来（[`sample/gumbel.py` L171-L211](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/gumbel.py#L171-L211)）：

```python
def gumbel_noised_argmax(logits, keys, mask, seed, pos, temp, IS_DRAFTING, USE_FP64, APPLY_TEMPERATURE=True):
    """Argmax of logits under Gumbel-max sampling, or plain argmax at temp 0.

    `keys` indexes the noise, so the same token draws the same noise wherever it
    appears; `pos` and `seed` place the draw in the request's stream, which is
    what lets a draft and its verification agree.
    """
    ...
    if temp != 0.0:
        ...
        u = murmur3_uniform32(seed, pos, keys)               # 同一个 seed、位置、token，噪声永远一样
        gumbel_noise = -tl.log(-_log1p_neg_stable(u))
        logits = tl.where(mask, logits + gumbel_noise, float("-inf"))
    return tl.max(logits, axis=0, return_indices=True)       # Gumbel-max：加噪声后取 argmax，等价于按概率采样
```

这样有四个好处：

- 不用 Python 循环，所有请求在一个 kernel 里生成噪声。
- 没有状态，结果和"这个请求跟谁一起组 batch""这是第几次调用"都无关。
- spec decode 里 draft 和 verify 在同一位置用同一份噪声，结果对得上。
- 不碰 CPU 端的状态，可以录进 CUDA graph。

#### 2. greedy 和随机采样合在一个 kernel 里

V1 先给所有行都算一次 argmax，再做完整的随机采样，最后按 temperature 挑结果（[`sampler.py` L320-L366](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/sampler.py#L320-L366)，节选）：

```python
if sampling_metadata.all_random:
    greedy_sampled = None
else:
    greedy_sampled = self.greedy_sample(logits)       # 不管是不是 greedy 行，先全部 argmax
    if sampling_metadata.all_greedy:
        return greedy_sampled, ...
logits = self.apply_temperature(...)                  # greedy 行的 temperature 先换成 1 再除
...
random_sampled, processed_logprobs = self.topk_topp_sampler(...)   # 所有行都随机采样一次
sampled = torch.where(
    sampling_metadata.temperature < _SAMPLING_EPS,
    greedy_sampled,                                   # temperature≈0 的行用 argmax 结果
    random_sampled,                                   # 其余用随机结果
    out=greedy_sampled,
)
```

batch 里只要 greedy 和随机请求混在一起，两条路就都要跑一遍。

V2 在上面那个 `gumbel_noised_argmax` 里判断：`temp == 0` 不加噪声，直接 argmax；否则加噪声再 argmax。每一行只算一次。

#### 3. 不需要处理时直接跳过

V2 每个 slot 有一个 `needs_logits_processing` 标记，请求加入时由各个子模块的 `add_request` 返回值决定。采样时先看这一批有没有请求需要处理（[`sampler.py` L238-L242](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/sampler.py#L238-L242)）：

```python
if not np.any(self.needs_logits_processing[idx_mapping_np]):
    return logits                                    # 没人需要：不转 fp32、不发任何 kernel

# Copy logits to a new FP32 tensor.
logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
```

每个子模块也会自己判断，比如 [`PenaltiesState.apply`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/penalties.py)：

```python
if not np.any(self.use_penalty[ctx.idx_mapping_np]):
    # No request uses penalties. Skip the kernel launch.
    return logits
```

V1 每一步都先 `logits = logits.to(torch.float32)`，复制一整张 `[行数, vocab]`，然后再走完整的流程。

#### 4. logprobs 不再生成整张词表的 log_softmax

V1 只要有请求要 logprobs，就对整个 batch 生成一张 `[行数, vocab]` 的 fp32 logprobs 表，再在上面做 `topk` 和 `gather`（[`sampler.py` L369-L421](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/sampler.py#L369-L421)，节选）：

```python
def compute_logprobs(logits):
    return logits.log_softmax(dim=-1, dtype=torch.float32)   # 整张词表都算一遍

def gather_logprobs(logprobs, num_logprobs, token_ids):
    topk_logprobs, topk_indices = torch.topk(logprobs, num_logprobs, dim=-1)
    token_logprobs = logprobs.gather(-1, token_ids)
    with gpu_sync_allowed(first_only=True):                   # 这里会触发 CPU-GPU 同步
        ...
        token_ranks = batched_count_greater_than(logprobs, token_logprobs)
```

V2 先在原始 logits 上 `topk` 找出要返回的 token id，然后用 [`_topk_log_softmax_kernel`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logprob.py#L16-L58) 只算这几个 token 的 logprob：

```python
max_val = ...                                      # 第一遍扫整行：求 max
se = ...                                           # 第二遍扫整行：求 sum(exp(logit - max))
lse = tl.log(se)
for j in range(0, topk, TOPK_BLOCK_SIZE):
    topk_ids = tl.load(topk_ids_ptr + req_idx * topk_ids_stride + k_offset, mask=k_mask, other=0)
    logits = tl.load(row_ptr + topk_ids, mask=k_mask)
    o = logits - max_val - lse                     # 只给选中的 token 算 logprob
    tl.store(output_ptr + req_idx * topk + k_offset, o, mask=k_mask)
```

输出只有 `[行数, k+1]`，整张 log_softmax 表不生成。采样 token 的排名由 `_ranks_kernel` 单独算。

#### 5. logits processor 的接口变了

V1 的接口（[`sample/logits_processor/interface.py` L97](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/logits_processor/interface.py#L97)）每一步调用一次 `update_state(batch_update)`。`batch_update` 里有 `removed`、`added`、`moved` 三个列表，processor 要自己维护"batch 第几行是哪个请求"。以 `logit_bias` 为例（[`builtin.py` L135-L162](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/logits_processor/builtin.py#L135-L162)）：

```python
def update_state(self, batch_update):
    needs_update = process_dict_updates(self.biases, batch_update, ...)   # batch 有变化？
    if needs_update:
        reqs, tok_ids, biases = [], [], []
        for req, lb in self.biases.items():          # 遍历所有带 bias 的请求，不只是新来的
            reqs.extend([req] * len(lb))
            tok_ids.extend(lb.keys())
            biases.extend(lb.values())
        self.bias_tensor = self._device_tensor(biases, torch.float32)     # Python list → H2D
        self.logits_slice = (self._device_tensor(reqs, torch.int32), self._device_tensor(tok_ids, torch.int32))

def apply(self, logits):
    if self.biases:
        logits[self.logits_slice] += self.bias_tensor
    return logits
```

V2 的接口（[`worker/gpu/sample/logits_processor/interface.py` L92-L150](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logits_processor/interface.py#L92-L150)）：

```python
class LogitsProcessor(ABC):
    def add_request(self, req_idx: int, sampling_params) -> bool: ...   # 请求加入：只写它自己的 slot，返回要不要处理
    def apply_staged_writes(self) -> None: ...                          # 把写入同步到 GPU
    def apply(self, logits, ctx: LogitsContext) -> torch.Tensor: ...    # ctx 里有 expanded_idx_mapping、pos、input_ids
```

没有 remove 和 move：slot 不会搬，请求结束后下一个请求直接覆盖那一行。同样是 `logit_bias`，V2 的 [`LogitBiasState.add_request`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logit_bias.py#L57-L116) 只写这一个请求：

```python
self.num_logit_bias.np[req_idx] = len(logit_bias)
self.logit_bias_token_ids.stage_write(req_idx, 0, logit_bias.keys())
self.logit_bias.stage_write(req_idx, 0, logit_bias.values())
```

内置的 bias、penalties、bad words 都按这个接口实现，放在同一个列表里按顺序执行（[`sampler.py` L69-L76](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/sampler.py#L69-L76)），自定义 processor 接在后面：

```python
# List order is pipeline order: bias adds, penalties scale, so the
# two do not commute.
self.logits_processors: list[LogitsProcessor] = [
    logit_bias_state,          # 白名单、logit_bias、min_tokens
    self.penalties_state,      # 三种 penalty
    bad_words_state,           # bad words
    *custom_logits_processors,
]
```

V1 还有一处浪费：penalties 每一步都把 Python list 拼成 tensor，H2D，再用 `scatter_add_` 从头数一遍每个 token 出现了几次（[`ops/penalties.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/ops/penalties.py#L39-L52)、[`model_executor/layers/utils.py` L26-L78](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/model_executor/layers/utils.py#L26-L78)）。V2 把计数当成 slot 状态留在 GPU 上：

| 什么时候 | 谁来做 | 做什么 |
|---|---|---|
| 请求加入时 | `_bincount_kernel` | prompt 里出现过的 token 写进 `prompt_bin_mask[slot]`；已有的输出（比如被抢占后恢复的请求）计入 `output_bin_counts[slot]` |
| 每一步采样后 | `_post_update_kernel` | 新采到的 token：`output_bin_counts[slot][token] += 1` |
| 每一步采样时 | `_penalties_kernel` | 直接读这两张表算 penalty |

#### 6. 验证 draft 时复用同一套参数处理

V1 的 rejection sampler（[`v1/sample/rejection_sampler.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/rejection_sampler.py)）自己再处理一遍采样参数。一个请求有多行 logits，就要用 [`expand_batch_to_tokens`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/rejection_sampler.py#L581-L592) 把 temperature、top_k、top_p 复制成和 logits 一样多的行。它的 docstring 举的例子是：`x = [a, b, c]`、`cu_num_tokens = [2, 5, 6]`，结果是 `[a, a, b, b, b, c]`。

V2 的 rejection sampler 直接调用普通采样那一套（[`spec_decode/rejection_sampler.py` L258](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L258)）：

```python
processed_logits = self.sampler.apply_sampling_params(...)   # 和普通采样同一套 kernel
```

参数不用复制：`expanded_idx_mapping` 已经告诉每一行 logits 去哪个 slot 读参数。

#### 7. 输出里直接带上"采了几个、拒了几个"

V2 的 [`SamplerOutput`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/output.py#L17-L23) 多了两个 GPU tensor：

```python
class SamplerOutput:
    sampled_token_ids: torch.Tensor
    logprobs_tensors: LogprobsTensors | None
    num_nans: torch.Tensor | None
    num_sampled: torch.Tensor          # 每个请求这一步接受了几个 token
    num_rejected: torch.Tensor         # 每个请求这一步拒绝了几个 draft
    sampling_mask_tensors: SamplingMaskTensors | None = None
```

它们由 `_get_num_sampled_and_rejected_kernel` 算出。紧接着 `_post_update_kernel` 用它们原地更新 slot 状态：`last_sampled_tokens`、`total_len`、`all_token_ids`、`output_bin_counts`、`num_computed_tokens`。全程在 GPU 上，不用等结果拷回 CPU，下一步准备输入和下一步 penalties 都直接读这些状态。

V1 的这些状态要等 CPU 拿到采样结果后，在 `InputBatch` 里用 Python 更新。

#### 汇总

| 差别 | V1 | V2 |
|---|---|---|
| 参数存放 | 按 batch 行，batch 一变就重建 | 按 slot，加入时写一次 |
| 随机数 | 有状态的 `torch.Generator`，逐个请求循环 | `hash(seed, pos, token)`，无状态，一个 kernel |
| greedy 和随机 | 两条路都算，再 `torch.where` | 同一个 kernel，`temp == 0` 不加噪声 |
| 不需要处理时 | 照样转 fp32、走完整流程 | 按 slot 标记直接跳过 |
| logprobs | 生成整张 `[行数, vocab]` 的 log_softmax | 只算选中的 k+1 个 token |
| processor 接口 | `update_state(removed/added/moved)`，batch 变化就重建全部索引 | `add_request(slot)` + `apply(logits, ctx)` |
| 验证 draft | 自己一套，参数复制成 token 粒度 | 复用 `apply_sampling_params` |
| 状态更新 | CPU 拿到结果后用 Python 更新 | `num_sampled`/`num_rejected` 留在 GPU，`_post_update_kernel` 原地更新 |

### 为什么换成 Triton

主要是为了减少 CPU 调度开销，让 GPU 更直接地完成参数读取、logits 处理和采样。

1. 减少 Python 循环和小算子调用。
2. 配合固定 slot 的请求状态管理。
3. 减少中间结果和显存读写。
4. 减少对 CPU 获取生成结果的依赖。

V1 的采样除了 top-k/top-p，基本都是 PyTorch 算子加 Python 循环。V2 几乎每一步都换成了 Triton kernel，展开如下。

**1. 按 slot 查参数，正好是 kernel 擅长的"间接读"。** 用 PyTorch 得先 `temperature[expanded_idx_mapping]` 把参数 gather 出来，每个参数多一个 kernel、多一块临时显存。logit_bias、stop token 这种"每个请求一串、长度不一"的数据更麻烦，要先在 CPU 上拼成扁平索引，这正是 V1 每次 batch 变化都要重建的东西。Triton kernel 里一行 `slot = tl.load(expanded_idx_mapping_ptr + token_idx)` 就解决了。

**2. Python 循环会发出大量小 kernel，CPU 跟不上。** V1 的 bad words 是"每个请求 × 每个 bad word"的双层循环，命中一次就发一个切片赋值；带 seed 的请求也是一个一个调用 `exponential_`。每发一个 kernel，CPU 都有固定开销，GPU 上的活却只有一点点。batch 一大，采样时间就主要花在 CPU 发 kernel 上。V2 一个 kernel 处理整个 batch，每行 logits 一个 program。

**3. 每个 PyTorch 算子都要把整张 logits 读写一遍。** vocab 15 万时，一行 fp32 logits 约 600 KB。V1 的 `to(float32)`、`masked_fill_`、`div_`、`argmax`、`log_softmax`、`torch.where` 几乎每一步都整张读一遍、写一遍。V2 的 kernel 可以只碰需要的部分：

- `_bias_kernel` 做 logit_bias 时只读写那几个 token。
- `_temperature_kernel` 遇到 temperature 为 0 或 1 的行直接 `return`。
- `_topk_log_softmax_kernel` 只输出 k+1 个值。
- greedy 和随机采样在同一个 kernel 里完成。

**4. 每个请求要做的事不一样，kernel 可以按行分支。** 同一个 batch 里，有的请求是 greedy，有的设了 bias，有的什么都没设。PyTorch 算子只能对整个 batch 统一处理，要么所有行都算一遍，要么用索引把 batch 拆开。Triton 每个 program 只管一行，读到自己 slot 的参数后直接走不同分支（[`logit_bias.py` L239-L242](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logit_bias.py#L239-L242)）：

```python
num_stop_token_ids = tl.load(num_stop_token_ids_ptr + req_state_idx)
pos = tl.load(pos_ptr + token_idx)
min_len = tl.load(min_lens_ptr + req_state_idx)
if num_stop_token_ids > 0 and pos + 1 < min_len:   # 只有这一行还没够长，才屏蔽 stop token
    ...
```

**5. 不引起 CPU-GPU 同步，能配合异步调度和 CUDA graph。** V1 的写法里有两类东西会卡住 CPU：

- **数据要先在 CPU 上。** penalties 要用 CPU 上的 `output_token_ids`，bad words 要在 CPU 上比前缀，min_tokens 要在 CPU 上 `len(out_tok_ids)`。开了异步调度，上一步的 token 可能还没回到 CPU，这些只能等。
- **输出大小取决于数据的算子。** 比如 V1 min_tokens 的恢复逻辑用了 `torch.unique_consecutive` 和 bool 索引（[`builtin.py` L253-L276](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/logits_processor/builtin.py#L253-L276)）。GPU 算完之前 CPU 不知道结果多长，只能停下来等。

V2 的 kernel 输入输出形状固定，用 `mask` 区分有效和无效，数据全从 GPU 上的 slot 读。CPU 不用等，可以接着准备下一步；这些 kernel 也能录进 CUDA graph。

**6. 有些算法 PyTorch 没有。** V2 的随机数是 `hash(seed, pos, token id)`（murmur3），PyTorch 只提供有状态的 `torch.Generator`，没有"给定坐标直接算随机数"的接口，只能自己写 kernel。

换成 Triton 也有代价：

- **有上限。** 白名单最多 1024 个 token、logit_bias 最多 1024 个、stop token 最多 128 个，超出直接报错（[`logit_bias.py` L20-L22](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logit_bias.py#L20-L22)）。V1 用 Python list 没有这个限制。
- **要 JIT 预热。** Triton kernel 第一次跑时要编译，所以 V2 多了 [`warmup_kernels`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/warmup.py#L218)，启动时用真实形状把 kernel 先跑一遍。
- **依赖平台的 Triton 支持。** 比如 Ascend 要靠 triton-ascend，每个 kernel 都要能在上面编译、跑对。
- **更难读、更难改。** 一个 kernel 里塞好几件事（比如 `_bias_kernel` 一个 kernel 做三件事），比几行 PyTorch 难维护。

### Triton 算子表

#### 两边共用的

| 算子 | 位置 | 说明 |
|---|---|---|
| `apply_top_k_top_p`（底下是 `_topk_topp_kernel` 等 Triton kernel） | [`v1/sample/ops/topk_topp_triton.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/ops/topk_topp_triton.py) | V2 直接从 V1 导入（[`sample/states.py#L7`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/states.py#L7)） |
| `flashinfer_sample` / `xpu_sample` | [`v1/sample/ops/topk_topp_sampler.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/ops/topk_topp_sampler.py) | 外部库提供的融合采样。V2 只在 batch 里没有 greedy、没有显式 seed 时使用 |

#### 每一步 V1 和 V2 各用什么

| 步骤 | V1 | V2 |
|---|---|---|
| 转 fp32 | `logits.to(torch.float32)`，每一步都做 | 需要处理时才 `empty_like + copy_` |
| allowed_token_ids | `masked_fill_`，`[num_reqs, vocab]` 的 bool 表 | `_bias_kernel` |
| logit_bias | `logits[idx] += bias`，索引由 Python 拼 | `_bias_kernel` |
| min_tokens | `index_put_`，需要恢复时再加 `unique_consecutive` 等 | `_bias_kernel` |
| penalties | `make_tensor_with_pad` + H2D + `scatter_add_` | `_bincount_kernel`（加入时）+ `_penalties_kernel` |
| bad words | Python 双层循环 + 切片赋值 | `_bad_words_kernel` |
| thinking budget | Python 端 state holder + torch 算子 | `_thinking_budget_kernel` |
| greedy | `logits.argmax` | 合进 `_gumbel_sample_kernel` |
| temperature | `logits.div_(temp)` | `_temperature_kernel` |
| min_p | builtin processor，torch 算子 | `_min_p_kernel` |
| top-k / top-p | `apply_top_k_top_p` | 同一个 |
| 随机采样 | `exponential_` + 逐个 Generator + `probs.div_(q).argmax()` | `_gumbel_sample_kernel` |
| greedy 和随机合并 | `torch.where` | 不需要 |
| logprobs | 整张 `log_softmax` + `topk` + `gather` + `batched_count_greater_than` | `topk` + `_topk_log_softmax_kernel` + `_ranks_kernel` |
| 采了几个、拒了几个 | 没有，CPU 上更新 | `_get_num_sampled_and_rejected_kernel` + `_post_update_kernel` |

#### V2 采样主流程

| 算子 | 位置 | 功能 |
|---|---|---|
| `_bias_kernel` | [`sample/logit_bias.py#L158`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logit_bias.py#L158) | 一个 kernel 做三件事：`allowed_token_ids` 白名单，`logit_bias` 加偏置，`min_tokens` 未达到时屏蔽 stop token |
| `_bincount_kernel` | [`sample/penalties.py#L216`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/penalties.py#L216) | 请求加入时算一次：prompt token 写成 bitmask，已有输出计入 `output_bin_counts` |
| `_penalties_kernel` | [`sample/penalties.py#L104`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/penalties.py#L104) | repetition、frequency、presence 三种 penalty 一起算；spec decode 时把这一行之前的 draft token 也计入 |
| `_bad_words_kernel` | [`sample/bad_words.py#L101`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/bad_words.py#L101) | 在 GPU 上比较已生成 token 和 bad word 前缀，命中就把最后一个 token 设成 -inf |
| `_thinking_budget_kernel`、`_update_committed_marker_cache_kernel` | [`sample/thinking_budget.py#L254`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/thinking_budget.py#L254)、[`#L156`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/thinking_budget.py#L156) | thinking token 用完预算后，强制输出结束标记 |
| `_temperature_kernel` | [`sample/gumbel.py#L21`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/gumbel.py#L21) | 按 slot 的 temperature 原地除 logits；temperature 为 0 或 1 的行直接跳过 |
| `_min_p_kernel` | [`sample/min_p.py#L8`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/min_p.py#L8) | 概率低于"最大概率 × min_p"的 token 设成 -inf |
| `_gumbel_sample_kernel`（内部调用 `gumbel_block_argmax`、`gumbel_noised_argmax`） | [`sample/gumbel.py#L282`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/gumbel.py#L282) | 按 vocab 分块，每块加哈希噪声后取局部 argmax，外面再取全局最大；temperature 为 0 就是 greedy |
| `_trace_replay_kernel` | [`sample/trace_replay.py#L61`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/trace_replay.py#L61) | trace replay 时，用记录下来的 token 覆盖采样结果 |
| `_get_num_sampled_and_rejected_kernel` | [`input_batch.py#L508`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L508) | 每个请求这一步接受了几个 token、拒绝了几个；chunked prefill 还没完的请求记 0 |
| `_post_update_kernel` | [`input_batch.py#L557`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L557) | 采样后原地更新 slot：`last_sampled_tokens`、`total_len`、`all_token_ids`、`output_bin_counts`、`num_computed_tokens` |

#### V2 logprobs 和输出

| 算子 | 位置 | 功能 |
|---|---|---|
| `_topk_log_softmax_kernel` | [`sample/logprob.py#L16`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logprob.py#L16) | 只对选中的几个 token 算 log_softmax |
| `_ranks_kernel` | [`sample/logprob.py#L61`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logprob.py#L61) | 算采样出的 token 在 vocab 里排第几 |
| `_fill_logprob_token_ids_kernel` | [`sample/logprob.py#L192`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/logprob.py#L192) | 把用户指定的 `logprob_token_ids` 按 slot 填进输出 |
| `_prompt_logprobs_token_ids_kernel` | [`sample/prompt_logprob.py#L229`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/prompt_logprob.py#L229) | prompt logprobs：取出每个 prompt 位置的下一个 token id |
| `_compact_sampling_mask_kernel` | [`sample/output.py#L26`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/output.py#L26) | 需要返回 sampling mask 时，把 top-k/top-p 之后剩下的 token 压缩成紧凑格式 |

#### V2 可选功能（默认不开）

| 算子 | 位置 | 功能 |
|---|---|---|
| `_philox_gumbel_kernel`、`_draft_step_kernel`、`_repeated_context_mask_kernel` | [`sample/watermark.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/watermark.py#L583) | 水印采样：用 Philox 随机数做 Gumbel 采样，并屏蔽重复上下文 |
| `_build_shard_plan_kernel`、`_pack_*` / `_unpack_*` | [`sample/batch_shard.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/batch_shard.py#L53) | 把采样按请求切到各个 TP rank 并行做，再把结果收回来 |

#### Spec decode 验证

V1 的 rejection sampler 也有 Triton kernel：`rejection_greedy_sample_kernel`、`rejection_random_sample_kernel`、`expand_kernel`、`sample_recovered_tokens_kernel`（[`v1/sample/rejection_sampler.py#L725`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/sample/rejection_sampler.py#L725) 起）。V2 没有复用，而是重写了一套：V2 不需要把参数复制成 token 粒度（V1 的 `expand_kernel` 就是干这个的），随机数也换成了哈希，resample 要跟着改。

| 算子 | 位置 | 功能 |
|---|---|---|
| `_rejection_kernel` | [`spec_decode/rejection_sampler_utils.py#L501`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L501) | 逐个比较 draft token 和 target 分布，决定接受到第几个 |
| `_resample_kernel`、`_insert_resampled_kernel` | [`#L749`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L749)、[`#L964`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L964) | 被拒绝的位置从残差分布重新采一个 token，写回结果 |
| `_compute_local_logits_stats_kernel`、`_compute_cumulative_log_p_kernel`、`_compute_local_residual_mass_kernel` | [`#L208`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L208) 起 | 概率型 rejection 要用的统计量：max、logsumexp、残差概率质量 |
| `_flatten_sampled_kernel`、`_gather_draft_sampled_kernel` | [`spec_decode/rejection_sampler.py#L58`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L58)、[`#L78`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L78) | 整理接受的 token 和 draft 采样结果 |

## V2 其他特性

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

这一篇放前面几篇没讲的 V2 特性：

- GPU 上准备输入和处理输出，以及 UVA
- 模块拆分
- `dummy_run` 不再一个函数干所有事
- `CudaGraphManager` 显式管理 CUDA graph
- 融合多步 draft 解码

### GPU 上准备输入和处理输出

MRV2 用 Triton kernel 在 GPU 上填 `input_ids`、`positions`、`seq_lens`、`logits_indices`、block table 和 slot mapping。采样之后，请求状态（上一步采样的 token、`num_computed_tokens` 等）也由 kernel 在 GPU 上更新。CPU 只算 `idx_mapping` 和 `query_start_loc` 两个小数组。

有两点要先说清楚：

- `query_start_loc` 不是 kernel 算的。它在 CPU 上用 `np.cumsum` 算好，再用 `async_tensor_h2d` 拷到 GPU（[`model_runner.py` L1441-L1448](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1441-L1448)）。只有开了 adaptive verification，`reallocate_drafts` 才会在 GPU 上重算一遍。
- 代码里没有叫 `prefill_token_ids` 的 tensor。走 UVA 的那张大表是 `req_states.all_token_ids`。

#### 输入准备

都在 [`prepare_inputs`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1367) 和 [`prepare_attn`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1569) 里调用。

| Kernel | 产出 | 位置 | 调用处 |
|---|---|---|---|
| `_prepare_prefill_inputs_kernel` | prefill 请求的 `input_ids`，以及 `next_prefill_tokens` | [`input_batch.py#L271`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L271) | [`model_runner.py#L1463`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1463) |
| `_prepare_pos_seq_lens_kernel` | `positions`、`seq_lens`，空出来的 `seq_lens` 补 0 | [`input_batch.py#L348`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L348) | [`model_runner.py#L1474`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1474) |
| `_combine_sampled_and_draft_tokens_kernel` | decode 请求的 `input_ids`（上一步采样的 token 加 draft token），以及 `logits_indices` | [`input_batch.py#L406`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L406) | [`model_runner.py#L1485`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1485) |
| `_expand_idx_mapping_kernel` | 有 draft 时，把 `idx_mapping` 按 logits 展开成 `expanded_idx_mapping` | [`input_batch.py#L691`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L691) | [`model_runner.py#L1455`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1455) |
| `_gather_block_tables_kernel` | 按 `idx_mapping` 从各请求的 slot 里取出这一步的 block table | [`block_table.py#L239`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/block_table.py#L239) | [`model_runner.py#L1576`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1576) |
| `_compute_slot_mappings_kernel` | 用 `positions` 和 block table 算每个 token 写进 KV cache 的 slot | [`block_table.py#L279`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/block_table.py#L279) | [`model_runner.py#L1581`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1581) |

还有一个只在 decode context parallel（DCP）时才用的 `_dcp_local_seq_lens_kernel`，在 [`cp_utils.py#L37`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/cp_utils.py#L37)。

#### 输出处理

| Kernel | 作用 | 位置 | 调用处 |
|---|---|---|---|
| `_get_num_sampled_and_rejected_kernel` | 每个请求这一步采了几个 token、拒绝了几个 draft。chunked prefill 还没跑完的请求记 0 | [`input_batch.py#L508`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L508) | [`sampler.py#L193`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/sample/sampler.py#L193)、[`rejection_sampler.py#L455`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L455) |
| `_post_update_kernel` | 在 GPU 上更新请求状态：`last_sampled_tokens`、`total_len`、`all_token_ids`、penalty 用的 `output_bin_counts`、`num_computed_tokens` | [`input_batch.py#L557`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L557) | `postprocess_sampled`，[`model_runner.py#L1692`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1692) |
| `_post_update_num_computed_tokens_kernel` | pooling 模型不采样，只把 `num_computed_tokens` 加上 `query_len` | [`input_batch.py#L659`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L659) | [`model_runner.py#L2350`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L2350) |

Sampler 自己的 kernel（`gumbel_block_argmax` 等）见 [Sampler](#sampler)。

#### 一步的流程

```mermaid
flowchart TD
    CPU["CPU: idx_mapping_np, query_start_loc_np = cumsum(num_scheduled_tokens)"] -->|async_tensor_h2d| G0["GPU: idx_mapping, query_start_loc"]
    G0 --> K1["_prepare_prefill_inputs_kernel<br/>读 all_token_ids (UVA) → prefill 的 input_ids"]
    G0 --> K2["_prepare_pos_seq_lens_kernel<br/>→ positions, seq_lens"]
    K2 --> K3["_combine_sampled_and_draft_tokens_kernel<br/>读 last_sampled_tokens, draft_tokens → decode 的 input_ids, logits_indices"]
    K1 --> F["forward"]
    K3 --> K4["_gather_block_tables_kernel / _compute_slot_mappings_kernel"]
    K4 --> F
    F --> S["sampler"]
    S --> K5["_get_num_sampled_and_rejected_kernel"]
    K5 --> K6["_post_update_kernel<br/>写 last_sampled_tokens, all_token_ids, num_computed_tokens"]
    K6 -.下一步直接读，不经过 CPU.-> K3
    S -.AsyncOutput 在 copy_stream 上做 D2H.-> OUT["CPU 拿到 token，交给 scheduler"]
```

#### GPU 知道、CPU 还不知道的值

就是上图里那条虚线。上一步采样出的 token 由 `_post_update_kernel` 直接写进 GPU 上的 `last_sampled_tokens`（[`input_batch.py` L573-L585](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L573-L585)）：

```python
req_id = tl.program_id(0)                               # 一个 program 处理 batch 里的一个请求
req_state_idx = tl.load(idx_mapping_ptr + req_id)       # 找到它的固定 slot
if req_state_idx < 0:
    # Filter rows with negative index entries.
    return

total_len = tl.load(total_len_ptr + req_state_idx)
num_sampled = tl.load(num_sampled_ptr + req_id)         # 这一步接受了几个 token（spec decode 可能 >1）
if num_sampled > 0:
    # 最后一个接受的 token，下一步 decode 要用它做 input
    token_id = tl.load(
        sampled_tokens_ptr + req_id * sampled_tokens_stride + num_sampled - 1
    )
    tl.store(last_sampled_tokens_ptr + req_state_idx, token_id)   # 写在 GPU 上，CPU 不参与
    tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)
```

下一步 `_combine_sampled_and_draft_tokens_kernel` 直接读这块 GPU 内存，拼出 decode 的 `input_ids`（[`input_batch.py` L440-L464](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/input_batch.py#L440-L464)）：

```python
seq_len = tl.load(seq_lens_ptr + batch_idx)
prefill_len = tl.load(prefill_len_ptr + req_state_idx)
if seq_len <= prefill_len:
    # Handling prefill tokens. No sampled or draft tokens.
    return                                               # 还在 prefill，input_ids 已由 prefill kernel 填好

# Keep prompt-tail slots intact; only rewrite generated-token slots.
first_logit_seq_pos = seq_len - num_logits
if NUM_NEW_SAMPLED_TOKENS > 0 and first_logit_seq_pos >= prefill_len:
    # Write the last sampled token ID to input_ids.
    # 从 GPU 上的 last_sampled_tokens 读，不需要等 CPU 拿到采样结果
    last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
    tl.store(input_ids_ptr + logits_start, last_token_id)

# Write the draft tokens (if any) to input_ids.
if num_draft_tokens > 0:
    # draft token 也是 GPU 上的 speculator 刚写的，CPU 同样不知道具体值
    mask = block < num_draft_tokens
    draft_tokens = tl.load(
        draft_tokens_ptr + req_state_idx * draft_tokens_stride + block,
        mask=mask,
    )
    tl.store(
        input_ids_ptr + query_end - num_draft_tokens + block,
        draft_tokens,
        mask=mask,
    )
```

开了异步调度后，第 N+1 步准备输入时，第 N 步采样出的 token 可能还没拷回 CPU。scheduler 只知道"这个请求要跑 1 个 token"（有 spec decode 时是 1+k 个），不知道 token 的具体值。具体值由 GPU 自己填，所以 CPU 不用等。

CPU 开销低，是因为这些 kernel 都是每个请求起一个 program（grid 是 `(num_reqs,)`），在 GPU 上做 gather 和写入。CPU 不用在 Python 里逐个请求拼 token。

#### UVA 用在哪

最大的一块是 `all_token_ids`，大小为 `[max_num_reqs, max_model_len]`。默认不在 GPU 上分配显存，而是放在 pinned CPU 内存里，GPU 通过 UVA 直接读（[`states.py` L32-L42](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/states.py#L32-L42)）：

```python
# NOTE(woosuk): This tensor can be extremely large (e.g., several GBs)
# depending on the configured max_num_reqs and max_model_len.
# To save GPU memory, we use UVA instead of GPU by default, but
# ngram_gpu benefits from dense device residency because it scans
# active rows repeatedly during proposal.
self.all_token_ids = StagedWriteTensor(
    (self.max_num_reqs, self.max_model_len),
    dtype=torch.int32,
    device=device,
    uva_instead_of_gpu=not use_dense_all_token_ids,   # 默认 True：走 UVA；ngram_gpu 才放显存
)
```

`StagedWriteTensor` 里根据这个开关二选一（[`buffer_utils.py` L154-L162](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L154-L162)）：

```python
uva_instead_of_gpu = uva_instead_of_gpu and is_uva_available()   # 平台不支持 UVA 就退回显存
if not uva_instead_of_gpu:
    # Create a GPU tensor (default)
    self.gpu = torch.zeros(size, dtype=dtype, device=device)      # 普通显存
else:
    # For a large but not-frequently-accessed tensor, we can use UVA instead of
    # GPU to save GPU memory
    self._uva_buf = UvaBuffer(size, dtype)                        # pinned CPU 内存，self.gpu 是它的 UVA 视图
```

读写它的有两个 kernel：

- `_prepare_prefill_inputs_kernel` 只读这一步要跑的 prompt token（从 `num_computed` 开始的 `query_len` 个），加上几个 lookahead token。
- `_post_update_kernel` 往里写这一步新采到的 token。

两者每一步只碰很少几个元素，所以用 UVA 走 PCIe 读写不会成为瓶颈。整张表却可能有几个 GB，放进显存很浪费。

除此之外，`prompt_len` 和 `prefill_len` 是 `UvaBackedTensor`（[`states.py` L52-L53](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/states.py#L52-L53)），prompt embeds 的指针表也走 UVA（[`prompt_embeds.py` L66-L68](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_states/prompt_embeds.py#L66-L68)）。

### 模块拆分

V1 几乎所有逻辑都在一个文件 [`gpu_model_runner.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py) 里，有 7221 行。V2 的主文件 [`gpu/model_runner.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py) 只有 2468 行，其余功能拆到了 [`gpu/`](https://github.com/vllm-project/vllm/tree/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu) 下的子目录：

| 目录或文件 | 拆出去的功能 |
|---|---|
| `sample/` | 采样相关：`penalties.py`、`logit_bias.py`、`min_p.py`、`bad_words.py`、`logprob.py`、`gumbel.py`、`thinking_budget.py`、`watermark.py` |
| `spec_decode/` | 每种 speculator 一个子目录（`eagle`、`mtp`、`ngram`、`dflash` 等），加上 `rejection_sampler.py` |
| `mm/` | 多模态：`rope.py`（mrope）、`encoder_runner.py`、`encoder_cache.py` |
| `model_states/` | 按模型类型拆的 `ModelState`：`default`、`encoder_decoder`、`encoder_only`、`mamba_hybrid`、`prompt_embeds` 等 |
| 平铺的文件 | `input_batch.py`、`block_table.py`、`states.py`、`buffer_utils.py`、`async_utils.py`、`cudagraph_utils.py`、`dp_utils.py`、`pp_utils.py`、`warmup.py`、`structured_outputs.py`、`kv_connector.py`、`pool/` |

### `dummy_run`

`dummy_run` 是"不带真实请求、用假数据跑一次模型"。启动和运行时有好几个场景需要它。

V1 的 [`_dummy_run`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L5476) 有 400 多行。它自己构造 attention metadata、自己调模型，和 `execute_model` 是两套代码。下面这些事都由它一个函数做。V2 把它们分开了：

| 用途 | V1 | V2 |
|---|---|---|
| 初始显存 profile（KV cache 分配前，用最大 batch 跑一次，看 activation 占多少显存） | `profile_run` 调 `_dummy_run(is_profile=True)` | 还是 [`profile_run`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1002) 调 `_dummy_run`，但 `_dummy_run` 里面调的是 `execute_model` |
| `torch.compile` 预热 | worker 对每个 size 调一次 `_dummy_run`（[`gpu_worker.py#L951`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_worker.py#L951)） | 同一段 worker 代码（V1 和 V2 共用 worker），同样转到 `execute_model` |
| Kernel JIT 预热 | 没有单独的路径 | 新增 [`warmup_kernels`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/warmup.py#L218)。它构造真实的 prefill 和 decode `SchedulerOutput`，走 worker 的 `execute_model` 和 `sample_tokens`，**不经过 `dummy_run`** |
| CUDA graph 捕获 | `_warmup_and_capture` 先调几次 `_dummy_run(NONE)` 预热，再调 `_dummy_run(FULL/PIECEWISE)` 捕获（[L6552](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L6552)） | 交给 `CudaGraphManager.capture`，**不经过 `dummy_run`**，见下一节 |
| DP 空转（EP+DP 时别的 rank 在跑，这个 rank 没请求也要陪跑一次 forward，否则集合通信会卡住） | `execute_dummy_batch` 调 `_dummy_run`。另外 `execute_model` 里遇到 external launcher 加 DP 的特殊情况，也会调一次 `_dummy_run(1)`（[L3996](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_model_runner.py#L3996)） | `execute_dummy_batch` 调 `_dummy_run`，里面同样走 `execute_model` |

```mermaid
flowchart LR
    subgraph V1
        A1["profile / compile 预热 / DP 空转 / CUDA graph 捕获"] --> D1["_dummy_run<br/>自己建 metadata、自己调模型"]
        E1["真实请求"] --> X1["execute_model"]
    end
    subgraph V2
        A2["profile / compile 预热 / DP 空转"] --> D2["_dummy_run<br/>造假 SchedulerOutput"] --> X2["execute_model(dummy_run=True)"]
        E2["真实请求"] --> X2
        W2["kernel JIT 预热"] -->|真实形状的 SchedulerOutput| X2
        C2["CUDA graph 捕获"] --> M2["CudaGraphManager.capture"]
    end
```

V2 的 [`_dummy_run`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L829) 只做三件事：造一个假的 `SchedulerOutput`，关掉 KV connector，然后调 `execute_model(dummy_run=True)`。

```python
# gpu/model_runner.py L885-L920（节选）
num_scheduled_tokens = {
    f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
}
dummy_scheduler_output = SchedulerOutput.make_empty()        # 假的调度结果
dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens

# Disable any use of KVConnector for dummy runs.
self.kv_connector.set_disabled(True)                         # dummy run 不做 KV 传输
...
    self.execute_model(                                      # 和真实请求走同一个 execute_model
        dummy_scheduler_output,
        intermediate_tensors=intermediate_tensors,
        dummy_run=True,
        skip_attn_for_dummy_run=skip_attn,
        is_profile=is_profile,
        ...
    )
self.kv_connector.set_disabled(False)
```

`execute_model` 用 `dummy_run` 这个参数跳过所有会改请求状态的操作（[L1743](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1743)）：

```python
if not dummy_run:
    # 只有真实请求才更新状态：结束、释放、新增、更新请求，写 block table
    self.update_pp_decode_requests()
    self.finish_requests(scheduler_output)
    self.free_states(scheduler_output)
    self.add_requests(scheduler_output)
    self.update_requests(scheduler_output)
    self.block_tables.apply_staged_writes()
    ...
# 往下是准备输入、DP 同步、forward，dummy 和真实请求共用这段代码
```

这样 dummy run 和真实请求走的是同一段 forward 代码。V1 里那种"dummy run 能跑通、真实请求出错"（或者反过来）的问题就不会再出现。

### CUDA graph：`CudaGraphManager`

源码里的类名是 `CudaGraphManager`。

**V1 是隐式的。** 模型外面套一层 [`CUDAGraphWrapper`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/compilation/cuda_graph.py#L145)。每次调模型，wrapper 看 forward context 里的 mode 和 batch descriptor，自己判断要不要用图：第一次见到这个形状就捕获，捕获过就 replay。要知道图在哪里、什么时候被捕获，得去 wrapper 里面找。

**V2 是显式的。** [`CudaGraphManager`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/cudagraph_utils.py#L150) 自己保存一张表：

```python
self.graphs: dict[BatchExecutionDescriptor, torch.cuda.CUDAGraph] = {}
# key 是 batch 形状：cg_mode、num_tokens、num_reqs、uniform_token_count、LoRA 数等
```

对外只有三个方法：

| 方法 | 什么时候调 | 做什么 |
|---|---|---|
| [`capture`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/cudagraph_utils.py#L424) | 启动时一次 | 把所有要用的形状都捕获好，放进 `self.graphs` |
| [`dispatch`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/cudagraph_utils.py#L523) | 每一步 | 按这一步的 token 数、请求数、LoRA 数找一张能用的图；找不到返回 `NONE`，这一步 eager 执行 |
| [`run_fullgraph`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/cudagraph_utils.py#L555) | 每一步（命中 FULL 时） | `self.graphs[desc].replay()` |

`capture` 的核心直接用 PyTorch 的 `torch.cuda.CUDAGraph` 和 `torch.cuda.graph`（[L462-L513](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/cudagraph_utils.py#L462-L513)，节选）：

```python
for desc in descs:                                     # 每个 batch 形状一张图
    # Prepare inputs and get forward function
    forward_fn = create_forward_fn(desc, warmup=True)  # 在图外准备 dummy 输入和 attn metadata

    # Warmup
    forward_fn(CUDAGraphMode.NONE)                     # 先 eager 跑一次预热
    ...
    # Capture with fresh attention state.
    forward_fn = create_forward_fn(desc, warmup=False)
    graph = torch.cuda.CUDAGraph()
    with (
        capture_pool(self.pool, self.vllm_config) as pool,
        torch.cuda.graph(graph, pool, stream=self._capture_stream(desc)),
    ):
        forward_fn(CUDAGraphMode.NONE)                 # 这次 forward 发出的 GPU 操作被录进图
    self.graphs[desc] = graph
```

`CudaGraphManager` 不关心图里录的是什么，调用方传一个 `create_forward_fn` 进来就行：

- 主模型用子类 [`ModelCudaGraphManager`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/cudagraph_utils.py#L584)。它的 `create_forward_fn` 跑一次模型 forward，并把输出的 hidden states 存进固定地址的 buffer，replay 后从这里取结果。
- speculator 可以传一个"跑 K-1 步 draft"的函数进来，就能把多步 draft 录成一张图，见下一节。

运行时在 [`model_runner.py#L2022`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L2022)：先 `dispatch` 得到描述符；FULL 就 `run_fullgraph`，否则走 piecewise 或 eager。

### 融合多步 draft 解码

**背景。** 假设每一步要生成 K 个 draft token（eagle、MTP 这类自回归 speculator）：

- 第 1 个 draft token 用 target 模型的 hidden states 一次生成。
- 第 2 到第 K 个只能一个接一个生成，每次是"输入 1 个 token、输出 1 个 token"的 decode，一共 K-1 次 draft forward。
- 每跑一次，每个请求的 position 和 seq_len 都加 1，attention 要用的 metadata 也跟着变。

**不融合**（[`_multi_step_decode`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L481)）：

```python
for step in range(1, num_speculative_steps):      # Python 循环 K-1 次
    # Rebuild every step when positions advance, or just once
    # on the first step when positions are constant (Gemma4 MTP).
    if not skip_attn and (self.advance_draft_positions or step == 1):
        slot_mappings = self.block_tables.compute_slot_mappings(...)
        ...
        attn_metadata = self._build_uniform_attn_metadata(...)  # 每一步在 CPU 上重建 attn metadata

    self.current_draft_step.fill_(step)

    if batch_desc.cg_mode == CUDAGraphMode.FULL:
        self.decode_cudagraph_manager.run_fullgraph(batch_desc)  # 每一步 replay 一次"单步"的图
    else:
        self._generate_draft(...)
```

K-1 步就是 K-1 次 CPU 重建 metadata，加 K-1 次 graph replay，CPU 和 GPU 来回交替。

**融合**（[`_fused_multi_step_decode`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L533)、[`_generate_fused_drafts`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L586)）：

```python
# _fused_multi_step_decode
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    ...
    self.decode_cudagraph_manager.run_fullgraph(batch_desc)  # 整个 K-1 步循环只 replay 一次
    return
...
attn_metadata = self._build_uniform_attn_metadata(...)       # eager 时也只在循环前建一次
self._generate_fused_drafts(...)

# _generate_fused_drafts：捕获时，这整个循环被录进同一张图
for step in range(1, num_speculative_steps):
    if attn_metadata is not None and (self.advance_draft_positions or step == 1):
        self.block_tables.compute_slot_mappings(...)          # Triton kernel，原地写 slot mapping
        self._update_draft_decode_metadata(attn_metadata, num_reqs)  # 原地更新 metadata，不重建

    self.current_draft_step.fill_(step)
    self._generate_draft(...)                                 # draft forward、采样、写下一步的输入
```

```mermaid
flowchart TD
    subgraph 不融合
        N0["step 1"] --> N1["CPU 重建 attn metadata"] --> N2["replay 单步图"] --> N3["step 2"] --> N4["CPU 重建 attn metadata"] --> N5["replay 单步图"] --> N6["... 共 K-1 轮"]
    end
    subgraph 融合
        F0["循环前建一次 attn metadata"] --> F1["replay 一张图"]
        F1 --> G["图里：step 1..K-1<br/>compute_slot_mappings → update_draft_decode_metadata → draft forward → 采样"]
    end
```

和不融合比，融合版本有三点不同：

- **metadata 只建一次。** 循环里不再重建。
- **每一步用的 tensor 地址都不变**（positions、seq_lens、slot mapping、metadata 里的 buffer）。每一步只在 GPU 上原地改它们的值，所以整个循环能录进一张图。
- **K-1 次 replay 变成 1 次。**

**`update_draft_decode_metadata` 是干什么的。** 有些 attention backend 会从 `seq_lens` 再算出额外的数据，比如 scheduler metadata、sparse 索引。position 加 1 后这些数据也要跟着更新。所以 backend 需要实现 [`update_draft_decode_metadata`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/attention/backend.py#L750)，在 GPU 上原地刷新这些数据：

```python
def update_draft_decode_metadata(self, metadata: M) -> None:
    """Update draft decode metadata in place.

    Speculators can record this call inside their draft decode CUDA graphs,
    so it runs once at capture and never again in Python. Implementations
    must emit only capture-safe operations and write results into persistent
    tensors that ``metadata`` already references.
    """
    raise NotImplementedError
```

docstring 里那句 "runs once at capture and never again in Python" 是关键：这个函数的 Python 代码只在**捕获时**跑一次，之后每次 replay 只重放它当时发出的 GPU 操作。所以实现时有三个限制：

- 只能用能被 CUDA graph 捕获的操作，比如不能有 `.item()` 这种要等 GPU 结果的 CPU 同步。
- 结果只能写进 `metadata` 已经引用的固定地址 tensor，不能新分配 tensor。
- 不能写"每次运行时在 CPU 上判断一下"的逻辑，因为 replay 时这段 Python 根本不执行。

**什么时候走融合路径。** speculator 初始化时，[`_configure_decode_metadata_update`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/spec_decode/speculator.py#L308) 检查所有 draft attention group 的 `supports_draft_decode_metadata_update`：

- 全部为 True，才走融合路径。
- 有一个不支持，就退回逐步重建，并打一条 info 日志。
- 目前声明支持的 backend 有 `triton_attn.py`、`mla/sparse_swa.py`、`mla/indexer.py`。
- Gemma4 MTP 这类 draft 每一步 position 不变（`advance_draft_positions=False`），只在 `step == 1` 更新一次，不依赖这个 hook。

一句话概括：不融合是"draft 每走一步，CPU 重建一次 metadata，GPU replay 一次单步图"；融合是"把 K-1 步连同 metadata 的原地更新一起录进一张图，运行时只 replay 一次"。
