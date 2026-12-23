# Persistent batch 和 input preparation

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

Persistent batch 用于跨 step 保存和复用请求状态，减少重复构建输入的开销。

V1 直接将这些持久化 tensor 用作当前 step 的模型输入，因此它们的行必须保持紧凑，并与本轮 batch 的请求顺序一致；请求加入、退出或顺序变化时，往往需要搬动和重排数据。

V2 将状态存储与输入组织分开：每个活跃请求在 `RequestState` 中占用固定槽位，每一步再通过 `idx_mapping`，按本轮 batch 的顺序提取所需数据，组装成 `InputBatch`。这样，batch 顺序可以变化，请求状态的存储位置无需跟着调整。

## 为什么 V1 要 `condense`

Attention 读的就是 persistent batch 里 block table 的前 `num_reqs` 行。中间一个 request 结束，这一行空了，后面的 request 还停在原下标，和 model input 对不上。所以要把后面的 row 往前挪。

[`remove_request`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L523-L532) 的 docstring 要求调用后必须再调 `condense()`。[`condense`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L698-L730) 做的事：从高位找非空 request，填进低位的空槽。跟着搬的有：

- [`swap_states`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L580-L587)：交换两个下标上的 token 前缀
- 同一次 `condense` 里把 `generators[旧下标]` 改挂到新下标（[第 809–811 行](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L809-L811)）
- [`BlockTable.move_row`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/block_table.py#L137-L146)：在 numpy 上把一行 block id 拷到目标 row，源 row 清零

Row 会被别的 request 盖掉，所以 V1 另存一份 [`CachedRequestState`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L35-L74)。

## 四个请求走一遍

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

### V1：挖洞，再把行搬紧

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

### V2：slot 不动，`idx_mapping` 指出这一 step 读哪一行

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

## Attention 的信息怎么写到 GPU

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

随后，[`apply_staged_writes`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/block_table.py#L132-L144) 将这些更新集中提交到 GPU，写入对应的持久 block table。只有一个 KV cache group 时，直接调用 `apply_write`；存在多个 group 时，通过 `FusedStagedWriter` 将多个表的更新合并到一次 kernel 执行中，减少 kernel 启动次数。`apply_write` 把暂存的行号、起点、内容打成三段，拷上 GPU，再写回持久 tensor（[`buffer_utils.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L196-L211)）。细节见 [async scheduling](03-async.md) 的 staged write。

执行 Attention 前，[`_gather_block_tables_kernel`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/block_table.py#L251-L276) 再按本轮 batch 的请求顺序，从持久表中提取数据，生成 Attention 使用的输入表。`req_idx` 表示请求在持久表中的固定行号，`batch_idx` 表示它在本轮输入表中的行号。上面的例子里，本轮顺序为 `[A, C, D]`，对应固定 slot 为 `[3, 1, 0]`，就依次将持久表的第 3、1、0 行复制到输入表的第 0、1、2 行。整个过程在 GPU 上完成，复制的只是 block 编号，实际 KV 数据的位置保持不变。

`_gather_block_tables_kernel` 里，`batch_idx` 是输出行，`req_idx` 是 slot：

```python
dst_row_ptr = dst_block_table_ptr + batch_idx * stride
req_idx = tl.load(batch_idx_to_req_idx + batch_idx)
src_row_ptr = src_block_table_ptr + req_idx * stride
block_ids = tl.load(src_row_ptr + offset, mask=offset < num_blocks)
tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)
```

## 长度信息

V2 将 `prompt_len`、`prefill_len` 等长度信息保存在 CPU 上。每个 step 开始前，先把这些信息复制到一块供 GPU 读取的缓冲区中，作为本轮的状态快照。GPU 执行当前 step 时，CPU 就能继续修改自己保存的状态，为下一步做准备，两者不会同时读写同一份数据。

这些缓冲区采用轮换使用的方式。GPU 正在读取缓冲区 A 时，CPU 将下一步的状态写入缓冲区 B；A 被再次使用前，必须保证 GPU 已经读完。缓冲池至少准备两块缓冲区；在该版本的 V2 异步调度配置下，数量为 `pp_size + 1`，用于容纳同时在途的多个 batch。

`prompt_len`、`prefill_len` 是 [`UvaBackedTensor`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L109-L124)：CPU 那份 `pin_memory=False`，每 step `copy_to_uva` 进 pool 的下一块 pinned buffer，GPU 读那一块。Pool 的槽数是 `max_concurrent_batches`，再和 2 取最大；V2 打开 async scheduling 时这个值等于 `pp_size + 1`（[`vllm.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/config/vllm.py#L578-L588)、[`buffer_utils.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/buffer_utils.py#L24-L26)）。`prompt_len` 是用户 prompt 的 token 数，`prefill_len` 是送进 model runner 的 token 数，preempt 恢复时可以带上已经生成、需要重算的 token，所以 `prefill_len >= prompt_len`。

在支持 UVA（Unified Virtual Addressing，统一虚拟寻址）的情况下，上面的快照仍位于 CPU 的锁页内存中，GPU 可以直接访问，无需先复制到显存。保存 token ID 的大表 `all_token_ids` 默认也采用这种方式，以节省显存并避免每步整表拷贝（[`states.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/states.py#L37-L51)）；GPU 读取 CPU 内存本身仍然存在数据传输开销。

## 这一 step 的 `input_ids` 从哪来

V1 和 V2 都可以直接复用 GPU 上的采样结果。两者的主要区别在于：V1 更多依赖 CPU 组织输入和计算位置映射，V2 则通过固定请求 slot，将更多输入组织工作交给 GPU kernel 完成。

### V1：CPU 拼 token，异步时再在 GPU 上回填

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

采样之后，如果下一步的 penalties、bad words 或自定义 processor 需要 CPU 上的真实历史 token，V1 仍会调用 [`update_async_output_token_ids`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu_input_batch.py#L1038-L1062)：等 D2H 完成，再用真实 token 替换占位值。这条等待发生在采样前。拼 `input_ids` 走 GPU 回填，采样参数走 CPU 历史。见 [async scheduling](03-async.md)。

### V2：`idx_mapping` 查出 slot，kernel 填 token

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

`last_sampled_tokens` 和 `draft_tokens` 都保存在 GPU 上，这条输入准备路径可以直接使用它们，无需 CPU 先读回 token 内容。完整 kernel 见 [V2 其他特性](05-other-features.md)。

`query_start_loc` 的前缀和仍在 [`prepare_inputs`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/worker/gpu/model_runner.py#L1438-L1448) 里用 numpy 算。选 CUDA graph 在这些 kernel 之前，CPU 需要这个前缀和。
