---
title: KV cache：分配、APC、事件和 Connector
description: 一次请求里 KV block 怎么分配、命中、上报和搬运。
date: 2026-12-23
tags:
  - vLLM
draft: true
---

# KV cache：分配、APC、事件和 Connector

目标：对这套缓存系统建立整体认识，并把几处关键实现讲清楚。主要代码在 vLLM V1 的 `vllm/v1/core/`。代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。Mooncake 收发线程版本：vLLM-Ascend [`v0.34.0rc1`](https://github.com/vllm-project/vllm-ascend/tree/v0.34.0rc1)。

围绕 cache 的功能有四块：

| 功能 | 做什么 |
|------|--------|
| `KVCacheManager` | 分配、释放、查询 block |
| APC | 用查询到的命中，让已经算过的前缀不再重算。不同 attention / 状态类型的命中规则不同 |
| KV event | 缓存状态变化后，经 ZMQ 主动发给外部 |
| KV connector | 在 PD 之间、Host 和 Device 之间传递 KV cache |

| 节 | 内容 |
|------|------|
| [一次请求里，cache 经过哪几步](#一次请求里cache-经过哪几步) | 四块功能怎么接在一次请求上 |
| [KvCacheBlock 的分配、释放、查询和淘汰](#kvcacheblock-的分配释放查询和淘汰) | `KvCacheBlock` 的分配、命中、释放和淘汰 |
| [KV event：上报和接收](#kv-event上报和接收) | `BlockStored` 怎么进队列、怎么经 ZMQ 发出去 |
| [共同的恢复边界](#coordinator-如何为不同缓存组找到共同的恢复边界) | 多 group 的共同恢复边界；SWA 和 GDN 为什么不能按同一种“尾部”理解 |
| [KV 缓存类型和 manager](#kv-缓存类型和-manager) | 11 个可注册的 manager，以及 Group / Layer / Plane / Block |
| [KV connector](#kv-connector) | Connector 的 Scheduler / Worker 接口，以及 Ascend Mooncake 的收发线程 |

建议顺序：先读前两节，再读恢复边界和 manager，最后读事件和 Connector。事件和 Connector 都建立在 block 生命周期上。

## 一次请求里，cache 经过哪几步

`KVCacheManager` 提供块的分配、释放和查询。APC 用查询结果跳过已经算过的前缀。KV event 把缓存状态变化发出去。KV connector 把 KV 搬出本机 block pool。

```text
请求到达
  request.block_hashes = hash(父块 hash, 本块 token, extra_keys)
        │
        ▼
scheduler 调 KVCacheManager.get_computed_blocks
  └─ coordinator.find_longest_cache_hit
        │ 命中长度、各 group 的块返回 scheduler
        ▼
若配了 KV connector
  └─ get_num_new_matched_tokens：本地命中之外，外部还能补多少 token
        │
        ▼
allocate_slots
  ├─ 本地已有 KV：touch，ref_cnt += 1
  ├─ 外部 KV：popleft 空槽，connector 随后写入
  └─ 本步要算的 token + lookahead：popleft 空槽
        │
        ▼
Worker forward，把新 K/V 写入 kv_cache[block_id]
        │
        ▼
step 结束，Scheduler.update_from_output
  ├─ cache_blocks：写满的块登记进 cached_block_hash_to_block
  ├─ take_events：BlockStored 等事件
  └─ 请求结束：free，ref_cnt 减到 0 后挂回 free queue
```

`get_computed_blocks` 在 [`kv_cache_manager.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_manager.py#L264-L321)。全部 token 都命中时，仍要重算最后一个 token 才能得到 logits，所以最长命中是 `num_tokens - 1`。

分配细节见 [下一节](#kvcacheblock-的分配释放查询和淘汰)。多 group 的命中长度见 [共同的恢复边界](#coordinator-如何为不同缓存组找到共同的恢复边界)。事件见 [KV event](#kv-event上报和接收)。Connector 见 [KV connector](#kv-connector)。

## KvCacheBlock 的分配、释放、查询和淘汰

请求到达后，先算本请求的 block hash，存进 `request.block_hashes`。Scheduler 用 `get_computed_blocks()` 让 `KVCacheManager` 调用 `find_longest_cache_hit()` 查命中。命中信息回到 Scheduler 后，再调用 `allocate_slots()`。

块 hash 由 [`hash_block_tokens`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_utils.py#L707-L737) 计算：父块 hash、本块 token、`extra_keys` 一起哈希。`extra_keys` 里可以有 LoRA、多模态特征、`cache_salt`。

### 一次分配

[`allocate_slots`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_manager.py#L371-L617) 先让 coordinator 接上已经算过的块，再为本步要算的 token 和投机 lookahead 分配新块。

```text
请求到达
  request.block_hashes = hash(父块 hash, 本块 token, extra_keys)
        │
        ▼
scheduler.get_computed_blocks
  └─ find_longest_cache_hit：用这些 hash 查 cached_block_hash_to_block
        │ 命中长度、块对象返回 scheduler
        ▼
allocate_slots
  │
  ├─ 本地已有 KV
  │    add_local_computed_blocks
  │    touch()：ref_cnt += 1，若当时在 free queue 里则摘出
  │    原块追加进 req_to_blocks
  │
  ├─ KV 在远端
  │    allocate_external_computed_blocks
  │    popleft 空槽位，ref_cnt = 1，追加进 req_to_blocks
  │    connector 随后把远端 KV 写入这些槽位
  │
  └─ 本步要算的 token + lookahead
       allocate_new_blocks
       popleft 空槽位，ref_cnt = 1，追加进 req_to_blocks
        │
        ▼
同一步 forward 把新 K/V 写入 kv_cache[block_id]
cache_blocks → cache_full_blocks
  新 hash 插入 cached_block_hash_to_block
        │
        ▼
请求结束，free_blocks
  ref_cnt -= 1
  ref_cnt > 0：还有请求共享，不动
  ref_cnt = 0：挂回 free queue 的头或尾
               哈希图里的旧记录保留，所以还能再命中
        │
        ▼
以后某个请求 miss，popleft 取到这块
  先从哈希图删除旧 hash，block.block_hash = None
  再 ref_cnt = 1，交给新请求
  forward 覆盖 kv_cache[block_id]
  写满后用新 hash 重新插入哈希图
```

[`allocate_new_computed_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_coordinator.py#L261-L309) 分两段：先对每个 group 做 `add_local_computed_blocks`，再对每个 group 做 `allocate_external_computed_blocks`。先 `touch` 本地命中块，后面某个 group 的 `get_new_blocks` 就不会把另一个 group 还没接上的命中块淘汰掉。

本地命中在 [`add_local_computed_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/single_type_kv_cache_manager.py#L280-L325)：`touch` 之后把原块追加进 `req_to_blocks`。滑出窗口的前缀用 null block 占位。

外部命中在 [`allocate_external_computed_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/single_type_kv_cache_manager.py#L327-L368)：`get_new_blocks` 取出空槽，追加进 `req_to_blocks`。这些槽里还没有 KV，等 connector 写入。

本步新算的块在 [`allocate_new_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/single_type_kv_cache_manager.py#L370-L410)。

### `touch`、`get_new_blocks`、`free_blocks`

[`touch`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L752-L770)：`ref_cnt += 1`。若 `ref_cnt` 当时是 0，这块还在 free queue 里，先摘出来。

[`get_new_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L666-L700)：从 free queue 队头 `popleft_n`。开了 prefix cache 时，若这块还挂着旧 hash，先 [`_maybe_evict_cached_block`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L729-L750)，从 `cached_block_hash_to_block` 删掉旧记录，并发 `BlockRemoved`。然后 `ref_cnt = 1`。

[`free_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L776-L807)：`ref_cnt -= 1`。大于 0 就还有请求在用。等于 0 时：

- 没有 hash，或没开 caching：挂回 free queue 队头，尽快再被拿走，利于局部性
- 有 hash：挂回 free queue 队尾，哈希图里的键值对留着，之后还能命中

所以请求结束后，缓存块并没有立刻从哈希图消失。真正删掉旧 hash 的时机，是这块后来被 `popleft` 拿去给新请求。

### 写满之后才登记

[`cache_full_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L226-L344) 只处理已经写满的块。null block、以及 `block_mask` 标成不可命中的块会跳过。登记进 `cached_block_hash_to_block` 之后，若开了 KV event，再往 `kv_event_queue` 追加一条 `BlockStored`。见 [KV event](#kv-event上报和接收)。

PD 场景下 `allocate_slots(..., delay_cache_blocks=True)` 会先返回，等远端 KV 写完再登记。否则 Decode 侧可能把还没写完的槽标成可命中。

## KV event：上报和接收

KV event 把缓存状态变化主动发出去。外部路由或网关可以据此知道哪些前缀现在可复用。

### 事件在哪产生

```text
KVCacheManager.allocate_slots
└─ KVCacheCoordinator.cache_blocks
   └─ 每个 group 的 SingleTypeKVCacheManager.cache_blocks
      └─ BlockPool.cache_full_blocks
         └─ kv_event_queue 追加一条 BlockStored
```

[`cache_full_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L226-L344) 先确定要处理的块，再给可复用的块建立索引，也就是往 `cached_block_hash_to_block` 里填。完成后记录 `BlockStored`：本次登记的 hash、起始边界前一个块的 `parent_block_hash`、逐块的 `extra_keys`，放入 `kv_event_queue`。

淘汰一块已缓存的 block 时，[`_emit_block_removed_events`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L611-L624) 追加 `BlockRemoved`。整池清空时追加 `AllBlocksCleared`。

### 每个 step 结束时发出去

[`Scheduler.update_from_output`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/sched/scheduler.py#L2457-L2472) 调用 `kv_cache_manager.take_events()`，清空 pool 队列。每条 `BlockStored` 按 `group_idx` 补上 `kv_cache_spec_kind` 和 `kv_cache_spec_sliding_window`（[`take_events`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_manager.py#L696-L721)）。若配了 KV connector，再 `connector.take_events()`，把 CPU、磁盘、远端那一侧的事件接到同一份列表后面。不同 connector 的实现不同，接到列表后面这件事相同。

列表非空时构建 `KVEventBatch(ts=time.time(), events=events)`，调用 `kv_event_publisher.publish()`。`publish` 写上 `data_parallel_rank`，把 batch 放进进程内队列。名为 `zmq-publisher` 的后台线程取出后做封装发送。

```text
每个 step 结束
Scheduler.update_from_output
├─ kv_cache_manager.take_events()
│  └─ 按 group_idx 补 kv_cache_spec_kind、kv_cache_spec_sliding_window
├─ connector.take_events()
│  └─ CPU、磁盘、远端事件接到同一份列表后面
└─ 列表非空
   └─ KVEventBatch(ts, events)
      └─ kv_event_publisher.publish()
         ├─ 写上 data_parallel_rank
         └─ 放进进程内队列
            └─ zmq-publisher 线程取出后 msgpack
               └─ PUB 三帧
                  ├─ topic
                  ├─ 8 字节序号
                  └─ payload
```

发送在 [`ZmqEventPublisher`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/distributed/kv_events.py#L306-L499)。编码用的是 `msgspec.msgpack.Encoder`。

### 上报格式

| 帧 | 类型 | 内容 |
|----|------|------|
| 0 | bytes | topic，默认空字节串 |
| 1 | 8 字节大端无符号整数 | 本 publisher 从 0 递增的序号 |
| 2 | msgpack | 下面的 batch |

一次上报的 msgpack 里可以有多条 event。每个调度步结束时发出。

```python
class BlockStored(KVCacheEvent):
    block_hashes: list[ExternalBlockHash]
    parent_block_hash: ExternalBlockHash | None
    token_ids: list[int]
    block_size: int
    extra_keys: list[tuple[Any, ...] | None] | None = None
    group_idx: int | None = None
    kv_cache_spec_kind: str | None = None
    kv_cache_spec_sliding_window: int | None = None

class BlockRemoved(KVCacheEvent):
    block_hashes: list[ExternalBlockHash]
    medium: str | None
    group_idx: int | None = None

class AllBlocksCleared(KVCacheEvent):
    pass

class KVEventBatch(EventBatch):
    events: list[BlockStored | BlockRemoved | AllBlocksCleared]
```

完整字段在 [`kv_events.py`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/distributed/kv_events.py#L56-L142)。

### 接收端怎么订

常见接法是：SUB 连 `tcp://localhost:5557`，REQ 连 `tcp://localhost:5558` 做补洞。服务端 topic 要和订阅一致。配置里 topic 默认是空字符串，空 topic 的订阅方要 `SUBSCRIBE ""` 才能收到全部消息。配了 `replay_endpoint` 时，同一条 `zmq-publisher` 线程用 ROUTER 按序号补发缓冲里的 batch。

端口会按 `data_parallel_rank` 偏移，rank 0 用配置里的原端口。

### 过程中的线程

```text
EngineCore 进程
├─ 主线程
│  run_engine_core → run_busy_loop → step
│  ├─ scheduler.schedule
│  ├─ model executor
│  └─ scheduler.update_from_output
│     ├─ kv_cache_manager.take_events()
│     ├─ connector.take_events()（配了 KV connector 才有）
│     └─ kv_event_publisher.publish()
│        只把 KVEventBatch 放进进程内队列，写上 data_parallel_rank
│
├─ zmq-publisher 后台线程
│  取出 batch → msgpack → PUB 三帧：topic、8 字节序号、payload
│  配了 replay_endpoint 时，同一线程用 ROUTER 补序号空洞
│
├─ input_thread
│  process_input_sockets，收请求，不碰 KV event
└─ output_thread
   process_output_sockets，回结果，不碰 KV event
```

主线程只入队。真正的 msgpack 和 ZMQ 发送在 `zmq-publisher` 上。

## Coordinator 如何为不同缓存组找到共同的恢复边界

只有一个 KV group 时，[`UnitaryKVCacheCoordinator.find_longest_cache_hit`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_coordinator.py#L574-L591) 查一次，命中长度就是恢复边界。

混合注意力模型有多组，例如 full attention 搭配滑动窗口或 Mamba。各组命中长度可以不一样。[`HybridKVCacheCoordinator.find_longest_cache_hit`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_coordinator.py#L796-L931) 从请求允许的最长命中开始，某一组把长度缩短后，再拿缩短后的长度去问其他组，直到各组都接受同一个长度。最后这个长度是所有 group 都能恢复的最长前缀。一组 full attention 加一组其他类型时，源码走 `is_simple_hybrid`，缩短一次后就停。

```python
hit_length = max_cache_hit_length
while True:
    curr_hit_length = hit_length
    for spec, group_ids, manager_cls, use_eagle in self.attention_groups:
        hit_blocks, new_hit_length = manager_cls.find_longest_cache_hit(...)
        curr_hit_length = new_hit_length
    if curr_hit_length >= hit_length:
        break
    hit_length = curr_hit_length
```

循环结束后，full attention group 的块列表再裁到这个最终长度。某一组曾经命中得更长、但被其他组拉短的那段，记成 `num_uncached_common_prefix_tokens`。

配了 KV connector 的混合模型，Scheduler 还可以走 [`get_computed_blocks_for_connector`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_manager.py#L323-L369)：先按 group 分别查命中。若某个落后的 group 比 full attention 命中得更深，就退回上面的共同边界。

### SWA 和 GDN 恢复时要留下什么

Full attention 的每个 query 能看到截至当前位置的全部历史，所以 APC 从序列开头查连续命中的前缀。SWA 和 GDN 的可恢复条件不同。

#### SWA

滑动窗口注意力。设窗口宽度为 \(W\)，包含当前位置。第 \(t\) 个 token 的注意力输出是：

$$
o_t = \mathrm{softmax}\left(\frac{q_t K_{[t-W+1,\, t]}^{\top}}{\sqrt{d}}\right) V_{[t-W+1,\, t]}
$$

SWA 每个 token 保留完整 KV，计算时再做划窗，所以保留之前 token 的 KV 就能恢复。例如计算位置 128 的 SWA，保留 \(0 \ldots 127\) 的 KV 就能直接复原。要从位置 \(t\) 继续算，留下能覆盖这个窗口的连续 KV 即可。窗口是 128 时，恢复位置 128 需要的是这段窗口尾部。

[`SlidingWindowManager.find_longest_cache_hit`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/single_type_kv_cache_manager.py#L958) 从候选边界向前查，确认恢复计算所需的窗口尾部有足够的连续块。窗口外的旧块可以由 manager 回收。

#### GDN

Gated DeltaNet。单个 head 的递推状态是矩阵 \(S_t\)，\(\alpha_t\) 是衰减系数，\(\beta_t\) 是更新门（[Gated Delta Networks](https://arxiv.org/abs/2412.06464) 式 10）：

$$
S_t = S_{t-1}\bigl(\alpha_t (I - \beta_t k_t k_t^{\top})\bigr) + \beta_t v_t k_t^{\top}
$$

$$
o_t = S_t q_t
$$

GDN 的“尾部”是某个前缀边界上的状态快照。第 127 个位置的状态依赖第 126 个位置更新后的 \(S\)。GDN 只有一份递推状态，新 token 会把它整份卷进去。要从某个边界继续算，必须拿到那个边界上的 \(S\)，不能靠把前面每个 token 的中间状态都当成可独立读取的 KV。

vLLM 里 Mamba / GDN 走 [`MambaManager`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/single_type_kv_cache_manager.py#L1417-L1535)。开 prefix cache 时要求 `mamba_cache_mode='align'`。`find_longest_cache_hit` 从候选边界向前找最近一个满足对齐要求、可以恢复的状态检查点。align 模式下，状态按 Mamba `block_size` 的整数倍保存。

### PD 之后，D 侧为什么可能看起来没命中

目前一种 PD 传递是：D 侧虽然 `cache_blocks`，实际主要留下了 full attention 的部分；GDN 和 SWA 只留下窗口或状态的尾部。

对 SWA，留下窗口尾部就可以恢复，这和它的计算方式一致。

对 GDN，若 P 只把最后一个 token 对应的状态传给 D，前面那些按 `block_size` 对齐的检查点没有一起留下，D 侧就登记不出可供后续请求命中的中间边界。复用时，共同恢复边界会被 GDN 这一组拉短，full attention 即使看起来命中了，也还得重算。Qwen 这类 full attention 加 GDN 的混合模型，混部给 D 发请求时，会出现“看似命中、实际还得重算”的情况。

这也可以从 D 侧的角色理解：按设计，D 侧常常用完就丢，不必承担跨请求命中。D 侧 `cache_blocks` 是较近的版本才加上的。序列不够长、性能还有余地时，没有先把 D 侧的中间检查点做成可复用前缀。

Hybrid 页对齐还会把 APC 的最小命中长度抬高。Qwen3.5 在 TP4 上 `block_size` 可以到 2048，前缀要攒满这么长才可能命中。这个问题和上面的 PD 尾部传递是两件事。页对齐的改法见 [细粒度 APC](../../ascend-qwen3.5-122b-opt/07-fine-grained-apc.md)。

## KV 缓存类型和 manager

模型按 attention 或缓存用途分成不同的 KV cache group，每组用一个 manager。内置注册在 [`register_all_kvcache_specs`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/single_type_kv_cache_manager.py#L2638-L2712)。一共 11 个可注册的 manager 类。前面 7 个对应常见的 attention 或递推状态类型，后面 4 个对应环形缓冲和 HiSparse 的分层缓存。若干 spec 共用同一个 manager：`MLAAttentionSpec`、`HiddenStateCacheSpec` 用 `FullAttentionManager`，`SlidingWindowMLASpec` 用 `SlidingWindowManager`。

| Manager | 对应 Attention 或缓存用途 | Attention 计算特性 | Manager 的作用 |
|---------|--------------------------|-------------------|----------------|
| `FullAttentionManager` | Full Attention，包括使用 MHA、GQA 的全局注意力层。默认也管理 MLA | 因果 Full Attention 的每个 query 可以访问截至当前位置的全部历史。MLA 使用压缩的潜在表示，具体读哪些位置由 attention backend 决定 | 为历史缓存分配和维护块。APC 从序列开头查连续命中的前缀 |
| `SlidingWindowManager` | Sliding Window Attention（SWA），也包括滑窗 MLA | 每个 query 只访问最近的固定长度窗口。窗口边界随 query 位置滑动 | 回收滑出窗口的旧块。APC 从候选边界向前查，确认恢复计算所需的窗口尾部有足够的连续块 |
| `ChunkedLocalAttentionManager` | Chunked Local Attention | 序列按固定边界切成 chunk。每个 query 只访问当前 chunk 内截至当前位置的 token | 按 chunk 边界回收旧块。APC 只查恢复位置所在 chunk 需要的历史，前面不再访问的位置用空块占位 |
| `RSWAManager` | Reference Sliding Window Attention（R-SWA） | 在 decode 时，query 可以访问完整 prompt，以及生成段最近的窗口 | 保留 prompt 和当前 decode 窗口，回收两者之间的完整块。APC 查询沿用 `FullAttentionManager` |
| `CrossAttentionManager` | Encoder–Decoder 的 Cross Attention | Q 来自 decoder，K/V 来自 encoder 输出。同一请求的多个 decode step 可以反复读同一份 encoder K/V | 按 encoder 输入长度为请求分配 KV 块，供该请求复用。关闭跨请求 APC |
| `SinkFullAttentionManager` | 带静态 Sink 的 Full Attention | Query 除了读取因果历史，还可以访问一组固定的 sink K/V | 沿用 Full Attention 的块管理和 APC 查询，初始化时额外校验 `sink_len` 是否按块对齐 |
| `MambaManager` | Mamba 状态空间层、GDN 线性注意力层 | 通过递推状态累积历史。继续计算时，从前缀末尾的状态恢复并处理后续 token | 分配和回收状态块。APC 从候选边界向前找最近一个满足对齐要求、可以恢复的状态检查点 |
| `CircularBufferManager` | 稀疏注意力索引器的尾部缓冲，例如 GLM-5.3-Flash 的 KeyPool | 索引器在压缩当前 token 组时，需要保留该组尚未压缩的原始 key。缓冲区槽位循环使用 | 每个请求分配一个环形缓冲块，贯穿请求生命周期，关闭 APC |
| `HiSparseSourceManager` | 稀疏 MLA + HiSparse 的 Host 后备层 | Decode 只对索引器选出的 Top-K 历史位置计算注意力。所需数据可能驻留在 Host | 管理 Host 块和前缀索引，等数据写入完成后再登记为可复用 |
| `HiSparseHotManager` | 稀疏 MLA + HiSparse 的 GPU 热区 | Top-K 选中的行如果已在 GPU 热区，可以直接读。未命中时，运行时从 Host 把选中的行搬入热区 | 当请求开始依赖仅驻留于 Host 的历史时，为它分配 GPU 热区块。行级查找、搬运和 LRU 由运行时负责 |
| `HiSparseResidentManager` | 稀疏 MLA + HiSparse 的 GPU 驻留页 | Top-K 选中的行如果仍在 GPU 驻留页中，算子直接读该页，跳过热区查找和 Host 拷贝 | 管理 GPU 驻留页及其块表，跟踪哪些逻辑页仍在 GPU、哪些已由 Host 承接 |

`MambaManager` 的命中查找见 [共同的恢复边界](#coordinator-如何为不同缓存组找到共同的恢复边界)。`CircularBufferManager.find_longest_cache_hit` 直接返回未命中。

### Group、Layer、Plane、Block

| 概念 | 含义 | 作用 |
|------|------|------|
| Group | 一组共享 Block 分配关系的缓存层 | 统一管理 Block 的分配、命中与释放 |
| Layer | 模型中具体的计算层 | 存储该层计算产生的 KV Cache |
| Plane | 单层缓存中可独立寻址的数据组成部分 | 例如 K Tensor、V Tensor |
| Block | 缓存分配和寻址的基本单位 | 存储一定数量 Token 对应的缓存数据 |

Group 决定哪些层共用分配关系，Layer 决定是哪一层，Plane 决定是该层的哪部分数据，Block 决定具体访问哪个缓存块。Connector 算传输地址时，也是按这四层往下定位。

## KV connector

上游接口版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。Mooncake 收发线程版本：vLLM-Ascend [`v0.34.0rc1`](https://github.com/vllm-project/vllm-ascend/tree/v0.34.0rc1)。

vLLM 通过 [`KVConnectorBase_V1`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/distributed/kv_transfer/kv_connector/v1/base.py) 定义统一的 Connector 接口。Mooncake、NIXL、LMCache 等不同实现都通过这套接口接入。配置由 `KVTransferConfig` 管理。接口细节也可以对照仓库里已有的 [KV Connector V1](../../kv-connector-v1/README.md)。

vLLM 将 Connector 分成 `SCHEDULER` 和 `WORKER` 两个 role。同一个实现类会按 role 构造。Scheduler Connector 是控制面，决定传什么、什么时候传。Worker Connector 是数据面，负责实际执行传输并反馈结果。

### Scheduler 侧接口

| 函数 | 功能 |
|------|------|
| `get_num_new_matched_tokens` | 查询外部可复用的 KV tokens 数量 |
| `update_state_after_alloc` | 根据本地 Block 分配结果更新传输计划 |
| `build_connector_meta` | 构建当前调度轮次的 Connector Metadata |
| `update_connector_output` | 接收 Worker 返回的 Connector 状态 |
| `request_finished` | 请求结束时判断是否需要延迟释放 Block |
| `take_events` | 获取 Connector 产生的 KV Cache Events |

### Worker 侧接口

| 函数 | 功能 |
|------|------|
| `register_kv_caches` | 注册本地 KV Cache Tensor |
| `bind_connector_metadata` | 绑定当前调度轮次的 Metadata |
| `start_load_kv` | 启动 KV Cache 加载 |
| `wait_for_layer_load` | 等待指定 Layer 的 KV Cache 加载完成 |
| `save_kv_layer` | 保存或传输指定 Layer 的 KV Cache |
| `wait_for_save` | 提交保存操作并执行必要同步 |
| `get_finished` | 获取异步收发完成的请求 ID |
| `clear_connector_metadata` | 清除当前轮次的 Metadata |

### Scheduler 上的顺序

`KVTransferConfig` 解析之后，`KVConnectorFactory` 创建 `scheduler.connector`，后续调度循环一直用这个实例。

1. 和 KV cache manager 交互，查询本地命中：`kv_cache_manager.get_computed_blocks`
2. 查询远端 KV Cache 命中：`get_num_new_matched_tokens`
3. KV Cache Manager 分配本地内存使用权：`kv_cache_manager.allocate_slots`
4. 分配后确认哪些 block 要传输：`connector.update_state_after_alloc`
5. 生成 metadata，下发给 Worker：`build_connector_meta(scheduler_output)`，放进 `SchedulerOutput.kv_connector_metadata`

### Worker 上的顺序

Worker 创建 Connector。等 KV Cache Tensor 分配完成后，调用 `register_kv_caches` 注册内存，并初始化收发线程。缓存池在服务启动时分配，请求调度时再从池中分配 Block，这两件事发生在不同阶段。

一步执行里：

1. Worker 绑定 Metadata。Metadata 包含关联请求、远端访问、目标和本地 `block_id`、有效范围（token 数、block size）。
2. Worker connector 按实际布局执行任务。Ascend Mooncake 把收发放到独立线程里。

### Ascend Mooncake 的收发线程

下面两套实现不要写成一条调用链。普通路径在 [`mooncake_connector.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py)，逐层路径在 [`mooncake_layerwise_connector.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py)。

#### 普通路径：D 侧 Pull

`KVCacheSendingThread` 跑在 Prefill 侧。它用 ZMQ 监听指定端口，等 D 侧来取控制消息和内存信息。P 侧这个线程本身不把 KV 推出去。

`KVCacheRecvingThread` 跑在 Decode 侧，主动拉取 P 侧 KV：

1. 传输任务入队：`add_request()` 把请求的传输信息放入 `request_queue`
2. 获取传输任务：`run()` 循环取出任务并提交处理
3. 获取远端 Metadata：本地没有远端内存布局时发起 Handshake
4. 构建传输地址：按 Group、Layer、Plane、Block ID 和内存布局计算地址和长度
5. 执行 KV Pull：调用 Mooncake Transfer Engine 的 `batch_transfer_sync_read`，把远端 KV 写入本地目标 Block
6. 完成通知：更新本地任务状态，并向 P 侧发送完成消息

#### Layerwise 路径：P 侧 Push

`KVCacheSendingLayerThread` 跑在 Prefill 侧。P 侧计算过程中就要知道 D 侧的目标写入地址，所以 D 侧要提前分配好 Block。

1. P 侧执行模型 Forward，计算当前 Layer 的 KV Cache
2. 当前层产生传输任务 `SendTask`，加入 `send_queue`
3. 发送线程取出任务，等待对应的 NPU Event 或 Stream 就绪
4. 构建传输地址，调用 `batch_transfer_sync_write`，将当前层 KV 写入 D 侧内存
5. 最后一层且请求对应的 Chunk 传输完成后，触发完成通知

`KVCacheRecvingLayerThread` 跑在 Decode 侧，用 ZMQ 监听控制消息，提供内存信息并跟踪传输完成状态。

#### Handshake

Handshake 让一侧拿到对侧 Worker 的实际 KV Cache 内存布局，通过 ZMQ 做一次请求与响应。

普通 connector 是 D 向 P 要布局，然后 D 去 Pull。Layerwise 是 P 需要先知道 D 的写入地址，再由 P Push。数据方向都是 P 到 D。

### 控制面连接

普通路径里，P 侧 `KVCacheSendingThread` 用 `with zmq_ctx(zmq.ROUTER, path)` 长期监听。D 侧 `KVCacheRecvingThread` 的控制面已经按对端地址池化：`remote_sockets` 是 `dict[str, deque[zmq.Socket]]`。[`_get_remote_socket`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1557-L1579) 池里有空闲 REQ 就取出，没有就新建；用完 [`_return_remote_socket`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1581-L1591) 放回。握手和完成通知都走这条路径。

```text
发往同一 addr 的信令
├─ 池里有空闲 REQ
│  └─ 取出，发完放回
└─ 池里没有
   └─ 新建一个 REQ，发完放回这个 addr 的 deque
```

学习笔记把这个池记成 `_req_socket_pool`。公开的 v0.34.0rc1 源码里，对应字段名是 `remote_sockets`。同一对端的控制面连接借出后还回，握手和完成通知可以重复使用这条连接。池的归还日志是 `logger.debug`。

Layerwise 路径里，P 侧向 D 取 metadata 也走 `remote_sockets`。完成通知 [`send_done_send_signal`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L2128-L2156) 仍用 `with zmq_ctx(zmq.REQ, path)`，发完就关。

Group、Layer、Plane、Block 的含义见 [上一节](#kv-缓存类型和-manager)。
