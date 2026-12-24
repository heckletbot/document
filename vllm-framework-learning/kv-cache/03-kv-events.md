# KV event：上报和接收

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

KV event 把缓存状态变化主动发出去。外部路由或网关可以据此知道哪些前缀现在可复用。

## 事件在哪产生

```text
KVCacheManager.allocate_slots
└─ KVCacheCoordinator.cache_blocks
   └─ 每个 group 的 SingleTypeKVCacheManager.cache_blocks
      └─ BlockPool.cache_full_blocks
         └─ kv_event_queue 追加一条 BlockStored
```

[`cache_full_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L226-L344) 先确定要处理的块，再给可复用的块建立索引，也就是往 `cached_block_hash_to_block` 里填。完成后记录 `BlockStored`：本次登记的 hash、起始边界前一个块的 `parent_block_hash`、逐块的 `extra_keys`，放入 `kv_event_queue`。

淘汰一块已缓存的 block 时，[`_emit_block_removed_events`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L611-L624) 追加 `BlockRemoved`。整池清空时追加 `AllBlocksCleared`。

## 每个 step 结束时发出去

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

## 上报格式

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

## 接收端怎么订

常见接法是：SUB 连 `tcp://localhost:5557`，REQ 连 `tcp://localhost:5558` 做补洞。服务端 topic 要和订阅一致。配置里 topic 默认是空字符串，空 topic 的订阅方要 `SUBSCRIBE ""` 才能收到全部消息。配了 `replay_endpoint` 时，同一条 `zmq-publisher` 线程用 ROUTER 按序号补发缓冲里的 batch。

端口会按 `data_parallel_rank` 偏移，rank 0 用配置里的原端口。

## 过程中的线程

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
