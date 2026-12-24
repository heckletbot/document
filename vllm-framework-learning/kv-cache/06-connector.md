# KV connector

上游接口版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。Mooncake 收发线程版本：vLLM-Ascend [`v0.34.0rc1`](https://github.com/vllm-project/vllm-ascend/tree/v0.34.0rc1)。

vLLM 通过 [`KVConnectorBase_V1`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/distributed/kv_transfer/kv_connector/v1/base.py) 定义统一的 Connector 接口。Mooncake、NIXL、LMCache 等不同实现都通过这套接口接入。配置由 `KVTransferConfig` 管理。接口细节也可以对照仓库里已有的 [KV Connector V1](../../kv-connector-v1/README.md)。

vLLM 将 Connector 分成 `SCHEDULER` 和 `WORKER` 两个 role。同一个实现类会按 role 构造。Scheduler Connector 是控制面，决定传什么、什么时候传。Worker Connector 是数据面，负责实际执行传输并反馈结果。

## Scheduler 侧接口

| 函数 | 功能 |
|------|------|
| `get_num_new_matched_tokens` | 查询外部可复用的 KV tokens 数量 |
| `update_state_after_alloc` | 根据本地 Block 分配结果更新传输计划 |
| `build_connector_meta` | 构建当前调度轮次的 Connector Metadata |
| `update_connector_output` | 接收 Worker 返回的 Connector 状态 |
| `request_finished` | 请求结束时判断是否需要延迟释放 Block |
| `take_events` | 获取 Connector 产生的 KV Cache Events |

## Worker 侧接口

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

## Scheduler 上的顺序

`KVTransferConfig` 解析之后，`KVConnectorFactory` 创建 `scheduler.connector`，后续调度循环一直用这个实例。

1. 和 KV cache manager 交互，查询本地命中：`kv_cache_manager.get_computed_blocks`
2. 查询远端 KV Cache 命中：`get_num_new_matched_tokens`
3. KV Cache Manager 分配本地内存使用权：`kv_cache_manager.allocate_slots`
4. 分配后确认哪些 block 要传输：`connector.update_state_after_alloc`
5. 生成 metadata，下发给 Worker：`build_connector_meta(scheduler_output)`，放进 `SchedulerOutput.kv_connector_metadata`

## Worker 上的顺序

Worker 创建 Connector。等 KV Cache Tensor 分配完成后，调用 `register_kv_caches` 注册内存，并初始化收发线程。缓存池在服务启动时分配，请求调度时再从池中分配 Block，这两件事发生在不同阶段。

一步执行里：

1. Worker 绑定 Metadata。Metadata 包含关联请求、远端访问、目标和本地 `block_id`、有效范围（token 数、block size）。
2. Worker connector 按实际布局执行任务。Ascend Mooncake 把收发放到独立线程里。

## Ascend Mooncake 的收发线程

下面两套实现不要写成一条调用链。普通路径在 [`mooncake_connector.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py)，逐层路径在 [`mooncake_layerwise_connector.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py)。

### 普通路径：D 侧 Pull

`KVCacheSendingThread` 跑在 Prefill 侧。它用 ZMQ 监听指定端口，等 D 侧来取控制消息和内存信息。P 侧这个线程本身不把 KV 推出去。

`KVCacheRecvingThread` 跑在 Decode 侧，主动拉取 P 侧 KV：

1. 传输任务入队：`add_request()` 把请求的传输信息放入 `request_queue`
2. 获取传输任务：`run()` 循环取出任务并提交处理
3. 获取远端 Metadata：本地没有远端内存布局时发起 Handshake
4. 构建传输地址：按 Group、Layer、Plane、Block ID 和内存布局计算地址和长度
5. 执行 KV Pull：调用 Mooncake Transfer Engine 的 `batch_transfer_sync_read`，把远端 KV 写入本地目标 Block
6. 完成通知：更新本地任务状态，并向 P 侧发送完成消息

### Layerwise 路径：P 侧 Push

`KVCacheSendingLayerThread` 跑在 Prefill 侧。P 侧计算过程中就要知道 D 侧的目标写入地址，所以 D 侧要提前分配好 Block。

1. P 侧执行模型 Forward，计算当前 Layer 的 KV Cache
2. 当前层产生传输任务 `SendTask`，加入 `send_queue`
3. 发送线程取出任务，等待对应的 NPU Event 或 Stream 就绪
4. 构建传输地址，调用 `batch_transfer_sync_write`，将当前层 KV 写入 D 侧内存
5. 最后一层且请求对应的 Chunk 传输完成后，触发完成通知

`KVCacheRecvingLayerThread` 跑在 Decode 侧，用 ZMQ 监听控制消息，提供内存信息并跟踪传输完成状态。

### Handshake

Handshake 让一侧拿到对侧 Worker 的实际 KV Cache 内存布局，通过 ZMQ 做一次请求与响应。

普通 connector 是 D 向 P 要布局，然后 D 去 Pull。Layerwise 是 P 需要先知道 D 的写入地址，再由 P Push。数据方向都是 P 到 D。

## 控制面连接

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

Group、Layer、Plane、Block 的含义见 [05](05-managers.md)。
