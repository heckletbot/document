# KV cache：分配、APC、事件和 Connector

目标：对这套缓存系统建立整体认识，并把几处关键实现讲清楚。主要代码在 vLLM V1 的 `vllm/v1/core/`。

围绕 cache 的功能有四块：

| 功能 | 做什么 |
|------|--------|
| `KVCacheManager` | 分配、释放、查询 block |
| APC | 用查询到的命中，让已经算过的前缀不再重算。不同 attention / 状态类型的命中规则不同 |
| KV event | 缓存状态变化后，经 ZMQ 主动发给外部 |
| KV connector | 在 PD 之间、Host 和 Device 之间传递 KV cache |

| 文档 | 内容 |
|------|------|
| [01-overview.md](01-overview.md) | 四块功能怎么接在一次请求上 |
| [02-block-lifecycle.md](02-block-lifecycle.md) | `KvCacheBlock` 的分配、命中、释放和淘汰 |
| [03-kv-events.md](03-kv-events.md) | `BlockStored` 怎么进队列、怎么经 ZMQ 发出去 |
| [04-hybrid-restore.md](04-hybrid-restore.md) | 多 group 的共同恢复边界；SWA 和 GDN 为什么不能按同一种“尾部”理解 |
| [05-managers.md](05-managers.md) | 11 个可注册的 manager，以及 Group / Layer / Plane / Block |
| [06-connector.md](06-connector.md) | Connector 的 Scheduler / Worker 接口，以及 Ascend Mooncake 的收发线程 |

建议顺序：先读 01、02，再读 04 和 05，最后读 03 和 06。事件和 Connector 都建立在 block 生命周期上。
