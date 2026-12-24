---
title: Mooncake KV Connector 源码学习笔记
description: 把 Mooncake 与 vLLM KV Connector 材料收成一条阅读线，覆盖调用链、地址计算和 Transfer Engine。
date: 2026-12-14
tags:
  - Mooncake
  - KV cache
draft: true
---

# Mooncake KV Connector 源码学习笔记

这份笔记把仓库里已有的 Mooncake 学习和 vLLM KV Connector 材料收成一条阅读线。第四、五、六章是正文，先把普通 Mooncake Connector 的调用链和地址算清，再看 Layerwise，最后才进 Transfer Engine 的通信实现。

版本锁定：**vLLM-Ascend `v0.34.0rc1`**。下面的函数表来自公开接口和本仓库旧笔记，**还没有逐个对过这个 tag 里的函数体**。正式往下写源码时，只引用该 tag，不跟 `main` 漂移。

社区重构任务仍开着：[vllm-ascend#10651](https://github.com/vllm-project/vllm-ascend/issues/10651)（拆自 [#9079](https://github.com/vllm-project/vllm-ascend/issues/9079)）。它要求 `mooncake_connector.py` 与 `mooncake_layerwise_connector.py` 按 vLLM 主仓 NIXL 的方式拆开 Scheduler / Worker，并理清 metadata、handshake、收发生命周期。读 0.34.0rc1 时先看这套拆分是否已经落地，再决定类图按重构前还是重构后画。

---

## 两套实现不要写成一条调用链

| 材料 | 代码 | 数据方向 | 在本笔记里的位置 |
|------|------|----------|------------------|
| [Mooncake 学习计划 · Connector](../mooncake-learning-plan/plan/03-vllm-kv-connector.md) | Mooncake 仓库 `mooncake-wheel/mooncake/mooncake_connector_v1.py` | Prefill **WRITE** 到 Decode | 方法名对照。不是 v0.34.0rc1 的正文 |
| [KV Connector V1](../kv-connector-v1/README.md) | vLLM `KVConnectorBase_V1` | 不规定 READ/WRITE | 第三章接口 |
| 本大纲第四至六章 | vLLM-Ascend [`mooncake_connector.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py) | 普通路径按 **D 侧 Pull** 学 | 待核源码后写成正文 |
| 第七章 | [`mooncake_layerwise_connector.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py) | **P 侧 Push**，逐层 | 普通路径吃透后再写 |
| [Store 阶段](../mooncake-learning-plan/plan/04-mooncake-store.md) | Mooncake Store Put/Get | Master 管地址，Client 的 TE 搬数据 | 1.3、10.6。不是 P2P Connector |

旧笔记里的 `send_kv_to_decode` → `batch_transfer_sync_write` 只描述 Mooncake wheel 那份实现。vLLM-Ascend 普通 Connector 的大纲按 Pull 写。两边方法名相近，传输方向和握手载体都要在 v0.34.0rc1 上重新对。

---

## 已有笔记怎么并进来

| 现有文档 | 并入 |
|----------|------|
| [概念](../mooncake-learning-plan/plan/01-concepts.md) | 第一章 |
| [Transfer Engine](../mooncake-learning-plan/plan/02-transfer-engine.md) | 第八章前半。协议当时只分了 RDMA / TCP，Ascend transport 还没写 |
| [Mooncake wheel Connector](../mooncake-learning-plan/plan/03-vllm-kv-connector.md) | 第四、五章的方法名对照 |
| [Store](../mooncake-learning-plan/plan/04-mooncake-store.md) | 1.3、10.6 |
| [接口](../kv-connector-v1/01-interfaces.md)、[最小实现](../kv-connector-v1/02-minimal-diy.md) | 第三章 |
| [先 P 后 D](../ascend-qwen3.5-122b-opt/11-layerwise-cpcd.md) | 第七章的调度时序，不是 Connector 源码 |
| [KV batch sync](../ascend-qwen3.5-122b-opt/12-kv-batch-sync.md) | 7.3、9.7。攒层再 sync，不是 Layerwise Connector 全文 |

---

## 建议的源码阅读顺序

1. **KV Connector Base** — 接口和职责边界。材料：[01-interfaces.md](../kv-connector-v1/01-interfaces.md)。
2. **MooncakeConnectorScheduler** — 请求和 block 生命周期。
3. **MooncakeConnectorMetadata** — Scheduler 交给 Worker 的内容。
4. **MooncakeConnectorWorker** — 内存注册和传输任务。
5. **Sending / Recving Thread** — 异步传输和地址计算。
6. **Mooncake Transfer Engine** — 底层搬运。材料先读 [TE 阶段](../mooncake-learning-plan/plan/02-transfer-engine.md)。
7. **MooncakeLayerwiseConnector** — 逐层传输和计算通信重叠。

---

## 一、背景与整体架构

### 1.1 PD 分离架构与 KV Cache 传输需求

已有结论见 [概念](../mooncake-learning-plan/plan/01-concepts.md)。Prefill 一次吃完 prompt，产出 KV，算力密、吞吐优先。Decode 按 token 自回归，延迟敏感。拆开之后，Decode 开跑前缺的是整段 prompt 的 KV。这块数据随上下文和层数变大，不能靠 NCCL/Gloo 凑合：对象大，路径要拓扑感知，还要和推理流水重叠。

### 1.2 Mooncake 的整体架构

同一篇概念笔记里的三块：Transfer Engine、Mooncake Store、EP/PG。本笔记只用前两块。Proxy 把请求拆成 Prefill 和 Decode；KV 离开 GPU block pool 之后才进入 Connector。

### 1.3 Mooncake Transfer Engine 与 Mooncake Store 的区别

| | Transfer Engine | Mooncake Store |
|--|-----------------|----------------|
| 角色 | 搬运工。注册内存、选网卡、批量读写 | 带 Master 的对象池 |
| 知不知道 prompt | 不知道 | Key 由上层 block hash 给定 |
| 和 Connector 的关系 | P2P Connector 的数据面 | `MooncakeStoreConnector` / Ascend Store 的 Put/Get |
| Master | P2P 用 `P2PHANDSHAKE`，不单独起 etcd | Master 管元数据，不搬字节 |

细节在 [Store 阶段](../mooncake-learning-plan/plan/04-mooncake-store.md)。Store 的 Put 是 `PutStart` → TE WRITE → `PutEnd`；Get 是先问副本位置，再 TE READ。

### 1.4 vLLM KV Connector 的定位与作用

已有结论见 [KV Connector V1](../kv-connector-v1/README.md)。Connector 是 vLLM 的插件：Scheduler 决定要远程命中或写出哪些 token / block，Worker 把这些 block 写成对端 paged KV。TE、RDMA、磁盘都不是接口的一部分。

### 1.5 Scheduler、Worker、Connector、Transfer Engine 之间的关系

```text
Scheduler 进程
  Connector Scheduler：匹配 token、记下 block、打包 metadata
        │  KVConnectorMetadata（随 SchedulerOutput）
Worker 进程
  Connector Worker：register_kv_caches、start_load_kv、收发线程
        │  只在这里创建 Transfer Engine
Transfer Engine
  registerLocalMemory / submitTransfer
```

Scheduler 不碰 RDMA，也不碰 GPU tensor。两边不共享 Python 内存。

---

## 二、KV Cache 基础知识

这一章仓库里还没有独立笔记。写源码前要先能画出 block 到 tensor 下标，否则第六章的地址会对不上。

- **2.1 KV Cache 的内存布局** — 待写。paged KV 的 tensor 形状、K/V 或 MLA 压缩态放在哪一维。
- **2.2 Physical Block、Logical Block、Block Table** — 待写。引擎分配的是物理 block；请求看到的是逻辑序列；block table 把两者接上。Connector 传的是 block id，TE 要的是地址。
- **2.3 KV Cache Group 与 KV Cache Spec** — 待写。一组层共享一种 spec 和 block 尺寸。`request_finished_all_groups` 按组释放。
- **2.4 Full Attention、SWA、MLA、SFA、GDN 的缓存结构差异** — 待写。Full attention 是按 token 的 K/V。SWA 只留窗口。MLA 是压缩 KV。SFA 还有 indexer / sparse 结构。GDN / Mamba 传的是卷积和循环状态，不是 attention block。形状不同，地址公式不能共用。
- **2.5 TP/DP 并行下的 KV Cache 分布** — 待写。TP 切 head 还是切 hidden，决定 P/D 的 rank 能不能一一对应。
- **2.6 Prefix Cache 与跨实例 KV Cache 复用** — 本地 prefix cache 只在本实例的 block pool 里。跨实例复用有两条：P2P 把这一次请求的 block 交给对端；Store 按 hash 让后来的请求命中。旧笔记的口径：被问到 prefix 跨实例命中时，回答走 Store，而不是 P2P Connector。见 [Connector 阶段自测第 10 题](../mooncake-learning-plan/plan/03-vllm-kv-connector.md)。

---

## 三、vLLM KV Connector 框架

材料已经写在 [接口](../kv-connector-v1/01-interfaces.md) 和 [最小实现](../kv-connector-v1/02-minimal-diy.md)。这里只留和 Mooncake 源码对接时要用的骨架。v0.34.0rc1 若跟过主仓 NIXL 重构，方法名可能加了 `get_transfer_results`、`request_finished_all_groups` 这一层，写第四章前先在该 tag 的 `KVConnectorBase_V1` 上对一遍。

### 3.1 KV Connector 接口定义

必须实现的 7 个方法：

| 侧 | 方法 | 最小合法行为 |
|----|------|----------------|
| Scheduler | `get_num_new_matched_tokens` | `(0, False)`。返回值是比本地已算 token **多出来** 的数量 |
| Scheduler | `update_state_after_alloc` | 无外部 token 时不要建立传输任务 |
| Scheduler | `build_connector_meta` | 返回 metadata，并清空本 step 的 pending |
| Worker | `start_load_kv` | 当前 forward 要用的 KV 在此前提交 |
| Worker | `wait_for_layer_load` | 整请求搬运可以是空的 |
| Worker | `save_kv_layer` | 同上 |
| Worker | `wait_for_save` | 没活就返回 |

`get_num_new_matched_tokens` 可能对同一请求调用多次，不应在这里改状态。记账放在 `update_state_after_alloc`。返回 0 个 token 时第二个 bool 必须是 `False`。

### 3.2 Scheduler Connector 与 Worker Connector

同一个类构造两次：`role=SCHEDULER` 和 `role=WORKER`。外壳按 role 转给 `*Scheduler` / `*Worker`。TE 只出现在 Worker。

### 3.3 Connector 的初始化与生命周期

`KVConnectorFactory.create_connector(config, role, kv_cache_config)`。构造函数是 `(vllm_config, role, kv_cache_config)`。`register_kv_caches` 在 Worker 进程生命周期里调用，不是每个 step。请求结束走 `request_finished`；异步保存要等 `get_finished` 报完成才能释放 block。

### 3.4 KV Connector Metadata 的构建与传递

`build_connector_meta` 生产 `KVConnectorMetadata`。Model runner 在 forward 前 `bind_connector_metadata`，forward 后清掉。Worker 用 `_get_connector_metadata()` 取，不要在外壳类上再藏一份 dict。

另两类元数据：Worker→Scheduler 的 `KVConnectorWorkerMetadata`（多 Worker 用 `aggregate`）；P/D 带外握手的 `KVConnectorHandshakeMetadata`。Mooncake 的 `MooncakeAgentMetadata` 属于握手或 side channel，和每 step 的 connector meta 不是同一份。

### 3.5 KV Cache Manager 与 Connector 的交互

顺序是：`get_num_new_matched_tokens` → CacheManager 分配 GPU block → `update_state_after_alloc`。看 `num_external_tokens` 决定要不要传输。`blocks` 非空不代表要 load，`MultiConnector` 里落选的子 connector 也会收到真实 block。

### 3.6 请求调度、异步传输与完成通知机制

异步 load 时，第二个返回值是 `True`，block 先占上，传输跨 step 完成。完成集合从 Worker 的 `get_finished` / `get_transfer_results` 回到 Scheduler 的 `update_connector_output`。`request_finished` 返回 `True` 表示 Connector 暂扣 block，直到发送完成。失败的接收也要出现在完成集合里，否则请求会停在等待传输。

---

## 四、Mooncake Connector 源码解析（核心）

对照文件：vLLM-Ascend `v0.34.0rc1` 的 `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py`。

下面的类名和方法名是阅读清单。**函数体尚未按该 tag 核验。** Mooncake wheel 笔记里同名方法的行为写在每一小节后面，只作对照。

### 4.1 类结构与职责划分

| 类 | 要看清的职责 | 状态 |
|----|----------------|------|
| `MooncakeConnector` | 外壳。按 role 转发，自己不搬数据 | 待核 |
| `MooncakeConnectorScheduler` | 命中、记账、metadata、延迟释放 | 待核 |
| `MooncakeConnectorWorker` | 注册 KV、握手、收发线程 | 待核 |
| `MooncakeConnectorMetadata` | 本 step 的 `reqs_to_recv` / `reqs_to_send` 一类计划 | 待核。wheel 笔记里就是这两类列表 |
| `MooncakeAgentMetadata` | 对端 KV 基址、block 列表、hostname、rpc port | 待核。wheel 笔记里由 ZMQ 传递 |
| KV Cache 收发线程 | 发送侧生命周期、接收侧真正 submit | 待核 |

#10651 若已进这个 tag，类会再拆成与 NIXL 对齐的 scheduler 模块和 worker 模块。读文件时先看是单文件还是已经拆包。

### 4.2 Scheduler 侧逻辑

| 函数 | 学习重点 | wheel 笔记里的对照（不是 v0.34 结论） |
|------|----------|----------------------------------------|
| `get_num_new_matched_tokens` | 远端还有多少 KV token 可以复用 | Decode 在 `do_remote_prefill` 时返回整段 prompt，第二个值表示异步 |
| `update_state_after_alloc` | 本地 block 分好之后，把传输任务记下来 | 记下 local block id 和远端地址 |
| `build_connector_meta` | 打成 Worker 能独立执行的 metadata | `MooncakeConnectorMetadata`，调用后应清空暂存 |
| `request_finished` | 请求结束后谁负责这些 block | Prefill 返回延迟释放，并把 host/port 交给下游 |
| `request_finished_all_groups` | 多 KV group 一起结束时怎么释放 | wheel 笔记未写。vLLM 基类里这是 HMA 路径 |

待核的问题：v0.34 的 Pull 路径上，`get_num_new_matched_tokens` 的 token 数从 `kv_transfer_params` 来，还是从 block hash 来；`request_finished` 返回的 dict 里哪些 key 是 Proxy 必须往 Decode 贴的。

### 4.3 Worker 侧逻辑

| 函数或模块 | 学习重点 | 状态 |
|------------|----------|------|
| `register_kv_caches` | 每层 KV tensor 基址注册给 TE | wheel：`batch_register_memory`；`block_len = tensor_size // num_blocks` |
| `start_load_kv` | 按 metadata 启动加载 | 待核是 Pull 提交，还是通知对端来写 |
| `get_finished` | 哪些请求发完、收完 | 异步路径必须把 id 交回 Scheduler |
| Handshake | P/D 交换基址、block、端口 | wheel：ZMQ，`VLLM_MOONCAKE_SIDE_CHANNEL_PORT`（默认 6557）+ tp_rank |
| Sending Thread | 发送侧控制和退出 | 待核 |
| Recving Thread | 接收侧执行传输 | 待核 |
| Transfer Engine | `initialize`、注册、批量读写 | 见第八章 |

wheel 笔记钉死的三点，只能当作假设去 v0.34 上验证，不能直接抄进正文：

1. TE 只在 Worker 里创建。
2. 握手走 side channel，KV 走 TE。Decode 发给 Prefill 的是 hostname、TE rpc port、各层基址、block id。
3. wheel 的数据方向是 Prefill `batch_transfer_sync_write`。Ascend 普通 Connector 的大纲按 D 侧 Pull 学，方向要在源码里单独确认。

### 4.4 核心数据结构

每个字段要写成三列：谁生成、谁传递、谁拿去算地址。下表先占位。

| 字段 | 要回答的问题 | 状态 |
|------|----------------|------|
| `kv_transfer_params` | Proxy 在 P 结束时贴上哪些 key，D 的 Scheduler 读哪些 key | 待核 |
| `local_block_ids` / `remote_block_ids` | 哪一侧的 block 空间 | 待核 |
| `kv_caches_base_addr` | 哪一次 register 写入，handshake 的哪一字段带走 | 待核 |
| `block_lens` / `block_strides` | 与 tensor shape、block size 的对应 | 待核 |
| `kv_group2layeridx` | group 如何落到 layer 下标 | 待核 |
| `engine_id` / `remote_engine_id` | 和 HTTP 端口、TE rpc port、side channel port 各是什么 | 待核 |

wheel 笔记里已经能说清的只有一件事：`remote_session = f"{hostname}:{rpc_port}"` 的 port 是 TE RPC，给 `openSegment` 用；`side_channel_port + tp_rank` 是握手端口。这两套端口在 v0.34 里是否还这样分，待核。

---

## 五、端到端 KV Cache 传输流程（核心）

以一次标准 PD 请求为例，把 v0.34.0rc1 的调用链串起来。下面是普通 Pull 的阅读提纲，省略异步调度和一部分控制消息。步骤标题固定，内容等对完源码再填。

对照用的 wheel 流程（WRITE，不是本提纲的数据方向）见 [阶段 3](../mooncake-learning-plan/plan/03-vllm-kv-connector.md)：Proxy 带 `do_remote_decode` 打到 Prefill；Prefill `request_finished` 延迟释放并带回 `do_remote_prefill` 与地址；Decode 分配 block 后用 ZMQ 把基址发给 Prefill；Prefill WRITE。

- **5.1 服务启动与内存注册** — Worker `register_kv_caches`，TE 注册每层基址。待核。
- **5.2 P 侧请求调度与 KV Cache 生成** — Prefill 本地算 KV，Connector 此时通常不搬。待核。
- **5.3 P 侧请求结束与 Block 延迟释放** — `request_finished`。待核返回值和 `kv_transfer_params`。
- **5.4 D 侧请求接收与远端 KV 命中判断** — `get_num_new_matched_tokens`。待核。
- **5.5 D 侧本地 Block 分配** — CacheManager 分配后 `update_state_after_alloc`。待核。
- **5.6 P/D Handshake 与元数据交换** — 基址、block、端口。待核对端是谁发起。
- **5.7 KV Cache 传输任务构建** — block id 变成 src/dst/len。这是第六章的入口。待核。
- **5.8 Transfer Engine 执行数据传输** — Pull 对应的 opcode。待核。
- **5.9 D 侧传输完成与恢复调度** — `get_finished` 之后请求离开等待传输状态。待核。
- **5.10 P 侧 Block 释放与异常回收** — 正常完成通知释放；超时或 D 失败时谁回收。待核。`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 是否仍是这个名字，也要在该 tag 里查。

---

## 六、KV Cache 传输地址计算（核心）

这一章是数据面。建议在第五章的任务构建函数里逐项填，不要先写通信库。

最简单的连续布局：

\[
Addr = BaseAddr + BlockID \times BlockStride
\]

源码里还要叠 TP 切分、KV Cache Group、Plane、block size、P/D block 尺寸是否相同。正式笔记里的每一条公式都要标出对应函数和 shape 注释。

- **6.1 Block ID 如何映射到物理地址** — 待核。`register_kv_caches` 里的 `block_len` 是否仍等于 `tensor_bytes // num_blocks`。
- **6.2 Layer、Group、Plane、Block 之间的关系** — 待核。group 决定 spec，layer 决定基址，plane 决定 K/V 或 MLA 的分量，block 决定段内偏移。
- **6.3 源地址、目标地址及传输长度计算** — 待核。Pull 时源在 P、目标在 D，长度按 token 还是按整 block。
- **6.4 连续 Block 合并传输** — 待核。相邻 block 并成一段的条件。
- **6.5 多 Layer、多 Plane 批量传输** — 待核。一次 batch 里有多少条 descriptor。
- **6.6 P/D 不同 TP 配置下的 Rank 映射** — 待核。不等 TP 时一个 P rank 对应哪些 D rank。
- **6.7 KV Head 切分与复制** — 待核。GQA 的 head 不够分时是切还是复制。
- **6.8 异构 KV Cache 布局与 Resharding** — 待核。HND / NHD / LBHNC 是否在 Connector 里改，还是要求两边启动时就一致。
- **6.9 混合 Attention 模型的传输适配** — 待核。attention block 和 Mamba/GDN state 是不是分属不同 group、不同长度。

---

## 七、普通 Connector 与 Layerwise Connector 对比

普通 Connector 看 `mooncake_connector.py`，Layerwise 看 `mooncake_layerwise_connector.py`。对比表是阅读目标，方向和时机等对完两个文件再定稿。

| 分析维度 | 普通 Connector | Layerwise Connector |
|----------|----------------|---------------------|
| 典型传输方向 | D 侧主动 Pull | P 侧主动 Push |
| 传输时机 | Prefill 完成后 | 逐层计算过程中 |
| 计算通信重叠 | 相对有限 | Layerwise overlap |
| Block 生命周期 | 延迟释放，直到整段传完 | 逐层传输完成 |
| 性能瓶颈 | 集中传输 | 逐层调度和同步 |

- **7.1 两种 Connector 的完整调用链对比** — 待写。普通路径 `save_kv_layer` 往往是空的；Layerwise 的正文在 `save_kv_layer` / `wait_for_layer_load`。
- **7.2 Layerwise 计算通信重叠机制** — 待写。
- **7.3 NPU Stream 与 Event 同步** — 已有一条性能笔记，不是 Connector 源码。[KV batch sync](../ascend-qwen3.5-122b-opt/12-kv-batch-sync.md)：每层 `Event::sync` 约 4ms，enqueue 间隙占 84.4%。改法是每 N 层才 sync，再 `batch_transfer_sync_write`。开关 `VLLM_CLOUD_KV_BATCH_SIZE`。这解释「同步粒度」，不代替 Layerwise Connector 的调用链。
- **7.4 Buffer 管理与数据重排** — 待写。batch sync 笔记里 Prefill 有一层 buffer，用来把 sync 从每层挪走。
- **7.5 不同负载下的适用场景** — 待写。和调度时序是两件事：[先 P 后 D](../ascend-qwen3.5-122b-opt/11-layerwise-cpcd.md) 改的是首 token 是否被 Decode 启动堵住，不改每层 sync。

---

## 八、Mooncake Transfer Engine 底层机制

从这里进入 [Mooncake 仓库](https://github.com/kvcache-ai/Mooncake)。抽象已经在 [TE 阶段](../mooncake-learning-plan/plan/02-transfer-engine.md)，Ascend 传输和异常路径还没写。

一次搬运的心智模型：

```text
init
  → registerLocalMemory
  → openSegment(对端)
  → allocateBatchID
  → submitTransfer
  → getTransferStatus 直到完成
```

- **8.1 Transfer Engine 初始化** — 已有。`init(metadata, local_server_name)`。P2P Connector 用 `P2PHANDSHAKE`。元数据服务只交换 segment、rkey、拓扑。
- **8.2 内存注册与注销** — 已有。没注册的地址，对端写不进去。注销、sleep 之后重新注册：待核 v0.34 的 `unregister_kv_caches` / `restore_kv_caches`。
- **8.3 Segment 与 Endpoint 管理** — 已有。Segment 是可被远程读写的地址空间；Buffer 是其中一段已注册区间。`openSegment` 不拷贝 KV。
- **8.4 控制面与数据面** — 已有。握手和 Master 都不走 payload。`WRITE` 是本地 source 写到远端 `target_id + offset`；`READ` 相反。主语是本地。
- **8.5 Ascend Transport 传输机制** — 待写。旧笔记只分了 RDMA 和 TCP。vLLM-Ascend 调用 TE 时协议字符串要在 v0.34 的 Worker 里确认。
- **8.6 批量传输与并发控制** — 已有概念：128 个不连续 block 是 128 个 `TransferRequest`，放进一个 batch。多 NIC 按 NUMA / GPU 亲和选 HCA。和 Connector 线程池怎么配合：待核。
- **8.7 传输完成检测** — 已有。`PENDING` 继续等，`COMPLETED` 才能把 request id 放进 `get_finished`。
- **8.8 超时、重试与异常处理** — 待写。换路径重试是 TE 的行为；请求级超时和 block 回收是 Connector 的行为。两边分开记。

---

## 九、性能分析与优化

仓库里还没有按模型、序列长度、并发、TP 扫过的传输剖面。已有的只有 batch sync 那一个点。

- **9.1 KV Cache 传输数据量计算** — 待写。层数 × block × block stride，再按 TP 切分后的本地份额。
- **9.2 Handshake 与 Metadata 开销** — 待写。
- **9.3 Python 传输任务构建开销** — 待写。地址列表在哪一层组出来。
- **9.4 Block 合并与批量传输优化** — 待写。对应 6.4。
- **9.5 多 Attention Layer 的 Plane 分组复用** — 待写。
- **9.6 传输线程与队列调度优化** — 待写。
- **9.7 计算通信重叠优化** — 见 7.3。batch sync 把每层 sync 收成每 N 层一次，TTFT 606ms → 531ms（2P1D，输入均长 8k）。
- **9.8 Profiling 与性能瓶颈定位** — 已有方法：先看 Event sync 和 enqueue 间隙，不要先假设是 RDMA 带宽。
- **9.9 不同模型、序列长度、并发及 TP 配置下的性能差异** — 待测。

---

## 十、进阶研究与功能演进

普通调用链和地址公式稳定之后再开。

- **10.1 KV Cache 双向传输（P→D、D→P）** — 待写。
- **10.2 PD 动态角色切换与 Connector 生命周期** — 待写。`kv_both` 只在旧笔记里知道「同一实例既能产又能消」。
- **10.3 D 侧 Prefix Cache 增量复用** — 待写。本地命中的前缀不再向 P 要；外部 token 只覆盖未命中的那段。
- **10.4 Agentic 多轮请求的 KV Cache 迁移** — 待写。
- **10.5 GDN/Mamba State 跨实例传输** — 待写。对应 2.4 和 6.9。状态张量不是 block 行。
- **10.6 Mooncake Store 与 P2P 传输协同** — 已有关系，没有配置步骤。P2P 不会自动把 KV 写进 Store。跨实例复用 prefix 要另走 Put/Get，或 `MultiConnector` 叠两条。见 [Store 阶段](../mooncake-learning-plan/plan/04-mooncake-store.md)。
- **10.7 KV Cache Event 与 Router 协同** — 待写。基类有 `take_events()`。和负载均衡怎么用，本仓库还没有 Connector 侧笔记。
- **10.8 Scheduler/Worker 解耦与架构重构** — 阅读 [vllm-ascend#10651](https://github.com/vllm-project/vllm-ascend/issues/10651)。验收标准包括：两个 Connector 的 Scheduler/Worker 边界与主仓 NIXL 一致；metadata、handshake、收发线程、block 选择的职责写清；PD 和 layerwise 行为不回退。
- **10.9 与 NIXL Connector 的实现对比** — 待写。#10651 把 NIXL 当作结构样板。对比时只对职责划分和生命周期，不先比传输库。

---

## 主要参考源码

| 仓库 | 入口 |
|------|------|
| vLLM-Ascend | [v0.34.0rc1](https://github.com/vllm-project/vllm-ascend/tree/v0.34.0rc1) |
| vLLM-Ascend | [mooncake_connector.py](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py) |
| vLLM-Ascend | [mooncake_layerwise_connector.py](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py) |
| vLLM | [KV Connector V1](https://github.com/vllm-project/vllm/tree/main/vllm/distributed/kv_transfer/kv_connector/v1) |
| Mooncake | [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) |

vLLM 主仓链接先指 `main` 上的接口目录。写第三章定稿时，改成与 vLLM-Ascend `v0.34.0rc1` 所对齐的 vLLM tag。
