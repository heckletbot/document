# KV 缓存类型和 manager

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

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

`MambaManager` 的命中查找见 [04](04-hybrid-restore.md)。`CircularBufferManager.find_longest_cache_hit` 直接返回未命中。

## Group、Layer、Plane、Block

| 概念 | 含义 | 作用 |
|------|------|------|
| Group | 一组共享 Block 分配关系的缓存层 | 统一管理 Block 的分配、命中与释放 |
| Layer | 模型中具体的计算层 | 存储该层计算产生的 KV Cache |
| Plane | 单层缓存中可独立寻址的数据组成部分 | 例如 K Tensor、V Tensor |
| Block | 缓存分配和寻址的基本单位 | 存储一定数量 Token 对应的缓存数据 |

Group 决定哪些层共用分配关系，Layer 决定是哪一层，Plane 决定是该层的哪部分数据，Block 决定具体访问哪个缓存块。Connector 算传输地址时，也是按这四层往下定位。
