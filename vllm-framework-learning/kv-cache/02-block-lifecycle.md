# KvCacheBlock 的分配、释放、查询和淘汰

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

请求到达后，先算本请求的 block hash，存进 `request.block_hashes`。Scheduler 用 `get_computed_blocks()` 让 `KVCacheManager` 调用 `find_longest_cache_hit()` 查命中。命中信息回到 Scheduler 后，再调用 `allocate_slots()`。

块 hash 由 [`hash_block_tokens`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/kv_cache_utils.py#L707-L737) 计算：父块 hash、本块 token、`extra_keys` 一起哈希。`extra_keys` 里可以有 LoRA、多模态特征、`cache_salt`。

## 一次分配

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

## `touch`、`get_new_blocks`、`free_blocks`

[`touch`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L752-L770)：`ref_cnt += 1`。若 `ref_cnt` 当时是 0，这块还在 free queue 里，先摘出来。

[`get_new_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L666-L700)：从 free queue 队头 `popleft_n`。开了 prefix cache 时，若这块还挂着旧 hash，先 [`_maybe_evict_cached_block`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L729-L750)，从 `cached_block_hash_to_block` 删掉旧记录，并发 `BlockRemoved`。然后 `ref_cnt = 1`。

[`free_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L776-L807)：`ref_cnt -= 1`。大于 0 就还有请求在用。等于 0 时：

- 没有 hash，或没开 caching：挂回 free queue 队头，尽快再被拿走，利于局部性
- 有 hash：挂回 free queue 队尾，哈希图里的键值对留着，之后还能命中

所以请求结束后，缓存块并没有立刻从哈希图消失。真正删掉旧 hash 的时机，是这块后来被 `popleft` 拿去给新请求。

## 写满之后才登记

[`cache_full_blocks`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/block_pool.py#L226-L344) 只处理已经写满的块。null block、以及 `block_mask` 标成不可命中的块会跳过。登记进 `cached_block_hash_to_block` 之后，若开了 KV event，再往 `kv_event_queue` 追加一条 `BlockStored`。见 [03](03-kv-events.md)。

PD 场景下 `allocate_slots(..., delay_cache_blocks=True)` 会先返回，等远端 KV 写完再登记。否则 Decode 侧可能把还没写完的槽标成可命中。
