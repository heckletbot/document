# 一次请求里，cache 经过哪几步

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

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

分配细节见 [02](02-block-lifecycle.md)。多 group 的命中长度见 [04](04-hybrid-restore.md)。事件见 [03](03-kv-events.md)。Connector 见 [06](06-connector.md)。
