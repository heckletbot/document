# Coordinator 如何为不同缓存组找到共同的恢复边界

代码版本：[vLLM `e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。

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

## SWA 和 GDN 恢复时要留下什么

Full attention 的每个 query 能看到截至当前位置的全部历史，所以 APC 从序列开头查连续命中的前缀。SWA 和 GDN 的可恢复条件不同。

### SWA

滑动窗口注意力。设窗口宽度为 \(W\)，包含当前位置。第 \(t\) 个 token 的注意力输出是：

$$
o_t = \mathrm{softmax}\left(\frac{q_t K_{[t-W+1,\, t]}^{\top}}{\sqrt{d}}\right) V_{[t-W+1,\, t]}
$$

SWA 每个 token 保留完整 KV，计算时再做划窗，所以保留之前 token 的 KV 就能恢复。例如计算位置 128 的 SWA，保留 \(0 \ldots 127\) 的 KV 就能直接复原。要从位置 \(t\) 继续算，留下能覆盖这个窗口的连续 KV 即可。窗口是 128 时，恢复位置 128 需要的是这段窗口尾部。

[`SlidingWindowManager.find_longest_cache_hit`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/single_type_kv_cache_manager.py#L958) 从候选边界向前查，确认恢复计算所需的窗口尾部有足够的连续块。窗口外的旧块可以由 manager 回收。

### GDN

Gated DeltaNet。单个 head 的递推状态是矩阵 \(S_t\)，\(\alpha_t\) 是衰减系数，\(\beta_t\) 是更新门（[Gated Delta Networks](https://arxiv.org/abs/2412.06464) 式 10）：

$$
S_t = S_{t-1}\bigl(\alpha_t (I - \beta_t k_t k_t^{\top})\bigr) + \beta_t v_t k_t^{\top}
$$

$$
o_t = S_t q_t
$$

GDN 的“尾部”是某个前缀边界上的状态快照。第 127 个位置的状态依赖第 126 个位置更新后的 \(S\)。GDN 只有一份递推状态，新 token 会把它整份卷进去。要从某个边界继续算，必须拿到那个边界上的 \(S\)，不能靠把前面每个 token 的中间状态都当成可独立读取的 KV。

vLLM 里 Mamba / GDN 走 [`MambaManager`](https://github.com/vllm-project/vllm/blob/e80b6c642f21fd5b24439825592f5b9ced36add8/vllm/v1/core/single_type_kv_cache_manager.py#L1417-L1535)。开 prefix cache 时要求 `mamba_cache_mode='align'`。`find_longest_cache_hit` 从候选边界向前找最近一个满足对齐要求、可以恢复的状态检查点。align 模式下，状态按 Mamba `block_size` 的整数倍保存。

## PD 之后，D 侧为什么可能看起来没命中

目前一种 PD 传递是：D 侧虽然 `cache_blocks`，实际主要留下了 full attention 的部分；GDN 和 SWA 只留下窗口或状态的尾部。

对 SWA，留下窗口尾部就可以恢复，这和它的计算方式一致。

对 GDN，若 P 只把最后一个 token 对应的状态传给 D，前面那些按 `block_size` 对齐的检查点没有一起留下，D 侧就登记不出可供后续请求命中的中间边界。复用时，共同恢复边界会被 GDN 这一组拉短，full attention 即使看起来命中了，也还得重算。Qwen 这类 full attention 加 GDN 的混合模型，混部给 D 发请求时，会出现“看似命中、实际还得重算”的情况。

这也可以从 D 侧的角色理解：按设计，D 侧常常用完就丢，不必承担跨请求命中。D 侧 `cache_blocks` 是较近的版本才加上的。序列不够长、性能还有余地时，没有先把 D 侧的中间检查点做成可复用前缀。

Hybrid 页对齐还会把 APC 的最小命中长度抬高。Qwen3.5 在 TP4 上 `block_size` 可以到 2048，前缀要攒满这么长才可能命中。这个问题和上面的 PD 尾部传递是两件事。页对齐的改法见 [细粒度 APC](../../ascend-qwen3.5-122b-opt/07-fine-grained-apc.md)。
