---
title: vLLM 框架学习
description: 把 Model Runner 与 KV cache 的分配、复用和搬运放在同一组笔记里。
date: 2026-12-23
tags:
  - vLLM
draft: true
---

# vLLM 框架学习

这一组笔记把推理框架里两条线放在一起：Worker 上的 Model Runner，以及 Scheduler 侧围绕 KV cache 的分配、复用和搬运。

读的时候名词用代码里的英文，说明用中文。vLLM 主仓钉在 [`e80b6c6`](https://github.com/vllm-project/vllm/commit/e80b6c642f21fd5b24439825592f5b9ced36add8)。Mooncake 收发线程钉在 vLLM-Ascend [`v0.34.0rc1`](https://github.com/vllm-project/vllm-ascend/tree/v0.34.0rc1)。

| 部分 | 看什么 |
|------|--------|
| [model-runner/](model-runner/README.md) | Model Runner V1 和 V2：persistent batch、异步调度、sampler、CUDA graph |
| [kv-cache/](kv-cache/README.md) | APC、`KVCacheManager`、KV event、各类 cache manager、KV connector |

两条线在一步调度里接上：Scheduler 用 `KVCacheManager` 查出能复用的前缀并分配 block，把 block id 交给 Worker；Model Runner 按这些 block 读写 `kv_cache[block_id]`。请求结束后 Scheduler 释放 block。KV event 把“哪些 hash 现在可复用”发出去。KV connector 在本机 block pool 之外搬 KV。

仓库里更早的专项笔记仍然单独放着：[KV Connector V1 接口](../kv-connector-v1/README.md)、[Mooncake KV Connector 大纲](../mooncake-kv-connector/README.md)、[Model Runner 原目录](../vllm-mrv2-learning-plan/README.md)。本文件夹是按这次学习整理的正文。
