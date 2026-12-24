# 文档

这里的文章按主题各放一个文件夹。每个文件夹用 `README.md` 作为入口，配图放在同一文件夹的 `figures/` 里。文件名只用小写英文、数字和连字符。

这些文章之后会放到 [heckletbot.github.io](https://heckletbot.github.io)。站点从 Markdown 读取下面这些字段：

```md
---
title: 标题
description: 列表和摘要里显示的一段话
date: 2026-12-24
tags:
  - 笔记
draft: true
---
```

入口文件已经按这个格式写好。`draft: true` 表示还没有发布到站点。数字范围里的 `~` 在站点上要写成 `\~`。

## Agent

| 文章 | 内容 |
|------|------|
| [Agent 系统架构与工程实践](agent-system/README.md) | Agent Loop、Memory、Swarm、Outer Loop 与 Hillclimbing |

## 推理框架

| 文章 | 内容 |
|------|------|
| [推理框架系统分析](reasoning-framework-analysis/README.md) | 新模型的观察、诊断和优化顺序 |
| [推理框架负载均衡路由器](reasoning-lb-router/README.md) | 混合模式和 PD 分离下的选路 |
| [llm-d：EPP 预测调度](llm-d-epp/README.md) | EPP 预测调度 Scorer 与 Coordinator |
| [切分策略学习笔记](parallelism-learning/README.md) | 集合通信，以及 DP、PP、TP、EP、SP、CP |
| [vLLM 框架学习](vllm-framework-learning/README.md) | Model Runner 与 KV cache，各一篇 |
| [vLLM Model Runner：V1 和 V2](vllm-mrv2-learning-plan/README.md) | Model Runner 对照正文，以及提问稿 |

`vllm-framework-learning/model-runner/README.md` 与 `vllm-mrv2-learning-plan/README.md` 是同一份 Model Runner 正文。提问稿只放在 `vllm-mrv2-learning-plan/prompts/`。

## KV cache 与 Mooncake

| 文章 | 内容 |
|------|------|
| [vLLM KV Connector V1](kv-connector-v1/README.md) | Connector 接口和最小实现 |
| [Mooncake 功能学习计划](mooncake-learning-plan/README.md) | 概念、Transfer Engine、Connector、Store |
| [Mooncake KV Connector 源码学习笔记](mooncake-kv-connector/README.md) | vLLM-Ascend 上的调用链和地址计算 |
| [在 vLLM-Ascend 0.30 上测自己的 Mooncake](vllm-ascend-0.30-mooncake-test/README.md) | PD 直传冒烟和替换自编译包 |

## 昇腾优化与硬件

| 文章 | 内容 |
|------|------|
| [昇腾 Qwen3.5-122B 优化方案](ascend-qwen3.5-122b-opt/README.md) | 五项关键优化和对应细稿 |
| [硬件互连费曼笔记](hardware-learning/README.md) | 从 PCIe 开始的互连笔记 |
