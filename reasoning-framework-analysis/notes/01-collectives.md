# 集合通信算子

首先讲一下常用的集合通信算子，主要分为点对点通信和集合通信算子。

| 通信分类 | 操作 | 含义 | 用途 |
|---------|------|------|------|
| 一对一 | Send | 一个 Rank 主动向指定 Rank 发送数据 | PP 中发送激活值、P/D 分离中发送 KV Cache |
| 一对一 | Recv | 一个 Rank 从指定 Rank 接收数据 | PP 中接收激活值、Decode 节点接收 KV Cache |
| 一对多 | Broadcast | Root 将同一份完整数据发送给所有 Rank | 同步模型参数、配置或随机种子 |
| 一对多 | Scatter | Root 将数据切成多个分片，分别发送给不同 Rank | 分发输入、参数或计算任务 |
| 多对一 | Gather | 多个 Rank 将数据发送给 Root，由 Root 拼接完整数据 | 汇总不同 Rank 的分片输出 |
| 多对一 | Reduce | 多个 Rank 的数据经过求和等运算，结果只保存在 Root | 汇总梯度、损失或统计指标 |
| 多对多 | AllGather | 收集所有 Rank 的分片，使每个 Rank 都得到完整数据 | FSDP 参数恢复、TP 数据拼接 |
| 多对多 | AllReduce | 聚合所有 Rank 的数据，使每个 Rank 都得到完整聚合结果 | DDP 梯度同步、TP 结果求和 |
| 多对多 | ReduceScatter | 先聚合所有 Rank 的数据，再将结果切分给不同 Rank | FSDP、ZeRO 的梯度聚合与分片 |
| 多对多 | AllToAll | 每个 Rank 将数据切分后，与所有其他 Rank 交换 | MoE/EP 中分发 Token 并回传 Expert 结果 |

Reduce 要先收其他 Rank 的数据，再做求和 / max 等规约，Root 上只留一份结果。Gather 是拼接，不做运算。

Scatter 把一份数据切成互不相同的分片再发给各 Rank；Broadcast 每张卡拿到的是同一份完整数据。

ReduceScatter 不是「先 Reduce 再 Scatter」两次独立通信。实际实现里各 Rank 边交换分片、边执行规约，通信量约为 AllReduce 的 $1/N$。

AllReduce 也是边传边规约。常用 Ring 或 Tree：Ring AllReduce 等价于一次 ReduceScatter 再接一次 AllGather。每个 Rank 最终都拿到完整聚合结果。

昇腾的开发者博客：

- [深度学习的分布式训练与集合通信（一）](https://www.hiascend.com/zh/developer/techArticles/20241111-1)
- [深度学习的分布式训练与集合通信（二）](https://www.hiascend.com/zh/developer/techArticles/20241122-1)
- [深度学习的分布式训练与集合通信（三）](https://www.hiascend.com/developer/techArticles/20250207-1)

## 补充

一对一是点对点；一对多、多对一、多对多才算集合通信。收发方决定大类，整块发还是分片发、接收端要不要规约，再分成上表这些操作 [1]。

Ring AllReduce 可以画成：

```text
AllReduce  ≈  ReduceScatter  +  AllGather

Rank0: a0          Rank0: sum[0]        Rank0: 完整 sum
Rank1: a1    RS →  Rank1: sum[1]   AG → Rank1: 完整 sum
Rank2: a2          Rank2: sum[2]        Rank2: 完整 sum
```

通信量按「每个 Rank 最终要拿到的结果」来比：ReduceScatter 之后每个 Rank 只留 $1/N$，所以约为 AllReduce 的 $1/N$。AllToAll 在 MoE 里常常是不等长的 AllToAllV：每个 Rank 按路由结果发出不同数量的 token [1][2]。

推理里这些原语传的是激活、token 和 KV。更细的对照见 [parallelism-learning/01-collectives.md](../../parallelism-learning/01-collectives.md)。下一篇：[并行策略](02-parallel-strategies.md)。

## 参考文献

[1] 华为昇腾社区. 深度学习的分布式训练与集合通信（一）. 2024. https://www.hiascend.com/zh/developer/techArticles/20241111-1

[2] 华为昇腾社区. 深度学习的分布式训练与集合通信（二）. 2024. https://www.hiascend.com/zh/developer/techArticles/20241122-1

[3] 华为昇腾社区. 深度学习的分布式训练与集合通信（三）. 2025. https://www.hiascend.com/developer/techArticles/20250207-1
