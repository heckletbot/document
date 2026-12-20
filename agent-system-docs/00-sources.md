# 00 文献与引用约定

## 收录门槛

主论据优先使用：

- CCF 推荐目录 A 类会议：NeurIPS、ICML、ICLR、ACL、AAAI、UIST 等
- 公认顶刊：Nature 等

补充材料仅在主文献覆盖不到时使用，并标明级别。下列材料默认只作背景，不进入正文主论据：

- 仅有 arXiv、检索时未见正式发表记录的工作（例如 MemGPT）
- 未列入 CCF 的会议（例如 COLM 上的 AutoGen）
- CCF-B 期刊综述（例如 Frontiers of Computer Science 上的 LLM Agent 综述）
- TMLR 论文（例如 CoALA）：框架有用，确认后再决定是否作为附录

CCF 级别以中国计算机学会《推荐国际学术会议和期刊目录（2026）》为准。

## 引用方式

正文用「作者, 会议/期刊, 年份」；文末给正式出处链接。数字只写论文报告过的结果，并注明任务与模型，避免把不同设定下的分数直接对比。

## 分章文献底座

### 01 系统概要

| 文献 | 出处 | 级别 | 本章用途 |
| --- | --- | --- | --- |
| Yao et al., ReAct | ICLR 2023 Oral | CCF-A | Agent = 推理 + 行动 |
| Shen et al., HuggingGPT | NeurIPS 2023 | CCF-A | LLM 作为控制器编排工具/模型 |
| Liu et al., AgentBench | ICLR 2024 | CCF-A | 交互环境中的 Agent 评价 |
| Zhou et al., WebArena | ICLR 2024 | CCF-A | 真实网页任务上的能力缺口 |

### 02 最小循环

| 文献 | 出处 | 级别 | 本章用途 |
| --- | --- | --- | --- |
| Wei et al., Chain-of-Thought | NeurIPS 2022 | CCF-A | 循环中的中间推理 |
| Yao et al., ReAct | ICLR 2023 | CCF-A | 思考-行动-观察交错 |
| Schick et al., Toolformer | NeurIPS 2023 | CCF-A | 何时调用工具、如何吸收结果 |
| Qin et al., ToolLLM | ICLR 2024 | CCF-A | 大规模真实 API 上的工具使用 |
| Yao et al., Tree of Thoughts | NeurIPS 2023 | CCF-A | 最小循环之上的搜索扩展 |
| Zhou et al., LATS | ICML 2024 | CCF-A | 把搜索接到环境反馈 |
| Yang et al., SWE-agent | NeurIPS 2024 | CCF-A | 接口设计决定循环质量 |

### 03 Swarm Memory

| 文献 | 出处 | 级别 | 本章用途 |
| --- | --- | --- | --- |
| Park et al., Generative Agents | UIST 2023 | CCF-A（HCI） | 记忆流、检索、反思 |
| Zhong et al., MemoryBank | AAAI 2024 | CCF-A | 长期记忆的存储、检索、遗忘 |
| Gutiérrez et al., HippoRAG | NeurIPS 2024 | CCF-A | 结构化长期记忆与多跳检索 |
| Maharana et al., LoCoMo | ACL 2024 | CCF-A | 超长程记忆评测 |
| Li et al., CAMEL | NeurIPS 2023 | CCF-A | 角色扮演式多智能体通信 |
| Hong et al., MetaGPT | ICLR 2024 Oral | CCF-A | SOP、角色、共享消息池 |
| Qian et al., ChatDev | ACL 2024 | CCF-A | 聊天链与沟通式去幻觉 |
| Du et al., Multiagent Debate | ICML 2024 | CCF-A | 多智能体辩论作为集体推理 |
| Cemri et al., MAST | NeurIPS 2025 Datasets & Benchmarks | CCF-A | 多智能体失败模式 |

### 04 外循环和验证器

| 文献 | 出处 | 级别 | 本章用途 |
| --- | --- | --- | --- |
| Shinn et al., Reflexion | NeurIPS 2023 | CCF-A | 语言反馈写入情景记忆 |
| Madaan et al., Self-Refine | NeurIPS 2023 | CCF-A | 生成-反馈-改写 |
| Gou et al., CRITIC | ICLR 2024 | CCF-A | 工具交互式校验 |
| Huang et al., Cannot Self-Correct Yet | ICLR 2024 | CCF-A | 无外部反馈时自我纠错不可靠 |
| Lightman et al., Let's Verify Step by Step | ICLR 2024 | CCF-A | 过程监督优于只看最终结果 |
| Zheng et al., LLM-as-a-Judge | NeurIPS 2023 D&B | CCF-A | 模型裁判及其偏差 |
| Wang et al., Self-Consistency | ICLR 2023 | CCF-A | 多路径采样后表决 |

### 05 Hillclimbing

| 文献 | 出处 | 级别 | 本章用途 |
| --- | --- | --- | --- |
| Khattab et al., DSPy | ICLR 2024 | CCF-A | 声明式流水线 + 指标驱动编译 |
| Yang et al., OPRO | ICLR 2024 | CCF-A | 用历史方案与分数迭代优化 |
| Fernando et al., Promptbreeder | ICML 2024 | CCF-A | 提示词与变异提示共同进化 |
| Yuksekgonul et al., TextGrad | Nature 2025 | 顶刊 | 把语言反馈回传到系统各部件 |
| Liu et al., AgentBench | ICLR 2024 | CCF-A | 优化必须对着可重复评测 |
| Zhou et al., WebArena | ICLR 2024 | CCF-A | 功能正确性作为成功标准 |

## 主文献链接

- Wei et al., 2022. [NeurIPS](https://proceedings.neurips.cc/paper/2022/hash/9d5609613524ecf4f15af0f7b31abca4-Abstract-Conference.html)
- Yao et al., 2023a. ReAct. [ICLR](https://iclr.cc/virtual/2023/oral/12647)
- Wang et al., 2023. Self-Consistency. [ICLR](https://iclr.cc/virtual/2023/poster/11718)
- Schick et al., 2023. Toolformer. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html)
- Park et al., 2023. Generative Agents. [ACM](https://dl.acm.org/doi/10.1145/3586183.3606763)
- Shinn et al., 2023. Reflexion. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html)
- Madaan et al., 2023. Self-Refine. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html)
- Yao et al., 2023b. Tree of Thoughts. [NeurIPS](https://proceedings.neurips.cc/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract.html)
- Shen et al., 2023. HuggingGPT. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/77c33e6a367922d003ff102ffb92b658-Abstract.html)
- Li et al., 2023. CAMEL. [NeurIPS](https://neurips.cc/virtual/2023/poster/72905)
- Zheng et al., 2023. LLM-as-a-Judge. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html)
- Zhong et al., 2024. MemoryBank. [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29946)
- Liu et al., 2024. AgentBench. [ICLR](https://iclr.cc/virtual/2024/poster/17388)
- Zhou et al., 2024a. WebArena. [ICLR](https://iclr.cc/virtual/2024/poster/17826)
- Hong et al., 2024. MetaGPT. [ICLR](https://iclr.cc/virtual/2024/oral/19756)
- Khattab et al., 2024. DSPy. [ICLR](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f1cf02ce09757f57c3b93c0db83181e0-Abstract-Conference.html)
- Gou et al., 2024. CRITIC. [ICLR](https://iclr.cc/virtual/2024/poster/18586)
- Huang et al., 2024. Cannot Self-Correct Reasoning Yet. [ICLR](https://iclr.cc/virtual/2024/poster/18956)
- Lightman et al., 2024. Let's Verify Step by Step. [ICLR](https://iclr.cc/virtual/2024/poster/17549)
- Yang et al., 2024. OPRO. [ICLR](https://iclr.cc/virtual/2024/poster/19209)
- Qin et al., 2024. ToolLLM. [ICLR](https://iclr.cc/virtual/2024/poster/18267)
- Du et al., 2024. Multiagent Debate. [ICML](https://proceedings.mlr.press/v235/du24e.html)
- Fernando et al., 2024. Promptbreeder. [ICML](https://proceedings.mlr.press/v235/fernando24a.html)
- Zhou et al., 2024b. LATS. [ICML](https://proceedings.mlr.press/v235/zhou24r.html)
- Qian et al., 2024. ChatDev. [ACL](https://aclanthology.org/2024.acl-long.810/)
- Maharana et al., 2024. LoCoMo. [ACL](https://aclanthology.org/2024.acl-long.747/)
- Gutiérrez et al., 2024. HippoRAG. [NeurIPS](https://neurips.cc/virtual/2024/poster/94043)
- Yang et al., 2024. SWE-agent. [NeurIPS](https://papers.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html)
- Cemri et al., 2025. Why Do Multi-Agent LLM Systems Fail? [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b1041e52d3be19f0a9bc491657488e4a-Abstract-Datasets_and_Benchmarks_Track.html)
- Yuksekgonul et al., 2025. TextGrad. [Nature](https://www.nature.com/articles/s41586-025-08661-4)
