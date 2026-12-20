# Agent 系统架构与工程实践文档

> 当前进度：第 1 章（Agent 系统概要）、第 2 章（最小循环）已完成正文；第 3–5 章仍为草稿骨架，后续逐章完成。全文维持在这一份文件内。

默认写作约定：

1. 文档对象是基于大语言模型的 Agent 系统，覆盖单智能体与多智能体（swarm）。
2. 「swam memory」按 **swarm memory** 理解：既覆盖单智能体长期记忆，也覆盖多智能体共享记忆。
3. 正文以 CCF-A 会议论文与公认顶刊（如 Nature）为主论据；未达该门槛的材料仅作背景，不作为主论据。

五章分工：

| 章 | 它管什么 | 边界 |
| --- | --- | --- |
| 1. Agent 系统概要 | 系统边界、模块、评价口径 | 具体循环实现放到后章 |
| 2. 最小循环 | 一次任务内部怎么走完 | 跨试验学习、系统级优化放到后章 |
| 3. Swarm Memory | 单智能体与多智能体如何记住、共享、检索 | 如何判定对错放到第 4 章 |
| 4. 外循环和验证器 | 一次试验失败后如何得到可信反馈 | 如何改提示词、工具、流程放到第 5 章 |
| 5. Hillclimbing | 如何用固定评测把系统一点点改好 | 单次任务求解放到第 2、4 章 |

```mermaid
flowchart TB
  O[1 系统概要<br/>Agent = 模型 + 记忆 + 工具 + 决策循环]
  I[2 最小循环<br/>观察 → 思考 → 行动 → 再观察]
  M[3 Swarm Memory<br/>单智能体记忆 + 多智能体共享状态]
  V[4 外循环和验证器<br/>试验 → 反馈 → 判定 → 再试]
  H[5 Hillclimbing<br/>固定评测 → 改一处 → 复测 → 锁住]

  O --> I
  I --> M
  I --> V
  M --> V
  V --> H
```

---

## 文献与引用约定

主论据优先使用：

- CCF 推荐目录 A 类会议：NeurIPS、ICML、ICLR、ACL、AAAI、UIST 等
- 公认顶刊：Nature 等

补充材料仅在主文献覆盖不到时使用，并标明级别。下列材料默认只作背景：

- 仅有 arXiv、检索时未见正式发表记录的工作（例如 MemGPT）
- 未列入 CCF 的会议（例如 COLM 上的 AutoGen）
- CCF-B 期刊综述（例如 Frontiers of Computer Science 上的 LLM Agent 综述）
- TMLR 论文（例如 CoALA）：框架有用，确认后再决定是否作为附录

CCF 级别以中国计算机学会《推荐国际学术会议和期刊目录（2026）》为准。正文用「作者, 会议/期刊, 年份」引用；文末给正式出处链接。数字只写论文报告过的结果，并注明任务与模型。

---

## 1. Agent 系统概要

本章界定基于大语言模型（LLM）的 Agent 系统的形式化定义、参考架构、单智能体与多智能体（swarm）的架构权衡以及评价方式概述。后四章（最小循环、Swarm Memory、外循环与验证器、Hillclimbing）在此框架之上逐层展开。

### 1.1 问题形式化与系统定义

不同于静态输入到输出映射的单轮语言模型调用，LLM Agent 系统可形式化为在外部环境中面向目标 $g$ 进行序贯决策的交互系统。在时间步 $t$，智能体依据交互历史上下文 $c_t = (o_0, \hat{a}_1, o_1, \dots, o_{t-1})$ 由策略 $\pi_\theta(\hat{a}_t \mid c_t, g)$ 选择动作。ReAct 将经典决策环境中的动作空间 $\mathcal{A}$ 扩展为 $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$，其中 $\mathcal{L}$ 表示自然语言空间（Yao et al., ICLR 2023）。属于 $\mathcal{L}$ 的内部动作（即推理轨迹 / thought）不改变外部环境状态，而是通过对当前上下文的归纳与规划将状态更新为 $c_{t+1} = (c_t, \hat{a}_t)$；属于 $\mathcal{A}$ 的外部动作则作用于知识库、API、代码库或操作系统等环境，并换回新的观察 $o_t \in \mathcal{O}$。在 HotpotQA 与 FEVER 上，推理与外部检索的交错有效抑制了纯思维链的幻觉与错误传播；在 ALFWorld 与 WebShop 上，仅凭少量上下文示例，该范式在绝对成功率上即分别超过模仿学习与强化学习基线 34% 与 10%（Yao et al., ICLR 2023）。

从系统结构看，大语言模型在 Agent 中承担**语言接口驱动的控制器（Controller）**角色。HuggingGPT 将其刻画为任务规划、模型选择、任务执行与响应生成四阶段过程，以自然语言统一编排外部专家模型（Shen et al., NeurIPS 2023）；Toolformer 则从模型侧表明，工具增强的核心在于决策何时调用 API、选择何种工具与参数，并将返回结果融入后续条件生成（Schick et al., NeurIPS 2023）。由于单次 LLM 推理本质上无状态，完整的 Agent 系统可抽象为六元组 $(\mathcal{S}, \mathcal{A}, \mathcal{L}, \mathcal{O}, \mathcal{M}, \pi_\theta)$，通过外部记忆模块 $\mathcal{M}$ 跨越上下文窗口限制并维持长程一致性（Park et al., UIST 2023）。相较于固定编排工作流（预定义控制流图），Agent 系统的本质特征在于控制流由策略 $\pi_\theta$ 根据环境实时观察动态决定。

### 1.2 参考架构与五层职责

把单次任务执行、状态持久化、结果验收与系统演进放到同一张视图里，Agent 系统可拆分为五个相互耦合的层次：

```mermaid
flowchart TB
  U[用户目标与任务规范] --> C[控制器与最小循环<br/>第 2 章：Think → Act → Observe]

  subgraph Runtime[在线执行层]
    C <-->|结构化动作 / 简洁观察| ACI[接口层 ACI 与工具]
    ACI <--> E[外部环境<br/>代码库 / API / 浏览器 / OS]
    C <-->|读检索 / 写反思与中间产物| M[状态与 Swarm Memory<br/>第 3 章：私有工作记忆 + 共享状态 + 长期记忆]
  end

  subgraph Control[验收与跨试验控制层]
    C -->|候选轨迹与产物| V[外循环与验证器<br/>第 4 章：执行测试 / 工具核对 / 过程监督 / 裁判]
    V -->|通过| OUT[交付结果与执行轨迹]
    V -->|失败与定位反馈| M
    V -->|触发修补或重试| C
  end

  subgraph Offline[离线演进层]
    OUT --> LOG[轨迹日志与失败归因]
    LOG --> H[Hillclimbing 系统优化<br/>第 5 章：固定夹具 → 单杠杆改动 → 复测回归]
    H -->|更新提示 / 示范 / ACI / 记忆与编排| C
    H -->|更新角色规范与验证策略| V
  end
```

这五个层次的职责与文献依据如下：

1. **控制器与最小循环（第 2 章）**：负责单次任务内的步进决策，在「推理—调用工具—吸收观察」的闭环里推进状态，直到命中终止条件或耗尽预算（Yao et al., ICLR 2023）。面对高复杂度探索任务时，可在单链循环之外叠加树搜索或蒙特卡洛树搜索（Yao et al., NeurIPS 2023; Zhou et al., ICML 2024）。
2. **Agent-Computer Interface（ACI）与工具层（第 2 章）**：传统观点常把工具封装视为胶水代码，但 SWE-agent 在固定底层模型的前提下证明，专门面向语言模型设计的计算机交互接口（ACI）是决定系统成败的一等架构层（Yang et al., NeurIPS 2024）。其总结出四条核心接口原则：（1）动作应简单明了、选项少、文档紧凑；（2）高频复合操作（如代码定位与编辑）应合并为高效原子动作，避免跨多轮拼接；（3）环境反馈须简短且含高信息量（例如编辑后直接返回修改片段而非整文件）；（4）在接口内嵌语法检查等护栏以阻断错误传播。在 SWE-bench 完整测试集（2,294 题）上，配备定制 ACI 的 SWE-agent（GPT-4 Turbo）达到 12.47% 的 pass@1 解决率，在 HumanEvalFix 上达到 87.7%（Yang et al., NeurIPS 2024），显著高于 SWE-bench 原论文中非交互式生成基线 Claude 2 的 1.96%（Jimenez et al., ICLR 2024）。
3. **状态与记忆层（第 3 章）**：LLM 推理调用本身无状态，上下文窗口受限于长度与注意力稀释，不能替代持久记忆。Generative Agents 通过记录自然语言观察、按近因/重要性/相关性综合检索并递归生成高层反思，维持了长程行为一致性（Park et al., UIST 2023）。在更长周期或知识密集场景中，还需要分层摘要、遗忘更新与结构化图谱索引（Zhong et al., AAAI 2024; Gutiérrez et al., NeurIPS 2024）；扩展到多智能体时，则进一步演化为私有工作记忆与共享任务状态的边界管理。
4. **外循环与验证器（第 4 章）**：内循环关注「下一步做什么」，外循环关注「这一轮尝试算不算过、错在哪、下一轮怎么改」。Reflexion 将外循环形式化为 Actor、Evaluator 与 Self-Reflection，把外部或模拟评估结果转化为语言反思写入情景记忆，在后续试验中持续改进行为（Shinn et al., NeurIPS 2023）。关键约束在于验证信号必须尽量接地于外部执行与工具核对（Gou et al., ICLR 2024）；Huang et al.（ICLR 2024）证明，缺乏外部反馈的纯内在自我纠错（intrinsic self-correction）在推理任务上不仅难以奏效，有时还会导致性能下降。
5. **离线评测与 Hillclimbing（第 5 章）**：外循环优化的是「当前这一次任务的输出」，而系统本身的能力上限必须依靠离线评测集上的系统级迭代来抬升。通过固定任务夹具与可复现指标，对提示词、示范样例、工具说明、验证顺序乃至编排结构进行单杠杆改动与自动优化（如 DSPy 编译、OPRO 轨迹优化、TextGrad 文本梯度回传），再用回归用例锁住增益（Khattab et al., ICLR 2024; Yang et al., ICLR 2024; Yuksekgonul et al., Nature 2025）。

### 1.3 单智能体与多智能体（Swarm）架构权衡

在决定系统从单智能体起步还是直接采用多智能体（swarm）之前，必须先厘清「拆成多个 Agent」究竟能换来什么，以及会引入什么系统性成本。

当任务跨越多类异构技能、需要长程上下文隔离或独立视角审查时，多智能体编排确实提供了清晰的结构化手段：

- **角色扮演与对话协作**：CAMEL 通过 inception prompting 约束「AI 用户」与「AI 助手」的角色边界，以多轮指令遵循推动任务完成（Li et al., NeurIPS 2023）。
- **SOP 驱动的流水线与共享消息池**：MetaGPT 将人类软件工程的标准作业程序（SOP）编码为产品经理、架构师、工程师、QA 等角色，并强制角色之间通过结构化中间文档与发布—订阅消息池通信，而非自由闲聊，从而抑制简单串联 LLM 引发的级联幻觉（Hong et al., ICLR 2024）。
- **分阶段聊天链与去幻觉**：ChatDev 按设计、编码、测试切分子任务，每个子任务由两名互补角色结对对话，并在响应前主动追问缺失细节（communicative dehallucination）（Qian et al., ACL 2024）。
- **多智能体辩论**：让多个模型实例独立求解后再互相审查并多轮修正，在算术、GSM8K、国际象棋与事实问答上优于单智能体与单次自我反思基线（Du et al., ICML 2024）。

然而，实证研究表明，**多智能体并不自动优于单智能体或简单的 Best-of-N 采样**。Cemri et al.（NeurIPS 2025 Datasets & Benchmarks）在 MAST 研究中系统标注了 7 个主流开源多智能体框架的 1,642 条执行轨迹，发现其整体失败率高达 **41%–86.7%**，并将失败归因为 14 种具体模式、三大类别：

| MAST 失败大类 | 轨迹占比 | 代表性具体失败模式（及占比） | 架构含义 |
| --- | --- | --- | --- |
| 系统设计问题（FC1） | 44.2% | 步骤重复（15.7%）、未识别终止条件（12.4%）、违背任务规范（11.8%）、历史上下文丢失（2.8%） | 多数失败源于流程、状态管理与规范设计缺陷，而非单纯底座模型太弱 |
| 智能体间失配（FC2） | 32.3% | 推理与行动不一致（13.2%）、任务跑偏（7.4%）、未澄清错误假设（6.8%）、意外重置对话（2.2%）、忽略他方输入（1.9%） | 仅增加通信协议无法自动解决协作对齐与信息损耗 |
| 任务验证缺陷（FC3） | 23.5% | 错误验证（9.1%）、缺失或不完整验证（8.2%）、过早终止（6.2%） | 缺少显式、可靠的外部验证器会直接放行错误产物 |

MAST 的干预实验进一步指出：在同一用户提示和同一底座模型（GPT-4o）下，仅改进角色规范设计就能使 ChatDev 成功率提升 **+9.4%**；且带有显式校验机制的系统整体失败更少（Cemri et al., NeurIPS 2025）。

据此，本架构文档确立的演进原则是：**默认以单智能体 + 强 ACI + 硬验证器作为最小可行基线，仅在出现明确瓶颈时才引入 Swarm**。具体选型判据如下：

| 场景特征 | 推荐形态 | 理由 |
| --- | --- | --- |
| 单一工具域、上下文可容纳完整轨迹、需快速试错 | 单智能体最小循环 + 外循环验证 | 通信开销为零，避免角色失配与信息传递损耗 |
| 上下文过长导致目标漂移，或子任务之间天然可隔离（如检索 / 编码 / 审查） | 分角色 Swarm + 结构化共享记忆 | 隔离各角色局部噪声，仅通过结构化产物交接（Hong et al., ICLR 2024） |
| 高风险写操作或强合规场景，需要独立审查与权限分离 | 生成者 / 验证者分离（双角色或辩论） | 防止同一上下文自我合理化，把验证权限与执行权限解耦 |
| 存在大量相互独立的探索分支 | 并行工作智能体 + 统一汇聚验证器 | 用并行度换时延，并由外循环按硬指标择优 |

### 1.4 评价方式概述

Agent 系统的评价核心在于检验多轮交互后的任务完成度与轨迹行为，而非单轮输出文本的表面流畅性（Liu et al., ICLR 2024）。现有顶会研究主要采用三类评价方式：

| 评价方式 | 核心机制 | 代表性工作与实证发现 |
| --- | --- | --- |
| 基于执行与环境状态的客观评价 | 在可复现沙箱或真实软件环境中，以单元测试、状态谓词或验收脚本判定功能正确性 | SWE-bench 用容器化 fail-to-pass 测试评测 2,294 个 GitHub issue，非交互基线 Claude 2 仅解出 1.96%（Jimenez et al., ICLR 2024）；WebArena 以网页最终状态计分，GPT-4 Agent 为 14.41%、人类为 78.24%（Zhou et al., ICLR 2024）；OSWorld 在 369 个操作系统任务上以脚本验收，人类为 72.36%、最佳模型为 12.24%（Xie et al., NeurIPS 2024） |
| 多环境交互与轨迹诊断评价 | 跨异构交互环境统计成功率，并对失败轨迹进行细粒度归因 | AgentBench 覆盖 OS、数据库、网页等 8 类环境与 29 个模型，指出商业模型（均分 2.15）显著领先 ≤70B 开源模型（0.51），首要失败原因为超出交互轮次上限（TLE，90% 以上轨迹在末 10 轮出现重复）（Liu et al., ICLR 2024）；MAST 对 1,642 条多智能体轨迹分类标注，量化系统设计、智能体间失配与任务验证三类根因（Cemri et al., NeurIPS 2025） |
| 基于模型裁判的开放式评价 | 对缺乏确定性测试脚本的开放任务，由强模型执行成对比较、单样本打分或参考引导评分 | Zheng et al.（NeurIPS 2023）表明 GPT-4 裁判在 MT-Bench 非平局设定下与人类一致率达 85%（人类间 81%），但存在位置、冗长与自我偏好偏差 |

三类方式按确定性互补：具备可执行环境的任务以客观状态验收为基准，轨迹诊断用于定位循环与协作瓶颈，模型裁判用于覆盖开放式质量评估。

---

## 2. 最小循环

本章聚焦单次任务执行内部的最小决策闭环（Inner Loop），讨论推理与行动的交错机制、外部动作空间与接口设计、超越单链贪心的搜索扩展，以及内循环的终止与退化模式。

### 2.1 推理—行动闭环与状态转移

将大语言模型用于多步求解的起点是思维链（Chain-of-Thought, CoT）：通过在自然语言空间 $\mathcal{L}$ 内生成显式中间推理步骤，模型可将复杂问题分解为序列化计算，且该能力在约 100B 参数量级涌现（PaLM-540B 仅凭 8 条示例即在 GSM8K 上达到当时最优）（Wei et al., NeurIPS 2022）。然而，CoT 始终运行在封闭文本流中，缺乏与外部环境的交互，导致事实幻觉与推理偏差沿链条累积传播；相对地，仅输出外部动作的 Act-only 范式虽能直接操作环境，却因缺少内部推理轨迹而难以完成子目标分解、状态跟踪与异常处理（Yao et al., ICLR 2023）。

ReAct 将两者统一为交错闭环：给定任务目标 $g$ 与初始观察 $o_0$，智能体在每一步 $t$ 依据当前轨迹上下文 $c_t = (o_0, \hat{a}_1, o_1, \dots, \hat{a}_{t-1}, o_{t-1})$，从扩展动作空间 $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$ 中采样动作 $\hat{a}_t \sim \pi_\theta(\cdot \mid c_t, g)$（Yao et al., ICLR 2023）。当 $\hat{a}_t \in \mathcal{L}$ 时，模型仅更新内部上下文 $c_{t+1} = (c_t, \hat{a}_t)$；当 $\hat{a}_t \in \mathcal{A}$ 时，环境执行该动作并返回观察 $o_t = \mathcal{E}(s_t, \hat{a}_t)$，上下文更新为 $c_{t+1} = (c_t, \hat{a}_t, o_t)$。依据任务性质，推理与行动的交错频率可分为两种模式：

- **密集交错（Dense Thought）**：适用于知识检索与推理主导的任务（如 HotpotQA、FEVER），每一步严格交替「思考—行动—观察」。在 FEVER 上，ReAct（60.9%）优于纯 CoT（56.3%）；在 HotpotQA 上，将 ReAct 的外部接地与 CoT-SC 的内部推理结合，仅需 3–5 次采样即可达到 21 次采样 CoT-SC 的水平（Yao et al., ICLR 2023）。
- **稀疏异步（Sparse / Asynchronous Thought）**：适用于长步数决策任务（如 ALFWorld、WebShop），由模型自主决定何时插入高层子目标规划与状态核对。在 ALFWorld 上，ReAct 最佳试验成功率达 71%，显著高于 Act-only 的 45%（6 组对照试验平均相对提升 62%）（Yao et al., ICLR 2023）。

最小内循环可形式化为如下算法：

```text
Algorithm 1: Minimal Reasoning-Acting Loop
Input: 目标 g, 策略 π_θ, 环境 E, 动作空间 A, 最大步数 T_max
1: c_1 ← (o_0)                              // 初始化轨迹上下文
2: for t = 1 to T_max do
3:   â_t ~ π_θ(· | c_t, g)                  // 在 A ∪ L 上决策
4:   if â_t ∈ L then
5:     c_{t+1} ← (c_t, â_t)                 // 内部推理：仅更新上下文
6:   else if â_t is TerminalAction then
7:     return Output(â_t, c_t)              // 显式终止并交付
8:   else
9:     o_t ← E(â_t)                         // 执行外部动作并获取观察
10:    c_{t+1} ← (c_t, â_t, o_t)            // 将动作与观察写回轨迹
11:  end if
12: end for
13: return Failure("Task Limit Exceeded", c_{T_max+1})
```

### 2.2 动作表示、工具调用与接口层（ACI）

在最小循环中，外部动作空间 $\mathcal{A}$ 的组织方式直接决定模型能否准确调用工具并吸收环境反馈。现有顶会研究围绕三个递进问题展开：模型如何学会调用工具、如何面对大规模工具池、以及如何表示动作与观察。

1. **自监督工具调用决策（Toolformer）**：在语言生成流中插入外部 API 调用需要同时解决「何时调用、调什么、传何参数、如何融合返回」四个问题。Toolformer 提出自监督过滤准则：对候选 API 调用执行后，仅当同时提供调用与返回结果使后续 token 的负对数似然损失下降超过阈值（$L_i^- - L_i^+ \ge \tau_f$）时才保留该样本用于微调。基于该机制，仅 6.7B 参数的 GPT-J 在计算器、检索、问答、翻译与日历等工具辅助下，零样本下游表现即可比肩规模大得多的 GPT-3（175B）（Schick et al., NeurIPS 2023）。
2. **大规模 API 空间的检索前置（ToolLLM）**：当外部动作空间扩展至数万级真实接口时，将全部工具文档写入上下文已不可行。ToolLLM 汇集来自 RapidAPI 的 16,464 个真实 RESTful API（覆盖 49 个类别、3,451 个工具）构建 ToolBench（126,486 条多步轨迹），并在进入决策循环前引入神经 API 检索器动态筛选候选子集。实验表明，向微调后的 ToolLLaMA 仅提供检索器推荐的 Top-5 API，其通过率与胜率不仅追平 ChatGPT，甚至高于直接提供真值 API 集合（67.3% vs. 66.7%），原因在于检索器能够发现功能更契合当前指令的替代接口（Qin et al., ICLR 2024）。
3. **动作表示统一：文本 / JSON 与可执行代码（CodeAct）**：主流 Agent 常将外部动作约束为预定义文本或 JSON 函数调用，受限于单步仅能触发单一原子工具且缺乏控制流表达能力。CodeAct 提出以可执行 Python 代码统一动作空间 $\mathcal{A}$，结合 Python 解释器在单轮动作内组合多个工具、编写循环与条件分支，并依据执行输出与报错信息多轮自调试（Wang et al., ICML 2024）。在 API-Bank 与包含 82 个多工具复合任务的 M3ToolEval 上对 17 个 LLM 的系统对比显示，CodeAct 在 12/17 个模型上取得更高成功率并在 12/17 个模型上减少了平均交互轮次；其中 `gpt-4-1106-preview` 较次优动作格式（文本）取得 **20.7%** 的绝对成功率提升（达 74.4%），同时平均减少 **2.1 轮** 交互（Wang et al., ICML 2024）。
4. **面向语言模型的接口设计（ACI）**：即便固定底层模型与工具能力，动作定义与观察格式的细微差异也会显著改变循环效率。SWE-agent 将连接策略 $\pi_\theta$ 与外部软件环境的中间层界定为 Agent-Computer Interface（ACI），其核心设计原则包括：精简命令选项与文档、将高频导航与编辑合并为紧凑原子操作、向模型返回简短且高信息密度的状态增量（而非冗长原始输出），并在编辑接口内嵌语法即时校验以阻断错误沿轨迹扩散（Yang et al., NeurIPS 2024）。在 SWE-bench 完整测试集（2,294 题）上，定制 ACI 配合 GPT-4 Turbo 将 pass@1 提升至 12.47%（HumanEvalFix 达 87.7%）（Yang et al., NeurIPS 2024）。

### 2.3 超越单链贪心：采样与树搜索扩展

Algorithm 1 沿单一轨迹贪心推进，一旦早期推理或工具调用走入死胡同，既无法前瞻评估也难以显式回溯。针对这一局限，现有研究在推理时计算（test-time compute）维度对最小循环进行了四类代表性扩展：

- **多路径采样边缘化（Self-Consistency）**：用温度/核采样替代贪心解码，独立采样 $m$ 条推理轨迹 $(\mathbf{r}_i, a_i)$，再对最终答案做多数表决 $\arg\max_a \sum_{i=1}^m \mathbb{I}(a_i = a)$。在 PaLM-540B 上，该方法在 GSM8K、SVAMP、AQuA 与 StrategyQA 上较单链 CoT 分别提升 +17.9%、+11.0%、+12.2% 与 +6.4%（Wang et al., ICLR 2023）。
- **内部推理树搜索（Tree of Thoughts, ToT）**：将问题求解表述为部分解状态 $s = [x, z_{1\dots i}]$ 上的树搜索，由「思想分解、候选生成、状态启发式评估与搜索算法（BFS/DFS）」四部分构成，支持前瞻与回溯。在强规划任务 Game of 24 上，GPT-4 配合 ToT 将成功率从 CoT 的 4% 提升至 74%（Yao et al., NeurIPS 2023）。
- **真实工具空间中的深度优先决策树（DFSDT）**：面向外部 API 不可逆或调用失败频发的场景，ToolLLM 在 ReAct 之上构建深度优先决策树，允许模型在当前分支受阻时显式调用放弃动作回溯并展开新分支，一旦找到可行解即终止以控制 API 开销。在 ToolBench 全部测试模型上，DFSDT 的通过率与胜率均显著优于 ReAct（例如 ChatGPT+DFSDT 的通过率超过 GPT-4+ReAct），且在复杂度更高的多工具指令上增益最为明显（Qin et al., ICLR 2024）。
- **环境耦合的蒙特卡洛树搜索（LATS）**：Language Agent Tree Search 将蒙特卡洛树搜索（MCTS）引入语言智能体，直接以真实环境交互替代内部世界模型，每轮循环依次执行 UCT 选择、采样 $n$ 个候选动作并由环境返回观察完成扩展、结合语言模型打分与环境反馈进行价值评估、模拟回传与失败反思；配合 GPT-4 在 HumanEval 上达到 92.7% pass@1，配合 GPT-3.5 在 WebShop 上取得 75.9 的平均分（Zhou et al., ICML 2024）。其节点选择准则定义为：

$$
\mathrm{UCT}(s) = V(s) + w\sqrt{\frac{\ln N(p)}{N(s)}}
$$

其中 $V(s)$ 为节点价值估计，$N(p)$ 与 $N(s)$ 分别为父节点与当前节点的访问次数，$w$ 控制探索与利用权衡。

下表对比了单链循环及其主要搜索扩展的结构差异：

| 范式 | 出处（级别） | 动作空间 | 外部环境反馈 | 显式回溯 / 搜索 | 适用任务特征 |
| --- | --- | --- | --- | --- | --- |
| CoT | Wei et al., NeurIPS 2022（CCF-A） | $\mathcal{L}$ | 无 | 无 | 封闭式多步算术、常识与符号推理 |
| ReAct | Yao et al., ICLR 2023（CCF-A） | $\mathcal{A} \cup \mathcal{L}$ | 有 | 无（单链） | 需实时检索或工具交互的常规任务 |
| Self-Consistency | Wang et al., ICLR 2023（CCF-A） | $\mathcal{L}$（独立多样本） | 无 | 采样表决 | 存在多条推理路径指向唯一答案的任务 |
| ToT | Yao et al., NeurIPS 2023（CCF-A） | $\mathcal{L}$（状态树） | 无 | BFS / DFS | 初期决策关键、需前瞻与回溯的组合规划 |
| DFSDT | Qin et al., ICLR 2024（CCF-A） | $\mathcal{A} \cup \mathcal{L}$（决策树） | 有 | DFS 回溯 | 多步真实 API 组合、单链易陷入无效调用的任务 |
| LATS | Zhou et al., ICML 2024（CCF-A） | $\mathcal{A} \cup \mathcal{L}$（MCTS 树） | 有 | UCT + 反思 | 探索空间大、需兼顾推理、行动与长期规划的复杂任务 |

### 2.4 终止条件与内循环退化模式

内循环的退出并不等同于任务成功。AgentBench 在 8 类交互环境中将内循环的终止结果系统划分为五类：**正常完成（Completed）**、**上下文超限（Context Limit Exceeded, CLE）**、**格式非法（Invalid Format, IF）**、**动作非法（Invalid Action, IA）** 以及 **任务轮次超限（Task Limit Exceeded, TLE）**（Liu et al., ICLR 2024）。其中 IF 与 IA 主要反映模型对动作模式与指令遵循的不足，而 **TLE 是所有评测模型中最主要的失败原因**。

对 TLE 轨迹的定量分析揭示了最小循环的两个结构性退化机制：

1. **错误无法自我诊断引发的重复死循环**：在 AgentBench 中，超过 **90%** 的 TLE 轨迹在最后 10 轮内出现严重重复（至少存在两轮输出的 Rouge-L 相似度 $\ge 0.8$），典型诱因是模型未能从环境报错信息中识别自身错误，从而反复发出等价的无效动作（Liu et al., ICLR 2024）。在代码与 API 任务中，此类退化同样表现为参数格式错位或语法错误在单链上下文中持续传播（Qin et al., ICLR 2024; Yang et al., NeurIPS 2024）。
2. **上下文线性膨胀与终止自判失准**：随着步数 $t$ 增加，原始观察 $o_t$ 不断追加进 $c_t$，既压缩有效工作记忆容量，也稀释模型对初始目标 $g$ 的注意力；同时，单链内循环依赖策略 $\pi_\theta$ 自行输出终止动作，缺乏独立于生成过程的真值判定。

这两类内循环固有局限直接引出了后续两章的核心机制：第 3 章通过外部记忆与共享状态管理突破有限上下文 $c_t$ 的瓶颈，第 4 章则通过外循环与外部验证器接管「是否真正完成」及跨试验纠错问题。

---

## 3. Swarm Memory

本稿将「swam memory」理解为 **swarm memory**：单智能体长期记忆，加上多智能体之间的共享状态与通信记忆。若你本意是别的术语，确认后改标题和范围。

### 本章要回答的问题

1. 为什么上下文窗口不等于记忆？
2. 单智能体至少要有哪几类记忆操作：写入、检索、反思、遗忘？
3. swarm 里，什么该私有，什么该共享？
4. 多智能体失败，有多少其实是记忆和通信失败？

### 建议写入的核心论点

**论点 1. 记忆是 Agent 跨步、跨会话保持一致的外部状态。**

Generative Agents 把记忆流定义为带自然语言描述、创建时间和最近访问时间的记录列表。检索同时考虑近因、重要性和相关性；观察会被递归综合成更高层反思，再写回同一记忆流（Park et al., UIST 2023）。这给出单智能体记忆的基本操作：记录、打分检索、反思合成。

MemoryBank 把长期记忆拆成存储、稠密检索和受艾宾浩斯遗忘曲线启发的更新机制，并区分对话原文、事件摘要和用户画像（Zhong et al., AAAI 2024）。HippoRAG 用开放知识图谱加 Personalized PageRank，模拟海马索引，服务多跳检索。论文摘要写：单步检索可达到与 IRCoT 一类迭代检索相当或更好的效果，同时便宜 10–20 倍、快 6–13 倍；正文在线检索对比处写的是便宜 10–30 倍、快 6–13 倍（Gutiérrez et al., NeurIPS 2024）。扩写时按具体实验设定引用。

**论点 2. 记忆系统必须用长程任务来评测。**

LoCoMo 构造平均约 600 轮、16K token、最多 32 个会话的超长对话，覆盖问答、事件摘要和多模态对话。即便使用长上下文或 RAG，模型仍明显落后于人类（Maharana et al., ACL 2024）。扩写时应把「能否在长程交互中答对、总结对、并且依据对话事实作答」写成记忆模块的验收标准。

**论点 3. Swarm memory 的关键是规定共享什么、以什么格式共享。**

- CAMEL：用角色扮演和 inception prompting 让用户 Agent 与助手 Agent 多轮协作（Li et al., NeurIPS 2023）。
- MetaGPT：把 SOP 编进流程，角色通过结构化文档协作；共享环境是消息池，并配合发布-订阅，减少把 LLM 简单串起来造成的级联幻觉（Hong et al., ICLR 2024）。
- ChatDev：用 chat chain 规定每个子任务里谁发起、谁响应；用 communicative dehallucination 要求先追问细节再继续（Qian et al., ACL 2024）。
- Multiagent Debate：多个模型实例先独立作答，再根据他人回答迭代修正，用于提升事实性与推理（Du et al., ICML 2024）。

据此，swarm memory 建议写成三层：

| 层 | 内容 | 例子 |
| --- | --- | --- |
| 私有工作记忆 | 当前角色的目标、草稿、局部观察 | 工程师 Agent 的代码上下文 |
| 共享任务记忆 | 已确认的需求、接口、中间产物、未决问题 | MetaGPT 的结构化文档 / 消息池 |
| 组织记忆 | 跨任务可复用的规范、失败案例、验收标准 | SOP、测试清单、历史反思 |

**论点 4. 共享记忆需要验证，swarm 也需要能回看约束的记忆。**

MAST 分析了 7 个多智能体框架、1642 条轨迹，失败率约 41%–86.7%。三类失败中，系统设计问题占 44.2%，智能体间失配占 32.3%，任务验证占 23.5%。具体模式包括步骤重复（15.7%）、不知道终止条件（12.4%）、推理与行动不一致（13.2%）、验证缺失或不完整（8.2%）（Cemri et al., NeurIPS 2025）。本章应把这些模式映射回记忆与通信设计：历史丢失、角色看不到关键约束、共享了未验证草稿等。

### 建议的章节结构

1. 上下文、工作记忆、长期记忆的分工
2. 单智能体记忆：写入、检索、反思、遗忘
3. 结构化记忆：摘要层级与图谱检索
4. Swarm：角色、私有状态、共享黑板、消息协议
5. 共享记忆的一致性：版本、确认、冲突
6. 失败模式：对照 MAST
7. 记忆评测：LoCoMo 式长程任务 + 任务成功率

### 建议写入的论文结论

- 缺少检索与综合机制时，把全部经历摘要进提示词，回答会变得空泛（Park et al., UIST 2023）。
- 长程记忆上，长上下文和 RAG 有帮助，但与人类仍有大幅差距（Maharana et al., ACL 2024）。
- 结构化中间产物和角色分工，有利于复杂协作（Hong et al., ICLR 2024; Qian et al., ACL 2024）。
- 多智能体收益取决于设计、对齐和验证（Cemri et al., NeurIPS 2025）。

### 本章后置的内容

- MemGPT：分层上下文管理很有影响，但目前检索到的正式记录仍是 arXiv，不作为主论据；若你希望保留，只能放「相关系统」并标明未达门槛。
- 向量数据库产品选型
- 具体 embedding 模型对比

### 待确认

1. 「swarm memory」是否就按「单智能体记忆 + 多智能体共享记忆」来写？
2. 共享记忆默认采用「黑板/消息池 + 结构化文档」，还是「每个 Agent 各自检索同一知识库」？
3. 要不要把人类也写成 swarm 中的一个记忆主体（审批、纠正、补约束）？

---

## 4. 外循环和验证器

### 本章要回答的问题

1. 最小循环跑完一次之后，系统如何知道该停、该改、还是该重来？
2. 验证器可以是哪些东西：测试、工具、过程标签、模型裁判、多智能体辩论？
3. 为什么「让模型自己再看一遍」不够？
4. 外循环的反馈如何写回记忆，供下一轮使用？

### 建议写入的核心论点

**论点 1. 外循环处理的是一次完整试验。**

最小循环在一次尝试内部交错思考与行动。外循环则是：提出方案 → 执行 → 验证 → 根据反馈决定接受、修补或重试。Reflexion 把这一层写成 Actor、Evaluator、Self-Reflection：评估器给出标量或语言反馈，反思模型把稀疏成败信号变成可执行的文字教训，写入情景记忆，供后续试验使用（Shinn et al., NeurIPS 2023）。论文报告其在 HumanEval 上 pass@1 达到 91%。

Self-Refine 用同一模型完成生成、反馈和改写，在对话、代码、数学等 7 类任务上平均约有 20% 的绝对提升（Madaan et al., NeurIPS 2023）。它适合作为外循环的最简形态，反馈仍来自模型自身。

**论点 2. 验证器应尽量接触外部事实，把模型自信当作辅助信号。**

CRITIC 模仿人类查证：先给出初稿，再调用搜索引擎、代码解释器等工具核对，然后按「验证 → 纠正 → 再验证」迭代（Gou et al., ICLR 2024）。这对问答幻觉、程序错误和有害内容都适用。

Huang et al.（ICLR 2024）指出：在没有外部反馈的 **intrinsic self-correction** 设定下，模型难以纠正自己的推理，有时改完更差。先前看起来有效的自我纠错，往往依赖了 oracle 标签。因此本章的设计原则应写成：

> 外循环可以让模型起草和改写，但「是否通过」要尽量交给测试、执行结果、检索证据、过程检查或独立裁判。

**论点 3. 验证器有粒度：最终结果与中间步骤要分开检查。**

Lightman et al.（ICLR 2024）比较 outcome supervision 与 process supervision。在 MATH 上，过程监督训练的奖励模型解题率 78.2%，结果监督为 72.4%；并发布 80 万条步骤级标签 PRM800K。对 Agent 而言，这意味着验证器既要看最终答案，也要能指出哪一步工具用错、哪条约束被破坏、哪次观察被忽略。

Self-Consistency 则提供另一种廉价验证：采样多条推理路径，对最终答案表决（Wang et al., ICLR 2023）。它能降低单条贪心轨迹的偶然错误，适合作为外循环的候选生成器，再交给更硬的验证器。

**论点 4. 模型裁判可用，同时必须处理其偏差；高风险验收优先交给可执行检查。**

Zheng et al.（NeurIPS 2023）表明，强模型裁判与人类偏好有较高一致性，GPT-4 在 MT-Bench 非平局设定下与人类一致率约 85%，人类之间约 81%。同时存在位置偏差、冗长偏差和自我偏好，且推理能力有限。因此：开放式质量可以用裁判；代码是否通过、网页任务是否完成、数字是否算对，应优先用可执行检查。

多智能体辩论（Du et al., ICML 2024）可以看作分布式验证：每个 Agent 既审查他人答案，也修正自己的答案。它适合事实性与推理题，仍需防止群体附和。

### 建议的章节结构

1. 内循环与外循环的边界
2. 外循环状态机：尝试、验证、修补、重试、放弃
3. 验证器谱系：执行器/测试 → 工具核对 → 过程检查 → 模型裁判 → 辩论/表决
4. 反馈的形态：通过/失败、分数、定位到步骤的批评、可执行补丁
5. 反馈如何进入记忆（接第 3 章）
6. 失败预算、防止反复空转
7. 反例：无外部反馈的自我纠错

建议的验证优先级：

```text
能跑测试就跑测试
能核对环境就核对环境
能逐步检查就逐步检查
以上都没有时，再用独立裁判或辩论
最后才考虑同模型自我复查
```

### 建议写入的论文结论

- Reflexion：语言反馈比单一标量奖励更利于后续试验（Shinn et al., NeurIPS 2023）。
- CRITIC：外部工具反馈是持续改进的关键（Gou et al., ICLR 2024）。
- Huang et al.：推理任务上，内在自我纠错并不可靠（ICLR 2024）。
- Lightman et al.：逐步验证能找出「答案碰巧对、过程已错」的情况（ICLR 2024）。
- LLM-as-a-Judge：可扩展，但要处理偏差（Zheng et al., NeurIPS 2023）。

### 本章后置的内容

- 如何根据多次评测改系统（放到第 5 章）
- 奖励模型训练细节（除非确认要写训练侧）
- 把验证器写成某个具体产品的配置手册

### 待确认

1. 你的目标系统里，验证器是否已经有硬信号（单测、编译、检索命中、人工验收）？
2. 外循环默认最多重试几次，还是按任务类型分开？
3. 模型裁判是否允许作为唯一验收，还是只能做辅助排序？

---

## 5. Hillclimbing

### 本章要回答的问题

1. 外循环改的是「这一次任务的答案」，Hillclimbing 改的是什么？
2. 没有梯度时，怎样系统地改进提示词、示例、工具说明和流程？
3. 怎样避免把评测集刷高、把真实任务改坏？
4. 一次只动一个杠杆，如何留下可复现的证据？

### 建议写入的核心论点

**论点 1. Hillclimbing 是系统级爬山：固定任务分布和成功标准，测量，改一处，再测量。**

外循环让同一个系统把一道题做对；Hillclimbing 让系统本身在一类题上变得更稳。AgentBench、WebArena 这类交互评测提供了可重复的任务与成功标准（Liu et al., ICLR 2024; Zhou et al., ICLR 2024）。没有固定夹具，分数变化无法归因。

建议的最小流程：

```text
1. 钉住夹具、指标、不许回退的底线
2. 跑基线，记下成功率、步数、成本、失败类型
3. 只选一个主失败模式
4. 提出单杠杆改动：若做 X，指标 Y 应因 Z 而动
5. 同一夹具复测；变好且底线还在，才保留
6. 为这次保留补一条会失败的回归用例
```

**论点 2. 对语言模型系统，爬山对象通常是提示、示范、工具说明和流程等文本参数。**

DSPy 把流水线写成声明式模块，再用编译器按指标收集示范、优化提示或微调（Khattab et al., ICLR 2024）。先把「要做什么」和「怎么提示」分开，优化才有稳定接口。论文报告，编译后的流水线可以超过开箱 few-shot，甚至超过专家手写示范。

OPRO 把优化问题写成自然语言，把历史方案及其分数放进元提示，让模型提出新方案；在提示词优化上，GSM8K 最高可比人工提示提升 8%，部分 BBH 任务提升最高约 50%（Yang et al., ICLR 2024）。

Promptbreeder 同时进化任务提示和「如何改任务提示」的变异提示，属于自指改进（Fernando et al., ICML 2024）。连「怎么改系统」本身也可以成为优化对象，适应度函数必须外置，并由外部评测判定是否保留。

**论点 3. 语言反馈可以当作文本梯度，在复合系统里回传。**

TextGrad 把 LLM 批评反向传播到提示、代码、分子或治疗计划等变量，用于优化复合 AI 系统，并在 Nature 发表（Yuksekgonul et al., Nature 2025）。对 Agent 文档而言，可把它写成：验证器给出的文本批评，不仅可以改这一次答案，还可以改工具说明、角色职责和验收提示。回传之后仍要回到固定评测，确认整体指标上升。

**论点 4. 爬山应对准可观察的失败模式。**

可与前几章的失败类型对齐：

| 观察到的失败 | 优先尝试的杠杆 |
| --- | --- |
| 循环内工具用错、观察太长 | 改接口与反馈格式（SWE-agent） |
| 长程约束丢失 | 改记忆写入与检索（第 3 章） |
| 自称完成但未验证 | 补硬验证器（第 4 章） |
| 角色互相等待或重复步骤 | 改共享记忆与终止条件（MAST） |
| 同类题稳定做错 | 改示范、提示或流程（DSPy / OPRO） |

一次只动一类杠杆，便于把指标变化归因到该处改动。

### 建议的章节结构

1. 外循环与 Hillclimbing 的差别
2. 夹具、指标、冻结线
3. 单杠杆原则与假设写法
4. 可优化对象：提示、示范、工具说明、记忆策略、验证顺序、角色分工
5. 自动优化方法：DSPy、OPRO、Promptbreeder、TextGrad 各自适用什么
6. 回归：保留改动必须变成后续可复查的检查
7. 停止条件：收益变小、成本上升、过拟合夹具

### 建议写入的论文结论

- DSPy：指标驱动的编译，可以把专家从手写提示链里解放出来（Khattab et al., ICLR 2024）。
- OPRO：历史分数本身就是优化上下文（Yang et al., ICLR 2024）。
- Promptbreeder：改进「如何改进」时，仍需外部适应度（Fernando et al., ICML 2024）。
- TextGrad：文本反馈可以优化复合系统的多个部件（Yuksekgonul et al., Nature 2025）。
- WebArena / AgentBench：功能正确性和交互评测，用来约束爬山方向。

### 本章后置的内容

- 大规模强化学习或继续预训练
- 自动改代码并直接上线（除非确认文档覆盖工程发布）
- 缺少固定评测时的主观判断

### 待确认

1. Hillclimbing 的对象是提示词与流程，还是也包括工具代码和记忆策略？
2. 你是否已有可重复的任务夹具？没有的话，第 5 章要先写「如何建立最小评测集」。
3. 自动优化（OPRO / DSPy / TextGrad）写到方法层即可，还是要落到可执行实验步骤？

---

## 待确认清单

请直接按编号回复。确认前不扩写正式章节。

### 全局

- [ ] 读者：个人学习 / 团队设计 / 对外分享
- [ ] 语言：维持简体中文
- [ ] 文献门槛：维持「CCF-A 或顶刊为主」
- [ ] 「swam memory」= swarm memory（单智能体记忆 + 多智能体共享记忆）
- [ ] 现在这五章的边界是否合适
- [ ] 全文维持这一份文档

### 1. 概要（已完成）

- [x] 已完成 1.1–1.4（问题形式化、五层参考架构、单/多智能体权衡、评价方式概述），不单列安全与小结节

### 2. 最小循环（已完成）

- [x] 已完成 2.1–2.4（推理—行动闭环、工具调用与 CodeAct/ACI、采样与树搜索扩展、终止与退化模式）

### 3. Swarm Memory

- [ ] 共享记忆默认形态：结构化文档 + 消息池，是否同意
- [ ] 人类是否作为 swarm 中的记忆与验收主体

### 4. 外循环和验证器

- [ ] 验证优先级：测试/执行 > 工具核对 > 过程检查 > 裁判，是否同意
- [ ] 模型裁判能否作为唯一验收

### 5. Hillclimbing

- [ ] 优化对象是否包含工具代码与记忆策略
- [ ] 是否需要先补一节「最小评测集怎么建」

### 文献例外

下列材料有用，但不满足当前门槛，默认不进正文主线：

- MemGPT（arXiv）
- AutoGen（COLM 2024 / ICLR workshop）
- CoALA（TMLR）
- Wang et al. LLM Agent 综述（Frontiers of Computer Science，CCF-B）

若要破例，请点名。

---

## 参考文献

- Wei et al., 2022. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS 2022. https://proceedings.neurips.cc/paper/2022/hash/9d5609613524ecf4f15af0f7b31abca4-Abstract-Conference.html
- Yao et al., 2023a. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR 2023. https://iclr.cc/virtual/2023/oral/12647
- Wang et al., 2023. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023. https://iclr.cc/virtual/2023/poster/11718
- Schick et al., 2023. Toolformer: Language Models Can Teach Themselves to Use Tools. NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html
- Park et al., 2023. Generative Agents: Interactive Simulacra of Human Behavior. UIST 2023. https://dl.acm.org/doi/10.1145/3586183.3606763
- Shinn et al., 2023. Reflexion: Language Agents with Verbal Reinforcement Learning. NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html
- Madaan et al., 2023. Self-Refine: Iterative Refinement with Self-Feedback. NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html
- Yao et al., 2023b. Tree of Thoughts: Deliberate Problem Solving with Large Language Models. NeurIPS 2023. https://proceedings.neurips.cc/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract.html
- Shen et al., 2023. HuggingGPT: Solving AI Tasks with ChatGPT and its Friends in Hugging Face. NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/77c33e6a367922d003ff102ffb92b658-Abstract.html
- Li et al., 2023. CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society. NeurIPS 2023. https://neurips.cc/virtual/2023/poster/72905
- Zheng et al., 2023. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html
- Zhong et al., 2024. MemoryBank: Enhancing Large Language Models with Long-Term Memory. AAAI 2024. https://ojs.aaai.org/index.php/AAAI/article/view/29946
- Liu et al., 2024. AgentBench: Evaluating LLMs as Agents. ICLR 2024. https://iclr.cc/virtual/2024/poster/17388
- Zhou et al., 2024a. WebArena: A Realistic Web Environment for Building Autonomous Agents. ICLR 2024. https://iclr.cc/virtual/2024/poster/17826
- Jimenez et al., 2024. SWE-bench: Can Language Models Resolve Real-World GitHub Issues? ICLR 2024 Oral. https://iclr.cc/virtual/2024/oral/19757
- Hong et al., 2024. MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework. ICLR 2024. https://iclr.cc/virtual/2024/oral/19756
- Khattab et al., 2024. DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines. ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/f1cf02ce09757f57c3b93c0db83181e0-Abstract-Conference.html
- Gou et al., 2024. CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing. ICLR 2024. https://iclr.cc/virtual/2024/poster/18586
- Huang et al., 2024. Large Language Models Cannot Self-Correct Reasoning Yet. ICLR 2024. https://iclr.cc/virtual/2024/poster/18956
- Lightman et al., 2024. Let's Verify Step by Step. ICLR 2024. https://iclr.cc/virtual/2024/poster/17549
- Yang et al., 2024. Large Language Models as Optimizers. ICLR 2024. https://iclr.cc/virtual/2024/poster/19209
- Qin et al., 2024. ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs. ICLR 2024. https://iclr.cc/virtual/2024/poster/18267
- Du et al., 2024. Improving Factuality and Reasoning in Language Models through Multiagent Debate. ICML 2024. https://proceedings.mlr.press/v235/du24e.html
- Wang et al., 2024. Executable Code Actions Elicit Better LLM Agents (CodeAct). ICML 2024. https://proceedings.mlr.press/v235/wang24h.html
- Fernando et al., 2024. Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution. ICML 2024. https://proceedings.mlr.press/v235/fernando24a.html
- Zhou et al., 2024b. Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models. ICML 2024. https://proceedings.mlr.press/v235/zhou24r.html
- Qian et al., 2024. ChatDev: Communicative Agents for Software Development. ACL 2024. https://aclanthology.org/2024.acl-long.810/
- Maharana et al., 2024. Evaluating Very Long-Term Conversational Memory of LLM Agents. ACL 2024. https://aclanthology.org/2024.acl-long.747/
- Gutiérrez et al., 2024. HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models. NeurIPS 2024. https://neurips.cc/virtual/2024/poster/94043
- Yang et al., 2024. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. NeurIPS 2024. https://papers.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html
- Xie et al., 2024. OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments. NeurIPS 2024 Datasets and Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2024/file/5d413e48f84dc61244b6be550f1cd8f5-Paper-Datasets_and_Benchmarks_Track.pdf
- Cemri et al., 2025. Why Do Multi-Agent LLM Systems Fail? NeurIPS 2025 Datasets and Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2025/hash/b1041e52d3be19f0a9bc491657488e4a-Abstract-Datasets_and_Benchmarks_Track.html
- Yuksekgonul et al., 2025. Optimizing generative AI by backpropagating language model feedback. Nature 639, 609–616. https://www.nature.com/articles/s41586-025-08661-4
