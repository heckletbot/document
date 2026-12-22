# Agent 系统架构与工程实践文档

> 当前进度：第 1–3 章已完成正文；第 4–5 章仍为草稿骨架，后续逐章完成。全文维持在这一份文件内。

默认写作约定：

1. 文档对象是基于大语言模型的 Agent 系统，覆盖单智能体与多智能体（swarm）。
2. 「swam memory」按 **swarm memory** 理解：既覆盖单智能体长期记忆，也覆盖多智能体共享记忆。
3. 正文以 CCF-A 会议论文与公认顶刊（如 Nature）为主论据；未达该门槛的材料仅作背景，不作为主论据。

五章分工：

| 章 | 它管什么 | 边界 |
| --- | --- | --- |
| 1. Agent 系统概要 | 定义、LLM 与 Harness 的关系、四层架构与交互 | 各层机制放到后章 |
| 2. Agent Loop | 一次任务内的推理、工具执行与状态更新 | 跨轮次验收与系统级优化放到后章 |
| 3. Swarm Memory | 单智能体与多智能体如何记住、共享、检索 | 如何判定对错放到第 4 章 |
| 4. 外循环和验证器 | 一次试验失败后如何得到可信反馈 | 如何改提示词、工具、流程放到第 5 章 |
| 5. Hillclimbing | 如何用固定评测把系统一点点改好 | 单次任务求解放到第 2、4 章 |

```mermaid
flowchart TB
  O[1 系统概要<br/>定义、Harness 与四层架构]
  I[2 Agent Loop<br/>观察 → 思考 → 行动 → 再观察]
  M[3 Swarm and Memory<br/>单智能体记忆 + 多智能体共享状态]
  V[4 Outer Loop and Verifier<br/>试验 → 反馈 → 判定 → 再试]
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

CCF 级别以中国计算机学会《推荐国际学术会议和期刊目录（2026）》为准。正文按首次出现顺序用编号引用，如 [1]；完整条目集中列于文末参考文献。数字只写论文报告过的结果，并注明任务与模型。

---

## 1. Agent 系统概要

本章界定 Agent 系统的形式化定义，说明 Agent、LLM 与 Harness 的关系，并概述四层架构及其交互。第 2–5 章分别展开 Agent Loop、Swarm & Memory、Outer Loop & Verifier 与 Hillclimbing。

### 1.1 Agent 系统定义

#### Agent 的形式化定义与核心特征

不同于把输入直接映射为输出的单轮调用，基于大语言模型的 Agent 系统是面向目标 $`g`$、在外部环境中进行序贯决策的闭环系统 [1]。在时间步 $`t`$，系统依据截至上一步的交互上下文选择动作：

```math
c_t = (o_0, \hat{a}_1, o_1, \ldots, \hat{a}_{t-1}, o_{t-1}), \qquad \hat{a}_t \sim \pi_\theta(\cdot \mid c_t, g).
```

ReAct 将动作空间扩展为 $`\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}`$，其中 $`\mathcal{L}`$ 为自然语言空间 [1]。属于 $`\mathcal{L}`$ 的内部动作只更新上下文，不改变环境；属于 $`\mathcal{A}`$ 的外部动作作用于知识库、API、代码库或操作系统，并换回观察 $`o_t`$。上下文更新为：

```math
c_{t+1} =
\begin{cases}
(c_t, \hat{a}_t), & \hat{a}_t \in \mathcal{L}, \\
(c_t, \hat{a}_t, o_t), & \hat{a}_t \in \mathcal{A}.
\end{cases}
```

据此，Agent 系统有四项核心特征：

1. **目标条件化**：每一步决策都相对于任务目标 $`g`$，而不是无目标的文本续写。
2. **闭环交互**：推理、行动与观察交错进行。纯思维链停留在文本内部，缺少环境接地，错误会沿推理链传播 [1]。
3. **动态控制流**：下一步做什么由策略根据当前观察决定，而不是由预先写死的工作流图决定。
4. **外部状态**：单次模型调用本身不保存跨步状态。长程一致性依赖上下文之外的记忆与环境状态 [2]。

在 HotpotQA 与 FEVER 上，推理与外部检索交错抑制了纯思维链的幻觉与错误传播；在 ALFWorld 与 WebShop 上，该范式以少量上下文示例分别超过模仿学习与强化学习基线 34% 与 10% 的绝对成功率 [1]。

#### Agent、LLM、Harness 之间的关系

三者不是同一对象。

- **LLM** 是条件生成器，也是策略 $`\pi_\theta`$ 的载体。给定已经组装好的上下文，它提出推理文本或动作。HuggingGPT 把 LLM 刻画为控制器，负责任务规划、模型选择、执行编排与响应生成 [3]。Toolformer 从模型侧说明，工具使用的关键是决定何时调用、调用哪个接口、传入什么参数，以及如何把返回结果写入后续生成 [4]。LLM 本身不执行工具，也不持久保存环境状态。
- **Harness** 是包裹 LLM 的运行时。它组装上下文、暴露动作接口、执行工具、格式化观察、读写记忆，并执行步数与终止约束。SWE-agent 把语言模型与计算机之间的这一接口称为 Agent-Computer Interface（ACI）：在固定底层模型时，命令是否简洁、反馈是否短而有信息、是否拦截非法编辑，都会改变任务成功率 [5]。在 SWE-bench 上，配备定制 ACI 的 SWE-agent 以 GPT-4 Turbo 达到 12.47% 的 pass@1 [5]。本文用 Harness 统称这一运行时；ACI 是其中面向环境的接口部分。上述论文并未使用 Harness 一词，该词是本文对运行时层的称呼。
- **Agent** 是 LLM 与 Harness 组成、并置于环境中追求目标 $`g`$ 的闭环系统。LLM 负责提出，Harness 负责落地并回收观察，环境负责返回事实。

三者的关系可以写成：

```math
\mathrm{Agent} = (\pi_\theta, \mathcal{H}), \qquad o_t = \mathcal{E}\bigl(s_t, \mathcal{H}(\hat{a}_t)\bigr).
```

其中 $`\mathcal{H}`$ 表示 Harness，$`\mathcal{E}`$ 表示环境，$`s_t`$ 表示环境状态。没有 Harness，LLM 只是单轮生成器；没有 LLM，Harness 只是固定编排的执行器。

#### Agent 系统的能力边界与基本组成

能力来自闭环，而不来自单次生成。系统能够完成需要多步检索、工具调用或环境操作的任务，前提是 Harness 能把动作变成环境可执行的操作，并把观察写回上下文。

边界同样清楚：

- 上下文窗口不能替代长期记忆。轨迹变长后，原始观察会挤占有效上下文 [6]。
- 模型对自己是否完成任务的判断不可靠。缺少外部反馈时，内在自我纠错在推理任务上难以奏效，有时还会使结果变差 [7]。
- 交互环境中的主要失败往往是步数耗尽后的重复动作，而不是单轮文本不够流畅。AgentBench 在 8 类环境中把这类失败记为任务轮次超限，且超过 90% 的此类轨迹在最后 10 轮出现高度重复 [6]。
- 系统能力受工具接口、可观察状态和验证信号约束。接口设计本身就能改变固定模型的任务表现 [5]。

基本组成包括：任务目标与规范；LLM；Harness（循环、上下文组装与 ACI）；工具与环境；记忆；验证器；以及用于跨任务改进的离线评测。单智能体是最小组成。当任务需要角色隔离或共享状态时，再扩展为 Swarm [8]。

### 1.2 Agent 系统分层架构

四层按时间尺度划分。Agent Loop 处理单次任务内的下一步，Swarm & Memory 处理跨步与跨角色的状态，Outer Loop & Verifier 处理一次尝试是否成立，Hillclimbing 处理系统本身是否变好。

| 层次 | 核心职责 | 解决的问题 |
| --- | --- | --- |
| Agent Loop | 推理、决策与行动 | 如何自主完成任务 |
| Swarm & Memory | 多智能体协作与知识管理 | 如何扩展任务处理能力与积累经验 |
| Outer Loop & Verifier | 实验执行、结果验证与反馈 | 如何通过多轮尝试获得更优结果 |
| Hillclimbing | 系统评估与持续优化 | 如何持续提升 Agent 系统自身能力 |

**Agent Loop** 在推理、行动与观察之间推进，直到终止或预算耗尽 [1]。动作接口属于 Harness，机制见第 2 章。

**Swarm & Memory** 保存跨步状态。单智能体记忆把观察写入外部存储并按需检索 [2]；多智能体则通过结构化产物与共享消息协作 [8]。机制见第 3 章。

**Outer Loop & Verifier** 在一次尝试结束后判定通过、修补或重试。Reflexion 把评估结果写成语言反思并写入情景记忆 [9]；验证应尽量依据工具与执行结果 [10]，因为缺少外部反馈的自我纠错并不可靠 [7]。机制见第 4 章。

**Hillclimbing** 在固定评测上改进系统本身，例如按指标编译提示流水线 [11]，或把文本反馈回传到提示与工具说明 [12]。机制见第 5 章。

### 1.3 各层之间的交互关系

#### 控制流、数据流与反馈机制

控制流自上而下启动，自下而上返回。外循环启动一次尝试；Agent Loop 逐步决定思考、调用工具或终止；需要协作时，Swarm 把子任务分给不同角色。验证器不替代循环内的逐步决策，只在尝试结束后给出通过或失败。

数据流有三类：

- **循环内**：Harness 把目标、检索到的记忆和最近观察组装成 $`c_t`$，LLM 输出 $`\hat{a}_t`$，环境返回 $`o_t`$。
- **跨角色**：共享记忆传递已确认的中间产物，而不是把全部私有轨迹互相倾倒 [8]。
- **跨尝试**：验证反馈写入记忆，供下一轮循环读取 [9]。

反馈分两级。循环内反馈是环境观察，用于决定下一步。循环外反馈是验证结果，用于决定接受、修补或重试。Hillclimbing 读取的是多次任务上的汇总指标，而不是单条轨迹。

```mermaid
flowchart TB
  G[任务目标 g] --> OL[Outer Loop]
  OL -->|启动一次尝试| AL[Agent Loop]
  AL -->|组装上下文| LLM[LLM 策略]
  LLM -->|动作| H[Harness]
  H -->|执行| E[环境]
  E -->|观察| H
  H -->|写回上下文| AL
  AL <-->|检索 / 写入| MEM[Swarm and Memory]
  AL -->|候选产物| V[Verifier]
  V -->|通过| OUT[交付]
  V -->|失败反馈| MEM
  V -->|修补或重试| OL
  OUT --> HC[Hillclimbing]
  HC -->|更新提示、接口、记忆与验证策略| H
  HC -->|更新验证策略| V
```

#### 单次任务执行、跨轮次迭代与跨任务演进的关系

三个时间尺度相互嵌套。

| 尺度 | 负责层次 | 一次推进改变什么 | 结束条件 |
| --- | --- | --- | --- |
| 单次任务执行 | Agent Loop，必要时加上 Swarm & Memory | 当前轨迹与环境状态 | 给出候选产物，或步数耗尽 |
| 跨轮次迭代 | Outer Loop & Verifier | 同一任务的下一次尝试及其反思 | 验证通过，或重试预算耗尽 |
| 跨任务演进 | Hillclimbing | 提示、接口、记忆策略、验证顺序或编排 | 固定评测上的指标不再稳定上升 |

单次执行失败，首先进入外循环，而不是直接改写系统。只有同类失败在固定评测上反复出现，才进入 Hillclimbing。Hillclimbing 改过的 Harness、记忆或验证器，会成为后续每一次单任务执行的固定条件。

---

## 2. Agent Loop（最小执行循环）

本章说明一次任务内部如何持续推理、执行工具并更新状态。跨轮次的验收与重试见第 4 章，跨任务的系统改进见第 5 章。

### 2.1 Agent Loop 的基本概念

Agent 持续进行模型推理、工具执行、环境反馈与状态更新的过程称为 Agent Loop。ReAct 把这一过程写成推理与行动的交错：每一步依据当前上下文和任务目标选择动作；属于语言空间的动作只更新上下文，属于工具空间的动作作用于环境并换回观察，直到给出结果或达到步数上限 [1]。

以 Coding Agent 为例，一个最小的 Agent Loop 可以提供四种基本操作。

- **Bash** 执行 Shell 命令，完成编译、测试和环境检查。
- **Read** 读取文件，获取源码、配置或日志。
- **Write** 创建文件或写入完整内容。
- **Edit** 局部修改已有文件。

模型根据任务目标和每次操作的结果决定下一步动作，直至任务完成或满足终止条件。SWE-agent 把连接模型与计算机的这一接口称为 Agent-Computer Interface（ACI）。它建立在 Linux shell 之上，把搜索、文件查看、区间编辑和常用命令组织成少量紧凑动作，并要求观察简短且信息密度高；在 SWE-bench 完整测试集（2,294 题）上，定制 ACI 配合 GPT-4 Turbo 达到 12.47% 的 pass@1 [5]。CodeAct 则把外部动作写成可执行代码，使单轮动作可以组合多个工具、编写控制流，并依据执行输出与报错继续修改。在 API-Bank 与包含 82 个多工具复合任务的 M3ToolEval 上，`gpt-4-1106-preview` 较次优的文本动作格式取得 20.7 个百分点的绝对成功率提升，达到 74.4%，平均交互轮次同时减少 2.1 轮 [13]。

循环停止时，任务仍可能没有完成。AgentBench 在 8 类交互环境中把步数耗尽记为任务轮次超限，且这是评测模型最主要的失败原因；超过 90% 的此类轨迹在最后 10 轮出现高度重复 [6]。

### 2.2 Harness（Agent 运行时框架）

Harness 负责驱动 Agent Loop。它维护当前会话的状态，协调模型 API、工具和记忆之间的信息传递。本文用 Harness 统称这一运行时；SWE-agent 的 ACI 是其中面向环境的接口部分。上述论文并未使用 Harness 一词 [5]。

- **Model API** 接收本轮上下文，返回工具调用请求或最终答复。HuggingGPT 把大语言模型写成控制器，由它负责任务规划、模型选择、执行编排与响应生成 [3]。Toolformer 从模型侧说明，工具使用的关键是决定何时调用、调用哪个接口、传入什么参数，以及如何把返回结果写入后续生成 [4]。模型本身不执行工具。
- **Tools** 执行具体操作。除了 Bash、Read 等本地工具，Harness 还可以把查询 GitHub PR、获取远端测试结果等外部 API 封装为工具。当候选接口达到上万时，不宜把全部文档写入上下文。ToolLLM 汇集 RapidAPI 上 16,464 个真实 API，并在进入决策前用检索器筛选候选子集；向微调后的 ToolLLaMA 只提供检索得到的 Top-5 API 时，通过率为 67.3%，高于直接提供真值 API 集合的 66.7% [14]。
- **Memory** 保存可跨会话复用的信息。Harness 可以在构建上下文时加载项目约定，也可以让模型通过工具按需检索和写入记忆。Generative Agents 按近因、重要性和相关性从记忆流中检索记录 [2]。

```mermaid
flowchart TD
    A["用户提交任务"] --> B["创建或恢复 Session"]
    B --> C["Harness 构建 Context"]
    M["Memory"] -->|按需检索| C
    C --> D["调用 Model API"]
    D --> E{"模型返回什么？"}
    E -->|工具调用请求| F["检查权限并执行工具"]
    F --> G["将工具调用和结果写入 Session"]
    G --> C
    G -.->|按需保存可复用信息| M
    E -->|最终答复| H["记录答复并结束本次任务"]
```

以运行测试为例，模型返回一条调用 Bash 的请求，参数为 `go test ./...`。Harness 在项目目录中执行命令，将退出码和报错信息写入 Session，并在下一次调用模型 API 时带上相关结果。模型据此决定修改代码、检查环境，还是结束任务。

### 2.3 Context、Session 与 Memory

三者的区别在于信息的使用范围、组织方式和保留时间。

| 概念 | 包含哪些信息 | 常见结构 | 保留多久 |
| --- | --- | --- | --- |
| Context（上下文） | 本轮推理所需的系统指令、工具定义、相关历史消息和检索结果 | 消息列表和工具定义，送入模型时编码为 Token 序列 | 每轮按需构建，容量受上下文窗口限制，通常不按天设置 |
| Session（会话） | 用户输入、模型回复、工具调用及结果、任务进度 | 以 Session ID 关联的消息或事件序列，可保存为 JSONL 文件或数据库记录 | 可随会话结束释放，也可持久化，例如最后一次活动后保留 30 天 |
| Memory（长期记忆） | 用户偏好、项目约定、技术决策和可复用经验 | Markdown 文件或带有内容、来源、更新时间等字段的记录，可建立向量索引 | 可跨会话长期保留，直到更新、过期或删除 |

例如，一份完整的测试日志可以保存在 Session 中，本轮 Context 只选取失败用例和相关报错。排查后确认的项目测试命令则可以写入 Memory，供以后的任务复用。

这一区分也对应已有实验结果。AgentBench 把上下文超限单列为失败类型，说明不断追加的原始观察会超出上下文窗口 [6]。SeCom 在 LOCOMO 与 Long-MT-Bench+ 上优于按单轮、整段会话以及若干摘要方法构造的记忆基线，说明记忆单元的粒度会同时影响检索和回答 [15]。MemoryBank 把长期记忆分成对话原文、事件摘要和用户画像，并用稠密检索与受遗忘曲线启发的更新来维护 [16]。

### 2.4 Agent Loop 的外围增强能力

随着任务轮数增加，Harness 需要处理长时间等待、上下文增长、工具执行权限和任务分工等问题。下面五种能力分别作用于循环的不同环节。

**Streaming（流式输出）** 调用模型 API 时，Harness 可以逐段接收响应，实时展示生成的文本和工具调用进度。一次工具调用的参数可能分多次到达，Harness 收齐并校验参数后再执行工具。

**Compaction（上下文压缩）** 当会话历史接近上下文窗口上限时，Harness 可以将早期记录压缩为摘要，保留任务目标、关键约束、已修改的文件和待解决的问题。后续调用使用摘要和近期消息，需要核对细节时再读取原始文件或日志。SWE-agent 的上下文管理从完整交互记录中选出下一轮实际输入 [5]。LongLLMLingua 针对长提示做与问题相关的压缩：在 NaturalQuestions 上，它以约 4 倍更少的 token，将 GPT-3.5-Turbo 的表现最多提升 21.4% [17]。

**Prompt Caching（提示词缓存）** 相邻两轮模型请求通常包含相同的系统指令、工具定义和历史消息。推理服务命中相同的输入前缀时，可以复用对应的 KV Cache，减少重复的 Prefill 计算。KVFlow 在多智能体工作流上进一步按即将执行的 Agent 管理这些前缀缓存；相对带分层 radix cache 的 SGLang，它在单条长提示工作流上最高加速 1.83 倍，在大量并发工作流上最高加速 2.19 倍 [18]。

以一份 20,000 Token 的测试日志为例，两种优化的效果有所不同。下表中的 Token 数是示意，用来区分两种机制改动的对象，不是某一篇论文的实验结果。

| 机制 | 对本轮模型输入的影响 | 主要收益 |
| --- | --- | --- |
| Compaction | 用 500 Token 的摘要替换原日志 | 腾出约 19,500 Token 的上下文空间 |
| Prompt Caching | 保留完整日志，命中的前缀仍占用上下文窗口 | 减少命中部分的重复计算 |

两者可以配合使用。压缩会改写部分历史消息，因此下一次请求可能只能复用改写位置之前的前缀。

**Sandbox（沙箱）** Sandbox 为工具提供受限制的执行环境，控制工具可以访问的文件、网络和系统资源。例如，Agent 可以在项目目录中修改代码和运行测试，同时限制测试进程读取项目以外的敏感文件。OSWorld 用虚拟机提供可重置的隔离计算机环境，避免任务执行不可逆地改动宿主机 [19]。SWE-agent 在 Docker 容器中执行命令，以保证运行可复现和安全 [5]。权限检查属于同一层：AgentDojo 表明，外部工具返回的数据可能挟持 Agent 去执行并非用户意图的操作；其简单工具过滤防御把攻击成功率降到 7.5% [20]。

**Subagent（子智能体）** 主 Agent 可以将相对独立的任务委派给子 Agent。例如，主 Agent 负责修复 Session ID 解析逻辑，子 Agent 同时检查其他模块是否存在类似问题，最后返回涉及的文件和检查结论。

每个子 Agent 都可以在独立的上下文中运行自己的 Agent Loop。Chain of Agents 让多个 worker 各自处理一段较短上下文，再由 manager 汇总；在问答、摘要和代码补全上，相对 RAG、全上下文和其他多智能体基线最高提升约 10% [21]。HuggingGPT 则由控制器把子任务分派给不同模型执行 [3]。多个 Agent 如何分工、传递结果和共享记忆，将在下一章展开。

---

## 3. Swarm Memory

本章展开第 1 章中的 Swarm & Memory。它覆盖单智能体的长期记忆，以及多智能体之间的共享状态与通信记忆。第 2 章已经区分 Context、Session 与 Memory；本章说明记忆如何写入、检索、综合、遗忘和共享。一次结果是否通过，放到第 4 章。

### 3.1 上下文、工作记忆与长期记忆

上下文窗口只容纳本轮推理需要的材料。轨迹变长后，原始观察会挤占窗口，模型也更容易丢掉早期约束 [6]。工作记忆保存当前角色正在使用的目标、草稿和局部观察，随这一轮任务推进而变化。长期记忆保存在上下文之外，供后续步骤和后续会话检索。

Generative Agents 说明了这种分工。把一名角色的全部经历摘要进有限窗口，回答会变得空泛；按当前情境从记忆流中取出相关记录，回答才具体 [2]。因此，长期记忆的职责是保存完整经历，并在需要时只把相关部分送回上下文。

### 3.2 单智能体记忆：写入、检索、反思与遗忘

单智能体记忆至少包含四类操作。

**写入。** Generative Agents 把记忆流定义为一组记忆对象，每个对象包含自然语言描述、创建时间和最近访问时间。最基本的记录是观察，也就是角色直接感知到的事件 [2]。

**检索。** 检索函数以当前情境为输入，返回一部分记忆供模型使用。分数由近因、重要性和相关性加权得到，三项先经最小–最大归一化到 $`[0,1]`$：

```math
\mathrm{score} = \alpha_{\mathrm{recency}}\cdot\mathrm{recency} + \alpha_{\mathrm{importance}}\cdot\mathrm{importance} + \alpha_{\mathrm{relevance}}\cdot\mathrm{relevance}.
```

论文实现中三个权重都取 1。近因按距离上次访问的游戏小时数指数衰减，衰减因子为 0.995；重要性由模型在写入时给出 1 到 10 的评分；相关性是查询与记忆嵌入的相似度。排在前面、且能放入上下文窗口的记忆进入提示 [2]。

**反思。** 只有原始观察时，角色难以从经历中归纳出更高层的判断。反思是写回记忆流的抽象结论。当最近事件的重要性分数之和超过阈值 150 时触发，实际运行中大约每天两到三次。生成时，模型根据最近 100 条记录提出问题，再检索相关记忆并综合成带引用的陈述 [2]。

**遗忘。** MemoryBank 用受艾宾浩斯遗忘曲线启发的更新来保留或丢弃记录。保留率写为：

```math
R = e^{-t/S},
```

其中 $`R`$ 是保留比例，$`t`$ 是经过的时间，$`S`$ 是记忆强度，首次写入时为 1。一条记忆被再次召回时，$`S`$ 增加 1，$`t`$ 重置为 0，因而更不容易被遗忘 [16]。论文也说明，这是简化模型，真实遗忘过程更复杂。

记忆单元的粒度会影响后续检索。SeCom 在 LOCOMO 与 Long-MT-Bench+ 上优于按单轮、整段会话以及若干摘要方法构造的记忆基线 [15]。

### 3.3 结构化记忆与多跳检索

长期记忆不宜只有一种形态。MemoryBank 同时保存带时间戳的对话原文、事件摘要和用户画像，并用稠密检索按当前对话取回相关记录 [16]。摘要便于跨会话复用，原文便于核对细节，画像保存可复用的偏好。

当答案依赖多段材料之间的联系时，单次向量检索容易只取回其中一段。HippoRAG 用语言模型把语料写成知识图谱，再以查询中的实体为种子运行 Personalized PageRank，在一次检索中完成多跳查找 [22]。在 2WikiMultiHopQA 上，取前 5 条结果时，全部支撑段落都被找回的比例 AR@5 为 75.7%，ColBERTv2 为 37.1% [22]。论文正文的在线检索对比使用 GPT-3.5 Turbo 和 1,000 条查询：相对 IRCoT，HippoRAG 的费用低 10–30 倍，时延低 6–13 倍 [22]。摘要中的费用表述是便宜 10–20 倍；正文附录给出的区间是 10–30 倍。离线建图的费用高于普通检索，这部分不计入上述在线对比。长期记忆是否真的被用上，还要用跨会话的长程对话来检验，见 3.7 [23]。

### 3.4 Swarm：角色、私有状态与共享记忆

多智能体协作首先要规定谁做什么，以及什么可以离开私有上下文。

CAMEL 用角色扮演组织协作：人类给出想法和角色后，任务说明角色把想法写成具体任务，AI 用户负责提出步骤，AI 助手负责执行。对话开始前写入角色提示，之后双方自动往返，直到用户角色判定任务完成 [24]。

MetaGPT 把标准化流程写进角色分工。产品经理、架构师、项目经理、工程师和测试工程师通过结构化文档交接，例如需求说明、接口定义和任务列表。消息发布到共享消息池，角色只订阅与自己职责相关的消息。论文指出，把语言模型简单串起来会造成级联幻觉；结构化中间产物用于核对中间结果 [8]。在 HumanEval 与 MBPP 上，MetaGPT 的 Pass@1 分别为 85.9% 与 87.7% [8]。

ChatDev 用对话链把软件开发分成设计、编码和测试。每个子任务由一名指导者和一名助手多轮对话，直到形成可交给下一阶段的文本或代码。沟通去幻觉要求助手在正式回复前先向指导者追问细节。在其软件开发评测中，完整系统的 Quality 为 0.3953；去掉沟通去幻觉后降为 0.3094 [25]。

多智能体辩论让多个模型实例先独立作答，再根据他人的回答和推理过程修正自己的答案。在 ChatGPT、3 个辩论者和 2 轮辩论的设置下，GSM8K 准确率为 85.0%，单模型直接作答为 77.0% [26]。辩论交换的是当前题目上的答案与理由，属于协作过程中的临时共享，不自动成为长期记忆。

据此，swarm memory 分成三层：

| 层 | 内容 | 例子 |
| --- | --- | --- |
| 私有工作记忆 | 当前角色的目标、草稿、局部观察 | 工程师 Agent 的代码上下文 |
| 共享任务记忆 | 已确认的需求、接口、中间产物、未决问题 | MetaGPT 的结构化文档与消息池 |
| 组织记忆 | 跨任务可复用的规范、失败案例、验收标准 | 流程约定、测试清单、历史反思 |

第 2 章中的子 Agent 在独立上下文里运行自己的循环，结束时把涉及的文件和检查结论交回主 Agent。这些结论进入共享任务记忆后，其他角色才能继续使用。

### 3.5 共享记忆的一致性

共享记忆要能回答三个问题：这条记录从哪里来，现在是否仍然有效，和其他记录冲突时以哪一条为准。

写入共享层的记录应带有来源角色、写入时间和所依据的产物。未经确认的草稿留在私有工作记忆中。后写入的记录若修改了已有约定，应保留旧记录并标明替代关系，避免其他角色继续读取已经失效的接口或结论。角色发现共享记录与当前观察不一致时，先把冲突写回共享层，再继续执行。

这些要求对应协作失败的形态。MetaGPT 用结构化文档减少自由对话中的信息走样 [8]；ChatDev 要求在信息不足时先追问 [25]。二者都把对方是否拿到完成任务所需的信息，当作协作能否继续的条件。

### 3.6 失败模式

MAST 分析了 7 个多智能体框架的 1,642 条轨迹，失败率为 41%–86.7%。论文同时说明，这些系统跑在不同基准上，失败率不能直接横向比较 [27]。三类失败中，系统设计问题占 44.2%，智能体间失配占 32.3%，任务验证占 23.5%。与记忆和通信直接相关的模式包括：

| 失败模式 | 占比 | 对记忆设计的含义 |
| --- | --- | --- |
| 步骤重复 | 15.7% | 已完成步骤没有被后续角色读到 |
| 推理与行动不一致 | 13.2% | 共享记录与实际执行结果脱节 |
| 不知道终止条件 | 12.4% | 完成标准没有写入共享任务记忆 |
| 对话历史丢失 | 2.8% | 跨角色上下文没有被保存 |
| 扣留信息 | 0.8% | 关键约束没有进入共享层 |
| 验证缺失或不完整 | 8.2% | 未核对的草稿被当成已确认结果 |

历史丢失和信息扣留的占比不高，但论文指出，不知道终止条件和扣留信息几乎只出现在失败轨迹中 [27]。共享记忆因此要保存完成标准、关键约束和已确认产物，并让相关角色能够读到。

### 3.7 记忆评测

记忆模块要用长程任务验收。LoCoMo 的对话平均约 600 轮、16K token，最多跨越 32 个会话，评测包括问答、事件摘要和多模态对话 [23]。论文报告，长上下文模型与 RAG 能使问答表现提升 22%–66%，但仍比人类低 56%；在时间推理上低 73% [23]。把会话存成观察后再检索，比直接放入原始对话更有效；会话摘要的召回率可以很高，回答却不一定更好，因为摘要会丢掉细节 [23]。

因此，记忆评测至少看三件事：能否根据长程对话答对问题，能否总结事件，以及回答是否依据对话中的事实。检索命中只说明材料被取回。最终任务是否成功，仍要结合第 4 章的验证结果判断。

---

## 4. 外循环和验证器

### 本章要回答的问题

1. Agent Loop 跑完一次之后，系统如何知道该停、该改、还是该重来？
2. 验证器可以是哪些东西：测试、工具、过程标签、模型裁判、多智能体辩论？
3. 为什么「让模型自己再看一遍」不够？
4. 外循环的反馈如何写回记忆，供下一轮使用？

### 建议写入的核心论点

**论点 1. 外循环处理的是一次完整试验。**

Agent Loop 在一次尝试内部交错思考与行动。外循环则是：提出方案 → 执行 → 验证 → 根据反馈决定接受、修补或重试。Reflexion 把这一层写成 Actor、Evaluator、Self-Reflection：评估器给出标量或语言反馈，反思模型把稀疏成败信号变成可执行的文字教训，写入情景记忆，供后续试验使用 [9]。论文报告其在 HumanEval 上 pass@1 达到 91%。

Self-Refine 用同一模型完成生成、反馈和改写，在对话、代码、数学等 7 类任务上平均约有 20% 的绝对提升 [28]。它适合作为外循环的最简形态，反馈仍来自模型自身。

**论点 2. 验证器应尽量接触外部事实，把模型自信当作辅助信号。**

CRITIC 模仿人类查证：先给出初稿，再调用搜索引擎、代码解释器等工具核对，然后按「验证 → 纠正 → 再验证」迭代 [10]。这对问答幻觉、程序错误和有害内容都适用。

Huang 等人指出：在没有外部反馈的 **intrinsic self-correction** 设定下，模型难以纠正自己的推理，有时改完更差 [7]。先前看起来有效的自我纠错，往往依赖了 oracle 标签。因此本章的设计原则应写成：

> 外循环可以让模型起草和改写，但「是否通过」要尽量交给测试、执行结果、检索证据、过程检查或独立裁判。

**论点 3. 验证器有粒度：最终结果与中间步骤要分开检查。**

Lightman 等人比较了结果监督与过程监督。在 MATH 上，过程监督训练的奖励模型解题率 78.2%，结果监督为 72.4%；并发布 80 万条步骤级标签 PRM800K [29]。对 Agent 而言，这意味着验证器既要看最终答案，也要能指出哪一步工具用错、哪条约束被破坏、哪次观察被忽略。

Self-Consistency 则提供另一种廉价验证：采样多条推理路径，对最终答案表决 [30]。它能降低单条贪心轨迹的偶然错误，适合作为外循环的候选生成器，再交给更硬的验证器。

**论点 4. 模型裁判可用，同时必须处理其偏差；高风险验收优先交给可执行检查。**

Zheng 等人表明，强模型裁判与人类偏好有较高一致性，GPT-4 在 MT-Bench 非平局设定下与人类一致率约 85%，人类之间约 81% [31]。同时存在位置偏差、冗长偏差和自我偏好，且推理能力有限。因此：开放式质量可以用裁判；代码是否通过、网页任务是否完成、数字是否算对，应优先用可执行检查。

多智能体辩论 [26]可以看作分布式验证：每个 Agent 既审查他人答案，也修正自己的答案。它适合事实性与推理题，仍需防止群体附和。

### 建议的章节结构

1. Agent Loop 与外循环的边界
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

- Reflexion：语言反馈比单一标量奖励更利于后续试验 [9]。
- CRITIC：外部工具反馈是持续改进的关键 [10]。
- [7]：推理任务上，内在自我纠错并不可靠。
- [29]：逐步验证能找出「答案碰巧对、过程已错」的情况。
- LLM-as-a-Judge：可扩展，但要处理偏差 [31]。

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

外循环让同一个系统把一道题做对；Hillclimbing 让系统本身在一类题上变得更稳。AgentBench、WebArena 这类交互评测提供了可重复的任务与成功标准 [6], [32]。没有固定夹具，分数变化无法归因。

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

DSPy 把流水线写成声明式模块，再用编译器按指标收集示范、优化提示或微调 [11]。先把「要做什么」和「怎么提示」分开，优化才有稳定接口。论文报告，编译后的流水线可以超过开箱 few-shot，甚至超过专家手写示范。

OPRO 把优化问题写成自然语言，把历史方案及其分数放进元提示，让模型提出新方案；在提示词优化上，GSM8K 最高可比人工提示提升 8%，部分 BBH 任务提升最高约 50% [33]。

Promptbreeder 同时进化任务提示和「如何改任务提示」的变异提示，属于自指改进 [34]。连「怎么改系统」本身也可以成为优化对象，适应度函数必须外置，并由外部评测判定是否保留。

**论点 3. 语言反馈可以当作文本梯度，在复合系统里回传。**

TextGrad 把 LLM 批评反向传播到提示、代码、分子或治疗计划等变量，用于优化复合 AI 系统，并在 Nature 发表 [12]。对 Agent 文档而言，可把它写成：验证器给出的文本批评，不仅可以改这一次答案，还可以改工具说明、角色职责和验收提示。回传之后仍要回到固定评测，确认整体指标上升。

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

- DSPy：指标驱动的编译，可以把专家从手写提示链里解放出来 [11]。
- OPRO：历史分数本身就是优化上下文 [33]。
- Promptbreeder：改进「如何改进」时，仍需外部适应度 [34]。
- TextGrad：文本反馈可以优化复合系统的多个部件 [12]。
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

- [x] 已按新提纲重写 1.1–1.3（系统定义、四层架构、层间交互）；引用改为编号，公式改为可渲染写法

### 2. Agent Loop（已完成）

- [x] 已按新提纲重写 2.1–2.4（基本循环、Harness、Context/Session/Memory、外围增强）

### 3. Swarm Memory（已完成）

- [x] 已按草稿骨架写成正文：单智能体记忆、结构化检索、共享记忆、失败模式与评测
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

[1] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao, "ReAct: Synergizing Reasoning and Acting in Language Models," in Proc. ICLR, 2023. https://iclr.cc/virtual/2023/oral/12647

[2] J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S. Bernstein, "Generative Agents: Interactive Simulacra of Human Behavior," in Proc. UIST, 2023. https://dl.acm.org/doi/10.1145/3586183.3606763

[3] Y. Shen, K. Song, X. Tan, D. Li, W. Lu, and Y. Zhuang, "HuggingGPT: Solving AI Tasks with ChatGPT and its Friends in Hugging Face," in Proc. NeurIPS, 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/77c33e6a367922d003ff102ffb92b658-Abstract.html

[4] T. Schick, J. Dwivedi-Yu, R. Dessì, R. Raileanu, M. Lomeli, E. Hambro, L. Zettlemoyer, N. Cancedda, and T. Scialom, "Toolformer: Language Models Can Teach Themselves to Use Tools," in Proc. NeurIPS, 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html

[5] J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press, "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering," in Proc. NeurIPS, 2024. https://papers.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html

[6] X. Liu, H. Yu, H. Zhang, Y. Xu, X. Lei, H. Lai, Y. Gu, H. Ding, K. Men, K. Yang, S. Zhang, X. Deng, A. Zeng, Z. Du, C. Zhang, S. Shen, T. Zhang, Y. Su, H. Sun, M. Huang, Y. Dong, and J. Tang, "AgentBench: Evaluating LLMs as Agents," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/17388

[7] J. Huang, X. Chen, S. Mishra, H. S. Zheng, A. W. Yu, X. Song, and D. Zhou, "Large Language Models Cannot Self-Correct Reasoning Yet," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/18956

[8] S. Hong, M. Zhuge, J. Chen, X. Zheng, Y. Cheng, J. Wang, C. Zhang, Z. Wang, S. K. S. Yau, Z. Lin, L. Zhou, C. Ran, L. Xiao, C. Wu, and J. Schmidhuber, "MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/oral/19756

[9] N. Shinn, F. Cassano, A. Gopinath, K. Narasimhan, and S. Yao, "Reflexion: Language Agents with Verbal Reinforcement Learning," in Proc. NeurIPS, 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html

[10] Z. Gou, Z. Shao, Y. Gong, Y. Shen, Y. Yang, N. Duan, and W. Chen, "CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/18586

[11] O. Khattab, A. Singhvi, P. Maheshwari, Z. Zhang, K. Santhanam, S. Vardhamanan, S. Haq, A. Sharma, T. T. Joshi, H. Moazam, H. Miller, M. Zaharia, and C. Potts, "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines," in Proc. ICLR, 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/f1cf02ce09757f57c3b93c0db83181e0-Abstract-Conference.html

[12] M. Yuksekgonul, F. Bianchi, J. Boen, S. Liu, P. Lu, Z. Huang, C. Guestrin, and J. Zou, "Optimizing generative AI by backpropagating language model feedback," Nature, vol. 639, pp. 609–616, 2025. https://www.nature.com/articles/s41586-025-08661-4

[13] X. Wang, Y. Chen, L. Yuan, Y. Zhang, Y. Li, H. Peng, and H. Ji, "Executable Code Actions Elicit Better LLM Agents," in Proc. ICML, 2024. https://proceedings.mlr.press/v235/wang24h.html

[14] Y. Qin, S. Liang, Y. Ye, K. Zhu, L. Yan, Y. Lu, Y. Lin, X. Cong, X. Tang, B. Qian, S. Zhao, L. Hong, R. Tian, R. Xie, J. Zhou, M. Gerstein, D. Li, Z. Liu, and M. Sun, "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/18267

[15] Z. Pan, Q. Wu, H. Jiang, X. Luo, H. Cheng, D. Li, Y. Yang, C.-Y. Lin, H. V. Zhao, L. Qiu, and J. Gao, "SeCom: On Memory Construction and Retrieval for Personalized Conversational Agents," in Proc. ICLR, 2025. https://proceedings.iclr.cc/paper_files/paper/2025/hash/e56f394bbd4f0ec81393d767caa5a31b-Abstract-Conference.html

[16] W. Zhong, L. Guo, Q. Gao, H. Ye, and Y. Wang, "MemoryBank: Enhancing Large Language Models with Long-Term Memory," in Proc. AAAI, 2024. https://ojs.aaai.org/index.php/AAAI/article/view/29946

[17] H. Jiang, Q. Wu, X. Luo, D. Li, C.-Y. Lin, Y. Yang, and L. Qiu, "LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression," in Proc. ACL, pp. 1658–1677, 2024. https://aclanthology.org/2024.acl-long.91/

[18] Z. Pan, A. Patel, Y. Shen, Z. Hu, Y. Guan, W.-L. Li, L. Qin, Y. Wang, and Y. Ding, "KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows," in Proc. NeurIPS, 2025. https://proceedings.neurips.cc/paper_files/paper/2025/hash/b7971d31a7d5eb0f1eed2f8f6f368195-Abstract-Conference.html

[19] T. Xie, D. Zhang, J. Chen, X. Li, S. Zhao, R. Cao, T. J. Hua, Z. Cheng, D. Shin, F. Lei, Y. Liu, Y. Xu, S. Zhou, S. Savarese, C. Xiong, V. Zhong, and T. Yu, "OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments," in Proc. NeurIPS Datasets and Benchmarks, 2024. https://papers.nips.cc/paper_files/paper/2024/hash/5d413e48f84dc61244b6be550f1cd8f5-Abstract-Datasets_and_Benchmarks_Track.html

[20] E. Debenedetti, J. Zhang, M. Balunovic, L. Beurer-Kellner, M. Fischer, and F. Tramèr, "AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents," in Proc. NeurIPS Datasets and Benchmarks, 2024. https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html

[21] Y. Zhang, R. Sun, Y. Chen, T. Pfister, R. Zhang, and S. Ö. Arık, "Chain of Agents: Large Language Models Collaborating on Long-Context Tasks," in Proc. NeurIPS, 2024. https://proceedings.neurips.cc/paper_files/paper/2024/hash/ee71a4b14ec26710b39ee6be113d7750-Abstract-Conference.html

[22] B. Jiménez Gutiérrez, Y. Shu, Y. Gu, M. Yasunaga, and Y. Su, "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models," in Proc. NeurIPS, 2024. https://neurips.cc/virtual/2024/poster/94043

[23] A. Maharana, D.-H. Lee, S. Tulyakov, M. Bansal, F. Barbieri, and Y. Fang, "Evaluating Very Long-Term Conversational Memory of LLM Agents," in Proc. ACL, 2024. https://aclanthology.org/2024.acl-long.747/

[24] G. Li, H. A. A. K. Hammoud, H. Itani, D. Khizbullin, and B. Ghanem, "CAMEL: Communicative Agents for \"Mind\" Exploration of Large Language Model Society," in Proc. NeurIPS, 2023. https://neurips.cc/virtual/2023/poster/72905

[25] C. Qian, W. Liu, H. Liu, N. Chen, Y. Dang, J. Li, C. Yang, W. Chen, Y. Su, X. Cong, J. Xu, D. Li, Z. Liu, and M. Sun, "ChatDev: Communicative Agents for Software Development," in Proc. ACL, 2024. https://aclanthology.org/2024.acl-long.810/

[26] Y. Du, S. Li, A. Torralba, J. B. Tenenbaum, and I. Mordatch, "Improving Factuality and Reasoning in Language Models through Multiagent Debate," in Proc. ICML, 2024. https://proceedings.mlr.press/v235/du24e.html

[27] M. Cemri, M. Z. Pan, S. Yang, L. A. Agrawal, B. Chopra, R. Tiwari, K. Keutzer, A. Parameswaran, D. Klein, K. Ramchandran, M. Zaharia, J. E. Gonzalez, and I. Stoica, "Why Do Multi-Agent LLM Systems Fail?," in Proc. NeurIPS Datasets and Benchmarks, 2025. https://proceedings.neurips.cc/paper_files/paper/2025/hash/b1041e52d3be19f0a9bc491657488e4a-Abstract-Datasets_and_Benchmarks_Track.html

[28] A. Madaan, N. Tandon, P. Gupta, S. Hallinan, L. Gao, S. Wiegreffe, U. Alon, N. Dziri, S. Prabhumoye, Y. Yang, S. Gupta, B. P. Majumder, K. Hermann, S. Welleck, A. Yazdanbakhsh, and P. Clark, "Self-Refine: Iterative Refinement with Self-Feedback," in Proc. NeurIPS, 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html

[29] H. Lightman, V. Kosaraju, Y. Burda, H. Edwards, B. Baker, T. Lee, J. Leike, J. Schulman, I. Sutskever, and K. Cobbe, "Let's Verify Step by Step," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/17549

[30] X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou, "Self-Consistency Improves Chain of Thought Reasoning in Language Models," in Proc. ICLR, 2023. https://iclr.cc/virtual/2023/poster/11718

[31] L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, Z. Lin, Z. Li, D. Li, E. P. Xing, H. Zhang, J. E. Gonzalez, and I. Stoica, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena," in Proc. NeurIPS Datasets and Benchmarks, 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html

[32] S. Zhou, F. F. Xu, H. Zhu, X. Zhou, R. Lo, A. Sridhar, X. Cheng, T. Ou, Y. Bisk, D. Fried, U. Alon, and G. Neubig, "WebArena: A Realistic Web Environment for Building Autonomous Agents," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/17826

[33] C. Yang, X. Wang, Y. Lu, H. Liu, Q. V. Le, D. Zhou, and X. Chen, "Large Language Models as Optimizers," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/19209

[34] C. Fernando, D. Banarse, H. Michalewski, S. Osindero, and T. Rocktäschel, "Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution," in Proc. ICML, 2024. https://proceedings.mlr.press/v235/fernando24a.html
