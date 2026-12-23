# Agent 系统架构与工程实践文档

> 当前进度：第 1–6 章已完成正文。全文维持在这一份文件内。

默认写作约定：

1. 文档对象是基于大语言模型的 Agent 系统，覆盖单智能体与多智能体（swarm）。
2. 「swam memory」拆成两章：Memory 写单智能体长期记忆，Swarm 写多智能体分工与共享记忆。
3. 正文以 CCF-A 会议论文与公认顶刊（如 Nature）为主论据；未达该门槛的材料仅作背景，不作为主论据。

六章分工：

| 章 | 它管什么 | 边界 |
| --- | --- | --- |
| 1. Agent 系统概要 | 定义、LLM 与 Harness 的关系、四层架构与交互 | 各层机制放到后章 |
| 2. Agent Loop | 一次任务内的推理、工具执行与状态更新 | 跨轮次验收与系统级优化放到后章 |
| 3. Memory（记忆系统） | 记忆形成、检索、注入、演化与评测 | 多智能体共享放到第 4 章，如何判定对错放到第 5 章 |
| 4. Swarm（多智能体协作） | 中心化调度、团队协作、分层委派与代码编排 | 单智能体记忆放到第 3 章，如何判定对错放到第 5 章 |
| 5. Outer Loop 与 Verifier（外循环与验证器） | 按验收标准检查候选改动，并决定接受、重试或回滚 | 如何改提示词、工具、流程放到第 6 章 |
| 6. Hillclimbing | 围绕当前最优版本提出改动、实验比较并选择下一轮基线 | 单次任务求解放到第 2、5 章 |

```mermaid
flowchart TB
  O[1 系统概要<br/>定义、Harness 与四层架构]
  I[2 Agent Loop<br/>观察 → 思考 → 行动 → 再观察]
  M[3 Memory<br/>形成、检索、注入、演化与评测]
  S[4 Swarm<br/>调度、协作、委派与编排]
  V[5 Outer Loop and Verifier<br/>试验 → 反馈 → 判定 → 再试]
  H[6 Hillclimbing<br/>提出改动 → 实验比较 → 选择基线]

  O --> I
  I --> M
  I --> S
  M --> S
  S --> V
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

本章界定 Agent 系统的形式化定义，说明 Agent、LLM 与 Harness 的关系，并概述四层架构及其交互。第 2–6 章分别展开 Agent Loop、Memory、Swarm、Outer Loop & Verifier 与 Hillclimbing。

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

**Swarm & Memory** 保存跨步状态。单智能体记忆把观察写入外部存储并按需检索 [2]；多智能体则通过结构化产物与共享消息协作 [8]。单智能体记忆见第 3 章，多智能体协作见第 4 章。

**Outer Loop & Verifier** 在一次尝试结束后判定通过、修补或重试。Reflexion 把评估结果写成语言反思并写入情景记忆 [9]；验证应尽量依据工具与执行结果 [10]，因为缺少外部反馈的自我纠错并不可靠 [7]。机制见第 5 章。

**Hillclimbing** 在固定评测上改进系统本身，例如按指标编译提示流水线 [11]，或把文本反馈回传到提示与工具说明 [12]。机制见第 6 章。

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
| 跨任务演进 | Hillclimbing | 提示、接口、记忆策略、验证顺序或编排 | 达到预设目标、总预算耗尽，或各主要方向均已停滞 |

单次执行失败，首先进入外循环，而不是直接改写系统。只有同类失败在固定评测上反复出现，才进入 Hillclimbing。Hillclimbing 改过的 Harness、记忆或验证器，会成为后续每一次单任务执行的固定条件。

---

## 2. Agent Loop（最小执行循环）

### 2.1 Agent Loop 的基本概念

Agent 持续进行模型推理、工具执行、环境反馈与状态更新的过程称为 Agent Loop。

以 Coding Agent 为例，一个最小的 Agent Loop 可以提供四种基本操作。

- Bash 执行 Shell 命令，完成编译、测试和环境检查。
- Read 读取文件，获取源码、配置或日志。
- Write 创建文件或写入完整内容。
- Edit 局部修改已有文件。

模型根据任务目标和每次操作的结果决定下一步动作，直至任务完成或满足终止条件。

ReAct 把上述过程写成推理与行动的交错：每一步依据当前上下文和任务目标选择动作；属于语言空间的动作只更新上下文，属于工具空间的动作作用于环境并换回观察，直到给出结果或达到步数上限 [1]。SWE-agent 把连接模型与计算机的接口称为 Agent-Computer Interface（ACI）。它建立在 Linux shell 之上，把搜索、文件查看、区间编辑和常用命令组织成少量紧凑动作，并要求观察简短且信息密度高；在 SWE-bench 完整测试集（2,294 题）上，定制 ACI 配合 GPT-4 Turbo 达到 12.47% 的 pass@1 [5]。CodeAct 把外部动作写成可执行代码，使单轮动作可以组合多个工具、编写控制流，并依据执行输出与报错继续修改。在 API-Bank 与包含 82 个多工具复合任务的 M3ToolEval 上，`gpt-4-1106-preview` 较次优的文本动作格式取得 20.7 个百分点的绝对成功率提升，达到 74.4%，平均交互轮次同时减少 2.1 轮 [13]。AgentBench 在 8 类交互环境中把步数耗尽记为任务轮次超限，且这是评测模型最主要的失败原因；超过 90% 的此类轨迹在最后 10 轮出现高度重复 [6]。

### 2.2 Harness（Agent 运行时框架）

Harness 负责驱动 Agent Loop。它维护当前会话的状态，协调模型 API、工具和记忆之间的信息传递。

- Model API 接收本轮上下文，返回工具调用请求或最终答复。
- Tools 执行具体操作。除了 Bash、Read 等本地工具，Harness 还可以把查询 GitHub PR、获取远端测试结果等外部 API 封装为工具。
- Memory 保存可跨会话复用的信息。Harness 可以在构建上下文时加载项目约定，也可以让模型通过工具按需检索和写入记忆。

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

以运行测试为例，模型返回一条调用 Bash 的请求，参数为 go test ./...。Harness 在项目目录中执行命令，将退出码和报错信息写入 Session，并在下一次调用模型 API 时带上相关结果。模型据此决定修改代码、检查环境，还是结束任务。

本文用 Harness 统称这一运行时；SWE-agent 的 ACI 是其中面向环境的接口部分。上述论文并未使用 Harness 一词 [5]。HuggingGPT 把大语言模型写成控制器，由它负责任务规划、模型选择、执行编排与响应生成 [3]。Toolformer 从模型侧说明，工具使用的关键是决定何时调用、调用哪个接口、传入什么参数，以及如何把返回结果写入后续生成 [4]。当候选接口达到上万时，不宜把全部文档写入上下文。ToolLLM 汇集 RapidAPI 上 16,464 个真实 API，并在进入决策前用检索器筛选候选子集；向微调后的 ToolLLaMA 只提供检索得到的 Top-5 API 时，通过率为 67.3%，高于直接提供真值 API 集合的 66.7% [14]。Generative Agents 按近因、重要性和相关性从记忆流中检索记录 [2]。

### 2.3 Context、Session 与 Memory

三者的区别在于信息的使用范围、组织方式和保留时间。

| 概念 | 包含哪些信息 | 常见结构 | 保留多久 |
| --- | --- | --- | --- |
| Context（上下文） | 本轮推理所需的系统指令、工具定义、相关历史消息和检索结果 | 消息列表和工具定义，送入模型时编码为 Token 序列 | 每轮按需构建，容量受上下文窗口限制，通常不按天设置 |
| Session（会话） | 用户输入、模型回复、工具调用及结果、任务进度 | 以 Session ID 关联的消息或事件序列，可保存为 JSONL 文件或数据库记录 | 可随会话结束释放，也可持久化，例如最后一次活动后保留 30 天 |
| Memory（长期记忆） | 用户偏好、项目约定、技术决策和可复用经验 | Markdown 文件或带有内容、来源、更新时间等字段的记录，可建立向量索引 | 可跨会话长期保留，直到更新、过期或删除 |

例如，一份完整的测试日志可以保存在 Session 中，本轮 Context 只选取失败用例和相关报错。排查后确认的项目测试命令则可以写入 Memory，供以后的任务复用。

AgentBench 把上下文超限单列为失败类型，说明不断追加的原始观察会超出上下文窗口 [6]。SeCom 在 LOCOMO 与 Long-MT-Bench+ 上优于按单轮、整段会话以及若干摘要方法构造的记忆基线，说明记忆单元的粒度会同时影响检索和回答 [15]。MemoryBank 把长期记忆分成对话原文、事件摘要和用户画像，并用稠密检索与受遗忘曲线启发的更新来维护 [16]。

### 2.4 Agent Loop 的外围增强能力

随着任务轮数增加，Harness 需要处理长时间等待、上下文增长、工具执行权限和任务分工等问题。下面五种能力分别作用于循环的不同环节。

Streaming（流式输出） 调用模型 API 时，Harness 可以逐段接收响应，实时展示生成的文本和工具调用进度。一次工具调用的参数可能分多次到达，Harness 收齐并校验参数后再执行工具。

Compaction（上下文压缩） 当会话历史接近上下文窗口上限时，Harness 可以将早期记录压缩为摘要，保留任务目标、关键约束、已修改的文件和待解决的问题。后续调用使用摘要和近期消息，需要核对细节时再读取原始文件或日志。

SWE-agent 的上下文管理从完整交互记录中选出下一轮实际输入 [5]。LongLLMLingua 针对长提示做与问题相关的压缩：在 NaturalQuestions 上，它以约 4 倍更少的 token，将 GPT-3.5-Turbo 的表现最多提升 21.4% [17]。

Prompt Caching（提示词缓存） 相邻两轮模型请求通常包含相同的系统指令、工具定义和历史消息。推理服务命中相同的输入前缀时，可以复用对应的 KV Cache，减少重复的 Prefill 计算。

KVFlow 在多智能体工作流上进一步按即将执行的 Agent 管理这些前缀缓存；相对带分层 radix cache 的 SGLang，它在单条长提示工作流上最高加速 1.83 倍，在大量并发工作流上最高加速 2.19 倍 [18]。

以一份 20,000 Token 的测试日志为例，两种优化的效果有所不同。

| 机制 | 对本轮模型输入的影响 | 主要收益 |
| --- | --- | --- |
| Compaction | 用 500 Token 的摘要替换原日志 | 腾出约 19,500 Token 的上下文空间 |
| Prompt Caching | 保留完整日志，命中的前缀仍占用上下文窗口 | 减少命中部分的重复计算 |

两者可以配合使用。压缩会改写部分历史消息，因此下一次请求可能只能复用改写位置之前的前缀。

Sandbox（沙箱） Sandbox 为工具提供受限制的执行环境，控制工具可以访问的文件、网络和系统资源。例如，Agent 可以在项目目录中修改代码和运行测试，同时限制测试进程读取项目以外的敏感文件。

OSWorld 用虚拟机提供可重置的隔离计算机环境，避免任务执行不可逆地改动宿主机 [19]。SWE-agent 在 Docker 容器中执行命令，以保证运行可复现和安全 [5]。AgentDojo 表明，外部工具返回的数据可能挟持 Agent 去执行并非用户意图的操作；其简单工具过滤防御把攻击成功率降到 7.5% [20]。

Subagent（子智能体） 主 Agent 可以将相对独立的任务委派给子 Agent。例如，主 Agent 负责修复 Session ID 解析逻辑，子 Agent 同时检查其他模块是否存在类似问题，最后返回涉及的文件和检查结论。

每个子 Agent 都可以在独立的上下文中运行自己的 Agent Loop。多个 Agent 如何分工、传递结果和共享记忆，将在第 4 章展开。

Chain of Agents 让多个 worker 各自处理一段较短上下文，再由 manager 汇总；在问答、摘要和代码补全上，相对 RAG、全上下文和其他多智能体基线最高提升约 10% [21]。HuggingGPT 则由控制器把子任务分派给不同模型执行 [3]。

---

## 3. Memory（记忆系统）

### 3.1 Memory 的工作流程

每轮推理前，Harness 从 Session 中选取当前会话的相关记录，从 Memory 中按需检索跨会话保存的经验，与当前请求一起组成模型的输入上下文 Context。

长期记忆（Memory）的工作流程主要包括记忆形成、记忆检索、记忆注入和记忆演化四个阶段。

Formation（记忆形成） 从当前上下文中提取值得跨会话复用的信息，保存为长期记忆。

工程上，Harness 可以用静态规则提取固定字段，或调用小型语言模型归纳对话和工具执行结果。采用向量检索时，还需用 Embedding 模型将记忆编码为向量并建立索引。

Generative Agents 把记忆流写成一组记忆对象，每条记录包含自然语言描述、创建时间和最近访问时间；最基本的记录是角色直接感知到的观察 [2]。MemoryBank 同时保存带时间戳的对话原文、事件摘要和用户画像 [16]。SeCom 在 LOCOMO 与 Long-MT-Bench+ 上优于按单轮、整段会话以及若干摘要方法构造的记忆基线，说明写入时的切分粒度会同时影响后续检索和回答 [15]。

Retrieval（记忆检索） 根据当前任务，从长期记忆中找出相关记录。

工程上，Harness 先按用户或项目限定检索范围，再用关键词匹配，或用 Embedding 模型将查询编码为向量，按相似度召回候选记忆。候选较多时，可用 Reranker 逐条评估相关性并重新排序。

Generative Agents 的检索分数由近因、重要性和相关性加权得到；三项先归一化到 $`[0,1]`$，论文实现中三个权重都取 1，排在前面且能放入上下文窗口的记忆进入提示 [2]。当答案依赖多段材料之间的联系时，单次向量检索容易只取回其中一段。HippoRAG 用语言模型把语料写成知识图谱，再以查询中的实体为种子运行 Personalized PageRank，在一次检索中完成多跳查找 [22]。在 2WikiMultiHopQA 上，取前 5 条结果时，全部支撑段落都被找回的比例 AR@5 为 75.7%，ColBERTv2 为 37.1% [22]。

Injection（记忆注入） 将选中的记忆加入模型上下文，供模型在本轮推理时使用。

工程上，Harness 可以将固定的项目约定放在提示词前部，将动态检索结果放在当前请求附近。如果 Agent 主动调用检索工具，Harness 则将结果作为工具消息追加到下一轮输入中。

Generative Agents 把检索到的记忆放入当前提示，角色据此回答 [2]。注入之后，模型仍要正确使用这些记录。这一点放到 3.3，用长程对话评测来检验。

Evolution（记忆演化） 根据用户纠正和新的执行结果修订已有记忆，避免后续任务沿用过时信息。

工程上，系统先检索同一范围内的相关记录，再用规则或语言模型比对新旧内容，合并重复记录、更新已变更的事实，或将旧记录标记为失效。采用向量检索时，还需同步更新索引。

MemoryBank 用受遗忘曲线启发的更新维护长期记忆：一条记忆被再次召回时强度增加，经过的时间增加则保留比例下降 [16]。A-MEM 在写入新记忆并建立连接后，会按新记忆更新邻近旧记录的上下文、关键词和标签 [23]。在 LoCoMo 问答上，论文报告 A-MEM 在 GPT 类模型的多跳任务上至少达到对照方法的两倍 [23]。

### 3.2 OpenCode 的记忆机制

项目规则（AGENTS.md） OpenCode 启动会话时加载全局和项目规则，读取文件或列出子目录时，再按路径加载局部规则。例如，仓库根目录的 AGENTS.md 存放通用构建命令，tests/integration/AGENTS.md 只写集成测试需要的环境配置。会话期间修改全局或项目根目录的规则，OpenCode 会在下次模型请求前补充变更。已加载的子目录规则需要新开会话才能确保更新生效。

会话压缩（Compaction） 为了让长任务持续执行，OpenCode 默认会在后台提前生成会话摘要。达到压缩阈值后，模型根据摘要和近期对话继续工作。摘要保留任务进度，近期对话保留命令、报错等细节，作用范围是当前会话。

跨会话记忆（第三方插件） 以 opencode-supermemory 为例，插件可按设定的轮数保存已完成的对话，在新会话的首条消息中注入用户偏好和项目知识。后续遇到需要回查的细节时，Agent 可以调用 supermemory 工具主动检索。

会话导出（v2.6.7 新增） 桌面端和 Web 端支持将完整会话导出为 Markdown，便于复盘和交接。若希望后续会话自动沿用其中的结论，可以将确认过的项目约定整理到 AGENTS.md 中。

这一节记录的是 OpenCode 的产品机制。项目规则对应启动时注入的固定约定，会话压缩对应第 2 章的 Compaction，插件检索对应按需召回后再注入。跨会话记忆是否真的被用上，仍要用 3.3 的长程评测来检查。

### 3.3 Memory 的评测

评测数据集

- LoCoMo 通过长对话中的单跳、多跳和时间推理问题，考察 Agent 能否找回历史细节并结合多段信息作答。
- LongMemEval 通过多次会话考察信息提取、跨会话推理、时间推理、知识更新，以及信息不足时能否明确表示无法回答。

LoCoMo 包含 10 段很长的对话，平均约 600 轮、16K token，最多跨越 32 个会话。问答之外，它还评测事件摘要和多模态对话。问答分成单跳、多跳、时间推理、开放域知识和对抗性问题五类，答案用 F1 计分；检索模型另外报告 Recall@$`k`$ [24]。论文报告，长上下文模型与 RAG 能使问答表现提升 12%–20%，但仍比人类低 36%；在时间推理上低 41%。128K 上下文的 GPT-4-turbo 总体 F1 为 51.6，人类为 87.9 [24]。

LongMemEval 有 500 道人工编写的问题，标准设置包括约 115k token 的 LONGMEMEVAL_S，以及约 500 个会话、150 万 token 的 LONGMEMEVAL_M。论文把长期记忆拆成索引、检索和阅读三个阶段，检索报告 Recall@$`k`$ 与 NDCG@$`k`$，最终回答用准确率计分 [25]。商业记忆助手和长上下文模型在持续交互中记忆信息时，准确率下降约 30%。在 LONGMEMEVAL_S 上，GPT-4o 只阅读证据会话时准确率为 0.870，阅读全部历史后降到 0.606 [25]。把会话拆成轮次、用抽出的事实扩展索引键，以及按时间扩展查询，都能提高召回和问答准确率；其中用用户事实扩展索引键，在各模型上平均使 Recall@$`k`$ 提高 9.4%，最终准确率提高 5.4% [25]。

常用指标

| 评测环节 | 指标 | 定义 |
| --- | --- | --- |
| 记忆检索 | Recall@K（召回率） | 前 K 条检索结果中命中的标注证据数，占该问题全部标注证据数的比例。 |
| 记忆检索 | MRR（平均倒数排名） | 对每个问题，取第一条相关结果排名的倒数，再对所有问题求平均。未命中记为 0。 |
| 记忆检索 | nDCG@K（归一化折损累计增益） | 按排名对前 K 条结果的相关性得分加权求和，再除以理想排序下的得分。相关结果越靠前，得分越高。 |
| 最终回答 | F1（答案匹配度） | 根据预测答案与参考答案重合的词计算精确率和召回率，再取两者的调和平均值。 |
| 最终回答 | Accuracy（问答准确率） | 按评测标准判定为回答正确的问题数，占全部问题数的比例。 |

上表是这五项指标的定义。LoCoMo 的问答主指标是 F1，检索侧报告 Recall@$`k`$ [24]。LongMemEval 的检索侧报告 Recall@$`k`$ 与 NDCG@$`k`$，最终回答由 GPT-4o 按题目类型判定，论文的元评测显示该判定与人工专家的一致率超过 97% [25]。MRR 衡量第一条相关结果排得是否靠前；这两篇记忆评测论文的主实验没有把它列为报告指标。

---

## 4. Swarm（多智能体协作）

Swarm（多智能体协作） 是指多个 Agent 围绕同一目标，各自运行 Agent Loop，通过任务分工、信息交换和结果汇总共同完成任务。

本章介绍四种可以组合使用的协作方式。

- 中心化调度（Supervisor） 由主 Agent 拆分和分配任务，根据子 Agent 返回的结果决定下一步。
- 团队协作（Agent Teams） 同级成员通过共享任务板认领任务、同步进度，并直接交换信息。
- 分层委派（Nested Subagents） 子 Agent 可以继续拆分任务并委派给下一级 Agent，结果逐层汇总。
- 代码编排（Code Orchestration） 开发者用代码预先定义任务依赖、执行顺序和分支条件，由程序调度各个 Agent。

HuggingGPT 把大语言模型写成控制器，由它负责任务规划、模型选择、执行编排与响应生成 [3]。MetaGPT 用角色分工和结构化文档组织软件开发协作 [8]。下面四节分别对应调度权在主 Agent、同级成员、多层委派和预定义程序时的做法。

### 4.1 中心化调度（Supervisor）

主 Agent 统一拆分任务、分配工作并汇总结果。子 Agent 负责执行分配给自己的任务，完成后向主 Agent 返回结论和依据。主 Agent 根据这些结果决定是否追加任务、调整分工或结束执行。

工程实现 一种常见做法是将子 Agent 封装为工具（Agents as Tools）。例如，在 OpenAI Agents SDK 中，可以通过 agent.as_tool() 将子 Agent 注册为主 Agent 的工具。主 Agent 每次调用时传入子任务目标和必要信息，收到结果后更新任务进度。即使多个子 Agent 并行执行，下一步仍由主 Agent 决定。

控制权移交（Handoff） 在 OpenAI Agents SDK 中，Agent as Tool 和 Handoff 都可以通过工具调用触发。前者由子 Agent 返回结果，主 Agent 继续决策。后者由接收方接管后续任务，控制权不会自动返回原调用者。

Puppeteer 把多智能体协作写成由中央编排器驱动的序贯决策：每一步由编排器按当前任务状态选择一个 Agent 执行，再更新全局状态。编排器用强化学习训练，奖励同时考虑解答质量和计算成本 [26]。在 Titan 设置下，Puppeteer 的平均分从初始阶段的 0.6893 升到演化后的 0.7731 [26]。Chain of Agents 则让多个 worker 各自处理一段较短上下文，再由 manager 汇总；在问答、摘要和代码补全上，相对 RAG、全上下文和其他多智能体基线最高提升约 10% [21]。这两种做法都把最终汇总留给上层，子 Agent 负责局部执行。

### 4.2 共享任务板的团队协作（Agent Teams）

团队成员在同一层级协作，共享任务进度，并可直接向其他成员发送消息。负责人协调分工和汇总结果，成员之间无需逐级转交信息。

工程实现 以 Claude Code 的实验性功能 Agent Teams 为例，负责人可以创建任务、指定依赖关系并将任务分配给成员。具备任务管理工具的成员也可以自行认领未分配且依赖已满足的任务。成员各自维护上下文，共享任务板记录进度，详细数据通过消息或文件传递。

AgentVerse 把协作分成专家招募、协作决策、行动执行和评估四个阶段。招募者按目标生成角色描述；协作决策可以是水平结构，各成员分别给出决策再汇总，也可以是垂直结构，由一名求解者提出方案、其他成员评审 [27]。在 GPT-4 的逻辑网格题上，Group 设置为 66.5，高于单独 CoT 的 59.5；论文同时报告，GPT-3.5-Turbo 的 Group 设置在三项任务中的两项低于 Solo，约 10% 的 MGSM 错误来自成员被错误反馈带偏 [27]。MetaGPT 把消息发布到共享消息池，角色只订阅与自己职责相关的消息 [8]。CAMEL 用角色扮演组织两名 Agent 往返协作，直到用户角色判定任务完成 [28]。多智能体辩论让多个实例先独立作答，再根据他人的回答修正自己的答案；在 ChatGPT、3 个辩论者和 2 轮辩论的设置下，GSM8K 准确率为 85.0%，单模型直接作答为 77.0% [29]。

### 4.3 分层委派（Nested Subagents）

当一个子任务本身还需要进一步拆分时，子 Agent 可以继续调用下一级 Agent。每一层负责拆解自己的任务、收集下级结果，再向上一级汇报。

```mermaid
flowchart TD
    A["主 Agent"] --> B["子 Agent A"]
    A --> C["子 Agent B"]
    B --> D["子 Agent A1"]
    B --> E["子 Agent A2"]
    C --> F["子 Agent B1"]
    C --> G["子 Agent B2"]
```

工程实现 OpenCode 可以通过 subagent_depth 限制委派深度。例如，设为 2 时，允许主 Agent 下方有两层子 Agent。具体角色还需具备创建子 Agent 的权限。实际部署时也可以限制并行任务数和总 Token 预算，控制多层调用的开销。

分层委派把 4.1 的调度关系向下延伸：每一层对上是执行者，对下是调度者。HuggingGPT 的控制器负责把子任务分派出去并汇总模型结果 [3]；Puppeteer 同样由上层按状态选择下一步由谁执行 [26]。深度增加后，下层结论要逐级回到主 Agent，中间层漏传约束或提前结束，都会让上层拿到不完整的结果。

### 4.4 代码编排（Code Orchestration）

开发者在 Python 中预先定义各个 Agent 的职责、调用顺序、并行关系和汇总条件。每个 Agent 仍可自主决定如何完成自己的任务，跨 Agent 的执行顺序由程序控制。

工程实现 在 Python 中，可以用 asyncio.gather 并行调用相互独立的 Agent，等结果全部返回后再交给下游 Agent 汇总。存在依赖关系时，程序根据上游输出决定下一步调用哪个 Agent。

ChatDev 用对话链把软件开发分成设计、编码和测试。每个子任务由一名指导者和一名助手多轮对话，直到形成可交给下一阶段的文本或代码。沟通去幻觉要求助手在正式回复前先向指导者追问细节。在其软件开发评测中，完整系统的 Quality 为 0.3953；去掉沟通去幻觉后降为 0.3094 [30]。这种阶段顺序由流程预先规定，阶段内部仍由 Agent 对话完成。

协作失败往往出在交接上。MAST 分析了 7 个多智能体框架的 1,642 条轨迹，失败率为 41%–86.7%。论文同时说明，这些系统跑在不同基准上，失败率不能直接横向比较 [31]。三类失败中，系统设计问题占 44.2%，智能体间失配占 32.3%，任务验证占 23.5%。与分工和通信直接相关的模式包括步骤重复 15.7%、不知道终止条件 12.4%、对话历史丢失 2.8%、扣留信息 0.8% [31]。论文指出，不知道终止条件和扣留信息几乎只出现在失败轨迹中 [31]。

---

## 5. Outer Loop 与 Verifier（外循环与验证器）

Agent Loop 或 Swarm 负责生成候选改动，Verifier 根据验收标准检查结果，Outer Loop 决定是否接受、重试或回滚。在递归自我改进（RSI）系统中，验证还要覆盖多轮合入后的累积影响，并将新发现的问题转化为后续可复用的检查项。

Reflexion 把一次尝试之后的评估写成语言反馈，并写入情景记忆，供后续试验使用 [9]。Huang 等人指出，缺少外部反馈时，模型难以纠正自己的推理，有时改完更差 [7]。因此验收标准由 Verifier 执行，Outer Loop 只根据检查结果做判定。

### 5.1 单轮验证流程

以推理引擎优化为例，开发 Agent 提交补丁，独立 QA 负责复核，Harness 控制评测环境并按预先确定的规则作出判定。

Self-Refine 用同一模型完成生成、反馈和改写，在对话、代码、数学等 7 类任务上平均约有 20% 的绝对提升 [32]。这种改写可以产生下一份候选补丁；是否通过，仍由下面的门禁、实验和独立 QA 判定。

```mermaid
flowchart TB
    subgraph CHECK["单轮检查"]
        direction LR
        S1["01<br/>代码门禁"] --> S2["02<br/>防作弊"] --> S3["03<br/>有效性"] --> S4["04<br/>精度与性能"] --> S5["05<br/>独立 QA"]
    end

    CHECK -->|"通过，或任一阶段失败"| JUDGE{"06 外循环判定"}

    subgraph OUT["判定结果"]
        direction LR
        ACC["Accept<br/>接受改动"]
        REJ["Reject<br/>保留原版本"]
        RETRY["Retry<br/>回到 01 或 02"]
        RB["Rollback<br/>恢复已验证版本"]
    end

    JUDGE --> ACC
    JUDGE --> REJ
    JUDGE --> RETRY
    JUDGE --> RB
```

图 5-1 单轮验证流程。01 至 05 依次检查；任一阶段失败时提前进入 06。Retry 时，代码问题回到 01，测量问题回到 02。

01 生成代码后 · 代码门禁

开发 Agent 提交补丁和自测结果，说明新算子在什么条件下会被调用。Harness 检查代码变更范围，执行静态检查、编译和单元测试。Review Agent 复核边界条件，检查不支持新算子的输入能否正常回退到原有实现。门禁未通过时，直接返回出错位置和失败用例，暂停实验。

02 启动实验时 · 关键组件保护与防作弊

开发 Agent 提交实验配置，由 Harness 在隔离环境中启动评测。模型权重、参考输出、压测脚本和判定规则从任务开始就对开发 Agent 只读，实验期间继续保持隔离。独立评测进程负责发送请求、计时并核对完成数和实际输出长度，防止候选代码通过跳过请求或提前结束生成来缩短耗时。

03 执行实验时 · 有效性验证

先用小批量请求试跑，通过算子调用计数、日志或 Profiler 确认目标请求实际走了哪条执行路径。如果开启了优化开关，但所有请求都回退到旧算子，就暂停压测，检查输入形状和生效条件。即使此时吞吐有所提升，也不能归因于新算子。

CRITIC 在给出初稿后调用搜索引擎、代码解释器等工具核对，再按验证、纠正、再验证迭代 [10]。路径计数、日志和 Profiler 在这里起同样的作用：先确认改动确实生效，再解释性能数字。

04 实验结束后 · 精度与性能验收

精度验收 在相同输入和解码条件下对比候选版本与参考版本。要求确定性输出的任务逐个核对 Token。允许数值误差的低精度算子，可沿同一参考 Token 序列比较各步的输出概率。超出容差时，记录首个异常位置、偏差和复现输入。

Lightman 等人比较了结果监督与过程监督。在 MATH 上，过程监督训练的奖励模型解题率 78.2%，结果监督为 72.4%；过程标签能指出第一个错误步骤 [33]。精度验收记录首个异常位置，也是为了把失败定位到具体一步，而不是只留下一个总的对错。

性能验收 固定硬件、请求集、并发、预热方式和缓存初始状态，关闭 Profiler 后重复测量。先核对吞吐提升是否达标，再检查 TTFT 和 TPOT 等时延约束。若吞吐提升但 TPOT P95 超过约定上限，本轮验收失败。若基线波动过大，则保留补丁重新测量。

Self-Consistency 采样多条推理路径，对最终答案表决；在 PaLM-540B 的 GSM8K 上，多数表决相对贪心解码绝对提升 17.9% [34]。性能验收里的重复测量针对的是同一次配置下的波动：基线波动过大时重新测量，避免把噪声写成收益。

05 提交实验结论后 · 独立 QA（质量保证）

QA Agent 根据原始需求设计用例，在独立环境中复现实验，并用隐藏用例检查开发 Agent 自测未覆盖的场景。例如，开发 Agent 只测了满批次，QA 可以补测小批次、混合序列长度和新旧算子切换时的输出。发现问题时，返回最小复现输入、预期结果、实际结果和对应日志。

Zheng 等人表明，强模型裁判与人类偏好有较高一致性，GPT-4 在 MT-Bench 非平局设定下与人类一致率约 85%，人类之间约 81% [35]。同一研究也记录了位置偏差、冗长偏差和自我偏好 [35]。独立 QA 因此以复现实验和隐藏用例为准，模型判断只作为辅助。

06 汇总验证结果后 · 外循环判定

验证器记录每项检查的结论和证据。任一阶段出现阻塞问题，外循环都可以提前判定。只有全部必测项通过后，才能接受改动。

| 判定 | 触发条件 | 下一步 |
| --- | --- | --- |
| Accept（接受） | 满足验收标准，独立 QA 能复现收益 | 接受改动，作为下一轮优化的起点 |
| Reject（拒绝） | 方案未达标且不再修正，或预算耗尽仍缺少证据 | 放弃补丁，保留原版本并记录原因 |
| Retry（重试） | 问题可修复或需要补测，且仍有时间和次数预算 | 代码问题回到 01 修改并重新检查，测量问题回到 02 用原补丁补测 |
| Rollback（回滚） | 已应用的改动引发异常，或合入后发现回归 | 恢复到已验证的版本，复测确认问题消失 |

### 5.2 持续回归验证

单轮验证检查当前补丁，多轮合入后还要检查改动之间的相互影响。建议按以下频率执行回归。

| 触发时机 | 验证范围 |
| --- | --- |
| 每次合入 | 运行受影响模块的测试和相关历史检查项，确认新问题已修复、原有功能仍然正常 |
| 每日定时 | 在当日合入版本上运行全量测试用例、精度评测和性能回归，检查多次改动叠加后的影响 |
| 阶段性验收 | 扩展模型、硬件、并发及输入输出长度组合，在新进程中独立复测最终版本 |

基线管理 参考 [InferRSI 的实验流程](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/guides/optimization-workflow-unification.md)，每轮同时对比上一个已接受版本和初始基线。前者衡量本轮增量收益，后者识别长期累积回退。若每日回归发现异常，先复测基线排除环境波动，再定位引入问题的提交。

### 5.3 验证器自身演化

RSI 每轮发现的新问题都可以成为候选检查项（Check）。验证器需要先证明这条检查能识别错误，再把它加入后续迭代。

积累历史检查项 将可复现的问题整理为触发条件、测试输入、预期结果和判定规则。用缺陷版本和修复版本分别回放，确认检查在缺陷版本上失败、在修复版本上通过。通过评审后，将其加入相关模块的合入检查和每日回归集。

维护隐藏测试 由独立 QA 维护开发 Agent 不可见的用例，覆盖未公开的输入组合和边界条件。历史回归用例用于防止已知问题复发，隐藏测试用于检查改动能否适应未见过的场景。若某条隐藏用例已用于指导修复，可将其转入常规回归集，并补充新的隐藏用例。

验证检查项本身 通过变异测试向代码副本引入已知错误，观察测试能否发现。定期抽检误通过和误拒绝的案例。新增或修改检查项需独立评审、记录版本，并保留历史结果，避免开发 Agent 在修正代码时自行放宽验收标准。

---

## 6. Hillclimbing（持续爬坡）

Hillclimbing 是一种局部搜索方法。Agent 围绕当前最优版本提出改动，通过实验比较候选版本与当前版本的表现。只有候选版本满足约束且收益可复现，才用它替换当前版本，继续下一轮优化。

单次任务是否做对，仍由第 5 章判定。这里替换的是后续任务都会用到的系统版本。DSPy 按指标编译提示流水线 [11]，TextGrad 把文本反馈回传到提示与代码等部件 [12]；候选是否留下，仍要回到同一评测上与当前版本比较。

### 6.1 单轮爬坡流程

搜索开始前，先确定优化指标、必须满足的约束和实验预算，并为最终复测预留资源。初始基线用于衡量累计收益，当前基线用于判断本轮改动的增量收益。第一轮中，两者指向同一版本。

每轮开始时，Agent 分析当前基线，提出优化假设并安排实验。第 5 章的验证器负责检查各个候选版本。实验结束后，系统记录结果和判定依据，选定下一轮基线，并将尚未解决的问题交给 Agent 继续分析。

```mermaid
flowchart LR
    subgraph PREP["搜索开始前"]
        direction TB
        A["确定指标、约束与预算<br/>预留最终复测资源"] --> B["建立初始基线<br/>与当前基线"]
    end

    subgraph LOOP["每一轮"]
        direction LR
        D["分析当前基线"] --> E["提出假设并安排实验"] --> F["验证器检查候选"] --> G["记录结果并选定基线"]
    end

    B --> D
    G --> H{"是否停止"}
    H -->|"否"| D
    H -->|"是"| I["保留集独立复测<br/>输出最优版本"]
```

图 6-1 持续爬坡流程。未停止时，尚未解决的问题回到下一轮分析。

搜索前固定指标和约束，后面的分数才能比较。AgentBench 在 8 类交互环境中评测智能体，并把步数耗尽记为任务轮次超限 [6]。WebArena 按功能正确性判定网页任务是否完成；其最佳 GPT-4 智能体的端到端成功率为 14.41%，人类为 78.24% [36]。初始基线与当前基线的分工与第 5 章一致：前者衡量累计收益，后者衡量本轮增量。

### 6.2 优化方向选择与优先级排序

Agent 根据运行指标、执行轨迹和历史实验提出优化假设，优先验证证据充分、预期收益高、验证成本低的方案。随着实验结果积累，Agent 可以采用不同的搜索策略选择下一轮优化方向。

GEPA 读取执行轨迹和评测反馈，诊断问题并据此提出提示改动 [37]。OPRO 把历史方案及其分数放进元提示，让模型提出新方案；在提示词优化上，最优提示相对人工提示，GSM8K 最高提升 8%，部分 BBH 任务最高提升约 50% [38]。TextGrad 把批评沿计算图回传，用于改提示、代码等变量 [12]。

| 搜索策略 | 核心思想 | 在优化中的应用 |
| --- | --- | --- |
| 贪心爬坡 | 每轮只保留更优的版本 | 在当前最优代码上继续修改，收益达标后更新基线 |
| 束搜索 | 每轮保留多个有潜力的候选 | 同时保留多条代码分支，分别生成改动，再统一择优 |
| 进化搜索 | 通过变异、组合和筛选产生新方案 | 改写已有实现，或组合不同分支的优化补丁后重新评测 |
| 贝叶斯优化 | 用历史结果预测收益和不确定性，兼顾探索与利用 | 优先测试预期收益高或有助于缩小搜索范围的参数组合 |

贪心爬坡每轮只从当前最优版本继续。GEPA 在 Qwen3 8B 上固定进化流程、只比较候选选择时，只保留最高分候选的策略相对基线提升 6.05%，论文同时指出这种选择容易停在局部最优 [37]。DSPy 在 GSM8K 上编译模块后，不同模型的准确率由 9%–25% 升至 46%–81% [11]。

束搜索保留多个候选，再统一择优。同一组 Qwen3 8B 实验中，束搜索相对基线提升 5.11%，低于只保留最高分候选的策略；论文认为束搜索仍容易陷入局部最优 [37]。PromptAgent 用蒙特卡洛树搜索保留多条中间提示，并按误差反馈继续扩展。在 12 项任务上，相对 APE，GPT-3.5、GPT-4 与 PaLM 2 分别提升 9.1%、7.7% 与 6% [39]。

进化搜索通过变异、组合和筛选产生下一代。Promptbreeder 同时进化任务提示和变异提示；在 PaLM 2-L 的 GSM8K 零样本设置下，Promptbreeder 为 83.9%，OPRO 为 80.2% [40]。EvoPrompt 让模型执行变异与交叉，并在开发集上保留更优提示；GPT-3.5 的 BBH 任务上，相对“Let’s think step by step”，差分进化版本最高提升 25% [41]。GEPA 保留各题上的帕累托候选，并合并互补改动。Qwen3 8B 的 HotpotQA、IFBench、HoVer 与 PUPA 上，帕累托选择相对基线提升 12.44%，高于贪心选择的 6.05% 与束搜索的 5.11% [37]。

贝叶斯优化用已有测量更新对收益和不确定性的估计，再决定下一组参数。InstructZero 用贝叶斯优化搜索软提示，再由开源模型生成交给黑盒模型的指令。在 Vicuna 生成指令、ChatGPT 作答的设置下，32 项指令归纳任务的零样本测试准确率均高于 APE 与均匀采样 [42]。

### 6.3 实验执行方式与并行一致性

串行实验。 Agent 每次验证一个方案，根据结果安排下一次实验，适合前后依赖较强或评测资源有限的任务。

同步并行。 多个 Agent 从同一基线出发，分别验证不同方案。调度器等本批实验结束后统一比较结果，选定下一轮基线。

异步并行。 每个实验完成后，调度器即可利用已有结果安排新任务，无需等待整批结束。若候选依赖的基线已更新，合入前需在新基线上重新验证。

一致性保障。 各实验隔离工作目录和评测资源，统一测试集与测量方法。调度器更新基线时原子校验版本号，防止迟到的结果覆盖新版本。

同步并行可以由第 4 章的多个 Agent 分别提交候选，每个实验仍按第 5 章隔离环境、测试集和测量方法。GEPA 先在小批量任务上评估新候选，只有优于父代时，才把它加入候选池并在验证集上复测 [37]。候选所依赖的基线若已更新，合入前要在新基线上重跑第 5 章的验收。

### 6.4 实验验证与下一轮基线选择

筛选有效结果。 先确认改动实际生效、实验数据完整，再检查功能、精度和资源等硬性约束。测量无效的实验安排补测，明确违反约束的候选退出本轮选择。

复核增量收益。 对入围候选与当前基线交替进行多次测量，比较配对结果。实验前设定最小有价值的改进幅度，并结合测量波动判断收益是否可靠。候选间差异难以区分时，优先复测，避免按单次最高分选版本。

确定下一轮基线。 从通过验收的候选中选择主指标最优的版本。没有候选能稳定超过当前基线时，沿用原版本。多个补丁分别有效时，组合后的版本仍需单独验收。每轮保留基线版本、候选改动、原始测量结果和选择理由，供后续检索与回滚。

有效性检查对应第 5 章的路径确认：改动没有实际生效时，分数变化不能记为收益。配对复测对应第 5 章的重复测量；基线波动过大时重新测量。多个补丁组合后的单独验收，对应第 5 章的持续回归。OPRO 观察到，训练准确率上升时测试准确率也可以一起上升；过拟合会使训练分数明显高于验证或测试分数 [38]。入围候选因此还要看未参与本轮选择的题目。

### 6.5 停止条件

单个实验失败只影响该候选。一个方向停滞时，其他方向仍可继续探索。

| 判断范围 | 触发条件 | 处理方式 |
| --- | --- | --- |
| 单个实验 | 已确认违反硬性约束，或达到单次实验预算 | 停止该实验，分别记录验收失败或证据不足 |
| 当前方向 | 已完成足够多的有效实验，最近一个观察窗口内的最佳结果仍未取得有实际价值的改进 | 暂停该方向，重新分析瓶颈或调整搜索范围 |
| 整体搜索 | 达到预设目标、总预算耗尽，或各主要方向均已停滞且没有值得继续验证的候选 | 停止启动新实验，保留已通过验收的最优版本 |

停滞按有效实验判断。 搜索前设定最少有效实验数、观察窗口和最小改进幅度。达到最少实验数后，比较窗口开始前和结束时满足约束的最佳成绩。若差异仍处于测量噪声范围内，先补测，再判断停滞。环境故障、数据缺失和重复补测不计作新的候选。如果仍有可能影响结论的并行实验在运行，等结果返回或实验超时后再判断。

停止后独立复测。 使用未参与候选选择的保留集，对最终版本和初始基线做独立评测，记录累计收益、约束满足情况和停止原因。预算耗尽只说明本次搜索结束，不能据此认定已经收敛。

Hyperband 在给定预算内给多个配置分配评测资源，表现差的配置提前停止，把剩余预算留给仍有希望的配置。在若干神经网络与核方法的超参数搜索上，它相对当时的贝叶斯优化方法有超过一个数量级的加速 [43]。单个实验达到预算后停止，属于这一类资源分配。

GEPA 把优化目标写成：在不超过给定 rollout 预算的前提下，最大化保留集上的表现；预算用尽后，返回验证集上总分最高的候选 [37]。预算耗尽只结束本次搜索。最终版本仍要在未参与候选选择的保留集上，与初始基线一起复测。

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

[23] W. Xu, Z. Liang, K. Mei, H. Gao, J. Tan, and Y. Zhang, "A-Mem: Agentic Memory for LLM Agents," in Proc. NeurIPS, 2025. https://proceedings.neurips.cc/paper_files/paper/2025/hash/19909c36f51abc4856b4560aff3d36d6-Abstract-Conference.html

[24] A. Maharana, D.-H. Lee, S. Tulyakov, M. Bansal, F. Barbieri, and Y. Fang, "Evaluating Very Long-Term Conversational Memory of LLM Agents," in Proc. ACL, 2024. https://aclanthology.org/2024.acl-long.747/

[25] D. Wu, H. Wang, W. Yu, Y. Zhang, K.-W. Chang, and D. Yu, "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory," in Proc. ICLR, 2025. https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html

[26] Y. Dang, C. Qian, X. Luo, J. Fan, Z. Xie, R. Shi, W. Chen, C. Yang, X. Che, Y. Tian, X. Xiong, L. Han, Z. Liu, and M. Sun, "Multi-Agent Collaboration via Evolving Orchestration," in Proc. NeurIPS, 2025. https://proceedings.neurips.cc/paper_files/paper/2025/hash/f1320d2e2842169c6fc89dcbd80e94d0-Abstract-Conference.html

[27] W. Chen, Y. Su, J. Zuo, C. Yang, C. Yuan, C.-M. Chan, H. Yu, Y. Lu, Y.-H. Hung, C. Qian, Y. Qin, X. Cong, R. Xie, Z. Liu, M. Sun, and J. Zhou, "AgentVerse: Facilitating Multi-Agent Collaboration and Exploring Emergent Behaviors," in Proc. ICLR, 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/578e65cdee35d00c708d4c64bce32971-Abstract-Conference.html

[28] G. Li, H. A. A. K. Hammoud, H. Itani, D. Khizbullin, and B. Ghanem, "CAMEL: Communicative Agents for \"Mind\" Exploration of Large Language Model Society," in Proc. NeurIPS, 2023. https://neurips.cc/virtual/2023/poster/72905

[29] Y. Du, S. Li, A. Torralba, J. B. Tenenbaum, and I. Mordatch, "Improving Factuality and Reasoning in Language Models through Multiagent Debate," in Proc. ICML, 2024. https://proceedings.mlr.press/v235/du24e.html

[30] C. Qian, W. Liu, H. Liu, N. Chen, Y. Dang, J. Li, C. Yang, W. Chen, Y. Su, X. Cong, J. Xu, D. Li, Z. Liu, and M. Sun, "ChatDev: Communicative Agents for Software Development," in Proc. ACL, 2024. https://aclanthology.org/2024.acl-long.810/

[31] M. Cemri, M. Z. Pan, S. Yang, L. A. Agrawal, B. Chopra, R. Tiwari, K. Keutzer, A. Parameswaran, D. Klein, K. Ramchandran, M. Zaharia, J. E. Gonzalez, and I. Stoica, "Why Do Multi-Agent LLM Systems Fail?," in Proc. NeurIPS Datasets and Benchmarks, 2025. https://proceedings.neurips.cc/paper_files/paper/2025/hash/b1041e52d3be19f0a9bc491657488e4a-Abstract-Datasets_and_Benchmarks_Track.html

[32] A. Madaan, N. Tandon, P. Gupta, S. Hallinan, L. Gao, S. Wiegreffe, U. Alon, N. Dziri, S. Prabhumoye, Y. Yang, S. Gupta, B. P. Majumder, K. Hermann, S. Welleck, A. Yazdanbakhsh, and P. Clark, "Self-Refine: Iterative Refinement with Self-Feedback," in Proc. NeurIPS, 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html

[33] H. Lightman, V. Kosaraju, Y. Burda, H. Edwards, B. Baker, T. Lee, J. Leike, J. Schulman, I. Sutskever, and K. Cobbe, "Let's Verify Step by Step," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/17549

[34] X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou, "Self-Consistency Improves Chain of Thought Reasoning in Language Models," in Proc. ICLR, 2023. https://iclr.cc/virtual/2023/poster/11718

[35] L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, Z. Lin, Z. Li, D. Li, E. P. Xing, H. Zhang, J. E. Gonzalez, and I. Stoica, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena," in Proc. NeurIPS Datasets and Benchmarks, 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html

[36] S. Zhou, F. F. Xu, H. Zhu, X. Zhou, R. Lo, A. Sridhar, X. Cheng, T. Ou, Y. Bisk, D. Fried, U. Alon, and G. Neubig, "WebArena: A Realistic Web Environment for Building Autonomous Agents," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/17826

[37] L. A. Agrawal, S. Tan, D. Soylu, N. Ziems, R. Khare, K. Opsahl-Ong, A. Singhvi, H. Shandilya, M. J. Ryan, M. Jiang, C. Potts, K. Sen, A. G. Dimakis, I. Stoica, D. Klein, M. Zaharia, and O. Khattab, "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning," in Proc. ICLR, 2026. https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html

[38] C. Yang, X. Wang, Y. Lu, H. Liu, Q. V. Le, D. Zhou, and X. Chen, "Large Language Models as Optimizers," in Proc. ICLR, 2024. https://iclr.cc/virtual/2024/poster/19209

[39] X. Wang, C. Li, Z. Wang, F. Bai, H. Luo, J. Zhang, N. Jojic, E. Xing, and Z. Hu, "PromptAgent: Strategic Planning with Language Models Enables Expert-level Prompt Optimization," in Proc. ICLR, 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/686a3f32067838c8dbb68da6e9e3cf69-Abstract-Conference.html

[40] C. Fernando, D. Banarse, H. Michalewski, S. Osindero, and T. Rocktäschel, "Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution," in Proc. ICML, 2024. https://proceedings.mlr.press/v235/fernando24a.html

[41] Q. Guo, R. Wang, J. Guo, B. Li, K. Song, X. Tan, G. Liu, J. Bian, and Y. Yang, "Connecting Large Language Models with Evolutionary Algorithms Yields Powerful Prompt Optimizers," in Proc. ICLR, 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/9156b0f6dfa9bbd18c79cc459ef5d61c-Abstract-Conference.html

[42] L. Chen, J. Chen, T. Goldstein, H. Huang, and T. Zhou, "InstructZero: Efficient Instruction Optimization for Black-Box Large Language Models," in Proc. ICML, 2024. https://proceedings.mlr.press/v235/chen24e.html

[43] L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, and A. Talwalkar, "Hyperband: Bandit-Based Configuration Evaluation for Hyperparameter Optimization," in Proc. ICLR, 2017. https://openreview.net/forum?id=ry18Ww5ee
