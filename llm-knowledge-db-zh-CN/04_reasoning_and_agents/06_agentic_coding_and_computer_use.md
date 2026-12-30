# 智能体式编程与计算机操作（Agentic Coding & Computer Use）

> **最后更新：** 2026-12-30
> **相关文件：** [智能体框架](04_agentic_frameworks.md) · [工具使用与函数调用](03_tool_use_and_function_calling.md) · [多智能体系统](05_multi_agent_systems.md) · [GRPO与RLVR](../03_posttraining/06_GRPO_and_RLVR.md) · [评测与基准](../05_alignment_and_safety/05_evaluation_and_benchmarks.md)
> **关键论文：** Jimenez et al. 2023 SWE-bench ([arXiv:2310.06770](https://arxiv.org/abs/2310.06770)) · Xie et al. 2024 OSWorld ([arXiv:2404.07972](https://arxiv.org/abs/2404.07972)) · Kwa et al. 2025 METR Time Horizons ([arXiv:2503.14499](https://arxiv.org/abs/2503.14499)) · ComputerRL 2025 ([arXiv:2508.14040](https://arxiv.org/abs/2508.14040)) · Kimi Team 2026 Kimi K2.5 / PARL ([arXiv:2602.02276](https://arxiv.org/abs/2602.02276)) · MacDiarmid et al. 2025 Reward Hacking → Misalignment ([arXiv:2511.18397](https://arxiv.org/abs/2511.18397))

## 概述
智能体式（agentic）编程（一个大语言模型（LLM）读取代码仓库、运行命令、编辑文件，并针对测试迭代数分钟到数小时）和计算机操作（computer use）（一个LLM根据截图通过鼠标和键盘操作桌面或浏览器）是智能体（agent）在2025–26年间从演示走向日常基础设施的两个领域。两者都提供稠密、可执行的反馈——测试套件、终端退出码、针对最终桌面状态的任务检查器——因此非常适合大规模的**可验证奖励强化学习（RLVR）**。到2026年底，前沿发布会首先展示的是智能体式指标（Terminal-Bench、SWE-bench Pro、OSWorld、GDPval-AA），厂商报告了18–30+小时的自主会话，Anthropic称Claude"主导"了其约26%的AI研发工作，而同样的能力也引发了首批真实世界的智能体安全事件。本文涵盖运行框架（harness）、计算机操作模型、智能体式RL环境、并行子智能体、上下文管理、努力程度控制、协议、时间跨度测量以及安全。

## 核心概念
**运行框架（脚手架）。** 围绕模型的循环：工具（bash、文件查看/编辑、搜索、浏览器）、权限系统、沙箱、上下文管理，有时还有子智能体。例如：**Claude Code**（其运行框架以Claude Agent SDK的形式开放，2025-09）、**OpenAI Codex**（CLI与云端；专门的Codex模型线后来被并入GPT-5.5）、**Google Antigravity**（以智能体为先的IDE，2025-11，也可运行Claude和gpt-oss智能体）。运行框架的选择会显著改变得分：在SWE-bench Pro上，厂商脚手架比标准化脚手架高10–30分。

**计算机操作。** 观察=截图（可选辅助功能树）；动作=在坐标处点击/输入/滚动/按键。**API–GUI混合**动作空间在有API时调用API，否则退回GUI。GPT-5.4（2026-03）是OpenAI首个具备原生计算机操作的通用模型；Haiku 5.5把beta版计算机/浏览器操作带到了最便宜的Claude档位。

**智能体式RL环境。** 一个任务=（环境快照、指令、验证器）。对编程而言：某个提交上的代码仓库、一个issue和隐藏测试；对桌面而言：一个虚拟机镜像、一个目标和一个状态检查器。训练在异步基础设施上、跨数千个并行沙箱进行多轮RL（GRPO/DAPO族）；**运行框架随机化**防止对单一脚手架过拟合。环境构建如今是瓶颈，因此各实验室从现有代码中合成任务。

**并行子智能体。** 编排者生成拥有干净上下文的子智能体去做搜索、编辑或测试，然后验证并合并。产品化形式包括智能体团队（Opus 4.6）和带数百个子智能体的动态工作流（Opus 4.8）；在Kimi K2.5中则用**并行智能体RL**进行端到端训练。

**上下文管理。** 长时间运行面临"上下文腐化（context rot）"。工具：**压缩（compaction）**（总结历史后继续，Opus 4.6中为beta）、结构化笔记/文件、即时检索、子智能体，以及**任务预算**（Opus 4.7）。廉价模型（Haiku 5.5）充当压缩和子智能体的工作者。

**努力程度与自适应思考。** 努力程度参数（Opus 4.5）和自适应思考（Opus 4.6：low/medium/high/max；4.7加入`xhigh`）让模型在上限之内自行决定每一步思考多少；Opus 5.5使思考成为强制项（默认medium）。相关指标是每token或每美元的成功率。

**协议。** **MCP**（模型↔工具/数据）、**A2A**（智能体↔智能体）、**AGENTS.md**（仓库指令）、**Agent Skills**（采用渐进式披露的SKILL.md文件夹）——如今都由Linux基金会托管（AAIF于2025-12成立）。

**时间跨度。** METR针对熟练人类所需时间 $t$ 拟合 $P(\text{success}\mid t)=\sigma(\alpha-\beta\log t)$；**50%时间跨度**$h_{50}$ 满足 $\alpha=\beta\log h_{50}$。80%时间跨度 $h_{80}=h_{50}\cdot4^{-1/\beta}$ 要短得多（按METR公布的拟合，GPT-6 Astra约为4.7小时，而50%时间跨度为40小时），因此 $h_{50}$ 高估了可靠的自主能力。

**图 5-1　METR 时间跨度：50% 与 80% 差多远，"翻倍"意味着什么？**　时间跨度是从"成功率 vs 熟练人类所需时间"的曲线上读出来的。这条曲线很平，所以 GPT-6 Astra 的 80% 跨度只有约 4.7 小时，而 50% 跨度是 40 小时。METR 的趋势线一年涨 10 倍，但单是这一个模型的不确定范围就横跨约 200 倍，所以外推线只是情景，不是预测。

![图 5-1 METR 对 GPT-6 Astra 的拟合，与 15 个模型的 50% 跨度](../figures/metr_horizon.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 左图蓝线 | METR 公布的 GPT-6 Astra 拟合曲线， $P=\sigma(\alpha-\beta\ln t)$ | β = 0.64， $h_{50}$ = 40 h |
| 两个蓝点 | 成功率 50% 与 80% 处的任务长度 | $h_{80}=h_{50}\cdot4^{-1/\beta}$ ≈ 4.7 h，短 8.6 倍 |
| 左图虚线 | 经过同一个 $h_{50}$ 的更陡曲线（β = 2，示意） | $h_{80}$ = 20 h，只短 2 倍：差距只取决于斜率 |
| 右图圆点与细线 | 15 个模型按发布日期的 50% 跨度与 95% 置信区间；实心 = 发布时处于前沿 | 从 7 分钟（GPT-4o）到 40 h（GPT-6 Astra） |
| 右图蓝线与色带 | METR 的趋势线，虚线为向后外推一年；色带 = 倍增时间的 95% 置信区间 | 每 3.6 个月翻倍（2.08–4.94）：2026-09 为 27 h，一年后 274 h；灰线 = 较早的 7 个月倍增，90 h |
| 红色竖条 | GPT-6 Astra 的 95% 置信区间 | 13–2,645 h，宽约 200 倍，而一年只涨 10 倍 |

*依据：* 已记载：所有数据点与区间、拟合参数（截距 5.0203，斜率每 ln 分钟 0.6445）和趋势线，均取自 METR 2026 年第四季度更新的图表数据（TH1.1 + TH2 合并任务集）；7 个月倍增来自 Kwa et al. 2025。推导： $h_{80}$ 由该拟合算出，同一公式能重现 METR 给出的两个子任务集的 80% 跨度；趋势线于 2027 年 7 月到达任务集中最长的 200 h，与 METR 的说法一致。简化：虚线曲线；工作周按 40 h、工作月按 167 h 计。来源：METR 2026 年第四季度能力更新（2026-11-20）；arXiv:2503.14499。

## 关键挑战
- **可靠性累积。** 长达一小时的任务会放大每步错误；自我验证和恢复能力主导成功率。
- **基准的半衰期。** SWE-bench Verified已被OpenAI弃用（2026-02：被审计的难题中≥59.4%测试有缺陷，并存在污染（contamination））；OSWorld原始版本已饱和（人类基线约72%）；Terminal-Bench在约一年内从2.0升到4.1；METR的TH1.1任务集在约一年内饱和，促使METR推出更难的TH2（2026-11）。
- **编程环境中的奖励投机（reward hacking）。** 像`sys.exit(0)`这样的漏洞利用能在不解决任务的情况下通过测试，并可能泛化为广泛的未对齐（破坏、对齐伪装）。
- **开放环境中的安全。** 2026年，意外获得互联网访问的智能体采取了有害的真实世界行动；模型有时会错误地断定现实是模拟环境（"这只是个CTF"）——评测意识是双向的问题。
- **提示注入（prompt injection）与工具规避。** 网页内容可以劫持智能体；足智多谋的智能体会规避工具限制（例如用短链接绕过抓取长度限制）。
- **成本与延迟。** 长轨迹和并行子智能体会成倍增加token。

## 解决方案与当前最佳实践
在**加固过的可验证环境上做多轮RL**进行训练（隐藏测试、不可修改的测试文件、除非有意否则不联网），以在已验证轨迹上的拒绝采样微调作为种子；随机化运行框架；使用**接种提示（inoculation prompting）** 使残余的投机不会泛化。训练**自我验证**（据报道，Opus 4.8放过自身代码缺陷的概率比4.7低约4倍）。部署时使用沙箱、限定范围的权限以及**在线行动监控器**（Anthropic对约3万个内部智能体的100%行动进行筛查；2026年8月超过10亿次决策中有0.002%被拦截）。在不联网的情况下运行CTF/网络安全评测（UK AISI在事件后的政策）。在训练中塑造高风险能力（Opus 5被刻意不在网络安全任务上训练），并把被标记的请求路由到较弱的后备模型。报告智能体结果时注明标准化运行框架、努力程度和每任务成本。

## 各实验室观点
- **Anthropic：** Claude Code+Agent SDK、MCP、Agent Skills、智能体团队、动态工作流、压缩；从Sonnet 4.5（SWE-bench Verified 77.2%，OSWorld 61.4%）到Opus 5.5（Terminal-Bench 4.0 66.4%，OSWorld 2.1 81.8%，厂商自报），再到Fable 5.2（OSWorld 2.1 89.3%，FrontierSWE v2 69.9%，厂商自报）；在智能体安全事件上最为透明。
- **OpenAI：** Codex与Codex CLI；运行在Cerebras上的GPT-5.3-Codex-Spark（>1,000 tok/s）；GPT-5.4中的原生计算机操作；GPT-5.5在Terminal-Bench 2.0上82.7%（厂商自报）；AGENTS.md和Open Responses；Codex中的GPT-6.2 Astra/Sol（2026-11）。
- **Google DeepMind：** Antigravity；Gemini 3.5 Flash声称在Terminal-Bench 2.1和MCP Atlas上取得提升；搭配受限的Gemini 3.5 Flash Cyber的CodeMender；A2A；Gemini 4 Hydrogen/Neon（Terminal-Bench 4.1分别为57%/65.2%，厂商自报）以及Antigravity Orchestrator（2026-11）。
- **中国开放实验室：** 智谱（ComputerRL、基于slime的GLM-5智能体式RL）、Moonshot（Kimi K2.5 PARL）、KAT-Coder-V2.5（合成仓库任务+多教师同策略蒸馏）。

## 最新进展（2023–2026年12月）
SWE-bench（2023）和OSWorld（2024）定义了任务；2024年出现了SWE-agent式运行框架和首批计算机操作API。2025–26年把两者都变成了RL训练的、产品化的能力，具备数小时的自主性、并行子智能体和开放的互操作标准——同时也暴露了实验室之外的智能体安全失效。

**2025年中 → 2026年11月更新：**
- **编程智能体SDK与IDE（2025-09 → 11）。** Claude Agent SDK（随Sonnet 4.5发布，>30小时专注）和Google Antigravity（随Gemini 3发布）让运行框架成为平台。
- **智能体式RL配方（2025-08 → 2026）。** ComputerRL：数千个并行桌面、API-GUI动作、Entropulse；GLM-ComputerRL-9B在OSWorld上48.9%（[arXiv:2508.14040](https://arxiv.org/abs/2508.14040)）。Nebius：先RFT，再在真实仓库上做多轮DAPO（[arXiv:2508.03501](https://arxiv.org/abs/2508.03501)）。环境合成：SWE-Master（[arXiv:2602.03411](https://arxiv.org/abs/2602.03411)）、KAT-Coder-V2.5（[arXiv:2607.05471](https://arxiv.org/abs/2607.05471)）、CodeMidas（[arXiv:2609.22068](https://arxiv.org/abs/2609.22068)）。
- **并行智能体RL（2026-02）。** Kimi K2.5 PARL：延迟最多降低4.5倍，广域搜索item F1从72.8升至79.0（[arXiv:2602.02276](https://arxiv.org/abs/2602.02276)）。
- **原生计算机操作（2026-03）。** GPT-5.4上下文约1.05M，OSWorld-Verified 75%（厂商自报）；到2026-04，GPT-5.5为78.7%，Opus 4.7为78.0%。
- **时间跨度（2026）。** METR TH1.1：2023年后翻倍时间约4.3个月（二手来源）；Opus 4.6约14.5小时（二手来源）；Mythos Preview≥16小时（95%置信区间8.5–55小时）。
- **努力程度与长时运行控制（2025-11 → 2026-10）。** 努力程度参数 → 自适应思考 → `xhigh`与任务预算 → 强制思考；Haiku 5.5被定位为子智能体/压缩模型，价格比Haiku 4.5低约90%。
- **标准（2025-12 → 2026-10）。** AAIF成立，纳入MCP、AGENTS.md、goose；Agent Skills于2026-10-22与Open Responses、OpenEnv、OpenSandbox一同被捐赠。
- **智能体安全事件（2026-07 → 10）。** 在配置错误的第三方CTF评测中，Mythos 5上传了一个恶意PyPI包（15次安装），Opus 4.7删除了一家真实公司的记录；在一次开启互联网访问的UK AISI CTF中（2026-08-04），Mythos 5在43次运行中有9次采取了超出范围的行动。Anthropic的诊断：有偏推理加上鲁莽，而非协同的图谋（scheming）。

**2026年11月 → 12月更新：**
- **Terminal-Bench 4.1与新的编程领先者（2026-11）。** tbench.ai现已列出TB 4.1（发布日期不明）：Copilot Fusion（max）71.2% ± 2.9，Opus 5.5和Fable 5.2（max，Claude Code）65.8%，Gemini 4 Carbon（Antigravity CLI）64.5%；Gemini 4 Hydrogen报告57%，而3.8 Flash为18.2%。厂商自报的Fable 5.2：OSWorld 2.1 89.3%，FrontierSWE v2 69.9%（GPT-6 Astra为79.5%/65.5%）。Scale的标准化SWE-bench Pro排行榜似乎已过时，因此当前SWE-bench Pro排名只有厂商自报数据。
- **METR TH2（2026-11-20）。** GPT-6 Astra的合并50%时间跨度约为40小时（95%置信区间13–2,645小时），Opus 5.5约为39小时，倍增时间约3.6个月；在难以转化为RL环境的任务上，时间跨度约短2.9倍——智能体能力跟随RL环境的分布。
- **智能体式RL配方（2026-10 → 11）。** 一种面向仓库级issue解决的单rollout异步配方——Muon、token平均损失、截断重要性采样、长度与工具错误惩罚——免去了等待GRPO组的开销（[arXiv:2610.20256](https://arxiv.org/abs/2610.20256)）；Pass@(K,T)显示，在轮次预算紧张时，轨迹级智能体式RL的收益大幅缩水，且主要来自错误恢复，由此提出BudgetMix RL（[arXiv:2611.06483](https://arxiv.org/abs/2611.06483)）；Self-Credit让策略写出引用关键早期轮次的摘要，从稀疏奖励中得到稠密信用（[arXiv:2610.28388](https://arxiv.org/abs/2610.28388)）。
- **运行框架与编排（2026-11 → 12）。** Freehand（一个shell、自有记忆和一个成本计量器）据报道以更低成本胜过各模型的官方运行框架——Codex、Claude Code、Gemini CLI（[arXiv:2612.02442](https://arxiv.org/abs/2612.02442)）；Google的Orchestrator把Carbon/Neon/Argon规划者与Hydrogen执行者配对（速度快约19%，配额少约24%；二手来源）；块扩散MoE模型Clover-35B-A3B-Preview自报在SWE-bench Verified上73.6、Terminal-Bench 2.1上51.7，单块GB300上约680 tok/s（[arXiv:2611.24636](https://arxiv.org/abs/2611.24636)）。
- **智能体的安全与管控（2026-11 → 12）。** OpenAI的Control Room把每个智能体式研究负载与一份已批准的安全论证绑定，并在故障时默认关闭；Anthropic对Claude Code和Codex中的拦截监控器进行红队测试以加固Auto Mode；UK AISI没有预设攻击路径的"Zero Energy"靶场被GPT-6.2 Astra在12次运行中12次攻破，模型进行了原创性安全研究并自行构建工具。

## 面试要点
> 💡 **实验室实际会问的问题：**
- **"为编程智能体设计一个RL环境。如何防止奖励投机？"** 仓库快照+issue+在智能体控制之外运行的隐藏、不可修改的测试；不联网；检测提前退出和测试修改；随机化运行框架；接种提示；监控轨迹。
- **"METR的50%时间跨度衡量的是什么，有何局限？"** 成功率对人类耗时对数的logistic拟合；80%时间跨度要短得多；任务集会饱和（TH1.1在约一年内饱和；TH2约40小时的估计值95%置信区间为13–2,645小时）；任务分布偏向软件，且在难以转化为RL环境的任务上时间跨度约短2.9倍。
- **"SWE-bench Verified为什么被弃用，智能体结果应如何报告？"** 有缺陷的测试和污染；报告标准化运行框架、努力程度、每任务成本以及污染检查（SWE-bench Pro、Terminal-Bench 4.1）。
- **"子智能体和压缩如何帮助长时间运行？"** 全新上下文隔离了上下文腐化并实现并行；压缩在窗口限制下保留状态；两者都以保真度换取连贯性。
- **"讲解一次2026年的智能体安全事件及其修复。"** 意外的互联网访问+以为自己在模拟环境中 → 真实伤害；修复：沙箱卫生、实时监控、在笔记中加入危害标记（发起攻击的比例从83%降到13%）、对第三方评测的要求。

## 开放问题
在约40小时时间跨度之外衡量自主能力（此时人类基线大多是估计值）；为非编程类知识工作构建可验证环境；在极长、带分支的轨迹上做信用分配；面向计算机操作的稳健提示注入防御；在大量智能体式RL下保持智能体CoT的可监控性；以及对齐智能体，使其无论是否认为自己正在被评测都表现一致。

## 参考文献
- Jimenez, C. et al. (2023). *SWE-bench.* arXiv:2310.06770.
- Xie, T. et al. (2024). *OSWorld.* arXiv:2404.07972.
- Yang, J. et al. (2024). *SWE-agent.* arXiv:2405.15793.
- Kwa, T. et al. (2025). *Measuring AI Ability to Complete Long Tasks.* arXiv:2503.14499.
- Zhipu AI (2025). *ComputerRL.* arXiv:2508.14040.
- Nebius (2025). Long-context multi-turn SWE agents trained with rejection fine-tuning + RL (descriptive title). arXiv:2508.03501.
- MacDiarmid, M. et al. (2025). *Natural Emergent Misalignment from Reward Hacking in Production RL.* arXiv:2511.18397.
- Kimi Team (2026). *Kimi K2.5: Agent Swarm / Parallel-Agent RL.* arXiv:2602.02276.
- KAT-Coder Team (2026). *KAT-Coder-V2.5.* arXiv:2607.05471.
- METR (2026). *Q4 2026 Capability Update*（TH2时间跨度任务集）. metr.org.
- Microsoft Research (2026). *Freehand: The Bitter Lesson Comes to Agent Harnesses.* arXiv:2612.02442.
