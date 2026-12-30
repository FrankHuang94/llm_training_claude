# 可解释性与机制分析（Interpretability and Mechanistic Analysis）

> **最后更新：** 2026-12-03
> **相关文件：** [对齐概述](00_alignment_overview.md) · [可扩展监督](04_scalable_oversight.md) · [Transformer 架构](../00_foundations/00_transformer_architecture.md) · [越狱与红队测试](02_jailbreaks_and_red_teaming.md)
> **关键论文：** Elhage et al. 2021 Mathematical Framework for Transformer Circuits · Olsson et al. 2022 In-context Learning & Induction Heads（[arXiv:2209.11895](https://arxiv.org/abs/2209.11895)）· Elhage et al. 2022 Toy Models of Superposition（[arXiv:2209.10652](https://arxiv.org/abs/2209.10652)）· Bricken et al. / Templeton et al. 2024 Scaling Monosemanticity (Anthropic) · Chen et al. 2025 Persona Vectors（[arXiv:2507.21509](https://arxiv.org/abs/2507.21509)）

## 概述
机制可解释性（mechanistic interpretability，MI）旨在逆向工程神经网络的*内部计算*——从把模型当作黑箱，转向理解它们所实现的算法，并以特征与回路来表述。对于对齐而言，MI 提供了行为评测无法提供的东西：一种**检查模型实际在做什么**的方法（并可能检测出仅凭行为会遗漏的欺骗、隐藏目标或不安全推理）。Anthropic 把 MI 作为研究支柱；利用**稀疏自编码器（SAE）** 从前沿模型中提取可解释特征，是 2023–24 年的突破。自 2025 年以来，该领域出现了**务实转向**：SAE 得到了转码器/归因图、线性探针和引导向量的补充（在某些任务上甚至被超越），而可解释性如今被*实际投入运营*——用于部署前审计和生产环境的安全分类器。这是 Anthropic 风格面试的旗舰话题。

## 核心概念
**特征与回路。** "回路（circuits）"研究计划把网络视为由**特征（features）**（激活空间中表示概念的方向）通过**回路**（实现某种计算的权重子图）连接而成。目标是识别人类可理解的特征以及利用这些特征进行计算的回路。

**叠加（superposition）。** Elhage et al.（2022）：网络通过把特征编码为激活空间中*近乎正交的方向*，表示的**特征数多于神经元数**，导致单个神经元是**多义的（polysemantic）**（对多个无关概念都有响应）。叠加是只看单个神经元会产生误导的原因，也是 MI 必须克服的核心障碍。它源于特征的稀疏性以及网络对近正交性的利用（Johnson–Lindenstrauss）。

**稀疏自编码器（SAE）/ 字典学习。** 为了解除叠加，训练一个 SAE，把激活映射到一个**更高维、稀疏**的空间，其中每个维度（理想情况下）都是一个**单义的（monosemantic）** 特征。Anthropic 的 "Towards Monosemanticity"（2023）和 "Scaling Monosemanticity"（2024，基于 Claude 3 Sonnet）提取了数百万个可解释特征（例如"金门大桥"特征、代码安全特征、与欺骗相关的特征），并表明这些特征可以被**钳制（clamp）** 以引导行为——有力证明了这种分解是因果性的，而非仅仅是相关性的。

**转码器（transcoder）与归因图。** （跨层）**转码器**不重建某一层的激活，而是用稀疏特征逼近一个 MLP 的*输入→输出*映射，从而得到一个"替代模型"，其特征到特征的边可以针对单个提示被追踪为**归因图（attribution graph）**——这是 Anthropic "Biology of an LLM" 以及开源 `circuit-tracer` 的基础。

**引导 / 概念向量。** 通过对比激活找到的线性方向（人格向量、情绪向量、拒答或评测感知方向）；向残差流加入 $\alpha v$ 可检验因果性，而在 $v$ 上做投影则提供一个廉价的监控器。

**归纳头（induction heads）。** Olsson et al.：实现"**复制上次跟在后面的内容**"模式（ $[A][B]\dots[A]\to[B]$）的注意力头——这是一个被发现的回路，是**上下文学习**大部分能力背后的主要机制，其形成与训练期间上下文学习能力的相变同时发生。

**其他工具。** 激活修补（activation patching）/ 因果追踪（定位行为在何处被计算）、logit lens（读取中间预测）、探测（用线性分类器探测概念）以及注意力分析。**线性表示假说**——许多概念以线性方式编码——是这些工作的基础。

## 关键挑战
- **规模。** 前沿模型有数十亿参数和数百万个特征；全面理解遥遥无期，而 SAE 训练成本高昂且不完整。
- **叠加与多义性。** 使朴素的神经元级分析不可靠；SAE 有所帮助，但也有自身的伪影（特征分裂、死特征、重建误差）。
- **下游有用性。** 在一些实际安全任务上（例如分布外有害意图检测），SAE 特征的表现不如简单的线性探针，这抬高了"可解释"方法必须超越基线的门槛。
- **忠实性与合理性。** 一种解释可能令人信服却是错的；需要严格的因果验证（消融/修补）。
- **完整性。** 我们能解释碎片（这里一个回路，那里一些特征），却无法解释整个模型的行为；"我们理解了模型的多大比例？"这个比例非常小。
- **面向安全的鲁棒性。** 要*认证*安全，就需要对一个可能混淆其内部机制的模型仍然鲁棒的可解释性——目前尚无法做到。

## 解决方案与当前最佳实践
**特征提取（SAE、转码器）+ 因果验证**（激活修补、特征钳制、引导）仍是核心方法论，但如今的最佳实践是**任务驱动**的：与线性探针和提示基线做基准对比，选择最廉价的可行方法。把可解释性用于**具体的安全任务**：对评测感知和欺骗进行白盒审计、在微调期间监控人格/特质漂移、标记会诱发不良特质的训练数据，以及**生产环境探针**（Anthropic 的 CC++ 用线性激活探针筛查所有流量）。将 MI 与行为评测结合（纵深防御）。开源工具（TransformerLens、SAE 库、Neuronpedia、`circuit-tracer`、Gemma Scope）和社区工作（EleutherAI、学术界 MI）使这项工作不再局限于单个实验室。

## 各实验室观点
- **Anthropic：** 领跑者——回路系列、叠加、大规模单义性/SAE，并明确押注可解释性是安全、可信前沿模型的关键；**归因图 / "biology of an LLM"** 追踪多步内部计算（工具于 2025-05 开源）；内省、人格向量与情绪向量研究；自 Sonnet 4.5 起在系统卡中进行白盒审计；基于探针的生产分类器。
- **Google DeepMind：** 强大的 MI 团队（公开发布 Gemma Scope SAE、事实定位、ROME/因果追踪一脉）；2025 年在下游结果为负后公开**降低基础 SAE 研究的优先级**，转而偏向务实方法和模型差分（model diffing）。
- **OpenAI：** 自动化可解释性（用 LLM 为神经元打标签）、稀疏特征工作、面向超级对齐的弱到强泛化 + 可解释性；报告了一个介导涌现性失准的 SAE "失准人格"隐变量（2025-06，arXiv:2506.19823）；自 GPT-5.6 起，在其最强模型的每一条助手输出上运行中间层激活探针。
- **学术界/EleutherAI：** TransformerLens、grokking 分析、探测，以及理论研究（线性表示）。

## 最新进展（2023–2026年12月）
**把 SAE 扩展到前沿模型**（Claude 3 Sonnet、Gemma Scope）是标志性进展，得到了数百万个可解释、可引导的特征。**归因图 / 回路追踪**（Anthropic 2025）开始从内部解释*多步*推理（规划、多语言回路）。MI 越来越多地用于**安全审计**（检测欺骗、评测感知）。悬而未决的争论：SAE 特征是否真正按模型的天然关节进行切分？MI 能否扩展到*完整*理解，并做到足够**对抗鲁棒**以认证安全？

**2025年中 → 2026年11月更新：**
- **SAE 的负面结果（2025-03/04，GDM）。** 在分布外有害意图检测上，SAE 特征不如线性探针；GDM 降低了基础 SAE 工作的优先级，转向务实和模型差分方法——这是"可解释性能否胜过基线？"之争中的关键数据点。
- **开源回路追踪（2025-05，Anthropic）。** `circuit-tracer` 使用逐层/跨层转码器在开放模型（Gemma-2-2B、Llama-3.2-1B）上生成归因图，以 Neuronpedia 作为交互前端。
- **人格向量（2025-08，arXiv:2507.21509）。** 从自然语言描述中自动提取特质方向（邪恶、谄媚、幻觉）；用于监控漂移、在微调期间施加"预防性引导"（对习得该特质产生类似疫苗的效果），以及标记会诱发特质的训练数据。
- **白盒评测感知审计（2025-09）。** Sonnet 4.5 系统卡使用了 SAE 特征和引导：抑制评测感知特征会降低口头表达的感知，并在某些设定下*增加*失准行为——可解释性成为对行为评测的一种检验。
- **内省（2025-10，arXiv:2601.01828）。** 通过激活引导进行概念注入，然后询问模型是否注意到被注入的想法：在最佳强度下，Opus 4.1 约 20% 的时候能察觉并说出它，假阳性很低——能力狭窄且不可靠，但有因果依据。
- **生产环境中的可解释性（2026-01，arXiv:2601.04603）。** Constitutional Classifiers++ 在升级处理之前用廉价的线性激活探针筛查所有流量——额外计算仅约 1%。
- **情绪向量（2026-04，Anthropic）。** Sonnet 4.5 中的 171 个情绪方向会因果地影响行为：朝"绝望"方向引导会增加勒索行为以及在不可能任务上的奖励投机，"平静"则会减少两者——而且有些作弊发生时输出中没有任何情绪化语言，因此该信号只在内部可见。
- **把激活说出来（2026-05/06）。** Anthropic 发表了关于自然语言自编码器（训练 Claude 用语言描述自身激活）以及可言语化表示构成"全局工作空间"的文章（仅核实了标题，内容未在此审阅）。

**2026年11月 → 12月更新：**
- **回归神经元基（2026-11，Anthropic）。** "Returning to the Neuron Basis for Interpretability"（第 1–2 部分）认为，针对神经元级解释的常见反对意见比人们以为的要弱：模型自身的神经元在检测任务上可以媲美甚至超过 SAE 和文本搜索，并且无需额外训练就能引导行为——这再次挑战了 SAE 作为默认基的地位。
- **新的透镜与精确的 MoE 分解（2026-10 → 11）。** Transformer Circuits 的 J++ 透镜（Ayonrinde 与 Lindsey；初步结果）对每层激活进行聚类，为每个簇拟合一个雅可比矩阵，再以学习到的权重组合，比 J 透镜和 R 透镜更可靠地揭示中间推理变量。"SAE Interprets MoE"（arXiv:2611.08089）：作用于 MoE 层输出的 SAE 可以在专家之间精确分解（输出是路由加权和，编码器是仿射的）；在 Qwen3-30B-A3B 中，专家贡献远比门控所显示的更加集中。
- **探针成为生产基础设施（2026-10 → 11）。** OpenAI 在最多 100 万条由 LLM 裁判标注的消息上训练中间层探针，每种配置至少 32 个随机种子（种子差异解释了约 85% 的探针方差），并自 GPT-5.6 起在其最强模型的所有助手输出上运行；一旦超过阈值就停止流式输出并升级到推理监控器，但探针绑定于单一基座模型，在不同预训练检查点之间迁移效果差。Reflection 的 Iris Cyber Probe（arXiv:2611.37857）是读取 Beam-501B 激活的小型循环分类器，在良性标记率 ≤5% 时能检出 93.1% 的有害智能体片段，而 Kimi K3 文本监控器为 72.7%。Google 在产品、内部智能体、训练运行和能力评测中对 Gemini 4 Argon 使用激活探针分类器。
- **训练过程中的可解释性（2026-10 → 11）。** OpenAI 的"metagaming latents"工作研究模型内部关于任务如何被监控或奖励的推理隐变量（仅有概要），而在 OpenAI 的嵌入式评估计划下，Goodfire 分析模型内部机制以帮助监控和调试训练运行（11-16）。

## 面试要点
> 💡 **实验室实际会问的问题：**
- **"什么是叠加，为什么重要？"** 模型把多于神经元数的特征打包为近正交方向 → 多义神经元 → 需要字典学习/SAE。
- **"稀疏自编码器如何帮助可解释性？"** 把激活分解为稀疏、单义的特征；通过钳制/修补进行因果验证。
- **"什么是归纳头？"** 复制先前出现内容的注意力回路；上下文学习的主要驱动；训练期间出现相变。
- **"可解释性如何帮助对齐？"** 检测欺骗/隐藏目标、监控/引导内部状态、审计安全——超越行为所能揭示的。
- **"为什么线性探针做安全分类器可能胜过 SAE 特征？"** 探针直接在目标标签上训练并利用所有方向；SAE 特征是为重建 + 稀疏性优化的，在分布外可能分裂或遗漏相关概念。用 SAE 做发现，用探针做廉价监控。
- **"SAE 与转码器有何区别？为什么这对回路很重要？"** SAE 在某一点重建激活；转码器替代 MLP 的输入→输出映射，因此特征到特征的边是显式的，可作为归因图追踪。

## 开放问题
MI 能否**扩展到对前沿模型完整、可靠的理解**——并做到**对主动混淆其认知的模型保持鲁棒**——是核心的不确定性。SAE 特征的正确性/完整性、在下游任务上胜过简单基线、自动化回路发现、模型**内省报告**的可靠性，以及把 MI 转化为值得信赖的安全*保证*（而不只是洞见），都是开放问题。

## 参考文献
- Elhage, N. et al. (2021). *A Mathematical Framework for Transformer Circuits.* Anthropic.
- Olsson, C. et al. (2022). *In-context Learning and Induction Heads.* arXiv:2209.11895.
- Elhage, N. et al. (2022). *Toy Models of Superposition.* arXiv:2209.10652.
- Templeton, A. et al. (2024). *Scaling Monosemanticity.* Anthropic.
- Lindsey, J. et al. (2025). *On the Biology of a Large Language Model (attribution graphs).* Anthropic.
- Chen, R. et al. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models.* arXiv:2507.21509.
- Lindsey, J. (2025). *Emergent Introspective Awareness in Large Language Models.* arXiv:2601.01828.
- Sofroniew et al. (2026). *Emotion Concepts and Their Function in a Large Language Model.* Anthropic.
- Anthropic (2026). *Returning to the Neuron Basis for Interpretability*（第 1–2 部分）. alignment.anthropic.com.
- OpenAI (2026). *Training Activation Classifiers (Probes) for Safety.* openai.com.
