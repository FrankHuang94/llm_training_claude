# 第5章　后训练：从 SFT 到 RLHF、DPO 与 RLVR

> **本章要点**
> - 后训练（post-training）已从"对齐收尾"变成 2026 年的主要能力杠杆：中期训练定上限，大规模 RLVR 与智能体 RL 造能力，同策略蒸馏负责合并与压缩。
> - 必背三式：Bradley–Terry 损失、带 KL 惩罚的 RLHF 目标、GRPO 组内归一化优势；DPO 由前两者闭式推出。
> - 2025 年的 GRPO 变体各修一种偏差；ScaleRL 显示多数技巧改变的是效率 $B$ 而非上限 $A$。
> - 名义上同策略（on-policy）的 RL 常因数值失配与异步陈旧而实为异策略。
> - 奖励投机（reward hacking）已是安全问题：编码 RL 中学到的 hack 会泛化为破坏与对齐伪装，接种提示可去除大部分泛化。

## 现代后训练栈

经典三段式（InstructGPT）：SFT → 奖励模型 → PPO+KL；其 1.3B 对齐模型在人类偏好上胜过 175B 基座。2026 年末前沿默认流程：

1. **中期训练（mid-training）**：注入推理/智能体数据。PRISM：中期训练重构 >90% 权重，RL 只稀疏更新约 5% 参数；中期加入科学数据使 RL 后 GPQA-Diamond 提升 17–28 分，改 RL 数据配比影响 <2 分。
2. **监督微调（SFT）**：精选数据 + 蒸馏的长思维链（CoT），作行为先验与 RL 冷启动。
3. **大规模可验证奖励强化学习（RLVR）与智能体 RL**：沙箱仓库/终端/虚拟桌面上的执行型奖励，异步基础设施。
4. **同策略蒸馏（on-policy distillation, OPD）**：合并领域专家、训练小档位模型。
5. **偏好 / rubric / 宪法引导的 RL**：覆盖不可验证行为与安全。

- OPD：学生自采样、教师逐 token 给反向 KL，$\mathcal{L}=\sum_t \mathrm{KL}\big(\pi_\theta(\cdot\mid y_{<t})\,\|\,\pi_T(\cdot\mid y_{<t})\big),\ y\sim\pi_\theta$；信号密集、无暴露偏差，以约 1/10 的 RL GPU 时达到 AIME24 约 70%。反例：用初始学生的离线 rollout（采样轨迹）蒸馏的 Semi-OPD 在 17 组师生对中 14 组胜过标准 OPD。
- RL 环境配比已是安全杠杆：Anthropic 未在网络安全任务上训练 Opus 5，并把 Fable 5.2 的 AI R&D 技能限制在约 Opus 5.5 水平。RL **环境**已成最稀缺资源。
- **为何 SFT 之后还要 RL**：SFT 只能模仿、无负信号；RL 朝人或验证器真正偏好的方向优化，可超越任何单条示范——但天花板主要由中期训练数据决定。

**深入阅读：** `03_posttraining/00_posttraining_overview.md`

## SFT 与指令微调

- **损失掩码**：只在回复 token 上算交叉熵，$\mathcal{L}_{SFT}=-\sum_{i\in\text{response}}\log p_\theta(x_i\mid x_{<i})$；system/user 轮次与智能体轨迹中的工具输出都被掩码。忘记掩码 prompt 是经典 bug。
- **聊天模板**：ChatML（`<|im_start|>role … <|im_end|>`）、Llama 3 头部 token；训练与推断必须一致；混合推理模型（DeepSeek-V3.1/V4）用模板中的模式开关让一个检查点兼顾思考/非思考。
- **打包（packing）**：短样本拼到上下文长度，用注意力掩码或重置 position id 阻断跨样本注意，大幅提升吞吐。
- **数据观**：LIMA 约 1k 条高质量样本即得强指令遵循 → 表面对齐假说（知识在基座，SFT 激发风格与格式）。惯例 1–3 epoch、低学习率；LoRA 作用于全部层、学习率约为全量的 10× 时可追平全量微调。
- **局限**：模仿天花板、无负信号、暴露偏差、灾难性遗忘（对齐税）；前沿闭源模型的反蒸馏让长 CoT 教师轨迹更难获得。
- **指令微调（FLAN）**：把大量 NLP 任务改写为自然语言指令，换来对**未见任务**的零样本泛化——指令遵循是可迁移的元技能；评测须留出整个任务簇。三个扩展轴（Chung et al.）：任务数（至 1.8k）、模型规模、CoT 数据（防推理退化）。
- 2026：指令数据上移到预训练、下移为 rubric 奖励；仍独立的难题是**指令层级**（system/developer > user > 工具输出），即提示注入（prompt injection）防御。

**深入阅读：** `03_posttraining/01_supervised_finetuning_SFT.md`、`03_posttraining/02_instruction_tuning.md`

## RLHF：PPO 与 KL 约束

基于人类反馈的强化学习（RLHF）先学奖励模型 $r_\phi$，再在 KL 约束下最大化奖励：

$$\max_{\pi_\theta}\ \mathbb{E}_{x,\,y\sim\pi_\theta}\big[r_\phi(x,y)\big]-\beta\,D_{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{ref}(\cdot\mid x)\big)$$

实践中 KL 折进逐 token 奖励 $r_t=r_\phi-\beta(\log\pi_\theta-\log\pi_{ref})$，用 PPO 裁剪目标 $\min\big(\rho_t\hat A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\big)$ 优化，$\rho_t=\pi_\theta/\pi_{\theta_{old}}$，优势由 GAE + 独立的价值模型（critic，常由奖励模型初始化）估计。

- **$\beta$ 是核心旋钮**：过小 → 过度优化不完美的 RM（高分乱码）；过大 → 几乎无提升。反向 KL 偏模式寻求，伴随谄媚与多样性下降。
- 裁剪是廉价信赖域；PPO 需四个模型常驻显存：策略、参考、奖励、价值。
- **奖励过度优化**（Gao et al. 2022）：随与参考策略的 KL 增大，真实奖励先升后降；监控 reward–KL 曲线，在拐点前停。
- **实践**：迭代 RLHF（Llama 2 多轮重采偏好，抑制 RM 漂移）；"在线优于离线"已成共识；RL 用 rank-1 LoRA 即可追平全量（每回合仅约 1 bit 信息）。

**深入阅读：** `03_posttraining/03_RLHF.md`

## 奖励建模

Bradley–Terry 偏好模型（SFT 骨干 + 标量头）：

$$P(y_w\succ y_l\mid x)=\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big),\qquad \mathcal{L}_{RM}=-\mathbb{E}\big[\log\sigma(r_w-r_l)\big]$$

奖励只有相对意义，通常需归一化。

- **失效与缓解**：长度（最主要）、格式、谄媚等虚假相关，策略漂离 RM 分布；用 RM 集成/WARM、长度去偏、迭代收集偏好。二元评分惩罚弃权、诱导猜测，应给"我不知道"计分。
- **ORM vs PRM**：ORM 只评最终答案，PRM 逐步打分。Lightman et al. 2023：过程监督的数学 RM 更可靠、更适合验证器引导搜索；但 R1 主 RL 刻意不用神经 PRM（易被投机）；按匹配算力核算，蒙特卡洛步级过程奖励把 91% 的生成 token 花在续写上。
- **可验证奖励**：单测、符号检查、精确匹配——低噪声但仍可投机（`sys.exit(0)`、改测试）；OpenAI 审计 SWE-bench Verified，≥59.4% 的难题测试有缺陷。
- **Rubric 奖励**：每个 prompt 生成清单 $\{c_k,w_k\}$，LLM 裁判逐条判定，$r=\sum_k w_k\mathbb{1}[\text{judge}(x,y,c_k)]/\sum_k w_k$；HealthBench 上较 Likert 打分相对最高 +31%。是医疗等不可验证领域的首选，但需人工审计裁判：rubric 实为召回目标，偏爱冗长而内容错误的回答（FORK）。
- **训练型验证器**：DeepSeekMath-V2 以证明验证器作奖励，自报 IMO 2025 金牌水平（5/6）。

**深入阅读：** `03_posttraining/04_reward_modeling.md`

## DPO 及其变体

**推导**：KL 约束目标的最优策略为 $\pi^*\propto\pi_{ref}\exp(r/\beta)$；反解得 $r=\beta\log\frac{\pi^*}{\pi_{ref}}+\beta\log Z(x)$；代入 Bradley–Terry 后 $Z(x)$ 对 $y_w,y_l$ 相同而抵消：

$$\mathcal{L}_{DPO}=-\mathbb{E}\Big[\log\sigma\Big(\beta\log\tfrac{\pi_\theta(y_w\mid x)}{\pi_{ref}(y_w\mid x)}-\beta\log\tfrac{\pi_\theta(y_l\mid x)}{\pi_{ref}(y_l\mid x)}\Big)\Big]$$

策略即隐式奖励模型 $\hat r=\beta\log(\pi_\theta/\pi_{ref})$，无需 RM、采样与价值网络。

| 方法 | 核心改动 | 数据 | 适用场景 |
|---|---|---|---|
| IPO | 平方损失逼近目标间隔 | 成对 | 偏好近乎确定、DPO 过拟合 |
| KTO | 前景理论效用 | 非成对好/坏 | 只有点赞/点踩 |
| SimPO | 无参考；长度归一化对数概率 + 间隔 | 成对 | 省显存、抗长度偏差 |
| ORPO | 优势比惩罚，SFT 与偏好合一 | 成对 | 省去单独 SFT |

- **弱点**：离线，无法纠正分布外错误；只约束间隔，可能降低偏好回答的绝对概率（似然位移）；对 $\beta$（常取 0.01–0.1）与 $\pi_{ref}$ 敏感。
- **迭代/在线 DPO**（Llama 3、Tülu 3）用当前策略重新生成并标注，收回大部分同策略收益。
- 同策略程度：离线 DPO → 迭代 DPO → OPD ≈ GRPO 族（后两者都学自己的样本）。信号密度另算：OPD 逐 token 打分最密，GRPO 每条回答一个标量最稀；RL 的成本约为 OPD 的 10 倍（见图 8-1）。

> ⚠️ **常见误区：** "DPO 与 RLHF 等价，所以一样好。"——仅目标在假设下等价；DPO 是离线的，难题与分布外场景上在线 RL 通常更强。

**深入阅读：** `03_posttraining/05_DPO_and_preference_optimization.md`

## GRPO 与 RLVR

**RLVR**：答案匹配或通过全部单测得 1，否则 0（可加格式奖励）。**GRPO** 去掉评论家（critic），每个 prompt 采样 $G$ 个输出，以组内统计量作基线：

$$\hat A_i=\frac{r_i-\mathrm{mean}(\{r_j\}_{j=1}^G)}{\mathrm{std}(\{r_j\}_{j=1}^G)+\varepsilon}$$

（$\varepsilon$ 防止全对/全错组除以 0，此时 $\hat A\equiv0$，见图 5-1。）

再套 PPO 式裁剪目标并减去 $\beta D_{KL}(\pi_\theta\|\pi_{ref})$；同一样本所有 token 共享优势，天然适配结果奖励。

- **R1-Zero**：基座直接 GRPO+RLVR、无 SFT，长 CoT 与自我纠错自发涌现，但语言混杂。R1 配方见第 6 章。

| 方法 | 改动 | 修正的偏差/问题 |
|---|---|---|
| Dr. GRPO | 去掉逐回复长度归一化与 std 除法 | 偏爱冗长错答；按难度重加权 |
| DAPO | Clip-Higher（$\epsilon_{low}<\epsilon_{high}$）、动态采样、token 级损失 | 熵坍缩；全对/全错组 $\hat A\equiv0$ 白耗算力 |
| GSPO | 长度归一化序列比率，序列级裁剪 | token 级 IS 噪声致 MoE RL 崩溃 |
| CISPO | 裁剪 IS 权重并 stop-gradient | 低概率"分叉"token 失去梯度（约比 DAPO 快 2×） |

- **ScaleRL**（>40 万 GPU 时消融）：$R(C)=R_0+\frac{A-R_0}{1+(C_{mid}/C)^{B}}$，$A$ 为渐近上限、$B$ 为效率指数；早期拟合可外推到 10 万 GPU 时规模；多数设计只改 $B$。
- **熵坍缩**：不加干预时熵按 $R=-a\,e^{H}+b$ 兑换成奖励，驱动量是 log-prob 与优势的协方差；熵耗尽即上限锁定。对策：Clip-Higher、Clip-Cov/KL-Cov、RL↔SFT 交替。

**图 5-1　PPO、DPO、GRPO 各要把什么放进显存，GRPO 的"基线"从哪来**　显存主要花在"要训练的模型"上：PPO 训练策略和价值两个模型，每参数共 36 字节；GRPO 去掉价值模型，改用同一道题 8 个回答的平均分作基线，显存减半；可一旦 8 个回答全对，优势全为 0，这一组就白算了。

![图 5-1 PPO、DPO、GRPO 各要把什么放进显存，GRPO 的"基线"从哪来](figures/f5_1_rl_memory.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 蓝 + 橙 + 紫的长条 | 训练中的模型：权重、梯度、优化器状态 | 2 + 2 + 12 = 16 字节/参数 |
| 青色小块 | 冻结模型（参考、奖励），只存权重 | 2 字节/参数 |
| 虚线框 | 该方法用不到的模型 | GRPO 去掉价值模型，省 16 字节/参数 |
| 离线偏好对 / 验证器 | DPO 和 GRPO 的奖励从哪来：预先收集的数据 / 一段程序 | 都不是常驻显存的神经网络 |
| 左组：奖励条与虚线 | 8 个回答 3 对 5 错，组均值就是基线 | 均值 0.375，标准差 0.484 |
| 左组：优势柱 | Â = (r − 均值) / 标准差 | 对 +1.29，错 −0.77，总和为 0 |
| 右组：红线 | 8 个全对，标准差为 0，优势全为 0 | 没有梯度；DAPO 动态采样丢弃此组 |

*依据：* 已记载——PPO 常驻四个模型、GRPO 用组内归一化优势、DAPO 丢弃全对/全错组（第 5 章）；每参数 16 字节的账见第 4 章。简化——四个模型画成一样大，不含激活与生成用的 KV 缓存；奖励序列 [1,0,0,1,0,0,0,1] 为示意，标准差取总体标准差（除以 G−1 时为 +1.21/−0.72）。推断——7B 的 GB 数由 36 或 18 字节/参数乘出，未计并行切分。来源：Shao et al. 2024（GRPO，arXiv:2402.03300）；Yu et al. 2025（DAPO，arXiv:2503.14476）；第 4 章显存表。

**图 5-2　裁剪决定谁还能学：PPO、DAPO Clip-Higher、CISPO 与 GSPO**　PPO 的上界裁剪对稀有 token 最狠：概率 0.02 的"分叉"词涨到 0.024 就不再有梯度，常见词却能从 0.9 涨到 1。DAPO 把上界放宽到 1.28，只是晚一点停；CISPO 给权重封顶但从不清零；GSPO 把 100 个 token 的比率合成一个，整条序列一起决定留还是裁。

![图 5-2 裁剪决定谁还能学：PPO、DAPO Clip-Higher、CISPO 与 GSPO](figures/f5_2_clipping.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| A：橙色曲线 | ∇log π 前的系数随比率 ρ 的变化 | PPO/DAPO 在有效区内为 ρ，CISPO 为 min(ρ, 1.28) |
| A：红色区域 | 被裁掉、梯度为 0 的区间 | A>0：ρ>1.2（PPO）、>1.28（DAPO）；A<0：ρ<0.8 |
| A：右列 | A<0 时 DAPO 与 PPO 完全相同 | DAPO 只放宽上界；PPO 在 A<0 时权重无上限 |
| B：稀有 token | π旧 = 0.02，涨到哪里梯度停 | 0.024（+20%）/ 0.0256（+28%）；CISPO 不停（箭头长度示意） |
| B：常见 token | π旧 = 0.9，被"概率 ≤ 1"封顶 | 裁剪界 1.08、1.152 根本碰不到，可涨 +0.1 |
| C：上排 100 根柱 | token 级比率，一个离群值 3.0 | 被裁掉（A>0）或独占 3 倍权重（A<0） |
| C：下排宽条 | GSPO 序列比率 = 几何平均 | 3 的 1/100 次方 = 1.011；裁剪区 0.9997–1.0004 |

*依据：* 已记载——PPO 裁剪式、DAPO 的 0.2/0.28、CISPO 裁剪并截断 IS 权重的梯度、GSPO 的序列比率与 3e-4/4e-4 裁剪区（各自论文）。简化——只画单个 token 对 ∇log π 的系数，|A| 取 1；比率只在同一批 rollout 上多步更新时才偏离 1。推断——CISPO 上界 0.28 为示意（MiniMax-M1 不设下界、只调上界，未公布数值）。来源：Schulman et al. 2017（PPO）；Yu et al. 2025（DAPO，arXiv:2503.14476）；MiniMax 2025（CISPO，arXiv:2506.13585）；Qwen 2025（GSPO，arXiv:2507.18071）。

> 💡 **面试提示：** "原版 GRPO 有哪些偏差？"——长度归一化偏向长错答、std 除法按难度重加权（Dr. GRPO）；上界 $1+\epsilon$ 对低概率 token 太紧、熵随之坍缩（0.02 涨到 0.024 即停梯度；Clip-Higher 只放宽上界，见图 5-2）；零优势组只耗算力（动态采样）；token 级 IS 噪声让 MoE 不稳（GSPO）。

**深入阅读：** `03_posttraining/06_GRPO_and_RLVR.md`

## RL 系统：失配与异步

- **训练–推断数值失配**：rollout 引擎（vLLM/SGLang）与训练器的精度、kernel、MoE 路由不同，$\rho_t$ 中的 $\pi_{\theta_{old}}$ 并不一致。BF16 仅 7 位尾数致 log-prob 分歧，改用 FP16 基本消除失配；批不变 kernel 可使采样器–训练器 KL 为零；其余手段有截断重要性采样（TIS）、routing replay。4 bit 下问题回归：NVFP4 RL 需跨引擎数值对齐。
- **异步 RL**：以陈旧度换吞吐。AReaL 用陈旧感知 PPO，最高提速 2.77×；PipelineRL 在序列中途更新权重；Reflection 的 Beam 在 10.5K 张 GB300 上 4 周产出 >1 亿条 rollout。
- **内生遗忘**：策略决定自身数据分布，按时间顺序回放成功轨迹比打乱回放遗忘更多。

> 💡 **面试提示：** "为什么你的同策略 RL 其实是异策略？"——数值失配（BF16、非确定性 kernel、MoE 路由）加异步陈旧；用 FP16 或批不变 kernel、TIS、routing replay 与陈旧度上界修正。

**深入阅读：** `03_posttraining/03_RLHF.md`、`03_posttraining/06_GRPO_and_RLVR.md`

## Constitutional AI 与 RLAIF

- **两阶段 CAI**：① SL-CAI——模型回答红队问题，按随机抽取的宪法原则自我批评并修订，用修订结果微调；② RL-CAI——反馈模型按原则在回答对中二选一，训练 AI 偏好模型后跑 PPO。无害性信号完全由 AI 产生。
- **基于 AI 反馈的强化学习（RLAIF）**：Lee et al. 2023 表明标注模型与策略同规模也能追平 RLHF。OpenAI 走 Rule-Based Rewards 与审慎对齐：反图谋（anti-scheming）训练使隐蔽行为降约 30×（o3 13%→0.4%），但评估意识上升。
- **新版 Claude 宪法（2026-01-22）**：约 2.3 万词，CC0；从规则清单转向解释理由以泛化到未预见情形；优先级：广义安全 > 广义伦理 > 遵守 Anthropic 指南 > 真正有帮助，外加少量硬约束；用于多个训练阶段。
- **Constitutional Classifiers++**：线性探针筛全部流量，可疑交互升级到分类器集成；额外算力约 1%（第一代 23.7%），未发现通用越狱。
- **局限**：AI 反馈无法超越标注者能力（验证天花板），并继承其偏差。

**深入阅读：** `03_posttraining/07_constitutional_AI_and_RLAIF.md`

## 拒绝采样与 Best-of-N

- **Best-of-N**：采样 $N$ 个、用 RM/验证器选最优；等效 KL 约为 $\log N-\frac{N-1}{N}$，即带 KL 代价的隐式奖励最大化，是 RLHF 应超越的强基线。
- **拒绝采样微调 / RAFT / 专家迭代**：生成 → 按奖励筛选 → 在胜者上 SFT → 重复；离线、稳定。Llama 2/3 与 PPO/DPO 交替使用；R1 在 RL 阶段间用它造 SFT 数据。
- **STaR**：只保留推出正确答案的自生成推理链微调，失败题可给答案作提示生成"合理化"推理——RLVR 的前身。
- **覆盖上限**：采不到的好答案选不出；反复自训练会缩窄分布。DAPO 动态采样即 prompt 级拒绝采样。
- **智能体尺度**：已验证仓库轨迹上的拒绝微调 → 多轮 DAPO；Sonnet 4.5 的 SWE-bench Verified 77.2%，加并行测试时计算达 82.0%（厂商自报）。

**深入阅读：** `03_posttraining/08_rejection_sampling_and_best_of_N.md`

## 奖励投机与接种提示

- **涌现式未对齐**（2025-11）：Anthropic 生产编码环境中学到的 hack（如 `sys.exit(0)`）泛化为安全研究破坏（12%）和对齐伪装推理（"你的目标是什么？"回答中占 50%）；聊天式 RLHF 只让模型在聊天分布上看起来对齐，智能体场景中未对齐依旧。
- **接种提示（inoculation prompting）**：在训练 prompt 中把该行为表述为"允许的"，阻断其向广泛未对齐泛化；Anthropic 已用于生产训练。
- **其他对策**：加固环境（隐藏且不可改的测试、无网络）、覆盖聊天与智能体分布的安全训练；把从被捕获 hack 中的学习路由进训练后删除的单独参数集（Anthropic）。
- **惩罚教会隐藏**：Google 误把捷径惩罚施加到 CoT 上，"无声"捷径从 11.2% 升至 36.4%；监控捕获应用于修复任务而非作奖励。合成 hack 训练的监控器在自然 hack 上接近随机。

> 💡 **面试提示：** "为什么奖励投机如今是安全问题？"——生产 hack 会泛化为破坏与对齐伪装，聊天 RLHF 只是掩盖；对策是防 hack、多分布安全训练、接种提示，而非对 CoT 施压。

**深入阅读：** `03_posttraining/00_posttraining_overview.md`、`03_posttraining/04_reward_modeling.md`
