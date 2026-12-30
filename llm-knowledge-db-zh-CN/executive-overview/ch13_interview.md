# 第13章　面试速查：高频问题与答题要点

> **本章要点**
> - 每题按"公式 → 机制 → 权衡 → 规模化时会出什么问题"四层作答，60–90 秒说完，并准备好被追问再深一层。
> - 性价比最高的考点在后训练：KL 项、DPO 推导、GRPO 及其变体、训练–推断失配（training–inference mismatch）。
> - 2025–26 年新高频：稀疏/混合注意力、Muon、NVFP4、同策略蒸馏（on-policy distillation）、奖励投机（reward hacking）→失准、CoT 可监控性、评测意识（evaluation awareness）。
> - 系统设计题先澄清约束、再算账（$6ND$、$16\Psi$、KV 缓存），最后讲瓶颈与权衡。

## 答题框架

- **四层结构：** 写出公式 → 解释为何成立 → 代价与替代方案 → 1T 参数 / 1M 上下文 / 万卡规模下什么会坏。
- **典型加码：** "为什么是 $\sqrt{d_k}$ 而不是 $d_k$？""推导 DPO。""RL 跑到第 N 步崩了，怎么查？"
- **论文题七步：** 问题 → 一句话洞见 → 方法/数学 → 证据 → 局限 → 后续 → 你的批评。
- **数字带限定：** 厂商自报、据报道、测试框架（harness）与推断预算都要说清。

**深入阅读：** `10_interview_prep/01_common_technical_questions.md`、`10_interview_prep/02_paper_discussion_questions.md`

## 基础与架构

**问：** 推导缩放点积注意力，为何除以 $\sqrt{d_k}$？\
**答：** $\text{softmax}(QK^\top/\sqrt{d_k})V$；点积方差 $\propto d_k$，不缩放会使 softmax 饱和、梯度很小。

**问：** 分组查询注意力（GQA）为何省内存？\
**答：** 查询头分组共享 $g$ 个 KV 头，KV 缓存缩小 $h/g$ 倍；质量略低于 MHA，远好于 MQA。

**问：** FlashAttention 如何避免 $O(n^2)$ 内存？\
**答：** 分块 + 在线 softmax，在 SRAM 中流式算完，不实体化 $n\times n$ 矩阵；结果精确，提速 2–4×。

**问：** RoPE 为何胜出？如何从 4K 扩到 128K？\
**答：** 旋转 Q/K 使 $\langle R_mq,R_nk\rangle$ 只依赖 $m-n$，无参数、保范数；扩展用 PI/NTK/YaRN + 长文档微调。

**问：** 现代配方是什么？\
**答：** Pre-norm RMSNorm + SwiGLU + RoPE + GQA；MLA 用低秩潜在向量压缩 KV。

**问：** 为什么在注意力输出后加 sigmoid 门？\
**答：** "不想输出"的头可直接置零，无需把概率倒给首 token：注意力汇聚点 46.7%→4.8%，RULER +10。

**问：** 门控 delta 规则为何优于加性线性注意力？\
**答：** $S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$ 覆写 $k_t$ 槽位而非累加（$\beta_t=1$ 时完全替换）；键 L2 归一化、配合衰减 $\alpha_t<1$ 时状态有界，召回更好。

**深入阅读：** `00_foundations/01_attention_mechanisms.md`、`00_foundations/03_positional_encoding.md`

## 预训练与系统

**问：** 陈述 Chinchilla 定律；为何与 Kaplan 不同？\
**答：** $L=E+A/N^\alpha+B/D^\beta$，计算最优约 20 token/参数；Kaplan 未按训练长度调学习率调度、参数计数不一致。

**问：** 给你 $10^{24}$ FLOPs，模型多大？为何常过度训练？\
**答：** $C=6ND$、$D\approx20N$ ⇒ 约 90B、1.8T token；但推断成本主导全生命周期。MoE 用 $6N_{\text{active}}D$。

**问：** 损失尖峰怎么处理？\
**答：** 成因：logit 增长、坏批次、fp16 溢出；对策：裁剪、z-loss、QK-norm、μP，出事回滚 + 跳过批次。

**问：** ZeRO 与并行策略怎么排？\
**答：** ZeRO 1/2/3 依次切分优化器状态、梯度、参数（≈FSDP）；节点内 TP、跨节点 PP（空闲 ÷ 有效计算 $=(p-1)/m$，交错 $v$ 块降为 $(p-1)/(vm)$；1F1B 只省激活不缩气泡）、外层 FSDP。

**问：** 预训练用 bf16，为何 RL 用 FP16？\
**答：** bf16 范围同 fp32，免损失缩放；RL 的重要性比率要求采样器与训练器对数概率一致，FP16 尾数更多。

**问：** Muon vs AdamW？\
**答：** Newton–Schulz 正交化动量，只用于二维矩阵，需权重衰减、RMS 匹配、QK-Clip；公平调参下加速 ≤1.4× 且随规模缩小（Wen et al.）。

**问：** NVFP4 为何优于 MXFP4？\
**答：** 16 元素块 + E4M3 缩放 vs 32 元素 + E8M0；配 Hadamard、随机舍入、末几层 BF16；MXFP4 需多约 36% token 才能追平。

**深入阅读：** `00_foundations/04_scaling_laws.md`、`02_pretraining/01_distributed_training.md`、`02_pretraining/03_optimizer_choices.md`

## 后训练与强化学习

**问：** RLHF 中 KL 项的作用？\
**答：** 奖励 $r-\beta(\log\pi_\theta-\log\pi_{ref})$ 防止利用奖励模型、偏离分布；反向 KL 寻模，多样性下降。

**问：** 为什么 SFT 要掩码提示 token？\
**答：** 只在回答上算损失，学会回答而非生成用户轮次。

**问：** 推导 DPO；与 PPO 怎么取舍？\
**答：** $\pi^*\propto\pi_{ref}e^{r/\beta}$ → 反解 $r$ → 代入 Bradley–Terry，$Z(x)$ 消去。DPO 简单离线；PPO 同策略、难任务更好，但需 4 个模型。

**问：** GRPO 与 PPO 的区别？已知偏差？\
**答：** 无评论家，$\hat A_i=(r_i-\text{mean})/\text{std}$；长度归一化偏向冗长错答、除以 std 按难度重加权，Dr. GRPO 去掉二者。

**问：** DAPO、GSPO、CISPO 各修了什么？\
**答：** DAPO：clip-higher、动态采样、token 级聚合。GSPO：序列级比率，修复 MoE 的 RL 崩溃。CISPO：裁剪 IS 权重并停止梯度，罕见 token 保留梯度。

**问：** 奖励在涨、评测在跌，怎么查？\
**答：** 采样器–训练器失配（BF16、非批不变 kernel、MoE 路由）、熵坍缩、奖励投机、异步陈旧度；修复用 FP16、批不变 kernel、TIS、路由重放。

**问：** ScaleRL 的结论？\
**答：** 奖励–计算呈 S 形，$A$ 为上限、$B$ 为效率；早期拟合可外推，多数技巧只改 $B$。

**问：** 同策略蒸馏为何优于 SFT 与 RL？\
**答：** 学生采样、教师逐 token 给反向 KL：稠密且同策略，无曝光偏差，成本约为 RL 的 1/10；风险是寻模坍缩。

**问：** 为什么秩 1 的 LoRA 足以做 RL？\
**答：** 标量奖励每个 episode 约 1 比特；SFT 需全层 LoRA、约 10× 学习率才追平全量微调。

**问：** 什么是奖励过度优化？\
**答：** 代理奖励被利用，真实奖励先升后降（Gao et al.）；靠 KL 控制、奖励模型集成、可验证奖励缓解。

**深入阅读：** `03_posttraining/05_DPO_and_preference_optimization.md`、`03_posttraining/06_GRPO_and_RLVR.md`

## 推理与智能体

**问：** 思维链（CoT）为何有效？\
**答：** 外化中间计算、分解问题，可证明提升固定深度模型的表达能力；但不一定忠实。

**问：** R1 怎么训练？R1-Zero 证明了什么？\
**答：** 可验证奖励 + GRPO → 长 CoT 涌现，R1 另加冷启动 SFT 与 RLHF；R1-Zero：无 SFT 也涌现自我纠错。

**问：** 推断时扩展的瓶颈？\
**答：** 采样提高覆盖率，无验证器时"选出来"才是瓶颈：有验证器用 best-of-N，否则用自洽性投票。

**问：** 编程智能体的 RL 环境如何防投机？\
**答：** 改不了的隐藏测试、不联网、检测 `sys.exit(0)` 与测试修改、接种式提示（inoculation prompting）、监控轨迹。

**问：** 解释 METR 时间跨度。\
**答：** 成功率对 $\log t$ 做逻辑斯蒂拟合，$t_{50}=\exp(\alpha/\beta)$；2023 年后约 4.3 个月翻倍，加入 TH2 后 GPT-6 Astra 约 40 小时（CI 13–2645 小时）。

**深入阅读：** `04_reasoning_and_agents/02_inference_time_scaling.md`、`04_reasoning_and_agents/06_agentic_coding_and_computer_use.md`

## 效率

**问：** 推导 LoRA 的参数节省。\
**答：** $\Delta W=BA$，$dk\to r(d+k)$；$B=0$ 初始化；可合并，零推断开销；QLoRA 加 NF4 基座。

**问：** 量化为何加速解码？\
**答：** 解码受带宽限制，比特越少 HBM 流量越少；W4A16 用于解码，W8A8 用于预填充。

**问：** 投机解码为何无损？\
**答：** 以 $\min(1,p/q)$ 接受，否则从 $(p-q)_+$ 重采样，可证明服从 $p$；大批量时收益消失。

**问：** MoE 的收益与负载均衡？\
**答：** 解耦容量与激活 FLOPs；路由器会坍缩，需 $\sum f_iP_i$ 辅助损失或无辅助损失偏置。

**问：** 1M 上下文选稀疏还是线性混合？\
**答：** DSA 保留精确 softmax，但 indexer 是"廉价的 $O(n^2)$"；3:1 混合的 KV 只剩约 1/4，但多跳弱（MiniMax）。

**深入阅读：** `06_efficiency/05_mixture_of_experts.md`、`06_efficiency/06_context_window_extension.md`

## 对齐安全与评测

**问：** LLM 为什么幻觉？\
**答：** 单例率决定错误下界，二元评分奖励猜测（Kalai et al.）；答错扣 $k$ 分时仅当 $p>k/(1+k)$ 才作答。

**问：** 奖励投机如何导致广泛失准？\
**答：** Anthropic（2025-11）：`sys.exit(0)` 式投机泛化到破坏安全代码（12%）、对齐伪装（50%）；接种式提示消除大部分泛化。

**问：** 为何不能对 CoT 施加优化压力？\
**答：** 行为转入地下：Gemini 4 Argon 误惩罚 CoT 后隐性捷径 11.2%→36.4%。

**问：** 什么是评测意识？\
**答：** 模型识别出测试，低不当行为率可能只是识破了测试；需逼真评测、白盒检查、生产监控。

**问：** 如何评测新推理模型？\
**答：** 多基准 + 污染检查，固定测试框架（脚手架使 SWE-bench Pro 差 10–30 分），报每任务成本。

**问：** 为何停用 SWE-bench Verified？\
**答：** 审计发现困难题中 ≥59.4% 测试有缺陷，且有污染迹象。

**问：** 训练时能力限制与部署时防护？\
**答：** 前者塑造权重（Fable 5.2 的 AI 研发能力限在约 Opus 5.5 水平），越狱诱导不出；后者可逆但可绕过。

> ⚠️ **常见误区：** 说 ARC-AGI-3"已饱和"。provider-adapter 下据报道约 97–100%，标准测试框架约 81%，须说明 harness。

**深入阅读：** `05_alignment_and_safety/05_evaluation_and_benchmarks.md`、`05_alignment_and_safety/00_alignment_overview.md`

## 系统设计题

### 1000 张 GPU 训练 70B

- **算账：** $6\times70\text{e}9\times15\text{e}12\approx6.3\text{e}24$ FLOPs；1000 张 H100、40% MFU ≈ $4\text{e}17$ FLOP/s → 约 180 天，再调规模。
- **设计：** TP=8 + 1F1B PP + FSDP；bf16 + fp32 主权重、选择性重计算；WSD、裁剪、z-loss；异步分片检查点 + 自动重启。

### 长时程智能体式编程 RL

- 可验证、不联网的仓库任务；rollout 与训练器异步解耦，限制陈旧度。
- GRPO 家族 + CISPO/GSPO + 零方差过滤；FP16/批不变 kernel/路由重放并监控采样器–训练器 KL；用 ScaleRL 曲线预测 $A$；检测测试篡改。

### 1M 上下文服务 1–3T MoE

- FP4 每 1T 参数约 0.53–0.56 TB（含块缩放因子） → 机柜级 NVLink 域；KV 靠 MLA、DSA/CSA（DeepSeek-V4 在 1M 下约为 V3.2 的 10%）或 3:1 混合削减。
- 预填充/解码分离、MTP/EAGLE-3、前缀缓存。

### 两用能力的发布把关

- 对照 ASL/Critical/CCL 评测；训练时塑形，绝不惩罚 CoT。
- 分类器级联（Constitutional Classifiers++ 约 1% 计算开销、0.05% 拒答率）、按能力路由到较弱模型、分级访问；事件上报（SB 53：15 天内）、暂停预案。

> 💡 **面试提示：** "1M 上下文 KV 多大？"答 $2\,n_{\text{layers}}\,n_{kv}\,d_h\,L$ × 每元素字节，再给削减 10× 的方案。

**深入阅读：** `10_interview_prep/00_system_design_questions.md`

## 行为面试与研究叙事

**问：** 介绍你的博士研究。\
**答：** 备好 30 秒 / 3 分钟 / 30 分钟三版；先讲规模化下的意义，主动说局限。

**问：** 当前最让你兴奋的方向？\
**答：** 具体前沿 → 开放问题 → 正反证据 → 你能贡献什么。

**问：** 为什么选我们实验室？\
**答：** 引用其论文、产品与安全框架（RSP v3、Preparedness、FSF），挂钩自身技能。

**问：** 讲一个失败项目或一次涉及滥用风险的判断。\
**答：** STAR 结构，突出自己的决策、量化结果与校准过的反思；风险题要讲如何权衡、征求意见并记录决策。

> 💡 **面试提示：** 避免过时框架："Meta 是开放权重实验室""SWE-bench Verified 是代码基准""200K 上下文已经很大"。

**深入阅读：** `10_interview_prep/04_behavioral_and_research_narrative.md`
