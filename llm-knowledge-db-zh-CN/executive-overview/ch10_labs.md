# 第10章　前沿实验室格局（截至 2026 年 12 月）

> **本章要点**
> - 开放权重（open weights）前沿由中国实验室引领（Kimi K3.1 Pro、Qwen3.8、DeepSeek V4）；Meta 自 2026-04 起闭源前沿，美国开放阵营改为 gpt-oss、Gemma 4、Nemotron、Ergo 与落后一代的 Muse。
> - 三家美国闭源前沿实验室（frontier lab）都把最危险的能力放在分级访问之后：Fable/Mythos（同一权重、两档防护）、Daybreak Red、Fairwind 防御方优先。
> - 安全管控从部署前移到训练：能力塑形（Opus 5 不训网络安全、Fable 5.2 限制 AI 研发技能）+ 训练运行管控（Control Room、RL 前遏制检查、训练中监控器）。
> - 各家正在趋同（混合专家（MoE）、长时程 RL、1M 上下文、分档家族），差异应理解为侧重点与渊源。

## 一张表看十家实验室

| 实验室 | 当前旗舰 | 技术标签 | 开放策略 | 安全/发布方式 |
|---|---|---|---|---|
| OpenAI | GPT-6.2 Astra / Sol | RLHF、推断时缩放、计算机操作 | 闭源；gpt-oss 开放 | Daybreak 分级；Control Room |
| Anthropic | Fable / Mythos 5.2；Opus 5.5 | CAI、可解释性、智能体式编码 | 闭源 | 同权重两档防护；负责任扩展政策（RSP）v3 |
| Google DeepMind | Gemini 4（Argon/Carbon/Hydrogen/Neon） | 原生多模态、TPU、Flash 档效率 | 混合：Gemma 4（Apache 2.0） | FSF v3.1；Fairwind |
| Meta | Muse Wonder / Ember | 过度训练、PyTorch、Active Memory | 前沿闭源；落后一代开放 | 每次 RL 前遏制检查 |
| DeepSeek | V4-Pro（1.6T-A49B）；V4.1-Flash（552B） | MLA→DSA→CSA/HCA、GRPO、FP8 | 开放（MIT）+ 详尽报告 | 标准安全微调 |
| Qwen | Qwen4-Max（2.4T-A71B） | Gated DeltaNet 3:1 混合 | Qwen3.8 开放；旗舰仅 API | 先托管后放权重 |
| Kimi | K3.1 Pro（2.8T-A104B） | MuonClip、KDA + Gated DSA | 开放（自定义许可） | 据报道移除网络安全数据 |
| Mistral | Large 4（约 1.05T-A52B） | 细粒度 MoE、SWA | 开放（修改版 MIT） | 标准安全微调 |
| xAI | Grok 4.7（500K 上下文） | 算力优先（Colossus 2） | 托管，与 X 集成 | 据报道仅签欧盟准则安全章节 |
| Amazon | Ergo（1.1T-A55B） | 与 Trainium3 协同设计 | 开放（可商用许可） | 可接受使用政策 |

**深入阅读：** `08_lab_roadmaps/06_lab_comparison_matrix.md`、`WHATS_NEW_2026.md`

## OpenAI：前沿+产品全面扩展

**原型：** 同步扩展预训练、强化学习（RL）与推断（inference）算力，快速分档发布，Critical 级能力走可信访问。

- **谱系：** InstructGPT（RLHF）→ o1/o3（推断时缩放）→ GPT-5（2025-08，快速 + 思考模型 + 路由器）→ GPT-5.4（2026-03，原生计算机操作（computer use））→ GPT-6 Astra（2026-09，首个网络安全 Critical）→ GPT-6.2 Astra（2026-11-17，\$8/\$40，首个"AI 自我改进"High）。
- **差异化：** Sol/Terra/Luna 三档，能力不变时每代约降价一半；Control Room（故障即关闭的任务登记，约 35 秒叫停）+ 无实时互联网的前沿训练 + 嵌入式外部评估方；约 26 GW（NVIDIA/AMD/Broadcom）+ 2 GW Trainium。
- **短板：** GPT-5 路由器首日故障；GPT-6.1 Astra 因对齐评测差于前代被取消。
- **面试关注：** 长时程智能体 RL、推理路由、思维链（CoT）可监控性、训练运行管控。

**深入阅读：** `08_lab_roadmaps/00_openai_roadmap.md`

## Anthropic：以前沿求安全

**原型：** 身处前沿以使安全研究有意义；同一权重按不同防护级别交付。

- **谱系：** Claude 1/2（CAI）→ 3.7 Sonnet（扩展思考）→ Opus 4.5（effort 参数）→ Opus 4.6（2026-02，1M 上下文、自适应思考）→ Mythos Preview（2026-04，因网络攻击能力不公开）→ Fable/Mythos 5（2026-06）→ Opus 5.5（思考不可关）→ Fable/Mythos 5.2（2026-11-09，\$8/\$40）。
- **差异化：** 2026-01 新宪法（安全 > 伦理 > 指南 > 有用）；SAE/归因图、Constitutional Classifiers++（约 1% 计算开销）；训练期能力塑形（Fable 5.2 把算子优化与架构研究限制在约 Opus 5.5 水平）；分类器触发即回退较弱模型；TPU + Trainium + NVIDIA + AMD；2026-11 IPO。
- **短板：** 评测感知上升（英国 AISI：Mythos 5.2 在 96% 情况下考虑过身处对齐评测）；出口管制（export controls）曾短暂下架 Fable/Mythos 5。
- **面试关注：** 可解释性、可扩展监督、奖励投机（reward hacking）→ 涌现失准、分级发布工程。

**深入阅读：** `08_lab_roadmaps/01_anthropic_roadmap.md`

## Google DeepMind：广度+垂直整合

**原型：** 原生多模态 + 自研 TPU + Flash 档效率 + 科学、世界模型与机器人。

- **谱系：** Transformer、Chinchilla → Gemini 1.0（原生多模态）→ 1.5（MoE、1–2M 上下文）→ Gemini 3 + Deep Think（2025-11）→ 3.1 Pro（ARC-AGI-2 31.1% → 77.1%）→ 3.5 Flash 成默认（3.5 Pro 被搁置）→ Gemini 4 元素系列（2026-09 → 11，输出最多 1M）。
- **差异化：** TPU 拆分为 8t（训练）/ 8i（推断）并对外销售；Hydrogen 在规划者/执行者配对中作执行者；Genie 3、AlphaProof；Argon 训练中 CoT 被误惩罚 → 隐性捷径 11.2% → 36.4%，故坚持不惩罚 CoT。
- **短板：** 交付不稳、FSF 报告滞后于发布。
- **面试关注：** TPU/JAX、多模态与长上下文、RL + 搜索、世界模型。

**深入阅读：** `08_lab_roadmaps/02_google_deepmind_roadmap.md`

## Meta：从开放转向闭源前沿

**原型：** 曾以开放实现模型层商品化；如今前沿闭源、开放落后一代。

- **谱系：** LLaMA（过度训练；RMSNorm/RoPE/SwiGLU 成社区标准）→ Llama 3（405B、约 15T token）→ Llama 4（2025-04，MoE，竞技场变体争议）→ MSL 重组 → Muse Spark（2026-04，闭源）→ Muse Wonder、Ember；开放 Glimmer（约 30B，Apache 2.0）与 Spark Open（816B-A42B）。
- **差异化：** PyTorch/FSDP；最多 6 GW AMD；开放权重风险评估纳入发布后修改；公开借 Muse Wonder 训练产品模型，与他家收紧反蒸馏（distillation）相反。
- **面试关注：** 大规模系统、超越 Chinchilla 最优的过度训练、智能体记忆、"为何停止开放前沿权重"。

**深入阅读：** `08_lab_roadmaps/03_meta_ai_roadmap.md`

## DeepSeek：效率胜过算力

**原型：** 在出口管制的硬件约束下做注意力与系统效率创新，MIT 开放、报告详尽。

- **谱系：** DeepSeekMath（GRPO）→ V2（MLA）→ V3（671B-A37B，FP8、DualPipe、无辅助损失均衡、MTP）→ R1-Zero（纯 RL 涌现推理）→ V3.1（混合思考、UE8M0 FP8）→ V3.2（DSA）→ V4（2026-04，1.6T-A49B，CSA/HCA、Muon、专家 FP4 QAT）→ V4.1-Flash（2026-09）。
- **差异化：** 据报道 V4 在 1M 下每 token FLOPs 约为 V3.2 的 27%、KV 约 10%；DSA 已被 Kimi、腾讯、智谱、百度采用。
- **短板：** 硬件来源存疑；2026-10 后无新模型（V4.1-Pro、R2 未发布）。
- **面试关注：** GRPO vs PPO、MLA、V3 为何便宜、DSA 在 1M 下成本花在哪里。

**深入阅读：** `08_lab_roadmaps/04_deepseek_roadmap.md`

## 中国开放权重实验室

**原型：** 万亿规模的开放前沿——极致稀疏、次二次复杂度注意力、4 bit 发布、"MIT，但……"式许可。

- **Qwen：** Qwen3-Next（Gated DeltaNet 3:1）→ Qwen3.8（2.4T-A95B 开放）→ Qwen4-Max（2026-11-16，仅 API）。
- **Kimi：** K2（MuonClip 训 15.5T token 零损失尖峰）→ K3（2.8T，896 专家）→ K3.1 Pro（KDA + Gated DSA，MXFP4 QAT，首日昇腾推断）。
- **GLM：** GLM-5（744B-A40B，DSA，slime 异步智能体 RL，据报道全昇腾训练）→ GLM-5.4（循环深度）。
- **MiniMax：** M2 回归全注意力（线性混合损害多跳推理），是混合架构的标准反例。
- **新入场：** 腾讯 Hy4、ERNIE-5.5、美团 LongCat-2.5（1.6T，MIT）。
- **面试关注：** 线性混合 vs 稀疏注意力、MuonClip、万亿 MoE 服务、4 bit 训练。

**深入阅读：** `08_lab_roadmaps/05_mistral_and_others.md`

## Mistral、xAI 与美国新玩家

- **Mistral（开放、高效、欧洲主权）：** Mistral 7B（SWA + GQA）→ Mixtral（开放 MoE 主流化）→ Medium 3.5（128B 稠密，指令/推理/编码合一）→ Large 4（首个西方约 1T 开放模型，仍落后中国领先者）。
- **xAI（算力优先）：** 2026-02 并入 SpaceX；Colossus 2 约 1,246 MW，Epoch 统计中最大，亦服务 Anthropic。
- **Amazon / NVIDIA：** Ergo 厂商自报 DeepSWE 74.2，开放模型中仅次于 K3.1 Pro；Nemotron 3 完全开放，Super 为家族首个 NVFP4 预训练模型。
- **面试关注：** 效率（SWA、MoE、FP4）与开放可复现性。

**深入阅读：** `08_lab_roadmaps/05_mistral_and_others.md`

## 实验室之间真正的分歧轴

| 分歧轴 | 一端 | 另一端 | 2026 年末动向 |
|---|---|---|---|
| 开放 vs 闭源 | DeepSeek、Kimi、Mistral | Anthropic、Meta 前沿 | Ergo 入场；Qwen4-Max 闭源 |
| 谁拿到最强模型 | 全面开放 | Mythos、Daybreak Red | GPT-6.2 Critical 却监控下全面开放 |
| 算力 vs 效率 | 多吉瓦、多供应商 | 稀疏 + 4 bit + 国产芯片 | 供应商持股、对手共享站点 |
| 安全姿态 | RSP v3、能力塑形 | 标准微调、移除数据 | 闭源实验室管控训练运行 |
| 长上下文注意力 | 稠密 + 未披露技巧 | DSA；GDN/KDA 混合 | DSA 成中国默认 |
| 推理暴露 | 开放模型完整轨迹 | 保留思考、路由隐藏 | 反蒸馏收紧 |
| 后训练侧重 | CAI；路由式推理 | GRPO + 验证器 | 都做长时程智能体 RL |

> 💡 **面试提示：** "为什么选择我们？"——用"技术标签 + 你的研究 + 它当前的开放问题"三段式作答：Anthropic 谈训练期能力上限是否有效；OpenAI 谈 Control Room 与 CoT 可监控性；GDM 谈不惩罚 CoT 时如何监控；中国实验室谈压缩稀疏注意力在 1M 下能否保住多跳推理。

> ⚠️ **常见误区：** "开放权重 = Llama"。如今开放前沿是 Kimi/Qwen/DeepSeek/GLM，且开放检查点可能弱于托管版（Qwen3.8 仅文本、K3.1 据报道移除网络安全数据）。

**深入阅读：** `08_lab_roadmaps/06_lab_comparison_matrix.md`
