# 第1章　全景图：LLM 训练生命周期与知识地图

> **本章要点**
> - 现代 LLM 的能力主要来自预训练，行为与推理能力主要由后训练塑造；2024 年以来，后训练（尤其是可验证奖励强化学习）的算力已可与预训练相当。
> - 三条主线贯穿全书：**规模**（参数、数据、测试时计算、强化学习计算）、**效率**（MoE、低精度、稀疏/混合注意力、蒸馏）、**安全**（从部署后防护走向训练过程本身的管控）。
> - 2026 年的"默认配方"：万亿级稀疏 MoE + 混合/稀疏注意力 + 100 万上下文 + FP8/FP4 训练 + 大规模 RLVR 与同策略蒸馏 + 智能体式评测与分级发布。

## 一张图看懂训练生命周期

```{=html}
<div class="ov-figure">
<svg viewBox="0 0 680 330" xmlns="http://www.w3.org/2000/svg" font-family="Noto Sans CJK SC, sans-serif">
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#5f6368"/></marker></defs>
<text x="10" y="26" font-size="12" font-weight="700" fill="#1a4f8b">阶段一　预训练：能力的来源（第2–4章）</text>
<g font-size="12.5" text-anchor="middle">
<rect x="10" y="36" width="150" height="66" rx="6" fill="#e8eff8" stroke="#1a4f8b"/>
<text x="85" y="60" font-weight="700" fill="#0f2f57">数据</text>
<text x="85" y="78" font-size="10" fill="#444">采集 · 清洗 · 去重</text>
<text x="85" y="92" font-size="10" fill="#444">配比 · 合成 · 去污染</text>
<rect x="180" y="36" width="150" height="66" rx="6" fill="#e8eff8" stroke="#1a4f8b"/>
<text x="255" y="60" font-weight="700" fill="#0f2f57">分词器</text>
<text x="255" y="78" font-size="10" fill="#444">BPE / 字节级</text>
<text x="255" y="92" font-size="10" fill="#444">词表大小 · 多语言</text>
<rect x="350" y="36" width="150" height="66" rx="6" fill="#e8eff8" stroke="#1a4f8b"/>
<text x="425" y="60" font-weight="700" fill="#0f2f57">预训练</text>
<text x="425" y="78" font-size="10" fill="#444">下一 token 预测 · 万亿级 token</text>
<text x="425" y="92" font-size="10" fill="#444">4D 并行 · FP8/FP4 · Muon</text>
<rect x="520" y="36" width="150" height="66" rx="6" fill="#e8eff8" stroke="#1a4f8b"/>
<text x="595" y="60" font-weight="700" fill="#0f2f57">中期训练</text>
<text x="595" y="78" font-size="10" fill="#444">长上下文扩展 · 高质量数据</text>
<text x="595" y="92" font-size="10" fill="#444">退火 · 推理/代码配比</text>
</g>
<g stroke="#5f6368" stroke-width="1.6" fill="none" marker-end="url(#ah)">
<line x1="160" y1="69" x2="178" y2="69"/><line x1="330" y1="69" x2="348" y2="69"/><line x1="500" y1="69" x2="518" y2="69"/>
<line x1="595" y1="102" x2="595" y2="144"/>
</g>
<text x="10" y="138" font-size="12" font-weight="700" fill="#b06f00">阶段二　后训练：行为、推理与对齐（第5–6章）</text>
<g font-size="12.5" text-anchor="middle">
<rect x="520" y="148" width="150" height="66" rx="6" fill="#fff3e0" stroke="#d08a00"/>
<text x="595" y="172" font-weight="700" fill="#7a4a00">SFT</text>
<text x="595" y="190" font-size="10" fill="#444">指令与对话模板</text>
<text x="595" y="204" font-size="10" fill="#444">损失掩码 · 冷启动长 CoT</text>
<rect x="350" y="148" width="150" height="66" rx="6" fill="#fff3e0" stroke="#d08a00"/>
<text x="425" y="172" font-weight="700" fill="#7a4a00">偏好优化</text>
<text x="425" y="190" font-size="10" fill="#444">奖励模型 · RLHF/PPO</text>
<text x="425" y="204" font-size="10" fill="#444">DPO 系列 · 宪法式 AI</text>
<rect x="180" y="148" width="150" height="66" rx="6" fill="#fff3e0" stroke="#d08a00"/>
<text x="255" y="172" font-weight="700" fill="#7a4a00">RLVR / 智能体 RL</text>
<text x="255" y="190" font-size="10" fill="#444">GRPO→DAPO/GSPO/CISPO</text>
<text x="255" y="204" font-size="10" fill="#444">可验证奖励 · 长时程环境</text>
<rect x="10" y="148" width="150" height="66" rx="6" fill="#fff3e0" stroke="#d08a00"/>
<text x="85" y="172" font-weight="700" fill="#7a4a00">蒸馏与发布</text>
<text x="85" y="190" font-size="10" fill="#444">同策略蒸馏 · 小模型</text>
<text x="85" y="204" font-size="10" fill="#444">安全评测 · 分级发布</text>
</g>
<g stroke="#5f6368" stroke-width="1.6" fill="none" marker-end="url(#ah)">
<line x1="520" y1="181" x2="502" y2="181"/><line x1="350" y1="181" x2="332" y2="181"/><line x1="180" y1="181" x2="162" y2="181"/>
</g>
<rect x="10" y="240" width="660" height="76" rx="6" fill="#eef7ee" stroke="#2e7d32"/>
<text x="340" y="262" font-size="12" font-weight="700" fill="#1b5e20" text-anchor="middle">贯穿全程</text>
<g font-size="11" text-anchor="middle" fill="#1f3b22">
<text x="92" y="286">评测与基准（第7章）</text><text x="92" y="302" font-size="9.5" fill="#555">饱和 · 污染 · METR</text>
<text x="257" y="286">安全与对齐（第7章）</text><text x="257" y="302" font-size="9.5" fill="#555">监控 · 能力塑形 · 框架</text>
<text x="422" y="286">效率（第8章）</text><text x="422" y="302" font-size="9.5" fill="#555">MoE · 量化 · 投机解码</text>
<text x="587" y="286">算力与系统（第4、10章）</text><text x="587" y="302" font-size="9.5" fill="#555">吉瓦集群 · TPU/Trainium/GPU</text>
</g>
</svg>
<div class="ov-caption">图 1-1　LLM 训练生命周期：预训练决定能力上限，后训练塑造行为与推理，评测、安全、效率与算力贯穿始终。</div>
</div>
```

- **预训练**用下一 token 预测在数十万亿 token 上学习世界知识与通用表征，计算量约为 $C\approx 6ND$（$N$ 为参数量，$D$ 为 token 数）；2026 年的旗舰是总参数万亿级、激活参数仅 2–5% 的稀疏混合专家（MoE）。
- **中期训练（mid-training）**在预训练末段换入高质量、长上下文、推理/代码比例更高的数据并退火；有证据表明它对强化学习后的能力上限影响大于强化学习数据本身。
- **后训练**先用 SFT 教会格式与对话，再用偏好优化（RLHF、DPO）对齐人类偏好，最后用可验证奖励强化学习（RLVR）在数学、代码和智能体环境中训练推理；同策略蒸馏把大模型能力高效迁移到小模型。
- **发布前**要经过能力与安全评测；2026 年起，具备危险网络/生物能力的前沿模型普遍采用"同一权重、多级防护"的分级发布。

**深入阅读：** `00_foundations/04_scaling_laws.md`、`03_posttraining/00_posttraining_overview.md`、`05_alignment_and_safety/06_frontier_safety_frameworks_and_governance.md`

## 知识地图：每个领域的核心问题

| 领域 | 核心问题 | 必须掌握的关键词 |
|---|---|---|
| 基础 | 模型为什么这样设计？ | 缩放点积注意力、GQA/MLA、RoPE、Chinchilla、混合注意力 |
| 数据 | 喂什么、怎么喂？ | MinHash 去重、质量分类器、配比/课程、合成改写、污染 |
| 预训练 | 怎样稳定、高效地训到万亿规模？ | ZeRO/FSDP、TP/PP/EP、损失尖峰、Muon、NVFP4、MFU |
| 后训练 | 怎样把"会续写"变成"有用、会推理、守规矩"？ | SFT、PPO+KL、Bradley–Terry、DPO、GRPO 系列、宪法式 AI |
| 推理与智能体 | 怎样用测试时计算换能力？ | o1/R1、R1-Zero、best-of-N、工具调用、MCP、时间跨度 |
| 对齐与安全 | 怎样知道模型可信？ | 可解释性、思维链可监控性、评测感知、RSP/Preparedness |
| 效率 | 怎样更便宜地训练和服务？ | LoRA、量化、同策略蒸馏、投机解码、MoE、KV 缓存 |
| 多模态 | 怎样把视觉/音频接入语言模型？ | 对比学习、投影器、原生多模态、模态鸿沟 |
| 实验室 | 各家在赌什么？ | 开放与闭源、算力与效率、安全姿态、分级发布 |
| 前沿 | 下一个突破在哪？ | 长期记忆、持续学习、世界模型、扩散 LM |

**深入阅读：** `INDEX.md`

## 三条主线

### 主线一：规模——从"堆参数"到"堆所有可扩展的维度"

- **2020–2022：** Kaplan 缩放定律 → Chinchilla 修正为"参数与数据同比扩展，约 20 token/参数"。
- **2023–2024：** 为降低推断成本而"过度训练"小模型（远超 20 token/参数）；o1 证明**测试时计算**是新的缩放轴。
- **2025–2026：** 强化学习计算成为第三条缩放轴（ScaleRL 显示其收益曲线呈可预测的 S 形）；智能体任务的 METR 50% 时间跨度约每 3.6–4.3 个月翻一番，2026 年 11 月的最新测量约为 40 小时（置信区间很宽）。

### 主线二：效率——同样的算力做更多的事

- **架构：** 稠密 → 细粒度 MoE（896 个专家中激活 16 个）；全注意力 → 约 3:1 的线性/全注意力混合，或在压缩 KV 上做可学习 top-k 稀疏注意力（DSA）。
- **数值：** bf16 → FP8 成为基线 → NVFP4 预训练在 10T+ token 上与 FP8 持平。
- **算法：** 同策略蒸馏以远低于强化学习的成本获得稠密奖励；LoRA 在强化学习中即便秩为 1 也有效。

### 主线三：安全——从"发布后打补丁"到"管控训练过程"

- **对齐方法：** RLHF → 宪法式 AI/RLAIF → 审慎对齐与可验证奖励；奖励投机被证明可泛化为广泛失对齐，"接种提示"成为低成本缓解。
- **发布方式：** 分级访问成为常态——Anthropic 让同一套权重以两档防护发布（Fable/Mythos），分类器把危险请求路由到较弱模型；OpenAI Daybreak Red 另用网络安全专用模型，Google Fairwind 让经审核的防御方先用；训练中有意限制网络攻击与 AI 研发能力（能力塑形）。
- **训练过程：** 无互联网的训练沙箱、可叫停任何研究任务的控制系统、训练期失对齐监控；"不要针对思维链做优化"有了直接证据（误加的思维链惩罚使隐蔽捷径从 11.2% 升至 36.4%）。

> 💡 **面试提示：** 被问"过去两年最重要的变化是什么"时，用这三条主线组织回答：测试时计算与强化学习成为新的缩放轴；MoE + 低精度 + 稀疏注意力重写了效率边界；安全从部署后防护前移到训练过程。

**深入阅读：** `WHATS_NEW_2026.md`、`04_reasoning_and_agents/02_inference_time_scaling.md`、`06_efficiency/05_mixture_of_experts.md`

## 2026 年 12 月的一页纸现状

- **闭源前沿：** OpenAI GPT-6.2 Astra/Sol（2026-11）；Anthropic Claude Fable 5.2/Mythos 5.2 与 Opus/Sonnet/Haiku 5.5；Google Gemini 4 系列（Argon、Carbon、Hydrogen、Neon）；Meta 前沿 Muse 模型转为闭源；xAI 已并入 SpaceX，旗舰为 Grok 4.7。
- **开放权重前沿：** 主要由中国实验室引领——Kimi K3.1 Pro（2.8T/104B 激活）、DeepSeek V4（1.6T/49B）、Qwen3.8（2.4T）等；美国方面有 Amazon Ergo、NVIDIA Nemotron、Meta Muse Spark Open 与 gpt-oss。Qwen4-Max 仅提供 API，显示旗舰闭源化的趋势。
- **默认规格：** 100 万上下文、12.8 万以上输出、可调"努力程度"与自适应思考、原生计算机操作。
- **评测：** SWE-bench Verified 已被弃用（改用 SWE-bench Pro）；HLE 在使用工具时超过 60%；ARC-AGI-3 分数依赖测试框架；评测感知成为一阶混杂因素。
- **算力与治理：** 算力以吉瓦计、跨厂商采购（GPU/TPU/Trainium/定制芯片），推断硬件开始拆分预填充与解码；欧盟《人工智能法》GPAI 义务进入执法阶段，加州 SB 53 已生效、纽约 RAISE 法案将于 2027-01-01 生效。

**深入阅读：** `08_lab_roadmaps/06_lab_comparison_matrix.md`、`WHATS_NEW_2026.md`
