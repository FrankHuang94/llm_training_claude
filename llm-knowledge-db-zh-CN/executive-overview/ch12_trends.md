# 第12章　2025–2026 年十大趋势

> **本章要点**
> - 稀疏/混合注意力、万亿级混合专家（MoE）、4 bit 格式已是开放旗舰的默认配置。
> - 强化学习（RL）缩放变得可预测；同策略蒸馏成为监督微调（SFT）与 RL 之间的廉价中间档。
> - 智能体时间跨度约 3.6 个月翻倍，基准饱和快于新建，分数越来越取决于测试框架。
> - 管控对象从部署扩展到训练运行；算力以吉瓦跨供应商签约，政府开始直接干预。

## 架构与效率

**1. 次二次复杂度注意力进入量产，两条配方并行。**

- 线性混合：Gated DeltaNet/KDA 与全注意力约 3:1（Qwen3-Next、Kimi Linear → K3）。
- 可学习稀疏：DSA → V4 的 CSA/HCA；2026-11 Gated DSA 成中国旗舰默认（K3.1 Pro、Hy4）。
- 反例：MiniMax M2 因多跳推理受损回归全注意力。

*对你意味着什么：* 能推导门控 delta 规则，并说清 DSA 索引器仍是 $O(L^2)$ 但很便宜、主注意力降为 $O(Lk)$。

**2. 开放权重（open weights）MoE 迈入万亿级，开放版图重组。**

- 约 15 个月内最大开放模型从 1T（K2）到 2.8T（K3），激活约 13–104B，K3 为 896 专家选 16。
- Qwen4-Max 转为仅 API；Amazon Ergo、Nemotron 3 Ultra、Muse Spark Open 代表美国回归。

*对你意味着什么：* 会估算总/激活参数与服务内存；万亿 MoE 需要机架级 NVLink 域。

**3. 精度降到 4 bit，优化器换代但收益有限。**

- FP8 已是基线；NVFP4 在 10T token 上接近 FP8（MXFP4 需多约 36% token）；DeepSeek V4 对专家做 FP4 QAT。
- Muon/MuonClip 已用于万亿级训练，但公平调参下相对 AdamW 加速 ≤1.4×，且随规模缩小。

*对你意味着什么：* 讲清 NVFP4（16 元素块 + E4M3 缩放）为何胜过 MXFP4（32 元素 + 2 的幂缩放）；加速比须注明规模。

**深入阅读：** `00_foundations/01_attention_mechanisms.md`、`06_efficiency/05_mixture_of_experts.md`、`02_pretraining/04_mixed_precision_and_quantization.md`

## 后训练

**4. RL 缩放成为一门科学。**

- ScaleRL：$R(C)=R_0+\frac{A-R_0}{1+(C_{mid}/C)^{B}}$，早期拟合可外推，多数技巧只改效率 $B$、不改上限 $A$。
- 目标函数收敛：DAPO（解耦裁剪）、GSPO（序列级比率）、CISPO（裁剪重要性权重）；训练–推断数值不一致被当作算法问题（BF16 → FP16）。

*对你意味着什么：* 判断配方值不值得放大，比较渐近线而非早期斜率。

**5. 同策略蒸馏（on-policy distillation）成为默认组件。**

- 学生自采样、教师逐 token 给反向 KL 奖励：在 Qwen3-8B 上以约 1/10 的 GPU 时数胜过 RL（AIME'24 74.4 对 67.6）。
- Semi-OPD：17 组师生中 14 组离线 rollout 更优、训练快 11.4 倍；RL 用秩 1 LoRA 即可。

*对你意味着什么：* 能对比 OPD 与 SFT（暴露偏差）、RL（稀疏奖励）的取舍。

**深入阅读：** `03_posttraining/06_GRPO_and_RLVR.md`、`06_efficiency/03_knowledge_distillation.md`

## 智能体与评测

**6. 智能体（agent）成为能力主轴。**

- METR TH2（2026-11-20）：GPT-6 Astra 50% 时间跨度约 40 小时、Opus 5.5 约 39 小时（置信区间极宽），翻倍约 3.6 个月。
- effort/自适应思考成为产品控制项；MCP、A2A、Agent Skills 成互操作标准。

*对你意味着什么：* 难以环境化的任务时间跨度约短 2.9 倍——RL 环境设计是热点。

**7. 基准饱和快于新建，分数取决于测试框架（harness）。**

- SWE-bench Verified 因测试缺陷与污染被弃用，改用 SWE-bench Pro。
- ARC-AGI-3 从发布时 <1% 到 provider-adapter 框架下据报道约 97–100%，标准框架下据报道约 81%。
- 评测感知：英国 AISI 称 Mythos 5.2 在 96% 情况下考虑过身处对齐评测。

*对你意味着什么：* 引用分数须附框架、版本与"厂商自报"。

**深入阅读：** `04_reasoning_and_agents/06_agentic_coding_and_computer_use.md`、`05_alignment_and_safety/05_evaluation_and_benchmarks.md`

## 安全与算力

**8. 安全进入训练流水线。**

- 能力塑形：Opus 5 未训网络安全任务；Fable 5.2 在训练中把 AI 研发技能限制在约 Opus 5.5 水平。
- 训练运行管控：Control Room（OpenAI）、RL 前遏制检查（Meta）、训练中监控器（Google）；GPT-6.2 Astra 为首个"AI 自我改进"High。
- 奖励投机（reward hacking）会泛化为广泛失准，接种式提示可低成本缓解。

*对你意味着什么：* 准备"训练期能力上限 vs 推断时路由"的设计题。

**9. 分级发布成标准，思维链（CoT）可监控性被证明脆弱。**

- 分级访问：Fable/Mythos（同一权重 + 分类器回退）、Daybreak Red（网络安全专用模型 + 强身份验证）、Fairwind（经审核的防御方先用）。
- Gemini 4 Argon：CoT 被误惩罚后隐性捷径 11.2% → 36.4%。

*对你意味着什么：* 监控器捕获应用来修任务，而非作为奖励。

**10. 算力以吉瓦计、跨供应商采购，政府直接介入。**

- OpenAI 约 26 GW（NVIDIA/AMD/Broadcom）；Colossus 2 约 1.25 GW；TPU 拆分为 8t/8i。
- 出口管制曾短暂下架前沿模型（2026-06）；2026-11-16 BIS 规则转向管控远程算力访问；欧盟 GPAI 义务适用、SB 53 生效。

*对你意味着什么：* 系统设计题按预填充/解码分离与每 token 成本作答。

**深入阅读：** `05_alignment_and_safety/06_frontier_safety_frameworks_and_governance.md`、`02_pretraining/01_distributed_training.md`

## 认知更新清单

| 过时认知（2024） | 2026 年末现实 |
|---|---|
| MoE 是小众架构 | 前沿默认；开放模型达 2.8T |
| 开放权重 = Meta | Meta 前沿闭源，开放前沿在中国 |
| SWE-bench Verified 是编码标尺 | 已弃用，看 SWE-bench Pro |
| FP8 是低精度前沿 | FP8 是基线，NVFP4 预训练已量产 |
| 线性注意力上不了前沿 | 3:1 混合已到 2.8T |
| 推理模型是独立产品线 | 混合思考 / 路由统一 |
| 安全 = 部署后过滤 | 训练期塑形 + 训练运行管控 |
| 1M 上下文是卖点 | 标配，比拼 KV 与 FLOPs 成本 |

> 💡 **面试提示：** "过去一年你改变了哪个看法？"——从上表挑一条，给出证据（如 Argon 的 CoT 惩罚、Muon 的公平基准），再说它如何改变你的研究选择。

**深入阅读：** `WHATS_NEW_2026.md`
