# 第15章　必读论文与学习路线

> **本章要点**
> - 先读 9 篇经典，再读定义 2026 年配方的十余篇；每篇都要能一句话说出 takeaway。
> - 讨论论文按"问题 → 洞见 → 方法 → 证据 → 局限 → 后续"准备。
> - 7 天速成覆盖概览全部章节和核心文件；4 周深入通读全部 73 个文件。
> - 概览给地图，完整知识库与 PDF 给深度和出处，第13章用于自测。

## 经典必读

- **Attention Is All You Need**（2017，arXiv:1706.03762）：用纯自注意力取代循环，序列建模可并行、可扩展。
- **Chinchilla**（2022，arXiv:2203.15556）：$N$ 与 $D$ 等比例扩展，约 20 token/参数，此前模型训练不足。
- **InstructGPT**（2022，arXiv:2203.02155）：SFT → 奖励模型 → PPO；1.3B 对齐模型胜过 175B 基座。
- **Constitutional AI**（2022，arXiv:2212.08073）：书面原则 + AI 反馈取代大部分人工标注。
- **DPO**（2023，arXiv:2305.18290）：$Z(x)$ 消去，偏好对齐变成单个监督损失。
- **LoRA**（2021，arXiv:2106.09685）与 **FlashAttention**（2022，arXiv:2205.14135）：低秩可合并更新；IO 感知的精确注意力。
- **Llama 3**（2024，arXiv:2407.21783）：公开的前沿配方与万卡级容错训练。
- **DeepSeek-R1**（2025，arXiv:2501.12948）：纯 RLVR 即可涌现长 CoT 与自我纠错。
- **荣誉提名：** Let's Verify Step by Step（arXiv:2305.20050）、DeepSeek-V3（arXiv:2412.19437）、Mamba（arXiv:2312.00752）、Toy Models of Superposition（arXiv:2209.10652）。

**深入阅读：** `10_interview_prep/02_paper_discussion_questions.md`

## 2025–26 必读

- **RL 目标：** DAPO（arXiv:2503.14476）、Dr. GRPO（arXiv:2503.20783）、GSPO（arXiv:2507.18071）、CISPO（arXiv:2506.13585）：让 GRPO 在规模化下稳定。
- **RL 缩放与数值：** ScaleRL（arXiv:2510.13786）：S 形曲线，技巧改 $B$ 不改 $A$；FP16 修复训练–推断失配（arXiv:2510.26788）：系统数值即算法问题。
- **蒸馏：** On-Policy Distillation、LoRA Without Regret（Thinking Machines 博客）：稠密反向 KL；RL 秩 1 足够。
- **预训练：** Muon is Scalable（arXiv:2502.16982）对照 Fantastic Pretraining Optimizers（arXiv:2509.02046）：公平调参下加速缩水；NVFP4 预训练（arXiv:2509.25149）。
- **架构：** DSA（arXiv:2512.02556）、Kimi Linear（arXiv:2510.26692）、Gated Attention（arXiv:2505.06708）：1M 上下文的不同路线。
- **安全：** 奖励投机（reward hacking）→失准（arXiv:2511.18397）：接种式提示（inoculation prompting）；CoT 可监控性（arXiv:2507.11473）：不要优化 CoT。
- **评测：** Why LMs Hallucinate（arXiv:2509.04664）：评分方式驱动幻觉；METR 时间跨度（arXiv:2503.14499）；匹配计算量的复核（arXiv:2611.13560）：按 token 与 GPU 小时计费后结论会变。

> 💡 **面试提示：** "大型 MoE 上做 RL 用 GSPO、CISPO 还是 DAPO？"路由引起的比率噪声用 GSPO；罕见高价值 token 被裁剪用 CISPO；DAPO 作基线；再引 ScaleRL：这些主要改变效率。

**深入阅读：** `03_posttraining/06_GRPO_and_RLVR.md`、`WHATS_NEW_2026.md`

## 七日速成计划

| 天 | 概览章节 | 知识库文件 | 当天结束时能做到 |
|---|---|---|---|
| 1 | 第1、2章 | `00_foundations/` | 推导注意力与 RoPE，算 KV 缓存，解 Chinchilla |
| 2 | 第3、4章 | `01_data/`、`02_pretraining/` | 讲数据管线、ZeRO/3D 并行、尖峰处理、FP4 |
| 3 | 第5章 | `03_posttraining/` | 推导 BT 与 DPO，手写 GRPO/DAPO 损失 |
| 4 | 第6、8章 | `04_reasoning_and_agents/`、`06_efficiency/` | 证明投机解码无损，讲 LoRA、MoE、R1 |
| 5 | 第7、11章 | `05_alignment_and_safety/`、`09_emerging_frontiers/` | 讲幻觉、奖励投机、CoT 监控、METR |
| 6 | 第9、10、12章 | `07_multimodal/`、`08_lab_roadmaps/` | 讲 CLIP/VLM，答"为什么选这家" |
| 7 | 第13、14章 | `10_interview_prep/` | 默写公式，计时答题，做 2 道系统设计 |

**深入阅读：** `WHATS_NEW_2026.md`

## 四周深入计划

- **第1周：** `00`–`02`（20 个文件）；从零写注意力、BPE、LoRA。
- **第2周：** `03` + `06`（16 个文件）；写 DPO、GRPO/DAPO/CISPO 损失与稀疏注意力玩具实现；精读 DPO、R1、DAPO、ScaleRL 原文。
- **第3周：** `04` + `05` + `07`（18 个文件）；精读奖励投机、CoT 可监控性、METR、幻觉论文。
- **第4周：** `08` + `09` + `10`（19 个文件）；按七步法各讲 10 篇论文；模拟技术、系统设计、行为面试各一轮。

**深入阅读：** `10_interview_prep/03_coding_exercises_for_LLM_engineers.md`

## 如何配合使用

- **本概览：** 地图与要点；每节末"深入阅读"直接指向对应文件。
- **完整中文 PDF：** `LLM训练知识库_简体中文版.pdf`（约 360 页，带书签），按需跳读：核心概念看机制，最新进展看 2026 数字，面试要点用于自测。
- **英文原版：** `llm-knowledge-db/` 有歧义时为准；引用数字前回原文与参考文献核对。
- **自测循环：** 遮住第13章答案 → 大声作答 → 对照 → 答不出回到对应文件；`GLOSSARY.md` 帮助用英文术语作答。

**深入阅读：** `INDEX.md`、`GLOSSARY.md`
