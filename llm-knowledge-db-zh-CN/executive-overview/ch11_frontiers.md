# 第11章　新兴前沿与开放问题

> **本章要点**
> - 1M token 已是默认上下文，但有效上下文远小于名义上下文；竞争转向 KV/FLOP 成本，压缩与记忆层级正在部分替代"更长的窗口"。
> - 持续学习（continual learning）在生产中仍被"检索增强生成（RAG）+ 定期重训"绕开；研究前沿是稀疏更新、同策略蒸馏修复与离线"睡眠"固化。
> - 序列建模收敛到混合架构：约 3:1 的线性（delta 规则）层与全/稀疏注意力层；门控 delta 规则恰是一步在线 SGD，即线性 TTT 层。
> - 扩散语言模型与 AR 的计算差距在缩小，但前沿质量尚未得到证明。

## 长上下文与记忆

- **上下文（context）**是窗口内注意力，可完全访问但成本二次、调用后即清空；**记忆**是跨窗口、跨会话的持久信息，可以是外部的（RAG、MemGPT 式分页），也可以是参数化或循环状态。
- **有效 ≪ 名义**：位置利用呈"lost in the middle"的 U 形，无关 token 累积会导致上下文腐化（context rot）。在 1M 下的 MRCR v2 8-needle 上，Opus 4.6 为 76%，Sonnet 4.5 为 18.5%（厂商自报）。
- **KV 成本**：全注意力的 KV 缓存（KV cache）元素数为 $2\,n_{\text{layers}}\,n_{kv}\,d_{\text{head}}\,L$。降本有两条路线：约 3:1 的线性:全注意力混合（Kimi Linear 在 1M 下 KV 最多减少 75%），以及在压缩 KV 上做学习式 top-k 稀疏注意力（据评述者，DeepSeek-V4 在 1M 下 KV 约为 V3.2 的 10%）。反例是 MiniMax M2，它以多跳推理变差为由退回了全注意力。
- **上下文工程**：NVIDIA（2026-11）发现，频繁压缩（compaction）时前沿模型在长时程任务上几乎不掉点；Anthropic 的智能体记忆层级把 Opus 5 在 CL-Bench 上的得分从 0.564 提到 0.828。

**深入阅读：** `09_emerging_frontiers/00_long_context_and_memory.md`

## 持续学习

- **灾难性遗忘（catastrophic forgetting）**：新任务的梯度覆盖共享表示，核心矛盾是稳定性与可塑性。EWC 用 $\sum_i\frac{\lambda}{2}F_i(\theta_i-\theta_i^*)^2$ 按 Fisher 信息锚定重要权重；回放最稳定；按任务配 LoRA 则实现参数隔离。
- **持续预训练配方**：学习率重新预热 + 重新衰减 + 回放约 1–5% 的旧数据。
- **稀疏记忆微调**（Meta FAIR）：只更新按类 TF-IDF 分数选出的记忆槽位，在 NaturalQuestions 上遗忘为 11%，全量微调为 89%，LoRA 为 71%。
- 强化学习（RL）只改动约 5% 的参数，遗忘少于监督微调（SFT），但仍会**内生地**遗忘，因为策略决定了自己的训练数据。领域训练损坏的指令遵循可以用同策略（on-policy）蒸馏修复。
- **睡眠框架**（Google）：交替进行醒与睡两个阶段，把短期记忆蒸馏固化进低秩混合专家（MoE）块，再剪除临时参数；报告称在持续翻译上遗忘接近于零。

**深入阅读：** `09_emerging_frontiers/01_continual_learning.md`

## 世界模型

- **世界模型（world model）**预测环境如何演化，让智能体能先"想象"再行动（Ha & Schmidhuber，Dreamer）。
- **生成式路线**：Sora 常违反物理规律，学到的更像外观统计；Genie 3 实时生成 720p/24 fps 的可交互世界，可保持数分钟一致，Genie 4 自 2026-11-18 起向 Ultra 订阅用户开放。
- **JEPA 路线**（LeCun）：在抽象表示空间中做预测，舍弃不可预测的细节；V-JEPA 2-AC 只用不到 62 小时机器人视频，就能在潜空间中零样本规划动作。
- Veo 3 能用"帧链"零样本解视觉推理题；Gemini Robotics 2.5 则直接拿通用前沿模型 Gemini 4 Argon 充当训练模拟器。
- LLM 内部的世界表示（Othello-GPT）是碎片化的，并非因果模型。

**深入阅读：** `09_emerging_frontiers/02_world_models.md`

## 测试时训练

- **测试时训练（TTT）**在推断时更新参数，区别于用冻结权重多生成 token 的推断时扩展。
- **TTT 层**：隐藏状态本身是一个小模型，每个 token 用自监督梯度下降更新一次。**门控 delta 规则** $S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$ 恰好是在 $\frac12\|Sk_t-v_t\|^2$ 上走一步 SGD，属于覆盖式而非累加式更新，这也是 Gated DeltaNet/KDA 优于加性线性注意力的原因。
- **TTT-E2E** 让滑动窗口 Transformer 在上下文上执行梯度步，在 128K 下比全注意力快 2.7×。推理类 TTT（在测试题的增强版本上微调）曾创下 ARC 纪录。主要代价是推断成本、内循环稳定性，以及与批处理和前缀缓存的冲突。

> 💡 **面试提示：** "证明门控 delta 规则是 TTT 层。"——$\nabla_S\frac12\|Sk_t-v_t\|^2=(Sk_t-v_t)k_t^\top$，先按 $\alpha_t$ 衰减，再以步长 $\beta_t$ 走一步，即得上式。

**深入阅读：** `09_emerging_frontiers/03_test_time_training.md`

## 非 Transformer 与混合

- **状态空间模型（SSM）**：$h_t=\bar Ah_{t-1}+\bar Bx_t$，推断时可递推（恒定内存），训练时可并行。Mamba 让参数依赖输入（选择性）；Mamba-3 引入复数值状态转移，用一半的状态规模达到 Mamba-2 的困惑度。
- 根本权衡：注意力完美召回但成本二次，SSM 成本线性但召回有损，弱项是精确复制和大海捞针。
- 混合架构胜出：Qwen3-Next 为 3 个 Gated DeltaNet 层配 1 个门控注意力层，Kimi K3 为 69 个 KDA 层配 24 个 MLA 层；Kimi K3.1 Pro 改为线性层 + 稀疏注意力层。MiniMax M2 是反例：标准基准上持平，但多跳推理更差，且对低精度状态敏感。

**深入阅读：** `09_emerging_frontiers/04_neuromorphic_and_non_transformer.md`

## 扩散与混合语言模型

- **掩码扩散**：损失 $\mathbb{E}\big[\frac1t\sum_{i:x_t^i=[M]}-\log p_\theta(x_0^i\mid x_t)\big]$ 是 NLL 的上界，用 $S\ll L$ 步即可输出 $L$ 个 token。LLaDA（8B）可与同规模 AR 模型竞争。块扩散在块间自回归、块内扩散，从而恢复 KV 缓存；LLaDA2.0 借助块扩散调度，把 AR MoE 转换成了 100B 的扩散模型。
- **计算差距缩小**：常被引用的 16× 在精确似然下为 12.8×，采用编码器-解码器块扩散时为 3.0–7.8×；Mercury 2 约 1,000 tok/s（厂商自报）。困惑度不是合适的标尺：均匀状态扩散的困惑度更差，GSM8K 成绩却更好。
- **多 token 预测（MTP）**：附加的预测头既提供训练信号，又充当自投机解码的草稿，已成标配。

**深入阅读：** `09_emerging_frontiers/06_diffusion_and_hybrid_language_models.md`

## 前沿开放问题

- **可靠推理**：奥赛已经饱和，但推理对扰动脆弱，思维链（CoT）也未必忠实。
- **组合泛化**：Transformer 靠记忆子模式完成多步组合（Faith and Fate）。交互式 ARC-AGI-3 发布时前沿模型均不到 1%，到 2026-11 据报道在 provider-adapter 框架下约 97–100%，标准框架下约 81%。
- **样本效率**：模型需数万亿 token，人类只需数百万词，差距约 $10^3$–$10^4\times$。
- **长时程自主性**：METR TH2 的估计约 40 小时，但置信区间为 13–2,645 小时，测量本身成了难题。
- **其余问题**：持续学习、行为的形式化验证、超人类系统的对齐。跨领域的争论包括：涌现是真实现象还是指标假象，以及规模化是否足够。

### 研究者视角：最值得投入的方向

- **评测科学**：抗污染、与评测框架无关、在评测感知下依然稳健的基准。
- **可监控性**：在更大规模 RL 与潜在推理下保持 CoT 可监控，并在自然失效上验证监控器。
- **持续学习**：多时间尺度更新能否安全地扩展到前沿模型。
- **架构**：为何约 3:1 的混合比例反复出现，以及扩散语言模型如何做 RL。
- **样本效率**：更强的归纳偏置，以及交互式学习。

**深入阅读：** `09_emerging_frontiers/05_frontier_open_problems.md`
