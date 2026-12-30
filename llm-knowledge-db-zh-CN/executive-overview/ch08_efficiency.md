# 第8章　效率：微调、量化、蒸馏与推断加速

> **本章要点**
>
> - 参数高效微调（PEFT）以 LoRA/QLoRA 为默认：覆盖全部线性层（尤其 MLP/MoE）、学习率约为全量微调的 10×；RL 中秩 1 即可匹敌全量微调。
> - 解码受显存带宽限制：量化（4 比特权重、8/4 比特 KV 缓存）与投机解码（无损，小 batch 最有效）是两大推断杠杆；实验室已直接发布 QAT 4 比特权重。
> - 同策略蒸馏（OPD）= 学生自采样 + 教师逐 token 反向 KL 奖励，兼具 RL 的同策略性与 SFT 的稠密监督，约 1/10 RL 成本，是 2026 年末最活跃的后训练研究方向。
> - 混合专家（MoE）把总参数与每 token 计算解耦：细粒度 + 共享专家 + 无辅助损失均衡成主流，开放模型已达 2.8T 总参数、896 选 16。
> - 1M 上下文的竞争已从名义长度转向每 token 成本：RoPE 拉伸 + 学习型稀疏注意力或 3:1 线性混合 + KV 压缩。

## PEFT 家族

- **为何有效**：任务适配位于低内在维度子空间；RL 更极端——标量奖励每回合只携带约 1 bit 信息。全量微调约需 16 字节/参数，面对 1–2.8T 的开放 MoE 几乎无人负担得起。

| 类别 | 代表 | 特点 |
|---|---|---|
| 加性 | 适配器（adapter） | 子层间插瓶颈 MLP；不合并则增加延迟 |
| 重参数化 | LoRA | 低秩更新，可合并，零推断开销 |
| 提示类 | Prompt/Prefix tuning | 训练软提示或每层 K/V 前缀；最轻但难优化 |
| 选择性 | BitFit、稀疏记忆微调 | 只调偏置 / 只更新最相关的记忆槽 |
| 缩放 | (IA)³ | 学习 K、V、FFN 激活的逐元素缩放，可合并 |

- **LoRA 胜出**：鲁棒 + 可合并。多 LoRA 服务（S-LoRA、Punica）在同一冻结底座上热切换数千适配器。
- **遗忘对比**（Meta FAIR，NaturalQuestions）：全量微调遗忘 89%、LoRA 71%、稀疏记忆微调 11%——LoRA 学得少也忘得少，但并非最强抗遗忘手段。

**深入阅读：** `06_efficiency/00_parameter_efficient_finetuning.md`

## LoRA 及其变体

$$W=W_0+\frac{\alpha}{r}BA,\quad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r\ll\min(d,k)$$

- 冻结 $W_0$、只训 $A,B$，可训练参数从 $dk$ 降到 $r(d+k)$。$A$ 高斯初始化、$B=0$，训练从预训练模型精确起步；推断时合并 $W_0+BA$，无额外延迟。
- **默认配方**：全部线性层（Q/K/V/O + MLP/专家），SFT $r=16$–$64$，RL $r=1$–$8$，$\alpha=2r$，学习率约全量微调的 10×。
- **QLoRA**：底座量化为 4 比特 NF4 + bf16 适配器 + 双重量化 + 分页优化器，单张 48GB GPU 可微调 65B；gpt-oss、Kimi K2 Thinking 等原生低比特底座使这一形态成为默认。
- **变体**：DoRA 分解幅值与方向、LoRA 只作用于方向，低秩时缩小与全量差距；LoRA+ 给 $B$ 更大学习率；rsLoRA 用 $\alpha/\sqrt{r}$；PiSSA/LoftQ 用 $W_0$ 的 SVD 初始化。
- **LoRA Without Regret**（Thinking Machines，2025-09）：覆盖所有层时 LoRA 可匹配全量微调，仅注意力层的 LoRA 明显落后；只有大规模 SFT 数据超出适配器容量时才落后。PRISM 发现 RL 只更新约 5% 参数，与此一致。

> 💡 **面试提示：** "为何秩 1 LoRA 在 RL 中能匹敌全量微调，在大规模 SFT 中却不行？"——策略梯度的标量奖励每回合约 1 bit，总信息量极小，秩 1 即可容纳；大规模 SFT 数据携带的比特数远超低秩容量。学习率需约 10× 的常见解释：$B=0$ 初始化与 $\alpha/r$ 缩放使有效更新起初很小。

**深入阅读：** `06_efficiency/01_LoRA_and_variants.md`

## 量化

- **为何加速**：解码受带宽限制，每个 token 都要从 HBM 读全部（MoE 为激活专家）权重，比特减半吞吐近乎翻倍。
- **映射**：$x_q=\text{round}(x/s)+z$；对称/非对称；粒度从按张量、按通道到按组（如 128 个权重共享缩放）。
- **PTQ vs QAT**：训练后量化（post-training quantization，PTQ）用小校准集定缩放，快、是社区标准；量化感知训练（QAT）在训练中模拟量化，≤4 比特更准但昂贵。训练越充分的模型对 PTQ 越敏感。

| 方法 | 应对离群值的思路 | 类型 |
|---|---|---|
| LLM.int8() | 离群维度留 fp16，其余 int8 | 混合分解 |
| SmoothQuant | 按通道缩放，把难度从激活迁到权重 | W8A8 |
| GPTQ | 近似二阶（Hessian）信息逐列量化并补偿误差 | 仅权重 W4 |
| AWQ | 保护乘以大激活通道的约 1% 显著权重 | 仅权重 W4 |
| Hadamard 旋转 | 把离群值摊到各通道 | 通用，亦用于 NVFP4 训练 |

- **取舍**：W4A16 适合带宽受限的解码；W8A8/FP8/W4A4 加速计算受限的预填充与大 batch。MXFP4（32 元素块、E8M0 缩放，约 4.25 bit/参数）与 NVFP4（16 元素块、E4M3 + FP32 缩放）在 Blackwell/Rubin 上可直接计算。
- **实验室发布 QAT 低比特**：gpt-oss-120b 用 MXFP4，单张 80GB GPU 可装；Kimi K2 Thinking INT4 QAT 生成约 2×、基准均在 INT4 下报告；DeepSeek-V4 专家 FP4 QAT；W4A4 也已成为发布格式。专家占大部分参数却只占少量 FLOPs，最值得量化。
- **KV 缓存量化**：fp8/int8/int4 削减长上下文主要显存；异步 RLVR 中 INT4 KV 比权重量化提速更多，但须把注意力 sink 与近期上下文留在 INT8。注意力、路由器、循环状态保持高精度。

> ⚠️ **常见误区：** 困惑度不变即"量化无损"。推理与长上下文任务对量化更敏感（长推理中 PTQ 误差会累积），须在这类评测上验证。

**深入阅读：** `06_efficiency/02_quantization_techniques.md`

## 蒸馏与同策略蒸馏

- **logit 蒸馏**（Hinton）：$\mathcal{L}=\alpha T^2 D_{KL}(p_T^{(T)}\Vert p_S^{(T)})+(1-\alpha)\mathcal{L}_{CE}$；温度软化的分布携带"暗知识"。白盒需教师 logit 与共享分词器。
- **序列级蒸馏**：在教师生成序列上做 CLM 训练，即用教师合成数据训练；黑盒可行，是开放社区主流。DeepSeek 把 R1 推理轨迹蒸馏进 1.5B–70B 模型，往往优于直接对小模型做 RL。
- **同策略蒸馏（on-policy distillation，OPD）**：离线蒸馏有暴露偏差（exposure bias）——学生在教师轨迹上训练，推断时却走自己的轨迹。OPD 让学生采样 $y\sim\pi_\theta$，教师给逐 token 稠密奖励

$$r_t=\log\pi_T(y_t\mid y_{<t})-\log\pi_\theta(y_t\mid y_{<t})$$

其期望为负的逐 token 反向 KL。Thinking Machines 报告以约 1/10 RL 的 GPU 时数达到 AIME24 约 70%，并修复领域中期训练丢失的指令遵循能力。

- **定位**：SFT 冷启动 → OPD →（可选）RL；Qwen3、KAT-Coder-V2.5 用多教师 OPD 合并领域专家。反向 KL 偏向寻模（mode-seeking），可能坍缩多样性，长前缀上教师信号衰减（EOPD、截断 top-$K$ 等修正）。
- **2026 年末研究潮**：Semi-OPD 用初始学生的离线 rollout，在 17 组师生中 14 组胜过标准 OPD（最多 +13.6%，训练 11.4× 加速）；学习动态研究发现先离线蒸馏能放大后续 OPD 增益。

> 💡 **面试提示：** "为何 OPD 达到教师水平比 RL 便宜约 10×？"——RL 每回合只有一个标量奖励；OPD 在学生自己的状态上得到逐 token 稠密信号，同策略性相同、每样本比特数多得多。

**深入阅读：** `06_efficiency/03_knowledge_distillation.md`

## 投机解码

- **原理**：投机解码（speculative decoding）中，目标模型一次前向验证 $\gamma$ 个候选与生成 1 个 token 成本相近（都受带宽限制）。草稿模型（draft model）提出 $\gamma$ 个 token → 目标模型并行验证 → 首次拒绝处重采样、丢弃其后。
- **为何无损**：以 $\min(1,p(x)/q(x))$ 接受草稿 token，拒绝时从归一化残差 $(p-q)_+$ 重采样，输出分布严格等于目标分布 $p$。加速 ≈ 接受率（$q$ 与 $p$ 的对齐度）× 草稿长度 − 开销。
- **草稿方案**：蒸馏小模型；Medusa 多解码头 + 树形验证；EAGLE-3 直接预测 token、融合多层特征、"训练时测试"，加速随草稿训练数据增长（最高 6.5×，batch 64 仍有 1.38× 吞吐）；MTP 模块（DeepSeek-V3、Qwen3-Next、GLM-5）天然是草稿，2026 年起草稿常随模型一同发布。
- **何时有效**：小 batch、延迟受限时收益最大；大 batch 计算饱和时优势缩小甚至有害。长推理输出放大收益。SSM/线性注意力混合模型中被拒 token 已写入循环状态，需状态检查点或重算。
- **边界**：自蒸馏改造的 MTP 解码器是**有损**的；扩散 LM 是免草稿的并行解码路线。

> ⚠️ **常见误区：** "投机解码以质量换速度。"经修正拒绝采样验证后，输出分布与目标模型完全一致，只改变速度。

**深入阅读：** `06_efficiency/04_speculative_decoding.md`

## 混合专家

$$y=\sum_{i\in\text{TopK}(g(x))}g_i(x)\,f_i(x),\quad g(x)=\text{softmax}(W_r x)$$

- **收益**：总参数（容量）与激活参数（计算）解耦。DeepSeek-V3 总 671B、激活 37B（256 选 8 + 1 共享）。路由多为 token 选专家的 top-$k$，亦有专家选 token（保证均衡）与 soft MoE。
- **负载均衡（load balancing）**：路由器不加干预会坍缩，超出专家容量的 token 被丢弃。辅助损失 $\mathcal{L}_{aux}=\alpha E\sum_i f_iP_i$（$f_i$ 为路由到专家 $i$ 的 token 比例，$P_i$ 为平均路由概率）；DeepSeek 的无辅助损失均衡动态调整每专家偏置，避免辅助损失的质量代价。
- **细粒度 + 共享专家（DeepSeekMoE）**：更多更小的专家提升专精，常开共享专家承载通用知识。

| 模型 | 总 / 激活 | 路由专家（激活/总）+ 共享 |
|---|---|---|
| Mixtral 8×7B | 约 47B / 约 13B | 2 / 8 |
| gpt-oss-120b | 116.8B / 5.1B | 4 / 128 |
| Kimi K2 | 约 1T / 32B | 8 / 384 |
| Qwen3.8 | 2.4T / 95B | 10 / 512 + 1 |
| Kimi K3 | 2.8T / 104B | 16 / 896 + 2 |

- **专家并行（EP）**：token 经 all-to-all 发往专家所在设备，是主要系统成本，需通信-计算重叠与机柜级 NVLink 域。所有专家都要存储，2.8T MoE 即使 MXFP4 也约 1.56 TB，故专家普遍 4 比特。
- **稀疏度趋势**：激活比例约 3–6%，因为容量随总参数增长，而服务成本跟随激活参数与带宽。
- **RL 难点**：采样器与训练器路由不一致使 token 级重要性比率噪声大；GSPO 序列级比率或路由重放可解决。

> 💡 **面试提示：** "Mixtral 与 DeepSeek-V3 架构差异？"——前者少量大专家（8 选 2）；后者大量细粒度专家 + 共享专家 + 无辅助损失均衡，再配 MTP、FP8、DualPipe。

**深入阅读：** `06_efficiency/05_mixture_of_experts.md`

## 上下文窗口扩展

约 1M token 的上下文窗口（context window）已是 2026 年末前沿标配（Claude 全系、GPT-6.2 Astra、DeepSeek-V4、Kimi K3.1 Pro），竞争焦点转向每 token 成本与有效利用。

- **位置外推**：PI 线性压缩位置到训练范围再短暂微调；NTK-aware 调 RoPE 基频，对高低频维度不均匀插值；YaRN = NTK-by-parts + 注意力温度校正，4K→128K 只需少量微调；配合长文档退火阶段。
- **流式**：StreamingLLM 保留少量开头注意力 sink + 近期窗口，无需重训即可流式生成。

| 1M 路线 | 机制 | 代价/收益 |
|---|---|---|
| 学习型稀疏（DSA） | FP8 lightning indexer 打分，主注意力只算 top-$k$ | indexer 仍 $O(L^2)$ 但常数小；KV 仍要存 |
| 压缩稀疏（CSA/HCA） | KV 块先压缩再选择 + 高压缩稠密分支 | V4-Pro 1M 时约为 V3.2 的 27% FLOPs、10% KV |
| 线性混合 3:1 | Gated DeltaNet/KDA 常数状态 + 少量全注意力 | KV 约省 75%；MiniMax 发现多跳推理变弱 |

- **KV 缓存经济学**：KV 随上下文 × batch × 层数线性增长，主导长上下文显存。手段：GQA/MLA、KV 量化、驱逐/压缩（H2O、SnapKV、KVTC 最高 20×）、PagedAttention 分页与前缀共享。
- **有效 ≠ 名义**："lost in the middle"呈 U 形利用率；needle 测试不充分，需 RULER、MRCR 与多跳任务。替代路线是 RAG 与上下文压缩：NVIDIA 发现靠后 token 成本可高达 7×，而频繁压缩几乎不损精度。

**深入阅读：** `06_efficiency/06_context_window_extension.md`
