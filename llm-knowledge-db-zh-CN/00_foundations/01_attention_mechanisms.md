# 注意力机制（Attention Mechanisms）

> **最后更新：** 2026-12-30
> **相关文件：** [Transformer 架构](00_transformer_architecture.md) · [上下文窗口扩展](../06_efficiency/06_context_window_extension.md) · [计算与内存效率](../02_pretraining/05_compute_and_memory_efficiency.md)
> **关键论文：** Dao et al. 2022 FlashAttention（[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)）· Dao 2023 FlashAttention-2（[arXiv:2307.08691](https://arxiv.org/abs/2307.08691)）· Shazeer 2019 MQA（[arXiv:1911.02150](https://arxiv.org/abs/1911.02150)）· Ainslie et al. 2023 GQA（[arXiv:2305.13245](https://arxiv.org/abs/2305.13245)）· Liu et al. 2023 Ring Attention（[arXiv:2310.01889](https://arxiv.org/abs/2310.01889)）

## 概述
自注意力（self-attention）的表达力是有代价的：时间与内存随序列长度 $n$ 按 $O(n^2)$ 增长。随着上下文窗口（context window）从 512（BERT）增长到 128K–10M token（2024–2026），注意力成为最主要的系统瓶颈——既体现在训练时的分数矩阵上，也体现在自回归推断（inference）时的键/值（KV）缓存上。业界的应对分为两条互补的路线：一是**精确的、IO 感知的内核**（FlashAttention），数学上完全不变，只是避免在慢速内存中物化 $n\times n$ 矩阵；二是**架构层面的近似**（MQA/GQA、滑动窗口、线性/稀疏注意力），通过改变计算内容来降低内存或 FLOPs。

理解这些机制至关重要，因为决定一个长上下文（long context）模型能否训练、能否部署的，往往是内存墙而不是原始 FLOPs。尤其是 KV 缓存，在大规模下主导了推断的内存与延迟（latency）。

## 核心概念
**FlashAttention（IO 感知）。** 核心洞见是：标准注意力是*内存受限*而非计算受限的——在 GPU HBM 上读写 $n\times n$ 分数矩阵占据了大部分实际耗时。FlashAttention 把 $Q,K,V$ 切成能放入高速 SRAM 的块，并用**在线 softmax** 计算注意力——维护滑动最大值 $m$ 和归一化因子 $\ell$，从而在单次流式遍历中算出输出，而无需存储完整的分数矩阵：
$$\ell^{(j)} = e^{m^{(j-1)}-m^{(j)}}\ell^{(j-1)} + \sum e^{S_{ij}-m^{(j)}}$$
这把内存从 $O(n^2)$ 降到 $O(n)$，并带来 2–4 倍加速。**FlashAttention-2** 改进了并行性和工作划分（更高的 GPU 占用率、更少的非矩阵乘 FLOPs）；**FlashAttention-3** 利用 Hopper（H100）的异步/FP8 特性获得进一步提升。

**多查询注意力（MQA）。** 所有头共享同一个键头和值头（ $h$ 个查询头，1 个 KV 头），使 KV 缓存缩小 $h$ 倍。这能大幅提升解码吞吐量（throughput），但可能降低质量并使训练不稳定。

**分组查询注意力（GQA）。** 介于两者之间： $g$ 个 KV 头由若干组查询头共享（$1 < g < h$）。GQA 只用一小部分 KV 缓存就几乎恢复了 MHA 的全部质量（LLaMA-2 70B、LLaMA-3、Mistral 均采用）。KV 缓存大小为 $2\cdot g\cdot d_k\cdot n\cdot \text{layers}$，因此把 $g$ 从 $h$ 降到例如 8 能节省大量内存。

**图 1-1　每生成一个 token，要把什么留在显存里？**　查询头从不缓存。真正占显存的是每层为每个 token 留下的 K、V 向量。GQA、MQA 让多个查询头共用一份 K/V，MLA 干脆只存一个小的潜变量。与普通多头注意力相比，8 组 GQA 的缓存缩小 8 倍，MLA 缩小 28 倍，MQA 缩小 64 倍。

![图 1-1 同一模型、四种注意力的 KV 缓存](../figures/kv_cache.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 蓝色梳齿 | 当前 token 的 64 个查询头，用完即弃 | 不进 KV 缓存 |
| 小方块（同一比例） | 一层为一个 token 缓存的数；每块 = 128 个数（K 绿、V 青） | MHA 64+64、GQA 8+8、MQA 1+1 块 |
| 扇形连线 | 一份 K/V 由几个查询头共用 | GQA 每份 8 个，MQA 全部 64 个 |
| 潜变量 c 与 RoPE 键 | MLA 每层只缓存一个压缩后的潜变量，用时再展开成各头 K/V | 512 + 64 = 576 个数，相当于 2.25 组的 GQA |
| 横条 | 128K 上下文、单条序列、bf16、全部 80 层的 KV 缓存 | 320 / 40 / 5 / 11.25 GiB |
| 红色虚线 | 一张 80 GB H100 的全部显存 | MHA 连一条序列都放不下 |

*依据：* 已记载：Llama 3 70B 的配置（80 层、64 头、8 个 KV 头、128K 上下文；Llama 2 70B 除上下文外相同）与 DeepSeek-V2 的 MLA 尺寸。简化：MHA、MQA 是该模型的假想变体，MLA 尺寸套用到 80 层只为比较；未计分页开销与 KV 量化。来源：Llama Team 2024（arXiv:2407.21783，表 3）；DeepSeek-AI 2024（arXiv:2405.04434）。

**滑动窗口注意力（SWA）。** 每个 token 只关注之前的 $w$ 个 token（Mistral 使用 $w=4096$）。堆叠 $L$ 层后，有效感受野为 $L\cdot w$。每层开销降为 $O(n\cdot w)$。

**Ring Attention。** 把序列按环形分布到多个设备上；每个设备持有一块 Q，并让 K/V 块沿环流转，使通信与计算重叠，从而实现几乎无限的上下文，只受设备总内存限制。

**线性注意力与 delta 规则。** 去掉 softmax 后，注意力可以写成在矩阵值状态 $S_t\in\mathbb{R}^{d_v\times d_k}$ 上的递推，每步内存为 $O(1)$。加性线性注意力（linear attention）（ $S_t=S_{t-1}+v_tk_t^\top$）只会不断累加，召回能力随之退化。**Gated DeltaNet** 则采用覆写：
$$S_t=\alpha_t\ S_{t-1}\big(I-\beta_t k_tk_t^\top\big)+\beta_t\ v_tk_t^\top,\qquad o_t=S_tq_t$$
其中 $\alpha_t$ 是衰减门， $\beta_t$ 是写入强度——这相当于一步在线回归，替换掉存放在键 $k_t$ 之下的值；键经 L2 归一化且衰减 $\alpha_t<1$ 时，状态保持有界。Kimi Delta Attention（KDA）把衰减从按头改为按通道。

**图 1-2　同一把"钥匙"写两次：加性规则 vs delta 规则**　加性规则只会往上累加，同一个键第二次写入时，新旧两个值就混在一起。delta 规则先擦掉这个键下原来存的值再写。写入强度拉满（β=1）时，读出的正好是最新的值；对一般的键，状态会稳定在固定大小，而不是越写越大。

![图 1-2 加性线性注意力与 delta 规则](../figures/delta_rule.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 4×4 方格 | 状态 $S$；第 $j$ 列 = 存在键 $k_j$ 下的值 | 键取正交基，所以每个键正好占一列 |
| 黑框列 | 本步写入的那一列 | ①②③ 依次写 $k_1$、 $k_2$、 $k_1$ |
| 灰色虚线框（③a） | delta 规则先把 $k_1$ 下的旧值清零： $S(I-k_1k_1^\top)$ | 加性规则没有这一步 |
| ④ 中的 o 列 | 用 $q=k_1$ 读出的值；右边灰列是正确答案 $v_1'$ | 加性读出 (3,2,1,0) = $v_1+v_1'$ ✗；delta 读出 (2,0,1,−1) ✓ |
| 左下曲线 | 16 维、200 次随机写入，把最近一次写入的值读回来的误差 | 加性升到约 3.4（ $\approx\sqrt{t/d}$）；delta 在 β=1 时为 0，β=0.5 时约 0.57 |
| 右下曲线与虚线 | 状态大小 $\lVert S\rVert_F$ 及其平衡值 $\sqrt{\beta d/(2-\beta)}$ | 加性 $\approx\sqrt t$，t=200 时为 14.4；delta 稳定在约 4（β=1）与 2.3（β=0.5） |

*依据：* 已记载：更新式 $S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$ 与读出 $o=Sq$（Gated DeltaNet）。简化：上图取 d=4、正交键、整数值、α=β=1；下图取 d=16、单位长度的随机键和值、α=1、种子 7。全部为计算所得，不是模型实测。推断：平衡值是对各向同性单位键推出的期望值，与模拟吻合；键不归一化时的发散、对抗键下按 $\sqrt t$ 增长，也由同一脚本算出。来源：Yang et al. 2024（arXiv:2412.06464）。

**可学习的 top-*k* 稀疏注意力。** 一个廉价的打分器为每个查询挑选要关注的历史 token（或 KV 块）；主注意力只在被选中的集合上运行。DeepSeek Sparse Attention（DSA）使用一个少头、FP8、ReLU 的"闪电索引器（lightning indexer）"——仍是 $O(n^2)$，但常数极小——并在 top-*k* token 上运行 MLA。

**图 1-3　四种注意力怎样"看"过去**　全注意力每步读全部过去的键。滑动窗口只读最近一段，但逐层把视野往回推。top-k 稀疏先让廉价索引器给全部键打分、再只读 k 个，不过 KV 仍须全部保留。线性/delta 注意力不读任何过去的键，只带着一个固定大小的状态。

![图 1-3 四种注意力各读哪些过去的键](../figures/attention_patterns.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 24×24 方格（a–c） | 第 i 个查询（行）是否读第 j 个键（列）；右上为因果遮蔽 | T=24：全注意力读 300 次（=24·25/2），窗口 147 次，top-k 129 次 |
| (c) 中的浅青与深绿 | 只被索引器打分的键，与它选中的 k 个；深绿竖条是许多查询都要的"重要"token | 打分仍覆盖全部 300 格，即 $O(n^2)$，但少头、FP8 |
| (d) 的 6×6 状态 | 线性/delta 注意力的记忆 S：每个 token 写入一次，读时 $o=Sq$ | 读 0 个键；状态 36 个数，与 T 无关 |
| 叠层图 | 滑动窗口每多一层，就再往回看 w 个 token | 3 层：18 = 3×6；Mistral 7B：32 × 4,096 ≈ 131K |
| 3:1 混合 | 4 层里只有 1 层全注意力层存随 n 增长的 KV | KV 剩 1/4，即最多少 75%（n→∞） |
| 横条 | 128K 上下文时，每个新 token 读取的键与必须保留的缓存 | 131,072 / ≈4,096 / 2,048 / 0；top-k 读得少，却要保留全部 KV 和索引器键 |

*依据：* 已记载：Mistral 7B 的 $w=4096$ 与 $L\cdot w$ 感受野；DeepSeek-V3.2 的 DSA 索引器为 $O(n^2)$、k = 2,048（腾讯 Hy4 的 k 相同）；Kimi Linear 为 3:1，KV 最多少 75%。简化：T=24、w=6、k=6 与 (c) 中选中的键为示意（随机种子生成）；窗口计为自身加前 w 个，同 Mistral 7B 的正文与参考实现（其图 1 则把自身算在 w 之内）；n 很大时忽略线性层的固定状态。来源：arXiv:2310.06825；arXiv:2512.02556；arXiv:2510.26692。

## 关键挑战
- **推断时的 KV 缓存内存。** 随上下文 × 批大小 × 层数线性增长；常常是部署长上下文模型时的硬约束。
- **质量与效率的权衡。** MQA/SWA 节省内存，但可能损害长距离召回；GQA 是务实的折中。
- **硬件相关的内核。** FlashAttention 需要针对每一代 GPU 重新调优；移植到 TPU/AMD 并不容易。
- **长程信息丢失。** 滑动窗口和稀疏模式有可能丢掉真正的长程依赖。

## 解决方案与当前最佳实践
稠密模型（dense model）的默认方案仍是 **FlashAttention-2/3 内核 + GQA**，长上下文则配合**滑动窗口或全局/局部混合**模式。对于 2026 年支持 1M token 的开放旗舰模型，选择集中在两条路线之间：(a) **约 3:1 的线性:全注意力混合**（Gated DeltaNet/KDA + 门控注意力或 MLA）；(b) **在（压缩后的）KV 上做可学习的 top-*k* 稀疏注意力**（DSA → CSA/HCA、MiniMax MSA），通常与 MLA 结合——到 2026 年底，两条路线正在合流（Kimi K3.1 Pro 把 KDA 线性层与门控 DSA 层搭配使用）。推断栈（vLLM、TensorRT-LLM）引入了 **PagedAttention**——以类似虚拟内存分页的方式管理 KV 缓存，消除碎片并支持高吞吐批处理。对 KV 缓存做量化（quantization）（FP8/INT8）日益成为标配。DeepSeek 的 **MLA** 把 K/V 压缩为低秩潜变量，以接近 GQA 的内存获得接近 MHA 的质量。

## 各实验室观点
- **Google** 提出了 MQA（Shazeer 2019），并在 TPU 部署中采用激进的 KV 削减；PaLM 使用了 MQA。
- **Meta/Mistral** 在开放模型中把 GQA（以及 Mistral 的 SWA）确立为标准。
- **DeepSeek** 把 MLA 作为设计空间中一个独特的点——做潜在 KV 压缩而不是共享头——随后在其上叠加可学习的稀疏性：NSA（研究）→ DSA（V3.2）→ CSA + HCA（V4，默认 1M 上下文）。
- **Moonshot/Qwen** 押注 delta 规则混合架构（Kimi Linear/K3 中的 KDA + MLA、K3.1 Pro 中的 KDA + 门控 DSA；Qwen3-Next/3.5 中的 Gated DeltaNet + 门控注意力）；Moonshot 还用 MoBA 块稀疏来支撑长上下文服务。
- **MiniMax** 的路径是闪电注意力（lightning attention）混合（M1）→ 全注意力（M2，理由是多跳推理受损以及状态对低精度敏感）→ 块稀疏的 MSA（M3）。
- **Anthropic/OpenAI** 的内核属于专有技术，但长上下文的 Claude/GPT 显然依赖 FlashAttention 级别的内核加上 KV 优化；两家如今都提供约 1M token 的窗口（Opus 4.6 的 1M beta，在 1M 长度的 MRCR v2 8-needle 上达到 76%；到 2026 年 11 月，所有在售 Claude 模型均标注 1M；GPT-5.4/GPT-6 Astra/GPT-6.2 Astra 约 1.05M）。OpenAI 的开放模型 gpt-oss 让 128 token 的带状层与稠密层交替，配合 GQA（64 个 Q 头 / 8 个 KV 头）和可学习的注意力汇（attention sink）logit。

## 最新进展（2023–2026年12月）
带 FP8 的 FlashAttention-3；**MLA** 经由 DeepSeek-V2/V3 得到普及；**PagedAttention/前缀缓存**成为服务标准；只在少数层使用全注意力的注意力-SSM 混合模型（Jamba、Zamba）；以及对**原生稀疏注意力**（例如 DeepSeek 的 NSA，2025）的研究——这类注意力可以端到端训练，而不是事后施加。

**2025年中 → 2026年11月更新：**
- **可训练稀疏性进入生产（2025-02 → 2025-12）。** NSA（arXiv:2502.11089，ACL 2025 最佳论文）组合了压缩、选择和滑动三条分支；MoBA（arXiv:2502.13189）在 KV 块上施加 MoE 风格的 top-*k* 门控。DeepSeek-V3.2-Exp/V3.2 中的 **DSA**（arXiv:2512.02556）分两阶段训练——先做稠密预热，用 KL 损失让索引器对齐主注意力分布，再做稀疏的继续训练——其质量与 V3.1-Terminus 持平，同时 API 价格下降超过 50%。GLM-5（2026-02；arXiv:2602.15763）在 744B 参数规模上采用了 DSA。
- **压缩稀疏注意力（2026-04）。** DeepSeek-V4 把每个 $m$-token 的 KV 块压缩成一个条目（CSA），由闪电索引器挑选 top-*k* 个压缩条目，并额外在压缩程度高得多的 KV 上做稠密注意力（HCA）。据报道，在 1M 上下文下 V4-Pro 每 token 所需 FLOPs 约为 V3.2 的 27%，KV 缓存约为其 10%；另据报道，稀疏注意力是在稠密训练之后、到 64K 阶段才开启的（DeepSeek-V4 技术报告：arXiv:2606.19348，据其 Hugging Face 模型卡）。
- **delta 规则混合架构（2025-09/10）。** Qwen3-Next（3 Gated DeltaNet : 1 门控注意力）报告在 32K 以上长度时预填充吞吐量是 Qwen3-32B 的 10 倍以上；Kimi Linear（arXiv:2510.26692）报告在 1M 长度下 KV 缓存最多减少 75%、解码吞吐量最高提升 6 倍。反面证据：MiniMax M2 放弃了线性/SWA 变体，因为它们损害多跳推理，且在低精度状态存储下很脆弱。
- **注意力汇已可被工程化处理。** 输出门控（arXiv:2505.06708）消除了首 token 汇（质量占比从 46.7% 降至 4.8%），并使 RULER 提升超过 10 分；gpt-oss 则在 softmax 分母中为每个头学习一个显式的汇 logit。GDN 混合模型中的激活尖峰集中出现在全注意力层之前（arXiv:2608.12149，单一来源）。
- **将预训练模型线性化。** STILL（arXiv:2602.02180）把显著 token 送入 softmax，其余 token 用线性方式汇总，仅需约 0.04B 训练 token；MiniCPM-SALA（arXiv:2602.11761，二手来源）把一个 Transformer 转换为 1:3 的稀疏:线性混合模型，成本约为从头训练的 25%。
- **对服务的影响。** DSA 类索引器额外引入了"索引器 K 缓存"，使预填充/解码之间的 KV 传输更复杂；KV 变换编码（PCA + 自适应量化 + 熵编码，ICLR 2026）报告最高 20 倍压缩；注意力-FFN 解耦部署（arXiv:2605.28302）表明，注意力开销低的模型可以把 ≥90% 的 GPU 分给 FFN 专家。

**2026年11月 → 12月更新：**
- **DSA 取代 MLA，成为混合架构中的全注意力层（2026-11）。** Kimi K3.1 Pro 的开放权重（2026-11-05；2.8T/104B，1M 上下文）保留 69 个 Kimi Delta Attention 层，但把 K3 的 24 个门控 MLA 层换成了 24 个门控 DSA（Gated DSA）层——即线性 + 稀疏的混合。腾讯 Hy4（770B/49B；权重已于 12 月初前上线 HF）在 MLA 之上运行带 IndexCache 的门控 DSA（64 个头；索引器选出 top 2,048 个 token）；ERNIE-5.5-Flash-Base（280B/14B）则把 37 个"高度压缩注意力（Heavily Compressed Attention）"层与 6 个 MLA+DSA 层混合，并在每一层都使用 QK-norm。GLM-5.4 循环的第二遍复用第一遍的稀疏 KV 缓存和索引器选择，只额外加一个 128 token 的滑动窗口，因此循环不增加索引开销（HF 模型卡；GLM-5.4 据 Raschka 的架构图鉴）。
- **delta 规则状态的稳定性（2026-11；摘要层面）。** Stable Gated DeltaNet-2（arXiv:2611.34051）把 GDN-2 在长上下文训练中的失败归因于擦除操作中读方向与改写方向的不对称：由此产生的非正规（non-normal）擦除算子即使没有写入，其增益也会复合成状态的指数增长；对称擦除加上受衰减调节的残差写入可给出 $O(T)$ 的状态范数上界，同时保留分块并行。Muir（arXiv:2611.08376）发现 GDN 式更新对擦除的敏感度远低于对写入的敏感度，因此擦除门可以是低秩的；又因为衰减慢的状态行主导了范数，所以要对读出重新加权（"匹配滤波读出"）。
- **稀疏注意力需要专门的位置方案与转换配方（2026-11；摘要层面）。** 腾讯混元的 Native Position Reindexing（arXiv:2611.37952）为每个查询选中的键分配连续的位置，使相对距离受注意力预算而非序列长度约束（见[位置编码](03_positional_encoding.md)）。FlashMorph2（字节跳动 Seed，arXiv:2611.24809）在把预训练 Transformer 转换为混合架构时决定哪些层保留全注意力：对采样得到的离散混合结构做端到端打分，并把层选择与模型适配联合优化。
- **用于训练的 FP8/FP4 注意力（2026-11-02；摘要层面）。** FLAMIA（Yandex，arXiv:2611.03344）为 Blackwell 上的训练提供 MXFP8 以及 NVFP4/FP8 混合的注意力内核：按 token 块缩放，使量化后的操作数能在不同矩阵方向之间复用；设置防护措施，防止因果信息经由共享缩放因子泄漏；前向与反向数值保持一致，并支持打包的变长文档——这是 FlashAttention-3 的 FP8 路线向 4 比特的延伸。

## 面试要点
> 💡 **实验室实际会问的问题：**
- **"为什么 GQA 能降低内存，代价是什么？"** KV 缓存缩小 $h/g$ 倍；质量损失较小，而 MQA 的损失更大。
- **"解释 FlashAttention 如何避免 $O(n^2)$ 内存。"** 在线 softmax + 在 SRAM 中分块；它是 IO 感知、精确的，基于内存受限的分析。
- **"给定模型/上下文，KV 缓存有多大？"** 计算 $2\cdot \text{layers}\cdot g\cdot d_k\cdot n\cdot \text{bytes}$——展示你会估算。
- **"你会如何部署一个 1M token 上下文的模型？"** 环形/序列并行、分页 + 量化的 KV、前缀缓存——以及在 2026 年，一个 KV 实际上呈次线性增长的架构（3:1 线性混合或压缩 top-*k* 稀疏注意力）。
- **"推导 gated DeltaNet 的更新式，并说明它为什么优于加性线性注意力。"** $S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$：它覆写 $k_t$ 对应的槽位而不是累加，因此召回更好；键经 L2 归一化且衰减 $\alpha_t<1$ 时，状态保持有界。
- **"DSA 与 3:1 delta 规则混合架构——你会选哪个？"** DSA 在选中子集上保留精确的 softmax（检索能力好，但索引器是 $O(n^2)$ 且多一份缓存）；混合架构提供 $O(1)$ 状态的层和极小的 KV，但存在多跳/召回差距的风险（MiniMax 的论点）。

## 开放问题
次二次方注意力（线性注意力、SSM）能否在检索/上下文任务上完全追平 softmax 注意力仍未有定论——2025–26 年的混合模型在基准（benchmark）上已经持平，但 MiniMax 的多跳结果以及循环状态对精度的敏感性让这个问题依然悬而未决。全局与局部注意力的最优混合比例、能达到稠密质量的可训练稀疏性，都是活跃的研究方向。不损失召回的 KV 缓存压缩尚未解决。

## 参考文献
- Dao, T. et al. (2022). *FlashAttention.* arXiv:2205.14135.
- Dao, T. (2023). *FlashAttention-2.* arXiv:2307.08691.
- Shah, J. et al. (2024). *FlashAttention-3.* arXiv:2407.08608.
- Ainslie, J. et al. (2023). *GQA.* arXiv:2305.13245.
- Liu, H. et al. (2023). *Ring Attention.* arXiv:2310.01889.
- Kwon, W. et al. (2023). *PagedAttention / vLLM.* arXiv:2309.06180.
- Yang, S. et al. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule.* arXiv:2412.06464.
- Yuan, J. et al. (2025). *Native Sparse Attention.* arXiv:2502.11089.
- Lu, E. et al. (2025). *MoBA: Mixture of Block Attention for Long-Context LLMs.* arXiv:2502.13189.
- Kimi Team (2025). *Kimi Linear: An Expressive, Efficient Attention Architecture.* arXiv:2510.26692.
- DeepSeek-AI (2025). *DeepSeek-V3.2*（DeepSeek Sparse Attention）. arXiv:2512.02556.
