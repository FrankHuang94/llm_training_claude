# 第2章　基础：Transformer、注意力与缩放定律

> **本章要点**
> - 现代默认块 = 仅解码器 + 前置 RMSNorm + SwiGLU + RoPE + GQA + 无偏置；2026 年开放前沿再叠加细粒度 MoE、混合 token 混合器、输出门控与 MTP 头。
> - 长上下文的瓶颈是内存（KV 缓存）而非 FLOPs：FlashAttention 精确地省 IO，GQA/MLA 省 KV；3:1 线性混合与可学习 top-$k$ 稀疏注意力是通往 1M 的两条路线，且正在合流。
> - Chinchilla：$C\approx6ND$、约 20 token/参数为计算最优；实践中为推断成本大幅过训练。
> - 交叉熵 = 熵 + KL；困惑度依赖分词器，跨模型比较用 BPB。

## Transformer 骨架与默认配方

- 核心优势：任意两位置交互只需 $O(1)$ 顺序步（RNN 为 $O(n)$），沿序列维完全并行。
- 仅解码器（因果 + 下一 token 预测）胜过仅编码器（BERT）与编码器-解码器（T5）：目标通用且自监督、扩展简单、天然支持上下文学习。
- 层结构：$x\leftarrow x+\text{Sublayer}(\text{Norm}(x))$，子层为注意力与 FFN；因果掩码 $M_{ij}=-\infty\,(j>i)$ 保证 $p(x)=\prod_i p(x_i\mid x_{<i})$。
- **稠密默认配方**（LLaMA 2/3、Mistral）：前置归一化（pre-norm，远比后置稳定）、RMSNorm（去掉均值中心化，更省且等效）、SwiGLU（$W_1x\odot\text{Swish}(W_3x)$，隐藏维约 $\frac{8}{3}d$ 以保持参数量）、RoPE、GQA、线性层无偏置。每层参数：注意力 $4d^2$ + FFN $2d\,d_{ff}$；嵌入 $Vd$。
- **2026 开放前沿块**：FFN 换成细粒度 MoE（数百专家、top-8~16、共享专家）；token 混合器常为约 3 线性/稀疏 : 1 全注意力；注意力输出加 sigmoid 门；稳定性部分交给优化器（Muon + QK-Clip，K2 在 15.5T token 上零损失尖峰）；标配 MTP 头；mHC 把多残差流的混合矩阵约束为双随机矩阵以恢复稳定传播。
- **注意力汇（attention sink）**：softmax 必须把质量放在某处，想"不作为"的头只能倾倒到首 token；输出门控可直接把该头置零（首 token 质量 46.7%→4.8%，RULER +10 分以上）；gpt-oss 则在 softmax 分母中学习显式汇 logit。

**深入阅读：** `00_foundations/00_transformer_architecture.md`、`00_foundations/05_model_architecture_variants.md`

## 注意力与 KV 缓存

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- 为何除以 $\sqrt{d_k}$：点积方差 $\propto d_k$，不缩放会把 softmax 推入饱和区、梯度消失。多头：$h$ 个头、每头 $d_k=d_{model}/h$，总计算量与单头相当。
- 复杂度：计算 $O(n^2d)$、分数矩阵内存 $O(n^2)$；推断时 KV 缓存随上下文 × 批 × 层数线性增长（$g$ 为 KV 头数）：

$$\text{KV 字节}=2\cdot L_{\text{layers}}\cdot g\cdot d_k\cdot n\cdot \text{bytes}$$

| 变体 | KV 头 | KV 缓存 | 质量/代价 |
|---|---|---|---|
| MHA | $h$ | 基准 | 最好 |
| MQA（PaLM） | 1 | ÷$h$ | 解码快，质量降、训练不稳 |
| GQA（Llama 3） | $1<g<h$ | ÷$h/g$ | 接近 MHA，务实折中 |
| MLA（DeepSeek） | 低秩潜变量 | ≈ 2.25 组 GQA | 近 MHA；RoPE 走解耦键分量 |

- **FlashAttention**：标准注意力受限于内存带宽（反复读写 HBM 中的 $n\times n$ 分数），而非计算。把 $Q,K,V$ 分块放进 SRAM，用在线 softmax 维护运行最大值 $m$ 与归一化项 $\ell$，单遍流式算完、不物化全矩阵：内存 $O(n^2)\to O(n)$，2–4× 加速，结果精确。FA-2 改进并行划分，FA-3 用 Hopper 异步与 FP8。
- 服务侧：PagedAttention（KV 分页消除碎片）、前缀缓存、FP8/INT8 KV 量化、Ring Attention（沿设备环切分序列）。

**图 2-1　每生成一个 token，要把什么留在显存里？**　查询头从不缓存。真正占显存的是每层为每个 token 留下的 K、V 向量。GQA、MQA 让多个查询头共用一份 K/V，MLA 干脆只存一个小的潜变量。与普通多头注意力相比，8 组 GQA 的缓存缩小 8 倍，MLA 缩小 28 倍，MQA 缩小 64 倍。

![图 2-1 同一模型、四种注意力的 KV 缓存](../figures/kv_cache.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 蓝色梳齿 | 当前 token 的 64 个查询头，用完即弃 | 不进 KV 缓存 |
| 小方块（同一比例） | 一层为一个 token 缓存的数；每块 = 128 个数（K 绿、V 青） | MHA 64+64、GQA 8+8、MQA 1+1 块 |
| 扇形连线 | 一份 K/V 由几个查询头共用 | GQA 每份 8 个，MQA 全部 64 个 |
| 潜变量 c 与 RoPE 键 | MLA 每层只缓存一个压缩后的潜变量，用时再展开成各头 K/V | 512 + 64 = 576 个数，相当于 2.25 组的 GQA |
| 横条 | 128K 上下文、单条序列、bf16、全部 80 层的 KV 缓存 | 320 / 40 / 5 / 11.25 GiB |
| 红色虚线 | 一张 80 GB H100 的全部显存 | MHA 连一条序列都放不下 |

*依据：* 已记载：Llama 3 70B 的配置（80 层、64 头、8 个 KV 头、128K 上下文；Llama 2 70B 除上下文外相同）与 DeepSeek-V2 的 MLA 尺寸。简化：MHA、MQA 是该模型的假想变体，MLA 尺寸套用到 80 层只为比较；未计分页开销与 KV 量化。来源：Llama Team 2024（arXiv:2407.21783，表 3）；DeepSeek-AI 2024（arXiv:2405.04434）。

> 💡 **面试提示：** "GQA 为何省内存、代价是什么？" KV 缓存缩小 $h/g$ 倍，质量损失远小于 MQA；并能现场用上式估算 KV 字节数。

**深入阅读：** `00_foundations/01_attention_mechanisms.md`、`06_efficiency/06_context_window_extension.md`

## 高效注意力：稀疏与线性

- **滑动窗口（SWA）**：每 token 只看前 $w$ 个（Mistral $w=4096$），$L$ 层感受野约 $L\cdot w$，每层 $O(nw)$。
- **可学习 top-$k$ 稀疏**：廉价打分器为每个查询挑出 token/KV 块。NSA → **DSA**（DeepSeek-V3.2：少头 FP8"闪电索引器"，仍 $O(n^2)$ 但常数极小；先稠密预热、用 KL 对齐索引器，再稀疏续训；API 价降 >50%）→ **CSA + HCA**（V4：每 $m$ 个 token 的 KV 压成一条，索引器选 top-$k$，另加重度压缩的稠密注意力；据报道 1M 时每 token FLOPs 约为 V3.2 的 27%、KV 约 10%）。
- **线性注意力与 delta 规则**：去掉 softmax 后变为矩阵状态 $S_t\in\mathbb{R}^{d_v\times d_k}$ 上的递推，每步 $O(1)$ 内存。加性形式 $S_t=S_{t-1}+v_tk_t^\top$ 只累加、召回退化；Gated DeltaNet 改为覆写：

$$S_t=\alpha_t\,S_{t-1}\big(I-\beta_t k_tk_t^\top\big)+\beta_t\,v_tk_t^\top,\qquad o_t=S_tq_t$$

- 其中 $\alpha_t$ 为衰减门、$\beta_t$ 为写入强度：相当于一步在线回归：$\beta_t=1$ 时整个替换键 $k_t$ 下存储的值，$\beta_t<1$ 时部分替换；键经 L2 归一化时擦除项不会放大状态，再有衰减（$\alpha_t<1$）时状态严格有界（见图 2-3）。KDA 把衰减从按头改为按通道。
- **3:1 混合**：Qwen3-Next（3 GDN : 1 门控注意力）、Kimi Linear（KV 最多少 75%，1M 解码吞吐最高 6×）。反例：MiniMax M2 退回全注意力（多跳推理受损、低精度状态脆弱）。
- **合流**：Kimi K3.1 Pro（2026-11）保留 69 层 KDA，把 24 层门控 MLA 换成门控 DSA——混合中的"全注意力"槽本身也稀疏了。

**图 2-2　四种注意力怎样"看"过去**　全注意力每步读全部过去的键。滑动窗口只读最近一段，但逐层把视野往回推。top-k 稀疏先让廉价索引器给全部键打分、再只读 k 个，不过 KV 仍须全部保留。线性/delta 注意力不读任何过去的键，只带着一个固定大小的状态。

![图 2-2 四种注意力各读哪些过去的键](../figures/attention_patterns.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 24×24 方格（a–c） | 第 i 个查询（行）是否读第 j 个键（列）；右上为因果遮蔽 | T=24：全注意力读 300 次（=24·25/2），窗口 147 次，top-k 129 次 |
| (c) 中的浅青与深绿 | 只被索引器打分的键，与它选中的 k 个；深绿竖条是许多查询都要的"重要"token | 打分仍覆盖全部 300 格，即 $O(n^2)$，但少头、FP8 |
| (d) 的 6×6 状态 | 线性/delta 注意力的记忆 S：每个 token 写入一次，读时 $o=Sq$ | 读 0 个键；状态 36 个数，与 T 无关 |
| 叠层图 | 滑动窗口每多一层，就再往回看 w 个 token | 3 层：18 = 3×6；Mistral 7B：32 × 4,096 ≈ 131K |
| 3:1 混合 | 4 层里只有 1 层全注意力层存随 n 增长的 KV | KV 剩 1/4，即最多少 75%（n→∞） |
| 横条 | 128K 上下文时，每个新 token 读取的键与必须保留的缓存 | 131,072 / ≈4,096 / 2,048 / 0；top-k 读得少，却要保留全部 KV 和索引器键 |

*依据：* 已记载：Mistral 7B 的 $w=4096$ 与 $L\cdot w$ 感受野；DeepSeek-V3.2 的 DSA 索引器为 $O(n^2)$、k = 2,048（腾讯 Hy4 的 k 相同）；Kimi Linear 为 3:1，KV 最多少 75%。简化：T=24、w=6、k=6 与 (c) 中选中的键为示意（随机种子生成）；窗口计为自身加前 w 个，同 Mistral 7B 的正文与参考实现（其图 1 则把自身算在 w 之内）；n 很大时忽略线性层的固定状态。来源：arXiv:2310.06825；arXiv:2512.02556；arXiv:2510.26692。

**图 2-3　同一把"钥匙"写两次：加性规则 vs delta 规则**　加性规则只会往上累加，同一个键第二次写入时，新旧两个值就混在一起。delta 规则先擦掉这个键下原来存的值再写。写入强度拉满（β=1）时，读出的正好是最新的值；对一般的键，状态会稳定在固定大小，而不是越写越大。

![图 2-3 加性线性注意力与 delta 规则](../figures/delta_rule.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 4×4 方格 | 状态 $S$；第 $j$ 列 = 存在键 $k_j$ 下的值 | 键取正交基，所以每个键正好占一列 |
| 黑框列 | 本步写入的那一列 | ①②③ 依次写 $k_1$、 $k_2$、 $k_1$ |
| 灰色虚线框（③a） | delta 规则先把 $k_1$ 下的旧值清零： $S(I-k_1k_1^\top)$ | 加性规则没有这一步 |
| ④ 中的 o 列 | 用 $q=k_1$ 读出的值；右边灰列是正确答案 $v_1'$ | 加性读出 (3,2,1,0) = $v_1+v_1'$ ✗；delta 读出 (2,0,1,−1) ✓ |
| 左下曲线 | 16 维、200 次随机写入，把最近一次写入的值读回来的误差 | 加性升到约 3.4（ $\approx\sqrt{t/d}$）；delta 在 β=1 时为 0，β=0.5 时约 0.57 |
| 右下曲线与虚线 | 状态大小 $\lVert S\rVert_F$ 及其平衡值 $\sqrt{\beta d/(2-\beta)}$ | 加性 $\approx\sqrt t$，t=200 时为 14.4；delta 稳定在约 4（β=1）与 2.3（β=0.5） |

*依据：* 已记载：更新式 $S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$ 与读出 $o=Sq$（Gated DeltaNet）。简化：上图取 d=4、正交键、整数值、α=β=1；下图取 d=16、单位长度的随机键和值、α=1、种子 7。全部为计算所得，不是模型实测。推断：平衡值是对各向同性单位键推出的期望值，与模拟吻合；键不归一化时的发散、对抗键下按 $\sqrt t$ 增长，也由同一脚本算出。来源：Yang et al. 2024（arXiv:2412.06464）。

> 💡 **面试提示：** "DSA 还是 3:1 delta 混合？" DSA 在选中子集上保留精确 softmax（检索强），但有 $O(n^2)$ 索引器与额外的索引器 K 缓存；线性层状态 $O(1)$，KV 只剩全注意力层的约 1/4，但有召回/多跳差距风险（MiniMax 的论点）。

**深入阅读：** `00_foundations/01_attention_mechanisms.md`、`00_foundations/05_model_architecture_variants.md`

## 分词

- 分词器定义概率分解的单位；算术、拼写、glitch token 等"模型"失败常是分词伪影。

| 算法 | 方向 | 准则 |
|---|---|---|
| BPE | 自底向上 | 合并最高频相邻对 |
| WordPiece | 自底向上 | 合并使 $\frac{c(xy)}{c(x)c(y)}$ 最大的对 |
| Unigram LM | 自顶向下 | EM 剪枝；支持子词正则化 |

- SentencePiece 是实现而非算法：处理原始文本、空格记为 `▁`，适配中日泰等无空格语言。字节级 BPE 零 OOV，代价是非拉丁字符占多个 token。
- **词表大小权衡**：大词表 → 序列短、计算省、有效上下文长；但嵌入/softmax 变大、稀有 token 欠训练、端侧内存贵。趋势：32K（Llama 2）→ 128K（Llama 3）→ 约 200K（GPT-4o）→ 256K。
- **繁殖率（fertility）**：每词 token 数。英语约 1.3；英语中心分词器下低资源语言高 2–4×，既是成本也是公平问题。
- 数字逐位或三位一组切分以助算术。分词器会换代：Claude Opus 4.7（2026-04）同文本多产 1.0–1.35× token，按 token 计的价格、"1M 上下文"与评测跨版本不可直接比较。

> ⚠️ **常见误区：** "token 效率提升 = 分词器压缩更好"。2025–26 年的头条节省（如 Opus 4.5 少 76% 输出 token）主要来自推理长度/冗长度而非繁殖率，两者须分开讨论。

**深入阅读：** `00_foundations/02_tokenization.md`、`01_data/02_tokenizer_training.md`

## 位置编码

- 自注意力对置换等变，位置须显式注入；演进方向是绝对 → 相对/旋转，驱动力是长度外推。
- **RoPE**：把 Q、K 的维度两两视为二维坐标，按 $m\theta_i$ 旋转，$\theta_i=10000^{-2i/d}$，于是

$$\langle R_m q,\;R_n k\rangle=g(q,k,\,m-n)$$

- 内积只依赖相对偏移；保范数、随距离衰减、零参数；只作用于 Q、K，不作用于 V。
- **ALiBi**：$\text{score}_{ij}\mathrel{+}=-m\cdot|i-j|$，每头斜率不同，无位置嵌入，零样本外推强。
- **扩展 RoPE**：位置插值 $m\to m\cdot L_{train}/L_{new}$；NTK-aware 调整底数、跨频率非均匀插值；YaRN = NTK-by-parts + 注意力温度校正（4K→128K 只需少量微调）；LongRoPE 逐维搜索缩放因子达 2M+。实践中配合提高 RoPE 底数与长文档退火。
- **1M 时代**：1M 已是标配，区分度转向满长多针检索（Opus 4.6 在 1M 的 MRCR v2 8-needle 得 76%，Sonnet 4.5 为 18.5%）；扩展分阶段进行（DeepSeek-V4 据报道 4K→16K→64K 开启稀疏→1M）。
- 新做法：混合架构中递推层的衰减像数据依赖的 ALiBi，使全注意力层可用 NoPE（据报道 K3 采用）。

**深入阅读：** `00_foundations/03_positional_encoding.md`、`06_efficiency/06_context_window_extension.md`

## 缩放定律

$$L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}},\qquad C\approx 6ND$$

- Chinchilla 用三种方法估计计算最优配置：方法 1、2 得到 $N^\star\propto C^{0.5}$、$D^\star\propto C^{0.5}$，即业界通用的**约 20 token/参数**；方法 3 的参数化拟合（$\alpha\approx0.34$、$\beta\approx0.28$，$E$ 为不可约损失）却隐含 $N^\star\propto C^{\beta/(\alpha+\beta)}\approx C^{0.46}$，最优 token/参数比随算力上升（$10^{24}$ FLOPs 时约 62，见图 2-4）。两者并不一致：复现研究查明主要是方法 3 的优化器过早停止，用从论文图中还原的数据重新拟合后也得到约 20。Chinchilla（70B/1.4T）以相同算力胜过 Gopher（280B/300B）。
- **Kaplan 为何偏向"更大模型、更少数据"**：未按训练时长调学习率调度，嵌入参数计数不一致。
- **过训练**：计算最优只最小化训练成本，而服务成本占主导，故 Llama 3 8B 训练约 15T token（约 1800 token/参数）。MoE 用 $C\approx6N_{\text{active}}D$（K2：$6\times32\text{B}\times15.5\text{T}\approx3\times10^{24}$）；开放 MoE 每激活参数 500–2,400 token。
- **数据受限**：重复约 4 轮近似新数据，之后收益递减。
- **新轴**：推断时计算（o1/R1）；RL 计算服从饱和 sigmoid（ScaleRL：比较渐近线 $A$ 而非早期斜率）；调优后优化器加速不超过 AdamW 的 1.4×。
- **涌现之争**：Wei 等（2022）称能力随规模突现；Schaeffer 等（2023）认为是不连续指标的假象，平滑指标下是渐进的。
- **困惑度作为治理坐标**（Pachocki，2026-11-22）：OpenAI 内部代码留出集上 GPT-3.5≈0.99、GPT-4≈0.91，低于约 0.8 出现网络安全与数学能力，下一跃迁约 0.68–0.70；提议监控里程碑达成前不越过该阈值。局限：跨实验室不可比、漏掉后训练增益、可被 Goodhart。

**图 2-4　固定算力，模型该多大？**　在固定算力 $C=6ND$ 下，损失随模型大小呈"碗形"，碗底就是计算最优的模型。碗底很平：在 $10^{24}$ FLOPs 处，按 20:1 选的模型大 1.8 倍，损失只高 0.2%。在同一算力下，论文自己的参数化拟合要求的 token/参数比约为这条法则的 3 倍。后来用从论文图中还原的数据重新拟合，结果与法则一致。

![图 2-4 Chinchilla 拟合的等算力曲线](../figures/chinchilla.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 四条蓝色曲线 | $10^{21}$ 至 $10^{24}$ FLOPs（由浅到深）下损失随参数量的变化 | 由 $L(N,D)$ 与 $D=C/6N$ 算出，α = 0.339、β = 0.285 |
| 实心点 | 论文拟合的最优点 | $10^{24}$ 时为 52B 参数、3.2T token |
| 空心圈 | 按 20 token/参数选的点 | $10^{24}$ 时为 91B 参数、1.8T token |
| 右图蓝线 | 论文拟合的最优点处的 token/参数 | 随算力上升： $10^{21}$ 时 34， $10^{24}$ 时 62 |
| 右图青线 | Epoch AI 重新拟合的结果，数据为从论文图中还原的 240 次训练 | 始终在 20 附近： $10^{21}$ 时 22， $10^{24}$ 时 18 |
| 右图虚线 | 20 token/参数法则 | 恒定不变 |

*依据：* 已记载：公式形式与方法 3 的常数（Hoffmann et al.）、来自方法 1、2 的 20:1 法则，以及重新拟合的结果（Besiroglu et al.，表 1）；后者把差距归因于取整与优化器过早停止。论文把指数印成 0.34 与 0.28，直接代入会在 $10^{24}$ 得到 41B、98 token/参数，所以图中用论文 TeX 源文件里未取整的值；它们也能重现论文"Gopher 的算力对应 40B 模型"的说法。计算所得，非实验数据。来源：arXiv:2203.15556；arXiv:2404.10102。

> 💡 **面试提示：** "给你 $10^{24}$ FLOPs，模型多大、数据多少？" 由 $C=6ND$、$D\approx20N$ 得 $N=\sqrt{C/120}\approx9\times10^{10}$，即约 90B 参数、1.8T token（按 20 token/参数法则；论文方法 3 的拟合会给出约 52B、3.2T，但损失只差约 0.2%，见图 2-4）；若需大规模服务则缩小模型并过训练。

**深入阅读：** `00_foundations/04_scaling_laws.md`、`01_data/03_data_mixing_and_curriculum.md`

## 信息论基础

- 熵 $H(p)=-\sum_x p(x)\log p(x)$ 是最短期望编码长度，即缩放定律中的 $E$。交叉熵分解：

$$H(p,q)=H(p)+D_{KL}(p\,\|\,q)$$

- $H(p)$ 固定，故最大似然 = 最小化交叉熵 = 最小化到数据的 KL = 最优无损压缩（"压缩即智能"）。
- KL 非对称、非度量：前向 KL（MLE）覆盖众数；反向 KL（RLHF 的 $-\beta D_{KL}(\pi_\theta\|\pi_{ref})$、同策略蒸馏）寻众数，解释 RLHF 降低多样性。PPO/GRPO 用低方差的 $k_3=(r-1)-\log r$ 估计器（无偏、非负）。
- 困惑度 $\text{PPL}=\exp\!\big(-\frac1N\sum_i\log q(x_i\mid x_{<i})\big)$，即有效分支因子。**BPB（bits-per-byte）**按字节归一化总负对数似然，跨分词器可比并直接对应压缩率。

> ⚠️ **常见误区：** "困惑度可跨模型比较"。它依赖分词器与留出集；分词器换代（如 Opus 4.7）后，单价、按词计的上下文、KV 缓存与按 token 计的评测都会变，应改报 BPB。

**深入阅读：** `00_foundations/06_information_theory_basics.md`、`03_posttraining/05_DPO_and_preference_optimization.md`

## 2025–26 架构格局

| 模型（日期） | 总/激活 | 专家 | token 混合器 |
|---|---|---|---|
| gpt-oss-120b（2025-08） | 116.8B/5.1B | 128，top-4 | GQA；带状/稠密交替 |
| Kimi K2（2025-07） | ~1T/32B | 384，top-8 | MLA |
| Qwen3-Next（2025-09） | 80B/~3B | 512（10+1） | 3 GDN : 1 门控注意力 |
| MiniMax-M2（2025-10） | ~230B/10B | 256 | 全注意力 |
| DeepSeek-V4-Pro（2026-04） | 1.6T/49B | — | CSA + HCA |
| Kimi K3（2026-07） | 2.8T/104B | 896（16+2） | 69 KDA : 24 门控 MLA |
| Kimi K3.1 Pro（2026-11） | 2.8T/104B | 896（16+2） | 69 KDA : 24 门控 DSA |

- 数据多为厂商自报。token 混合器四类：3:1 delta 混合、top-$k$ 稀疏（GLM-5 用 DSA）、SWA 混合、SSM 混合（Nemotron 3）。
- 激活参数维持约 10–104B，专家数增至 512–896、top-10/16：细粒度带来更多专家组合与更好专化，代价是 all-to-all 通信、路由稳定性与总参数内存。数值格式也成为架构选择（MXFP4 权重、INT4 QAT、NVFP4 预训练）。
- 闭源化：Qwen4-Max（2.4T/71B）仅 API，Meta 前沿转为闭源 Muse；新开放万亿级 MoE 来自 LongCat-2.5 与 Amazon Ergo。

**深入阅读：** `00_foundations/05_model_architecture_variants.md`、`06_efficiency/05_mixture_of_experts.md`
