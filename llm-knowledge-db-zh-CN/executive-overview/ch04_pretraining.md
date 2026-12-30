# 第4章　预训练与大规模分布式训练

> **本章要点**
>
> - 预训练目标已收敛到因果语言建模（CLM）：每个 token 都提供监督、天然可生成；FIM 补代码填空，MTP 兼作投机解码草稿。
> - 先算账：Adam 混合精度约 16 字节/参数（另加激活），训练 FLOPs ≈ $6ND$；各种并行本质上都是"用通信换内存"。
> - 标准布局：TP 限于 NVLink 域、PP 跨节点、ZeRO/FSDP 在外层、MoE 加 EP、长上下文加 SP/CP；MFU 35–55% 即属良好。
> - 稳定性靠预防（bf16、μP、预热、裁剪、z-loss、QK-norm/QK-Clip）+ 回滚跳批；Muon 已在万亿级落地，但公平基准下对 AdamW 加速 ≤1.4×。
> - 精度路线 bf16 → FP8 → NVFP4：FP4 预训练靠细粒度块缩放、Hadamard 变换、随机舍入和少量 BF16 层。

## 预训练目标

因果语言建模（causal language modeling，CLM）按链式法则最大化对数似然：

$$\mathcal{L}_{CLM}=-\sum_{i=1}^{n}\log p_\theta(x_i\mid x_{<i})$$

即交叉熵（最小化与数据分布的 KL）。每个 token 既是输入又是标签，配合因果掩码可单次前向并行训练整条序列。

| 目标 | 机制 | 现状 |
|---|---|---|
| MLM（BERT） | 掩约 15% token，双向预测 | 仅掩码位有损失、非生成式；留在编码器 |
| Prefix-LM / T5 | 前缀双向后缀因果；T5 把片段换成哨兵由解码器生成 | UL2；编码器-解码器迁移 |
| UL2 | 短片段/长片段/前缀三种去噪混合 | 目标混合的代表 |
| FIM | 重排为 `<PRE>`前缀`<SUF>`后缀`<MID>`中间 | 不改架构学会填空；代码模型 FIM 率 50–90% |
| MTP | 额外模块预测后 $k$ 个 token | 数据效率 + 内置草稿；DeepSeek-V3、Qwen3-Next、GLM-5 |

- **CLM 胜出的原因**：监督稠密、原生生成、支持上下文学习、缩放干净。代价是暴露偏差（exposure bias）：训练用真实前缀、推断用自身输出，误差累积。
- **MTP 新形态**：可由最后一层兼任（ERNIE-5.5），也可经自蒸馏后装（GSM8K 解码 >3×，精度损失 <5%）。
- **扩散 LM**：掩码扩散是可生成的多掩码率 MLM，靠 AR 转换达到规模（LLaDA2.0，100B）；对 AR 的"16× 算力差距"在新实践下降至 3.0–12.8×。
- **天花板在 CLM 阶段**：PRISM 发现中期训练加入科学数据可在 RL 后带来 GPQA-Diamond +17–28 分，而调 RL 数据配比影响 <2 分。

**深入阅读：** `02_pretraining/00_pretraining_objectives.md`

## 算力与显存预算

- **6N 法则**：稠密模型每 token 训练 ≈ $6N$ FLOPs（前向 $2N$、反向 $4N$），总量 $C\approx 6ND$；MoE 按激活参数计，注意力另有随序列长度增长的项。
- **MFU**：$\text{MFU}=\frac{6ND/T}{\text{峰值FLOP/s}\times\text{设备数}}$，PaLM 540B 约 46% 是标杆。损耗来自访存受限算子、通信、气泡、kernel 启动，对策是算子融合（`torch.compile`、Triton）。
- **每参数显存（Adam + 混合精度）**：

| 组成 | 字节/参数 |
|---|---|
| bf16 参数 + 梯度 | 2 + 2 |
| fp32 主权重 | 4 |
| Adam 动量 $m$ + 方差 $v$ | 4 + 4 |
| 合计（不含激活） | ≈16（70B → 约 1.1TB） |

- **激活内存** ∝ batch × seq × $d$ × 层数，长上下文下常超过参数内存。
- **激活检查点（activation checkpointing）**：反向时重算，多约 33% 计算，激活降到 $O(\sqrt{L})$；选择性重算只重算便宜但占内存的算子（如注意力）。
- **下放（offloading）**：ZeRO-Offload/Infinity 把状态放到 CPU/NVMe，用带宽换容量，仅在必要时使用。

**图 4-1　每个参数 16 字节：谁占了显存，ZeRO 又切掉了谁**　混合精度 Adam 训练中，每个参数的 16 个字节里有 12 个是优化器状态。ZeRO 1、2、3 级依次把优化器状态、梯度、权重本身分给数据并行的各张卡，每卡显存从 16Ψ 降到 16Ψ/N。

![图 4-1 每参数字节数与 ZeRO 下每张卡保存的分片](../figures/zero_memory.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 上方 16 个字节格 | 训练时为一个参数保存的全部内容 | 权重 2 + 梯度 2 + fp32 主权重 4 + Adam $m$ 4 + $v$ 4 = 16 B；70B 模型为 1.12 TB |
| 紫色括号（K = 12） | 优化器状态，含 fp32 主权重 | 占 75%，所以 ZeRO-1 先切它 |
| 每张卡的 16×4 方格 | 列 = 16 个字节，行 = 参数分成的 4 段；实心 = 本卡保存，空心 = 存在别的卡上（ZeRO-3 在用到权重前临时收集） | 按 4 张卡画：数据并行存 64 格，ZeRO-1/2/3 存 28/22/16 格 |
| 分色横条 | Ψ = 75 亿、N = 64 时的每卡显存（按比例） | 120 / 31.4 / 16.6 / 1.9 GB |
| 公式 | 每卡字节数 | $16\Psi$、 $4\Psi+12\Psi/N$、 $2\Psi+14\Psi/N$、 $16\Psi/N$ |
| 通信 | 每步每卡发送的元素数 | 数据并行、ZeRO-1、ZeRO-2 均为 $2\Psi$；ZeRO-3 为 $3\Psi$（约 1.5×：前向、反向各收集一次权重） |
| 红线 | 一张 80 GB 卡的显存（80 GiB ≈ 86 GB） | 纯数据并行时，7.5B 模型的状态就已放不下 |

*依据：* 已记载：16 字节的构成、K = 12、三个公式、75 亿参数 × 64 卡的例子与 $2\Psi$、 $3\Psi$ 通信量均出自 ZeRO 论文。简化：只算模型状态，不含激活、缓冲与碎片；方格画 4 张卡，显存数字按 64 张卡算。来源：Rajbhandari et al. 2019（arXiv:1910.02054）。

> ⚠️ **常见误区：** "FlashAttention 降低了注意力复杂度。"它消除的是 $O(n^2)$ **内存**，$O(n^2)$ **计算**仍在，要靠稀疏/线性注意力。另外 MFU 分母取决于按 bf16、FP8 还是 NVFP4 报峰值，跨工作比较须固定精度。

**深入阅读：** `02_pretraining/05_compute_and_memory_efficiency.md`

## 分布式并行

| 方式 | 切分什么 | 通信代价 | 放置 |
|---|---|---|---|
| DP | 只切 batch，状态全复制 | 每步梯度 all-reduce | 最外层 |
| ZeRO-1/2 | +优化器状态 / +梯度 | 与 DP 相当 | 外层 |
| ZeRO-3/FSDP | +参数，按层即时物化 | 参数 all-gather + 梯度 reduce-scatter，约 DP 的 1.5 倍 | 外层 |
| TP | 层内矩阵（FFN 列切/行切；注意力按头） | 每层 all-reduce | NVLink 域内 |
| PP | 按层分段 | 段间传激活；气泡 = 有效计算的 $\frac{p-1}{m}$（占总时长 $\frac{p-1}{m+p-1}$） | 跨节点 |
| SP/CP | 序列维度 | 注意力跨分片交换（Ring Attention） | 长上下文 |
| EP | 专家 | token all-to-all | MoE 层 |

- **3D → 4D**：数据并行（DP）× 张量并行（TP）× 流水线并行（PP），再叠加 SP/CP 或 EP。TP 限于 NVLink 域（HGX 上 TP=8，NVL72 等机柜级域可更宽）；PP 用交错 1F1B；DeepSeek-V3 的 DualPipe 近乎零气泡并重叠通信。
- **极端稀疏 MoE**：Kimi K3 896 个路由专家激活 16 个，all-to-all 与负载倾斜成为瓶颈，机柜级 NVLink 域正成为 EP 单元。
- **矩阵优化器与分片冲突**：Muon 的 Newton–Schulz 需要完整动量矩阵，FSDP 下每个矩阵都要 all-gather；Dion 用低秩幂迭代直接作用于分片矩阵。
- **RL 系统**：rollout 与训练器分离，异步 + 有界陈旧度（AReaL 至多 2.77×）；须对齐数值（batch-invariant kernels、FP16）才算真正同策略。

**图 4-2　流水线并行的"气泡"：卡在等什么？**　流水线在灌满和排空时，总有卡在等上下游。这段空闲就是气泡；微批次越多，它的占比越小。1F1B 的气泡与 GPipe 完全一样大，省的只是激活显存。真正缩短气泡的是交错调度，即每张卡分管 v 块不相邻的层。

![图 4-2 GPipe、1F1B 与交错 1F1B 的时间表](../figures/pipeline_bubble.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 绿色与橙色格 | 某个微批次（格内编号）在这张卡上的前向与反向 | p = 4 张卡、m = 8 个微批次；前向 1 格、反向 2 格（示意） |
| 灰色斜线 | 空闲，即气泡 | GPipe 与 1F1B 每卡 9 格，交错为 4.5 格 |
| 右侧竖线与格数 | 完成一步训练的时长 | 33 / 33 / 28.5 格 |
| 绿色阶梯 | 第 1 张卡同时要保存的激活 | 峰值 GPipe 8 份（= m）、1F1B 4 份（= p）、交错 5.5 份 |
| 浅色格 | 交错时每张卡的第 2 块层 | 每块只有半段层：前向 0.5 格、反向 1 格 |
| 红字 | 常写的 $(p-1)/m$ 衡量的是什么 | 空闲 ÷ 有效计算 = 37.5%；占总时长则为 $(p-1)/(m+p-1)$ = 27.3% |

*依据：* 已记载：GPipe、1F1B（PipeDream-Flush）与交错 1F1B 的调度规则；交错把气泡降到 $(p-1)/(vm)$，通信量增至约 v 倍。简化：固定顺序的列表调度，忽略通信时间，前向:反向 = 1:2 为示意。推断：交错时 5.5 份的峰值按 Megatron-LM 的顺序模拟得出（第 1 张卡预热 10 块再加 1 块）。来源：Huang et al. 2019（arXiv:1811.06965）；Narayanan et al. 2021（arXiv:2104.04473）。

> 💡 **面试提示：** "8k GPU 训 400B 如何设计并行？"——TP 放节点内（每层通信，需 NVLink）；PP 跨节点，用足够多微批次和交错 1F1B 压气泡；外层 FSDP 分片状态；长上下文加 SP，MoE 加 EP 并重叠 all-to-all。每一步都用带宽与显存账论证。

**深入阅读：** `02_pretraining/01_distributed_training.md`

## 训练稳定性

损失尖峰（loss spike）常见成因：大梯度撞上尖锐区域、注意力/输出 logit 增长致 softmax 饱和、fp16 溢出、坏批次；万卡规模下静默数据损坏（SDC）也会伪装成优化不稳定，且很多问题在 10B 以下不出现。

| 手段 | 机制 |
|---|---|
| 梯度裁剪（gradient clipping） | $\lVert g\rVert>c$ 时 $g\leftarrow g\cdot c/\lVert g\rVert$，常用 $c=1.0$ |
| 预热（warmup） | 早期梯度大、Adam 二阶矩未成熟时防发散 |
| 初始化 / μP | 残差分支缩放 $1/\sqrt{2L}$；μP 使最优超参与宽度无关，小模型调参直接迁移 |
| z-loss | 加 $\lambda(\log Z)^2$，约束 softmax 对数配分函数 |
| QK-norm | 注意力前归一化 Q、K |
| QK-Clip | 头 $h$ 最大 logit $S^h_{\max}>\tau$ 时，$W_q^h,W_k^h$ 各乘 $\sqrt{\gamma_h}$，$\gamma_h=\tau/S^h_{\max}$ |
| 输出门控 | SDPA 后加 sigmoid 门：首 token 注意力 46.7%→4.8%，容许更大学习率 |

- **监控与恢复**：盯梯度范数、每头最大 logit、逐层激活统计；用小规模代理廉价复现不稳定；尖峰时回滚并跳过问题批次（PaLM 方案）。确定性、可续的数据加载是前提。
- **新失稳来源**：Muon 的 logit 增长（Kimi K2 靠 QK-Clip 在 15.5T token 的 1T MoE 上零尖峰）；加宽残差流破坏恒等映射，mHC 用 Sinkhorn–Knopp 投影到双随机矩阵修复。
- **RL 阶段**：熵坍缩满足 $R=-a\,e^{H}+b$；BF16 仅 7 位尾数使训练器与 rollout 引擎不一致 → 改 FP16、LM head 保持 FP32；大 MoE 用 GSPO 序列级比率。

> 💡 **面试提示：** "QK-norm 与 QK-Clip 有何区别？Kimi 为何需要后者？"——QK-norm 在前向中归一化激活，但 MLA 推断时不物化每头 key，难以使用；QK-Clip 在每步更新后按头缩放权重，直接压住 Muon 引起的 logit 增长，不改前向。

**深入阅读：** `02_pretraining/02_training_stability.md`

## 优化器与学习率调度

**AdamW** 维护梯度一阶、二阶矩的滑动平均（$\hat m_t,\hat v_t$ 为偏差校正值）：

$$m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2,\quad \theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

逐坐标自适应缩放应对 Transformer 各参数差异巨大的梯度尺度；权重衰减解耦为直接施加 $-\eta\lambda\theta$。常用 $\beta_2=0.95$、权重衰减 0.1、裁剪 1.0；代价是 $8\Psi$ 字节 fp32 状态（Adafactor 分解二阶矩、Lion 只存动量可省内存）。

- **Muon**：对 2D 权重用 Newton–Schulz 把动量 $M=U\Sigma V^\top$ 正交化为 $\approx UV^\top$，只存一份动量；嵌入、输出头、norm 仍用 AdamW。规模化要点：解耦权重衰减、更新 RMS 匹配 AdamW（乘 $\approx0.2\sqrt{\max(A,B)}$）、超大规模加 QK-Clip。Moonlight 报告约 2× 计算效率；Kimi K2、GLM-5、DeepSeek-V4（据报道）、ERNIE-5.5-Flash-Base 均用 Muon。
- **Dion**：摊销幂迭代只正交化秩 $r$ 子空间，兼容 FSDP/TP 分片。
- **公平基准的冷水**：Fantastic Pretraining Optimizers 对 11 种优化器逐一调参，相对调优好的 AdamW 加速均 **≤1.4×**，且随规模缩小；Muon 需 μP 与 $1/\text{width}$ 权重衰减才能保住约 1.4×。

| 调度 | 形状 | 取舍 |
|---|---|---|
| 余弦 | 预热 → 余弦退火 | 须预定总步数 |
| WSD | 预热 → 长期恒定 → 短促衰减 | 可从任意检查点衰减、便于续训分支，配合数据退火 |

> 💡 **面试提示：** "论文称比 AdamW 快 2×，如何评估？"——查基线是否逐优化器调参、增益随规模的趋势、超参迁移规则（μP、权重衰减缩放）、墙钟时间与通信成本，而不只看步数。

**深入阅读：** `02_pretraining/03_optimizer_choices.md`

## 混合精度与低精度

| 格式 | 符号/指数/尾数 | 要点 |
|---|---|---|
| fp16 | 1/5/10 | 最大约 65504，需损失缩放 |
| bf16 | 1/8/7 | 与 fp32 同范围，预训练默认 |
| FP8 | E4M3 / E5M2 | 前者精度高、后者范围大 |
| FP4 | E2M1 | 仅 16 个编码（15 个不同值），必须块缩放 |

- **经典混合精度（mixed precision）配方**：fp32 主权重（防小更新被 16 位舍入吞掉）+ bf16 计算 + fp32 累加；LayerNorm、softmax、路由器保持高精度。
- **FP8**：按张量或分块缩放（Transformer Engine），H100 上约 bf16 的 2× 吞吐；DeepSeek-V3 以细粒度块量化完成生产级 FP8 预训练。
- **MXFP4 vs NVFP4**：32 元素块 + 2 的幂（E8M0）缩放 vs 16 元素块 + E4M3 缩放 + 每张量 FP32 缩放；后者跟踪局部范围更紧，MXFP4 需多约 36% token 才能追平。
- **FP4 稳定配方**：权重 2D 块缩放、Wgrad 输入随机 Hadamard 变换、梯度随机舍入、少数敏感层留 BF16。NVIDIA 以此训练 12B 模型 10T token 接近 FP8；Nemotron 3 Super 与 BF16 损失差 <1%，但 Mamba 输出投影因 flush-to-zero 须留 MXFP8。
- **RL 回到 FP16**：减少训练器与采样器 log-prob 失配；4 比特 RL 还需跨引擎对齐执行。

**图 4-3　MXFP4 与 NVFP4：同一组 32 个数怎么量化**　两种格式都只存 4 位 E2M1 数。MXFP4 让 32 个数共用一个 2 的幂缩放，NVFP4 则每 16 个数配一个更细的 E4M3 缩放。因此一个离群值拖累的邻居更少，代价是每个数多 0.25 bit。

![图 4-3 MXFP4 与 NVFP4 量化同一组 32 个数](../figures/fp4_blocks.svg)

| 图中元素 | 含义 | 关键数字/说明 |
|---|---|---|
| 顶部数轴 | E2M1 能表示的 8 个幅度，间距不均匀 | 0、0.5、1、1.5、2、3、4、6；16 个编码只有 15 个不同的值（±0） |
| 浅蓝横线 | 乘上块缩放 s 之后真正存在的值 | MXFP4：32 个数都用 s=2；NVFP4：s=1.5 与 s=0.28125 |
| 圆点、深蓝短横、两者间的竖线 | 原值、量化后的值、误差 | 离群值 9 在 MXFP4 中变成 8，在 NVFP4 中仍是 9（=6×1.5） |
| 红色短横与红圈 | 变成 0 的非零值 | MXFP4 有 12/32 个，NVFP4 有 5/32 个 |
| 每半块下的文字 | 第 1–16 个与第 17–32 个数的均方误差 | 后一半没有离群值，MXFP4 的误差却仍是 0.087，NVFP4 为 0.004 |
| 底部汇总 | 存储开销与整体误差 | 每个数 4.25 bit（4+8/32）对 4.5 bit（4+8/16，另加每张量 1 个 FP32）；2,000 组随机输入的误差中位数 0.112 对 0.026，约 4.3 倍 |

*依据：* 已记载：32 元素块 + E8M0 缩放（OCP MX），16 元素块 + E4M3 缩放 + 每张量 FP32 缩放（NVFP4），两者都存 E2M1 元素。简化：输入是 32 个 N(0,1) 随机数，其中一个换成 9；FP32 缩放取 1；元素就近舍入、平局取偶、超出 ±6 饱和。MXFP4 的缩放向下取整（OCP）或向上取整（常见变体）在这里都得到 2。推断：误差与变成 0 的个数由脚本算出，并非来自训练；"需多约 36% token"无法由本图验证。来源：OCP Microscaling Formats v1.0；NVIDIA 2025（arXiv:2509.25149）。

**深入阅读：** `02_pretraining/04_mixed_precision_and_quantization.md`

## 检查点与容错

- **检查点（checkpoint）必存状态**：参数、优化器（optimizer）状态、调度器/步数、RNG、数据加载位置，缺一不能精确续训。
- **分片 + 异步**：各 rank 写自身分片并支持重分片（PyTorch DCP）；先快照到主机内存再后台落盘，跨节点内存冗余可近乎即时恢复。
- **频率**：Young/Daly 最优间隔 $\approx\sqrt{2\cdot C\cdot\text{MTBF}}$；Llama 3 在 16k GPU 上遭遇数百次中断，规模越大越应频繁做廉价的内存内检查点。
- **其他**：校验和、自动重启与热备；保留 WSD 衰减前检查点作分支点；发布态常为多精度 QAT 权重（Amazon Ergo 1.1T：MXFP4 626 GB / BF16 2.22 TB）；异步 RL 的权重广播本质是持续检查点。

**深入阅读：** `02_pretraining/06_checkpoint_and_resumption.md`

## 2026 算力格局

- **吉瓦级集群**（Epoch AI，2026-12-02）：Colossus 2 1,246 MW、Anthropic–Amazon New Carlisle 1,037 MW、Stargate Abilene 824 MW；算力按 GW 签约（OpenAI–AMD 6 GW），同步训练越来越受电力而非芯片约束。
- **加速器**：Vera Rubin NVL72 已出货（Rubin 50 PF NVFP4）；TPU 8t 训练 pod 9,600 芯片约 121 EF FP4，另有推断用 8i；Trainium3 UltraServer 144 芯片，Trainium4 目标 2027 下半年；AMD MI455X 2026 Q3 量产；华为称 Atlas 950 SuperPoD 已商用（厂商自报）。
- **预填充-解码分离**：Rubin CPX（GDDR7）专攻计算受限的预填充；Trainium3SR 以 SRAM 解码芯片配 Trainium3，Ergo 从 >400 提升到最高 2,200 tok/s（厂商自报）。
- **管制转向算力**：2026-11-16 BIS 规则将向为中国等受限地区总部企业提供 >12M 总 TPP 的数据中心出口先进芯片纳入许可——远程访问成为被监管对象。

**深入阅读：** `02_pretraining/01_distributed_training.md`、`02_pretraining/05_compute_and_memory_efficiency.md`
