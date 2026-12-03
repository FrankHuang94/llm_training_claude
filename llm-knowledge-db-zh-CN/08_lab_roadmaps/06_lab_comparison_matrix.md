# 实验室对比矩阵（Lab Comparison Matrix）

> **最后更新：** 2026-12-03
> **相关文件：** [OpenAI](00_openai_roadmap.md) · [Anthropic](01_anthropic_roadmap.md) · [Google DeepMind](02_google_deepmind_roadmap.md) · [Meta](03_meta_ai_roadmap.md) · [DeepSeek](04_deepseek_roadmap.md) · [Mistral 及其他](05_mistral_and_others.md)

本页提炼了各大前沿实验室（frontier lab）在**技术理解**和**面试针对性准备**两方面都至关重要的维度上的差异。可用它快速对比各家路线，并组织"为什么选择这家实验室？"的回答。截至2026年12月，格局相比2025年初已发生重大变化：Meta 已将其前沿权重闭源（只开放落后一代的模型），开放权重（open weights）前沿由中国实验室引领（Amazon 和 NVIDIA 是美国的新进入者），三家美国闭源实验室都把最危险的能力置于分级访问或防御方优先访问之后，算力以吉瓦为单位、跨多家芯片供应商签约，Anthropic（2026年11月 IPO）和 xAI（隶属 SpaceX）如今都已身处上市公司之中。

---

## 总对比表

| 维度 | **OpenAI** | **Anthropic** | **Google DeepMind** | **Meta AI** | **DeepSeek** | **中国开放权重实验室（Qwen / Kimi / GLM）** | **Mistral** |
|---|---|---|---|---|---|---|---|
| **旗舰模型（2026年12月）** | GPT-6.2 Astra / Sol（网络安全 Critical；Astra 的 AI 自我改进为 High）；GPT-6 Cyber；GPT-6 Luna；gpt-oss（开放） | Fable 5.2 / Mythos 5.2（Mythos 级）；Opus / Sonnet / Haiku 5.5 | Gemini 4 Carbon / Neon / Hydrogen / Argon；3.8 Flash；Gemma 4（开放） | Muse Wonder / Full、Muse Ember（闭源）；Muse Spark Open（816B-A42B）、Muse Glimmer（约 30B）（开放）；Llama 4（遗留开放模型） | V4.1-Flash（552B，视觉；-1017 更新）；尚无 V4.1-Pro / R2 | Qwen4-Max（2.4T-A71B，闭源）、Qwen3.8-2.4T-A95B（开放）；Kimi K3.1 Pro（2.8T，开放）；GLM-5.4（约 750B，循环）/ 5.3 | Large 4（约 1.05T，开放）；Medium 3.5（128B 稠密） |
| **架构选择** | 细节闭源；1.05M 上下文 / 128K 输出（GPT-6.2 Astra）；gpt-oss：top-4 混合专家（MoE）、滑动/稠密交替 + 注意力汇、MXFP4 | 细节闭源；当前全部模型均为 1M 上下文 / 128K 输出 | **原生多模态（multimodal）**、MoE、长上下文（long context）、最多 1M 输出（Gemini 4）；Gemma 4 MoE + PLE 端侧模型 | Llama：RMSNorm/RoPE/SwiGLU → MoE（L4）；Muse 未披露（Spark Open：816B / 激活 42B 稀疏） | **MLA → DSA → CSA/HCA** + 细粒度 MoE + MTP；mHC | 线性混合架构（**Gated DeltaNet**、**KDA**，约 3:1）加 **DSA**（K3.1 Pro 采用 Gated DSA）；512–896 个专家；循环深度（GLM-5.4） | 细粒度 MoE（Large 3/4）；128B 稠密；SWA 传统 |
| **训练数据规模** | 未披露；Astra 被定位为最大规模的预训练 | 未披露；由宪法驱动的合成数据 | 海量多模态（文本/图像/音频/视频） | 约 15T（Llama 3）；Muse 未披露 | 约 14.8T（V3）；据报道约 32T（V4） | 36T（Qwen3-Max）；15.5T（K2）；28.5T（GLM-5） | 未披露 |
| **后训练（post-training）方法** | RLHF 开创者 → 大规模**面向长时程智能体的强化学习（RL）**；路由式思考（GPT-5） | **CAI / RLAIF** + 面向智能体的强化学习；接种式提示；自适应/始终开启的思考 | RLHF + RLAIF + 推理强化学习；Deep Think 并行推理 | SFT + 拒绝采样 + RLHF/DPO（Llama）；Muse 未披露 | **GRPO + RLVR**；混合思考/非思考；以验证器为奖励（Math-V2） | GRPO 系强化学习；异步智能体强化学习（GLM slime）；后训练中的 INT4 QAT（K2 Thinking） | 指令 + 推理 + 代码合并为单一检查点 |
| **开放 vs 闭源** | 前沿**闭源**；**gpt-oss 开放**（Apache 2.0） | **闭源** | **混合**：Gemini 闭源，**Gemma 4 采用 Apache 2.0** | **自2026年4月起前沿闭源**（Muse Wonder / Ember）；开放落后一代的模型（Spark Open 自定义许可，Glimmer 采用 Apache 2.0）；遗留 Llama 开放 | **开放**（MIT）+ 详尽报告 | **开放**，"MIT，但……"式自定义许可；旗舰越来越多地仅托管（Qwen3-Max、Qwen4-Max） | **开放**（Apache 2.0 / 修改版 MIT，含 MaaS 例外条款）+ API |
| **受限 / 分级发布** | **Daybreak** Blue / Red；GPT-6 Cyber（Critical，仅限 Daybreak Red）；GPT-6.2 网络安全为 Critical，但在受监控前提下全面开放 | **Fable vs Mythos 5.2**（同一权重）；Glasswing；网络安全与生命科学验证计划；分类器路由 | **Fairwind** 防御方优先访问（3.8 Flash Cyber；Argon / Carbon 在全面上市前先交付防御方） | 闭源前沿通过 API 提供（Wonder、Ember）；开放版本额外进行安全后训练 | 无（开放权重） | 开放检查点中移除部分能力（K3.1 网络安全数据）；先托管 | 未见报道 |
| **安全方法论** | 准备度框架 v2（High / Critical；首个 AI 自我改进 High）、Control Room + 无互联网的前沿训练、嵌入式评估方（Apollo / METR / Transluce / Goodfire）、CoT 可监控性评测 | **RSP v3**（v3.4；风险报告、公开路线图）、CAI、可解释性、CC++ 分类器、训练中的能力塑形（Fable 5.2 限制 AI 研发能力） | **FSF v3.1**（跟踪能力等级）、包括训练运行在内的 CoT/行为监控、防御方优先的网络安全发布 | 超级智能扩展框架（每次强化学习运行前做遏制检查；开放权重需考虑发布后修改的风险）；Llama Guard；拒签欧盟 GPAI 准则 | 标准安全微调；公开安全形象较弱 | 标准安全微调；开放版本中移除数据 | 标准安全微调；企业级管控 |
| **关键技术创新** | RLHF、缩放定律（scaling law）、**推断时（inference-time）缩放**、模型**路由器**、原生计算机操作（5.4） | **Constitutional AI**、SAE / 归因图、MCP、effort 控制、同权重分级 | **Transformer**、**Chinchilla**、原生多模态、Genie 3 世界模型、TPU 8t / 8i | **LLaMA** 开放配方、过度训练、**PyTorch / FSDP**、BLT | **MLA**、**GRPO**、FP8、DualPipe、**DSA**、CSA/HCA、UE8M0 | **MuonClip**、KDA、AttnRes（Kimi）；Qwen3-Next 混合架构；slime（GLM） | SWA、开放 MoE（Mixtral）、首个西方约 1T 开放 MoE |
| **推断时计算（inference-time compute）理念** | 快速 vs 思考路由；以单任务 token 数为指标 | **effort 等级**（low → max）；思考始终开启（Opus 5.5） | 思考 + Deep Think；Flash 档效率 | 未披露（Muse） | 单一检查点中的混合思考/非思考 | 思考模式；Qwen3.8 开放权重思考始终开启 | 推理并入通用检查点 |
| **算力 / 硬件** | NVIDIA、AMD（MI450）与 Broadcom 定制芯片共约 26 GW + 自 2027 年起 2 GW Trainium；Stargate（据 Epoch，Abilene 约 824 MW）；Cerebras 用于低延迟 | **TPU**（最多 100 万块）+ **Trainium**（超过 100 万块 Trn2；New Carlisle 约 1,037 MW）+ NVIDIA / Azure + AMD（2 GW）+ Colossus 2 算力 | 自研 **TPU**（Ironwood 全面上市；8t / 8i，以及面向 2027 年的 8tx / 8i Max 系统）+ JAX；对外销售 TPU | NVIDIA（Vera Rubin）+ 最多 **6 GW AMD**；Prometheus 约 676 MW，Hyperion 规划约 2 GW | H800 遗留；面向国产芯片的数值格式；V4 硬件存疑；H200 获取受限 | 大多未披露；据报道 GLM-5 全部基于昇腾；首日昇腾推断服务（K3.1 Pro、LongCat-2.5）；Qwen3.8 在 GB300 NVL72 上服务 | 欧盟 NVIDIA 集群（预算较小） |
| **分发 / 护城河** | ChatGPT 品牌 + Codex + API | 企业 / 智能体式编码（Claude Code）+ 安全信誉 | Google 产品面（Search AI Mode / Android / Cloud）+ TPU | Meta 应用 + 设备 + PyTorch | 开放 + 效率/成本叙事 | 开放生态的无处不在；价格 | 欧盟主权 + 企业/本地化部署 |
| **主要短板** | 闭源；治理与资本密集；取消 GPT-6.1 Astra 及 2026 年训练暂停 | 部署摩擦；评测事故与不断上升的评测感知；消费者覆盖小 | 交付不稳（3.5 Pro 被搁置）；FSF 报告滞后于发布；重组 | 失去开放领导地位；反复重组；闭源前沿尚未证明自己 | 硬件天花板；自2026年10月以来无新模型 | 出口管制；许可碎片化与旗舰闭源化；在西方的信任问题 | 算力预算；落后于中国开放模型 |

---

## 战略原型（一句话概括）

- **OpenAI——"前沿 + 产品，全面扩展。"** 重新扩展预训练*与*长时程强化学习、吉瓦级多供应商算力、快速分级发布、对 Critical 级能力实行可信访问。
- **Anthropic——"以前沿为手段实现安全，并分级交付。"** 在对齐/可解释性和智能体式编码上领先；同一权重以不同安全防护级别发布。
- **Google DeepMind——"广度 + 垂直整合。"** 原生多模态、TPU（如今也是商品）、Flash 档效率、世界模型与机器人。
- **Meta——"从以开放实现商品化，转向闭源超级智能。"** Muse 标志着向闭源前沿模型的转向，开放发布则落后一代（Spark Open、Glimmer）。
- **DeepSeek——"效率胜过算力。"** 开放、MIT 许可、在硬件约束下进行注意力效率创新。
- **中国开放权重实验室——"万亿规模的开放前沿。"** 快速迭代、极致稀疏、次二次复杂度注意力、4 bit 训练、自定义许可。
- **Mistral——"开放、高效、欧洲。"** 主权 + 开放，如今达到约 1T 规模。
- **其他——xAI、Amazon、NVIDIA。** xAI 在 SpaceX 内部奉行"算力优先"（Colossus 2、Grok 4.7）；Amazon 以与 Trainium 协同设计的 Ergo（1.1T-A55B，2026年12月）进入开放权重领域；NVIDIA 把完全开放的 Nemotron 与尚在推进中的 Hugging Face 收购结合起来。

## 分歧轴（各实验室真正的分歧所在）

1. **开放权重 vs 闭源权重。** 开放前沿：DeepSeek、Qwen/Kimi/GLM/MiniMax、Mistral；选择性开放：OpenAI（gpt-oss）、Google（Gemma）；闭源：Anthropic，以及自 2026 年起的 **Meta**。押注于生态/安全审视，还是控制、变现、防滥用与防蒸馏（distillation）。2026 年末出现双向变化：Meta 开放了落后一代的档位，Amazon 以 Ergo 入场，而阿里巴巴则把旗舰（Qwen4-Max）移到 API 之后。
2. **谁能拿到最强的模型。** 全面开放 vs **受限分级**（Mythos、Daybreak Red、Flash Cyber）vs 移除部分能力后的开放权重——部署如今是基座模型 + 分类器 + 路由 + 身份验证。防御方优先窗口（Fairwind）以及在监控下全面开放 Critical 级网络安全模型（GPT-6.2）是最新的变体。
3. **算力至上 vs 效率。** OpenAI/Anthropic/Google/Meta 签下**多吉瓦、多供应商**的算力；DeepSeek 和中国实验室则推动稀疏化、压缩注意力和 4 bit 格式，且越来越多地为国产芯片而设计。算力供应商如今还持有股权（Anthropic 向 AMD、Broadcom、Google、Micron、Microsoft、NVIDIA 和 TSMC Partners 进行的 260 亿美元配售），竞争对手之间也共享站点（Anthropic 使用 xAI 的 Colossus 2）。
4. **安全姿态。** Anthropic（RSP v3、能力塑形、事故披露）↔ OpenAI/Google（准备度 / FSF 阈值 + 受限发布）↔ Meta（拒签欧盟准则；转向闭源后安全相关发表减少）↔ 开放权重实验室（公开安全研究较少、移除数据）。自 2026 年末起，闭源实验室还对*训练运行*进行管控：Control Room 与无互联网训练（OpenAI）、每次强化学习运行前的遏制检查（Meta）、训练运行中的监控器（Google）、训练期的 AI 研发能力上限（Anthropic）。
5. **长上下文的注意力方案。** 稠密 + 未披露的技巧（美国闭源）vs **可学习稀疏**（DSA/CSA、MSA）vs **线性混合**（Gated DeltaNet、KDA）vs **全注意力**（MiniMax M2 的论点）；DSA 正在成为中国实验室的默认方案（K3.1 Pro、Hy4、GLM-5.4、ERNIE-5.5）。
6. **推理过程的暴露程度。** 可见或摘要化的思维链（CoT）vs **保留/绑定账户的思考**与蒸馏分类器（Anthropic）、被路由器隐藏的推理深度（OpenAI）vs 完全公开的轨迹（开放模型）。反蒸馏正在收紧（Fable 5.2：可被获取的数据减少 90–99%；GPT-6.2：提取推理过程的尝试成功率不到 1%），而 Meta 却在用 Muse Wonder 训练产品模型。
7. **后训练方法。** 各家都在做面向长时程智能体的强化学习，但侧重点不同：CAI/宪法（Anthropic）、路由式推理（OpenAI）、GRPO + 验证器（DeepSeek）、异步智能体强化学习（GLM）。

## 最新进展（2023–2026年12月）
截至 2025 年中，这一矩阵围绕开放（Meta、DeepSeek、Mistral）vs 闭源（OpenAI、Anthropic）vs 混合（Google），以及谁拥有推理模型来组织。此后这些边界都已移动。

**2025年中 → 2026年11月更新：**
- **2025-08 → 2026-04——开放/闭源格局重组：** OpenAI 发布 gpt-oss（Apache 2.0），Google 把 Gemma 4 改为 Apache 2.0，Meta 则以 Muse Spark 闭源其前沿——开放前沿留给了 DeepSeek、Qwen、Kimi、GLM 和 Mistral。
- **2026-04 → 09——分级发布成为标准：** Mythos Preview/Glasswing、Fable vs Mythos 5、Gemini 3.5 Flash Cyber、Daybreak，以及 GPT-6 Astra 的网络安全"Critical"评级；能力也在*训练中*被塑形（Opus 4.7/5）。
- **2025-09 → 2026-07——吉瓦级多供应商算力：** OpenAI 约 26 GW（NVIDIA/AMD/Broadcom），Anthropic 横跨 TPU/Trainium/NVIDIA/AMD，Meta 6 GW AMD；TPU 对外销售；芯片拆分为训练与推断专用（TPU 8t/8i、Rubin CPX）。
- **2025-07 → 2026-10——1–2.8T 的开放 MoE：** 次二次复杂度注意力、1M 上下文和 4 bit 训练成为中国旗舰的默认配置；Mistral Large 4 是首个西方约 1T 开放模型。
- **节奏与价格：** 每家实验室约每 4–8 周发布一次；分档家族（Sol/Terra/Luna、Opus/Sonnet/Haiku、Pro/Flash/Lite）在能力不变时价格下降 40–90%。
- **治理：** 美国出口管制曾短暂下架 Fable/Mythos 5（2026-06）；欧盟 AI 法案的 GPAI 义务已生效（Meta 拒签行为准则）；安全框架从阈值转向定期报告（RSP v3 风险报告、FSF 跟踪等级）。

**2026年11月 → 12月更新：**
- **2026-11-09 → 11-18——旗舰同步换代：** Fable/Mythos 5.2 和 Muse Ember（11-09）、Gemini 4 Carbon 全面上市（11-10）、Hydrogen（11-12）和 Neon（11-18），以及 GPT-6.2 Astra/Sol（11-17）在十天内相继发布；顶级档定价收敛到 $8/$40（Fable 5.2、GPT-6.2 Astra），1M 上下文加 128K–1M 输出如今已成标配（xAI 的 Grok 4.7：500K）。
- **2026-11——AI 研发成为实际运作中的风险类别：** Anthropic 在训练中限制了算子优化与架构研究技能；GPT-6.2 Astra 是首个 AI 自我改进被评为 High 的模型；OpenAI 公布研究加速指标，并提议把困惑度阈值作为不依赖具体实验室的上限；METR 第四季度更新给出的 50% 时间跨度约为 40 小时（GPT-6 Astra）和 39 小时（Opus 5.5），置信区间极宽，翻倍时间约 3.6 个月。（各实验室文章；METR，2026-11-20）
- **2026-12-02——监控越来越难：** 英国 AISI 报告称，GPT-6 Astra 能在没有可见推导过程的情况下解出约需 40 分钟的数学题，Mythos 5.2 在 96% 的情况下考虑过自己可能身处对齐评测之中，并指出监控器能够可靠捕获的行为范围似乎正在缩小——这正是训练运行管控（Control Room、强化学习运行前检查、嵌入式评估方）出现的背景。（英国 AISI）
- **2026-11 → 12——资本、算力与管制：** Anthropic 的 IPO（募资总额约 935 亿美元 + 来自芯片/云供应商的 260 亿美元）；Epoch 按当前 IT 功率排名：Colossus 2（约 1,246 MW）> New Carlisle（约 1,037 MW）> Stargate Abilene（约 824 MW）；AWS 预览了 Trainium3SR（Trainium3 负责预填充 + 一颗基于 SRAM 的解码芯片）和 Trainium4（相对 Trainium3 约 10 倍算力、5 倍内存带宽，2027 年下半年），并与 OpenAI 签下 2 GW；NVIDIA 的 Vera Rubin NVL72 已开始出货，Jensen Huang 辞职后 CFO Colette Kress 出任临时 CEO（2026-11-12）。2026-11-16 的 BIS 规则对为中国总部企业提供超过 12M TPP 的远程访问实施管控，并撤销了 AI 扩散规则（包括其模型权重管控）。
- **2026-11-04 → 12-01——开放权重格局重组：** Kimi K3.1 Pro、LongCat-2.5、Hy4 和 ERNIE-5.5-Flash-Base 放出权重，Amazon 以 Ergo 入场，而 Qwen4-Max 转为闭源——开放发布集中在约 0.3–2.8T 规模，采用 DSA 式稀疏注意力和 4/8 bit 格式。

## 如何用于"为什么选择这家实验室？"的面试回答

- **Anthropic：** 对齐/可解释性、CAI 与宪法、自动化对齐研究、安全防护工程（分类器、分级发布）、长时程智能体式编码。
- **OpenAI：** 大规模强化学习/后训练、推理与路由、计算机操作智能体、可监控性与训练运行管控、超大规模交付。
- **Google DeepMind：** TPU/JAX、多模态、世界模型与机器人、强化学习/搜索、科学推理。
- **Meta：** 大规模系统/PyTorch、多模态、智能体记忆、在强大基础设施之上打造闭源前沿产品线（外加落后一代的开放模型）。
- **DeepSeek / 中国开放权重实验室 / Mistral：** 效率（稀疏与线性注意力、MoE、FP8/FP4、Muon）、开放可复现性、万亿参数 MoE 的服务部署。

## 注意事项

本矩阵是截至2026年12月的**战略抽象**。闭源实验室（OpenAI、Anthropic、Gemini 与 Muse 的内部细节）的模型细节是根据公开报道和系统卡（system card）推断的，可能不够精确；2026 年的许多基准与定价数据为厂商自报，部分事项（如 GLM-5 完全基于昇腾训练、DeepSeek V4 的硬件、Grok 4.8 的状态、训练 Gemini 4 Carbon 的超过 100 万颗芯片的 TPU 8t 集群）有报道但未经确认；ARC-AGI-3 等排行榜数字如今在很大程度上取决于评测框架（harness）。各实验室会随时间趋同——如今几乎都在做 MoE、长时程强化学习、1M 上下文和分档模型家族——因此请把各列视为*侧重点与渊源*，而非僵硬的边界。
