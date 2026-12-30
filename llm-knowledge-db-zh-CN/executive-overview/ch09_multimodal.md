# 第9章　多模态

> **本章要点**
> - 开放 VLM 的经典配方：预训练视觉编码器（SigLIP）+ 轻量连接器 + 强 LLM。旗舰模型已转向原生多模态（multimodal）预训练，但万亿 MoE 配 1–3B 编码器依然常见。
> - 对比式对齐给出共享嵌入空间，但"共享"不等于"交织"：模态鸿沟真实存在。
> - 理解用连续特征，生成用离散 token（VQ/RVQ 编解码器）；原生语音与联合音视频生成已成标配。
> - 2026 年多模态的头部能力是计算机操作（computer use）与具身 VLA。

## VLM 架构与连接器

- **视觉-语言模型（VLM）**的视觉编码器是 ViT：图像切成图块（如 14×14）作为 token，多用 CLIP 或 **SigLIP 2** 预训练。
- **CLIP**：批内 $N$ 个图文对，拉近 $N$ 个正确配对、推远 $N^2-N$ 个错误配对，得到可零样本分类的共享嵌入空间。

| 连接器 | 代表 | 权衡 |
|---|---|---|
| MLP 投影 | LLaVA | 视觉 token 前置；简单、数据高效、最流行 |
| 门控交叉注意力 | Flamingo | LLM 可冻结、适合多图；更复杂 |
| Q-Former 重采样器 | BLIP-2 | 压缩成少量固定 token |

- 训练：先冻结 ViT 与 LLM 只训连接器（对齐），再做视觉指令微调。
- **视觉 token 预算**：图块大小 $p$ 时 $H\times W$ 图像产生 $HW/p^2$ 个 token（2,576 px 方图、$p=14$ 约 $3.4\times10^4$ 个），注意力成本平方增长 → 任意分辨率切块、池化与 token 合并。
- 典型失败：视觉幻觉（过度依赖语言先验）、小字 OCR、GUI 定位。

**深入阅读：** `07_multimodal/00_vision_language_models.md`

## 跨模态对齐与模态鸿沟

- **InfoNCE**：$\mathcal{L}=-\frac{1}{N}\sum_i\log\frac{\exp(\langle z_i^I,z_i^T\rangle/\tau)}{\sum_j\exp(\langle z_i^I,z_j^T\rangle/\tau)}$（双向对称、温度 $\tau$ 可学习），最大化的是跨模态互信息的下界，这是跨模态对齐（cross-modal alignment）的标准目标。**SigLIP** 改用逐对 sigmoid 损失。
- **模态鸿沟（modality gap）**：图像与文本嵌入位于两个分离的窄锥，源于初始化并被对比目标保持，其大小影响下游性能。
- **ImageBind**：各模态都对齐到图像这一枢纽，未配对模态之间（音频↔文本）涌现对齐。
- 局限：全局对比会丢掉字幕未提的细节；原生模型在联合预训练中**隐式**对齐，显式对比阶段是否必要仍无定论。

> 💡 **面试提示：** "CLIP 与 SigLIP 有何不同？"——InfoNCE 要在全局批次上做 softmax 归一化，依赖超大批次；SigLIP 对每一对做带可学习尺度 $t$、偏置 $b$ 的二元 sigmoid 分类，对批大小灵活、易分片、扩展更好。

**深入阅读：** `07_multimodal/02_cross_modal_alignment.md`

## 原生多模态预训练

- **后期融合**（连接器）模块化、便宜、偏理解；**早期融合**（单个 Transformer 处理交错多模态 token，如 Gemini、Chameleon）融合紧密、可任意到任意（any-to-any）生成，但模态竞争与稳定性更难。
- 表示：**连续嵌入**用于理解，**离散 token**（VQ-GAN、EnCodec）用于自回归生成。万亿规模两者并存：LongCat-2.5 把视觉离散化，Kimi K3.1 Pro 保留连续特征。
- **"模态税"**（联合训练对文本能力的损耗）：Qwen3-Omni（30B-A3B）报告相对单模态模型无性能退化。
- **JEPA**：预测被掩码区域的*表示*而非像素；V-JEPA 2 在 100 万小时以上视频上预训练，其 AC 变体仅用不到 62 小时无标注机器人视频即可在潜空间 MPC 零样本抓放。

**深入阅读：** `07_multimodal/01_multimodal_pretraining.md`

## 音频、视频与任意到任意

- **Whisper**：68 万小时弱监督网络音频，规模胜过精标。
- **神经编解码器**（EnCodec，残差向量量化）码率为 $f\,Q\log_2K$ 比特/秒，在保真度与序列长度间权衡。
- **原生语音**优于 ASR→LLM→TTS 级联：延迟低、保留韵律、支持全双工打断。**Thinker–Talker**（Qwen3-Omni）让 Talker 以多模态隐藏状态而非文本为条件，首包延迟约 234 ms。
- **视频**的核心难题是 token 爆炸，靠长上下文与帧采样缓解；Veo 3、Sora 2 联合生成音视频，Veo 3 能用"帧链（chain-of-frames）"零样本解视觉推理题。

**深入阅读：** `07_multimodal/03_audio_video_and_beyond.md`

## 2025–26 年格局

- **视觉并入旗舰开放 MoE**：Qwen3.5、Kimi K3、DeepSeek V4.1-Flash 均原生视觉，独立"-VL"产品线在最高端消失。
- **连接器仍在**：Mistral Large 4（约 1.05T）配 1.6B 编码器，Kimi K3.1 Pro（2.8T）配 401M 编码器。
- **托管 ≠ 开放**：Qwen3.8 开放权重仅含文本，原生视觉的 Qwen4-Max 仅提供 API。
- **计算机操作**：OSWorld-Verified 达约 78–79%，超过约 72% 的人类基线，于是转向带部分得分的 OSWorld 2.x（Fable 5.2 在 OSWorld 2.1 上为 89.3%，厂商自报）。
- **实时与具身**：Gemini 4 Live（2026-12）初始延迟约 0.39 s；Gemini Robotics 2.5 以 Gemini 4 Argon 作模拟引擎训练 VLA（厂商自报成功率比 Gemini Robotics 2 高 30–100%）。

> 💡 **面试提示：** "1T MoE 为何配 1.6B 编码器而不原生训练视觉？"——复用强预训练编码器，文本预训练保持便宜稳定，视觉与语言迭代解耦；代价是融合较松、无原生图像生成。

**深入阅读：** `07_multimodal/00_vision_language_models.md`、`07_multimodal/01_multimodal_pretraining.md`
