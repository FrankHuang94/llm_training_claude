# Mixed Precision and Low-Precision Training

> **Last Updated:** 2026-12-30
> **Related Files:** [Training Stability](02_training_stability.md) · [Compute & Memory Efficiency](05_compute_and_memory_efficiency.md) · [Quantization Techniques](../06_efficiency/02_quantization_techniques.md)
> **Key Papers:** Micikevicius et al. 2017 Mixed Precision Training ([arXiv:1710.03740](https://arxiv.org/abs/1710.03740)) · Kalamkar et al. 2019 bfloat16 ([arXiv:1905.12322](https://arxiv.org/abs/1905.12322)) · Micikevicius et al. 2022 FP8 Formats ([arXiv:2209.05433](https://arxiv.org/abs/2209.05433)) · DeepSeek-AI 2024 DeepSeek-V3 (FP8 training) ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) · NVIDIA 2025 Pretraining LLMs with NVFP4 ([arXiv:2509.25149](https://arxiv.org/abs/2509.25149))

## Overview
Training in reduced numerical precision is one of the highest-leverage efficiency techniques: it roughly halves (fp16/bf16) or quarters (fp8) memory and doubles/quadruples tensor-core throughput versus fp32, with little to no quality loss when done carefully. The journey fp32 → fp16/bf16 → fp8 → **fp4** tracks GPU hardware generations (Volta → Ampere → Hopper → Blackwell → Rubin); by 2026 4-bit (NVFP4) pretraining has moved from research to production-scale runs. This file covers the *training-time* numerics; **inference quantization** (GPTQ/AWQ/int4) is in [Quantization Techniques](../06_efficiency/02_quantization_techniques.md).

## Core Concepts
**Floating-point formats.** A float = sign + exponent (range) + mantissa (precision).
- **fp32**: 1/8/23 — baseline.
- **fp16**: 1/5/10 — high precision but *narrow exponent* (max ~65504); prone to overflow/underflow → needs loss scaling.
- **bf16**: 1/8/7 — *same exponent range as fp32* (huge dynamic range) but only 7 mantissa bits. Trades precision for range; the **default for LLM pretraining** because range matters more than precision for stability, and it needs no loss scaling.
- **fp8**: E4M3 (1/4/3, more precision) and E5M2 (1/5/2, more range). Hopper/Blackwell tensor cores support fp8 matmul.
- **fp4 (E2M1)**: only 16 codes (15 distinct values, since ±0 coincide), usable only with fine-grained **block scaling** (microscaling).

**Microscaling (block-scaled) formats.** Each small block of elements shares a scale factor. **MXFP4** (OCP MX): 32-element blocks with a power-of-two (E8M0) scale. **NVFP4** (Blackwell): 16-element blocks with an **E4M3** scale *plus* a per-tensor FP32 scale — smaller blocks and non-power-of-two scales track local dynamic range more tightly, which is why NVFP4 beats MXFP4 in training. DeepSeek's **UE8M0** FP8 scales are likewise exponent-only (power-of-two) block scales.

**Figure 3-3. MXFP4 vs NVFP4: quantizing the same 32 numbers.** Both formats store 4-bit E2M1 numbers. MXFP4 gives 32 of them one power-of-two scale, while NVFP4 gives every 16 their own finer E4M3 scale. One outlier therefore spoils fewer neighbors, at a cost of 0.25 bits more per number.

![Figure 3-3: MXFP4 and NVFP4 quantizing the same 32 numbers](../figures/fp4_blocks.svg)

| In the drawing | Meaning | Key numbers |
|---|---|---|
| Number line at the top | The 8 magnitudes E2M1 can represent, unevenly spaced | 0, 0.5, 1, 1.5, 2, 3, 4, 6; 16 codes but only 15 different values (±0) |
| Light blue lines | The values that exist after multiplying by the block scale s | MXFP4: s=2 for all 32; NVFP4: s=1.5 and s=0.28125 |
| Dots, dark blue dashes, lines between | Original value, quantized value, error | the outlier 9 becomes 8 in MXFP4 and stays 9 (=6×1.5) in NVFP4 |
| Red dashes and rings | Nonzero values that became 0 | 12 of 32 in MXFP4, 5 of 32 in NVFP4 |
| Text under each half | Mean squared error of numbers 1–16 and 17–32 | the second half has no outlier, yet its error is 0.087 in MXFP4 against 0.004 in NVFP4 |
| Summary | Storage and overall error | 4.25 bits per number (4+8/32) vs 4.5 (4+8/16, plus one FP32 per tensor); median error over 2,000 random inputs 0.112 vs 0.026, about 4.3× |

*Basis:* Documented: 32-element blocks with an E8M0 scale (OCP MX) and 16-element blocks with an E4M3 scale plus a per-tensor FP32 scale (NVFP4), both storing E2M1 elements. Simplified: the input is 32 draws from N(0,1) with one replaced by 9; the FP32 scale is 1; elements round to nearest even and saturate at ±6. Rounding the MXFP4 scale down (OCP) or up (a common variant) gives 2 either way here. Inferred: errors and zero counts are computed by the script, not taken from training; the "36% more tokens" result cannot be checked with this drawing. Sources: OCP Microscaling Formats v1.0; NVIDIA 2025 (arXiv:2509.25149).

**Mixed-precision training (the classic recipe).** Keep an **fp32 master copy** of weights; do forward/backward in fp16/bf16; accumulate matmuls in fp32. For **fp16**, apply **loss scaling**: multiply the loss by a large factor $S$ before backprop so small gradients don't underflow to zero, then unscale before the optimizer step (dynamic loss scaling adjusts $S$ on overflow). **bf16** typically skips loss scaling thanks to its range.

**FP8 training.** Cast matmul inputs to fp8 with **per-tensor (or finer) scaling factors** that track each tensor's dynamic range (delayed scaling uses a history of amax). NVIDIA's **Transformer Engine** automates this. Sensitive components (optimizer states, master weights, certain reductions, sometimes attention) stay in higher precision. fp8 gives ~2× throughput over bf16 on H100.

**FP4 training (NVFP4 recipe).** Quantize GEMM inputs to NVFP4 with **2D block scaling** for weights (so forward and backward see consistent quantization), **random Hadamard transforms** on the weight-gradient (Wgrad) GEMM inputs to spread outliers, **stochastic rounding** on gradients to keep them unbiased, and a few sensitive layers (mostly the final blocks) in BF16.

## Key Challenges
- **Overflow/underflow (fp16).** Narrow range causes NaNs/inf or silent gradient underflow; loss scaling is required and fiddly.
- **Precision loss (bf16/fp8).** Few mantissa bits cause rounding errors that can accumulate (e.g., in large reductions, LayerNorm, softmax).
- **FP8 stability.** Outliers and shifting dynamic ranges make per-tensor scaling delicate; some layers/operations must remain higher precision.
- **FP4 bias and flush-to-zero.** With at most 15 distinct levels per block, deterministic rounding biases gradients and tiny values flush to zero (Nemotron 3 kept Mamba output projections in MXFP8 for this reason).
- **Determinism & reproducibility.** Low precision plus non-deterministic reductions complicate debugging of instabilities — and in RL, BF16 rounding makes trainer and sampler disagree.

## Solutions & Current Best Practices
**bf16 remains the safe pretraining default** (fp32 master weights + bf16 compute, fp32 accumulation, no loss scaling). For **fp16** (older hardware), use **dynamic loss scaling**. For **fp8** (Hopper+), use **Transformer Engine** with per-tensor/blockwise scaling, keep optimizer states and sensitive ops in higher precision, and validate stability carefully. For **fp4** (Blackwell+), use **NVFP4** with 2D weight scaling, Hadamard transforms on Wgrad, stochastic rounding, and BF16 for the most sensitive layers. Always **accumulate gradients/reductions in fp32**, and keep **LayerNorm/softmax/router** computations in higher precision. For **RL post-training**, consider **FP16** (more mantissa) to keep rollout and trainer log-probs consistent.

## Lab Perspectives
- **Google** co-developed **bfloat16** for TPUs and uses it pervasively; Ironwood (TPU v7) is specified at ~4.6 PF FP8 per chip.
- **NVIDIA** drives fp8 via Transformer Engine and now **NVFP4**: Nemotron 3 Super (120B-A12B) and Ultra were pretrained in NVFP4; Rubin is marketed at 50 PF NVFP4.
- **DeepSeek** demonstrated **production fp8 pretraining** for V3 with fine-grained (tile/block) quantization, then UE8M0 FP8 scales (V3.1) aimed at domestic chips and **FP4 QAT** for routed experts in V4.
- **Moonshot / OpenAI** push 4-bit into post-training and release: Kimi K2 Thinking uses INT4 weight-only QAT; gpt-oss ships MoE weights in MXFP4; Kimi K3.1 Pro (2026-11) ships MXFP4 weights / MXFP8 activations via QAT.
- **Meta/OpenAI/Anthropic** do not disclose current pretraining precision; bf16 with fp8 for the largest matmuls was the 2024-era norm.

## Latest Developments (2023–Dec 2026)
**FP8 training went mainstream** for frontier models (DeepSeek-V3's detailed fp8 recipe is a key reference). **Blackwell** hardware adds fp4 and microscaling (MX) formats; research explores **fp4 / sub-8-bit training** with block scaling and stochastic rounding. **Precision scaling laws** (Kumar et al. 2024) characterize the loss penalty of low-precision training/inference as a function of bits, model size, and tokens — informing how aggressively to quantize.

**Mid-2025 → Nov 2026 update:**
- **Longest public FP4 run (2025-09, v2 2026-03).** NVIDIA trains a 12B hybrid Mamba-Transformer on **10T tokens in NVFP4** with loss and accuracy close to FP8; MXFP4 needed ~36% more tokens to match ([arXiv:2509.25149](https://arxiv.org/abs/2509.25149)).
- **NVFP4 at production scale (2025-12 → 2026-04).** Nemotron 3 Super (120B / 12B active) is pretrained in NVFP4 on ~25T tokens, with a reported <1% loss gap vs BF16; Mamba output projections stayed in MXFP8 because of flush-to-zero ([arXiv:2512.20856](https://arxiv.org/abs/2512.20856), [arXiv:2604.12374](https://arxiv.org/abs/2604.12374)). Checkpoints were released in NVFP4, FP8 and BF16.
- **Hardware-targeted FP8 scales (2025-08).** DeepSeek-V3.1's **UE8M0 FP8** (exponent-only, power-of-two block scales) was described as "tailored for next-generation domestically built chips" — export controls now shape number formats.
- **FP4 QAT for experts (2026-04).** DeepSeek-V4 applies FP4 quantization-aware training to routed-expert weights, and its sparse-attention indexer reportedly computes in FP4; experts dominate parameter memory, so this is where 4-bit pays most.
- **4-bit post-training and release (2025-08 → 2026-07).** gpt-oss MoE weights are post-trained into MXFP4 (~4.25 bits/param); Kimi K2 Thinking applies INT4 weight-only QAT to MoE components during post-training (~2× generation speed, all benchmarks reported at INT4); Kimi K3 weights ship as MXFP4.
- **FP16 returns for RL (2025-10).** BF16's 7-bit mantissa makes rollout-engine and trainer log-probs diverge; FP16 RL largely removes the training–inference mismatch without importance-sampling patches ([arXiv:2510.26788](https://arxiv.org/abs/2510.26788)).

**Nov → Dec 2026 update:**
- **Low-bit release formats at trillion scale (2026-11 → 12).** Kimi K3.1 Pro ships MXFP4 weights with MXFP8 activations obtained through quantization-aware training; Amazon Ergo (1.1T) ships MXFP4 (626 GB), MXFP8 (1.17 TB) and BF16 (2.22 TB) checkpoints; LongCat-2.5 ships W4A4 weights with an 8-bit KV cache; Tencent Hy4 has an FP8 release; and ERNIE-5.5-Flash-Base was pretrained in FP8 mixed precision (33.5T tokens, with Muon) and released in FP8 and BF16 (HF model cards).
- **FP4 pretraining at multi-trillion tokens, and low-precision attention (2026-11-02; abstract-level).** NVIDIA's Dory1.0-4B pretrains the first 4.5T of its 6T tokens in NVFP4 ([arXiv:2611.03998](https://arxiv.org/abs/2611.03998)); FLAMIA (Yandex, [arXiv:2611.03344](https://arxiv.org/abs/2611.03344)) adds MXFP8 and mixed NVFP4/FP8 attention kernels for Blackwell training, with token-block scaling and safeguards that stop causal information leaking through shared scales — attention, usually kept in higher precision, is the next block moving to 8/4-bit.
- **4-bit RL needs aligned engines, not just matched formats (2026-10; abstract-level).** miniTE ([arXiv:2610.23928](https://arxiv.org/abs/2610.23928)) shows cross-engine numerical execution mismatch destabilizes native NVFP4 RL even when weights and formats match; cross-engine-aligned W4A4 GEMMs train Qwen3-30B-A3B stably, close to BF16. KV4-RL ([arXiv:2610.14448](https://arxiv.org/abs/2610.14448)) finds INT4 KV caches speed asynchronous RLVR rollouts more than weight quantization does, but only keep learning intact if attention sinks and recent context stay in INT8.
- **Formats designed into hardware (2026-12-01).** AWS says Trainium4 (2H 2027) is now on track for 10× compute, 5× memory bandwidth and 2× memory capacity versus Trainium3, and introduces "CPTC", a quantization format with higher precision than standard data types that cut the KV cache 3.5× in Amazon's tests; Google quotes TPU 8t training pods at ~121 EF FP4.

## Interview Angles
> 💡 **What labs actually ask:**
- **"bf16 vs fp16 for training — which and why?"** bf16: fp32-range exponent → stable, no loss scaling; fp16: more precision but needs loss scaling.
- **"Why keep an fp32 master copy of weights?"** Small updates would be lost to rounding in 16-bit; master weights preserve them.
- **"What is loss scaling and when is it needed?"** Scale loss to keep small fp16 gradients above underflow; dynamic scaling backs off on overflow.
- **"What makes fp8 training hard?"** Per-tensor dynamic-range scaling, outliers, and keeping sensitive ops higher precision.
- **"Why does NVFP4 train better than MXFP4, and what else does an FP4 recipe need?"** 16- vs 32-element blocks and E4M3 vs power-of-two scales (+ per-tensor FP32 scale) give finer range tracking; add Hadamard transforms on Wgrad, stochastic rounding on gradients, 2D weight scaling, and BF16 for sensitive layers.
- **"Why might you use FP16 rather than BF16 for RL?"** The policy-gradient ratio needs sampler and trainer to agree on log-probs; more mantissa bits reduce mismatch.

## Open Problems
How low *training* precision can go (below fp4, or fp4 for all tensors including attention and optimizer states) without quality loss is unresolved. Principled per-tensor vs per-block scaling, outlier handling, which layers must stay high-precision and why, and the precise precision-scaling-law tradeoffs at frontier scale (e.g., whether FP4 penalties grow with token count) are active research, as is co-design of formats (MX/NVFP4/UE8M0) with optimizer numerics, non-NVIDIA hardware, and RL training–inference consistency.

## References
- Micikevicius, P. et al. (2017). *Mixed Precision Training.* arXiv:1710.03740.
- Kalamkar, D. et al. (2019). *A Study of BFLOAT16.* arXiv:1905.12322.
- Micikevicius, P. et al. (2022). *FP8 Formats for Deep Learning.* arXiv:2209.05433.
- DeepSeek-AI (2024). *DeepSeek-V3 (FP8 training).* arXiv:2412.19437.
- Kumar, T. et al. (2024). *Scaling Laws for Precision.* arXiv:2411.04330.
- Rouhani, B. et al. (2023). *Microscaling Data Formats for Deep Learning.* arXiv:2310.10537.
- NVIDIA (2025). *Pretraining Large Language Models with NVFP4.* arXiv:2509.25149.
- NVIDIA (2025). *Nemotron 3 (hybrid Mamba-Transformer MoE).* arXiv:2512.20856.
- Sea AI Lab (2025). *Defeating the Training-Inference Mismatch via FP16.* arXiv:2510.26788.
