# Attention Mechanisms

> **Last Updated:** 2026-12-30
> **Related Files:** [Transformer Architecture](00_transformer_architecture.md) · [Context Window Extension](../06_efficiency/06_context_window_extension.md) · [Compute & Memory Efficiency](../02_pretraining/05_compute_and_memory_efficiency.md)
> **Key Papers:** Dao et al. 2022 FlashAttention ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)) · Dao 2023 FlashAttention-2 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)) · Shazeer 2019 MQA ([arXiv:1911.02150](https://arxiv.org/abs/1911.02150)) · Ainslie et al. 2023 GQA ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)) · Liu et al. 2023 Ring Attention ([arXiv:2310.01889](https://arxiv.org/abs/2310.01889))

## Overview
Self-attention's expressivity comes at a cost: time and memory scale as $O(n^2)$ in sequence length $n$. As context windows grew from 512 (BERT) to 128K–10M tokens (2024–2026), attention became the dominant systems bottleneck — both for the score matrix during training and for the key/value (KV) cache during autoregressive inference. The field's response splits into two complementary lines: **exact, IO-aware kernels** (FlashAttention) that keep the math identical but avoid materializing the $n\times n$ matrix in slow memory, and **architectural approximations** (MQA/GQA, sliding window, linear/sparse attention) that change what is computed to reduce memory or FLOPs.

Understanding these mechanisms is essential because the memory wall — not raw FLOPs — typically determines whether a long-context model is trainable and servable. The KV cache in particular dominates inference memory and latency at scale.

## Core Concepts
**FlashAttention (IO-awareness).** The insight is that standard attention is *memory-bound*, not compute-bound: reading/writing the $n\times n$ scores to GPU HBM dominates wall-clock time. FlashAttention tiles $Q,K,V$ into blocks that fit in fast SRAM and computes attention with **online softmax** — maintaining running max $m$ and normalizer $\ell$ so the output is computed in a single streaming pass without ever storing the full score matrix:
$$\ell^{(j)} = e^{m^{(j-1)}-m^{(j)}}\ell^{(j-1)} + \sum e^{S_{ij}-m^{(j)}}$$
This cuts memory from $O(n^2)$ to $O(n)$ and gives 2–4× speedups. **FlashAttention-2** improves parallelism and work partitioning (better GPU occupancy, fewer non-matmul FLOPs); **FlashAttention-3** exploits Hopper (H100) async/FP8 features for further gains.

**Multi-Query Attention (MQA).** All heads share a single key and value head ($h$ query heads, 1 KV head), shrinking the KV cache by a factor of $h$. This dramatically improves decoding throughput but can degrade quality and destabilize training.

**Grouped-Query Attention (GQA).** Interpolates: $g$ KV heads shared among groups of query heads ($1 < g < h$). GQA recovers nearly all MHA quality at a fraction of the KV cache (LLaMA-2 70B, LLaMA-3, Mistral use it). The KV cache size is $2\cdot g\cdot d_k\cdot n\cdot \text{layers}$, so reducing $g$ from $h$ to e.g. 8 is a large saving.

**Figure 1-1. What has to stay in memory for every token?** Query heads are never cached. What fills memory is the K and V vectors that every layer keeps for every token. GQA and MQA let many query heads share one K/V pair, and MLA stores a single small latent instead. Against plain multi-head attention the cache shrinks 8× with 8-group GQA, 28× with MLA and 64× with MQA.

![Figure 1-1: KV cache of one model under four attention types](../figures/kv_cache.svg)

| In the drawing | Meaning | Key numbers |
|---|---|---|
| Blue comb | The 64 query heads of the current token, used once and thrown away | not cached |
| Small squares, all at one scale | What one layer caches for one token; one square = 128 numbers (K green, V teal) | MHA 64+64, GQA 8+8, MQA 1+1 squares |
| Fans | How many query heads share one K/V pair | 8 for GQA, all 64 for MQA |
| Latent c and RoPE key | MLA caches one compressed latent per layer and expands it to K/V when needed | 512 + 64 = 576 numbers, like GQA with 2.25 groups |
| Bars | KV cache of one sequence at 128K context in bf16, all 80 layers | 320 / 40 / 5 / 11.25 GiB |
| Red dashed line | All the memory of one 80 GB H100 | MHA does not fit even for a single sequence |

*Basis:* Documented: the Llama 3 70B shape (80 layers, 64 heads, 8 KV heads, 128K context; Llama 2 70B is the same apart from context) and DeepSeek-V2's MLA sizes. Simplified: MHA and MQA are hypothetical variants of that model, and the MLA sizes are applied to its 80 layers for comparison; paging overhead and KV quantization are left out. Sources: Llama Team 2024 (arXiv:2407.21783, Table 3); DeepSeek-AI 2024 (arXiv:2405.04434).

**Sliding-window attention (SWA).** Each token attends only to the previous $w$ tokens (Mistral uses $w=4096$). Stacking $L$ layers gives an effective receptive field of $L\cdot w$. Reduces per-layer cost to $O(n\cdot w)$.

**Ring Attention.** Distributes the sequence across devices in a ring; each device holds a block of Q and streams K/V blocks around the ring, overlapping communication with computation, enabling near-infinite context limited only by total device memory.

**Linear attention and the delta rule.** Dropping the softmax lets attention be written as a recurrence over a matrix-valued state $S_t\in\mathbb{R}^{d_v\times d_k}$ with $O(1)$ memory per step. Additive linear attention ($S_t=S_{t-1}+v_tk_t^\top$) only accumulates and its recall degrades. **Gated DeltaNet** instead overwrites:
$$S_t=\alpha_t\ S_{t-1}\big(I-\beta_t k_tk_t^\top\big)+\beta_t\ v_tk_t^\top,\qquad o_t=S_tq_t$$
where $\alpha_t$ is a decay gate and $\beta_t$ a write strength — an online regression step that replaces the value stored under key $k_t$; with L2-normalized keys and a decay $\alpha_t<1$ the state stays bounded. Kimi Delta Attention (KDA) makes the decay channel-wise rather than head-wise.

**Figure 1-2. Writing twice to the same key: additive rule vs delta rule.** The additive rule can only pile up, so after a second write to the same key the old and new values are mixed. The delta rule first erases what is stored under the key and then writes. At full write strength (β=1) a read then returns exactly the latest value, and with ordinary keys the state settles at a fixed size instead of growing.

![Figure 1-2: additive linear attention and the delta rule](../figures/delta_rule.svg)

| In the drawing | Meaning | Key numbers |
|---|---|---|
| 4×4 grid | The state $S$; column $j$ holds the value stored under key $k_j$ | orthonormal keys, so each key owns one column |
| Black frame | The column written in this step | ①②③ write to $k_1$, $k_2$, $k_1$ |
| Dashed gray frame (③a) | The delta rule clears the old value under $k_1$: $S(I-k_1k_1^\top)$ | the additive rule has no such step |
| Column o in ④ | The value read with $q=k_1$; the gray column is the right answer $v_1'$ | additive reads (3,2,1,0) = $v_1+v_1'$ ✗; delta reads (2,0,1,−1) ✓ |
| Lower left curves | 16 dimensions, 200 random writes: error when reading back the latest value | additive climbs to about 3.4 ($\approx\sqrt{t/d}$); delta is 0 at β=1 and about 0.57 at β=0.5 |
| Lower right curves and dashed lines | Size of the state $\lVert S\rVert_F$ and its equilibrium $\sqrt{\beta d/(2-\beta)}$ | additive $\approx\sqrt t$, 14.4 at t=200; delta settles at about 4 (β=1) and 2.3 (β=0.5) |

*Basis:* Documented: the update $S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$ and the read-out $o=Sq$ (Gated DeltaNet). Simplified: the top uses d=4, orthonormal keys, whole-number values and α=β=1; the bottom uses d=16, random unit-length keys and values, α=1 and seed 7. Everything is computed, nothing is measured on a model. Inferred: the equilibrium is the expected value for isotropic unit keys and matches the simulation; the blow-up without key normalization and the $\sqrt t$ growth under adversarial keys come from the same script. Source: Yang et al. 2024 (arXiv:2412.06464).

**Learned top-*k* sparse attention.** A cheap scorer selects which past tokens (or KV blocks) each query attends to; the main attention runs only over the selected set. DeepSeek Sparse Attention (DSA) uses a few-head FP8 ReLU "lightning indexer" — still $O(n^2)$ but with a tiny constant — and runs MLA over the top-*k* tokens.

**Figure 1-3. Four ways of looking at the past.** Full attention reads every past key at each step. A sliding window reads only the recent ones, but every layer pushes its reach further back. Top-k sparse attention lets a cheap indexer score everything and then reads only k keys, though the whole KV cache still has to be kept. Linear or delta attention reads no past keys and carries one fixed-size state.

![Figure 1-3: which past keys four kinds of attention read](../figures/attention_patterns.svg)

| In the drawing | Meaning | Key numbers |
|---|---|---|
| 24×24 grids (a–c) | Whether query i (row) reads key j (column); the upper right is the causal mask | T=24: full 300 reads (=24·25/2), window 147, top-k 129 |
| Light teal and dark green in (c) | Keys the indexer only scores, and the k it picks; dark columns are "important" tokens many queries want | scoring still covers all 300 cells, so $O(n^2)$, but with few FP8 heads |
| 6×6 state in (d) | The memory S of linear/delta attention: each token writes once, reading is $o=Sq$ | 0 keys read; 36 numbers for any T |
| Stacked rows | A sliding window reaches w tokens further back with every layer | 3 layers: 18 = 3×6; Mistral 7B: 32 × 4,096 ≈ 131K |
| 3:1 hybrid | Only 1 layer in 4 is full attention with a KV cache that grows with n | a quarter of the KV is left, so at most 75% less (n→∞) |
| Bars | Keys read, and cache kept, per new token at 128K context | 131,072 / ≈4,096 / 2,048 / 0; top-k reads little but keeps all KV plus indexer keys |

*Basis:* Documented: Mistral 7B's $w=4096$ and $L\cdot w$ reach; the $O(n^2)$ indexer and k = 2,048 of DeepSeek-V3.2's DSA (Tencent Hy4 uses the same k); Kimi Linear's 3:1 ratio with up to 75% less KV. Simplified: T=24, w=6, k=6 and the keys picked in (c) are illustrative (seeded); the window is the token itself plus the w before it, as in Mistral 7B's text and reference code (its Figure 1 counts the token itself among the w); the linear layers' fixed state is ignored for large n. Sources: arXiv:2310.06825; arXiv:2512.02556; arXiv:2510.26692.

## Key Challenges
- **KV-cache memory at inference.** Grows linearly with context × batch × layers; often the binding constraint for serving long-context models.
- **Quality–efficiency tradeoff.** MQA/SWA save memory but can hurt recall over long ranges; GQA is the pragmatic compromise.
- **Hardware-specific kernels.** FlashAttention must be re-tuned per GPU generation; portability to TPUs/AMD is nontrivial.
- **Long-range information loss.** Sliding window and sparse patterns risk dropping genuinely long-range dependencies.

## Solutions & Current Best Practices
The dense-model default remains **FlashAttention-2/3 kernels + GQA**, with **sliding-window or hybrid global/local** patterns for long context. For 1M-token open flagships in 2026 the choice is between (a) **~3:1 linear:full hybrids** (Gated DeltaNet/KDA + gated attention or MLA) and (b) **learned top-*k* sparse attention over (compressed) KV** (DSA → CSA/HCA, MiniMax MSA), typically combined with MLA — and by late 2026 the two routes are merging (Kimi K3.1 Pro pairs KDA linear layers with Gated DSA layers). Inference stacks (vLLM, TensorRT-LLM) add **PagedAttention** — virtual-memory-style paging of the KV cache to eliminate fragmentation and enable high-throughput batching. Quantizing the KV cache (FP8/INT8) is increasingly standard. DeepSeek's **MLA** compresses K/V into a low-rank latent, achieving GQA-like memory with MHA-like quality.

## Lab Perspectives
- **Google** introduced MQA (Shazeer 2019) and uses aggressive KV reduction for TPU serving; PaLM used MQA.
- **Meta/Mistral** standardized GQA (and Mistral, SWA) in open models.
- **DeepSeek** bet on MLA as a distinct point in the design space — latent KV compression rather than head sharing — then layered learned sparsity on top: NSA (research) → DSA (V3.2) → CSA + HCA (V4, 1M default context).
- **Moonshot/Qwen** bet on delta-rule hybrids (KDA + MLA in Kimi Linear/K3, KDA + Gated DSA in K3.1 Pro; Gated DeltaNet + gated attention in Qwen3-Next/3.5); Moonshot also serves long context with MoBA block sparsity.
- **MiniMax** went lightning-attention hybrid (M1) → full attention (M2, citing multi-hop losses and low-precision state sensitivity) → block-sparse MSA (M3).
- **Anthropic/OpenAI** kernels are proprietary but long-context Claude/GPT clearly rely on FlashAttention-class kernels plus KV optimizations; both now ship ~1M-token windows (Opus 4.6 1M beta, 76% on MRCR v2 8-needle at 1M; by Nov 2026 every current Claude model lists 1M; GPT-5.4/GPT-6 Astra/GPT-6.2 Astra ~1.05M). OpenAI's open gpt-oss alternates 128-token banded and dense layers with GQA (64 Q / 8 KV heads) and learned sink logits.

## Latest Developments (2023–Dec 2026)
FlashAttention-3 with FP8; **MLA** popularization via DeepSeek-V2/V3; **PagedAttention/prefix caching** as serving standards; hybrid attention-SSM models (Jamba, Zamba) that use full attention only in a few layers; and research into **native sparse attention** (e.g., DeepSeek's NSA, 2025) that is trainable end-to-end rather than applied post-hoc.

**Mid-2025 → Nov 2026 update:**
- **Trainable sparsity reached production (2025-02 → 2025-12).** NSA (arXiv:2502.11089, ACL 2025 best paper) combines compressed, selected and sliding branches; MoBA (arXiv:2502.13189) applies MoE-style top-*k* gating over KV blocks. **DSA** in DeepSeek-V3.2-Exp/V3.2 (arXiv:2512.02556) is trained in two stages — a dense warm-up aligning the indexer to the main attention distribution with a KL loss, then sparse continued training — and matched V3.1-Terminus quality while API prices fell >50%. GLM-5 (2026-02; arXiv:2602.15763) adopted DSA at 744B parameters.
- **Compressed sparse attention (2026-04).** DeepSeek-V4 compresses each $m$-token KV block into one entry (CSA), lets a lightning indexer pick the top-*k* compressed entries, and adds dense attention over a far more heavily compressed KV (HCA). At 1M context V4-Pro reportedly needs ~27% of V3.2's per-token FLOPs and ~10% of its KV cache; sparse attention is reportedly switched on only at a 64K stage after dense training (DeepSeek-V4 tech report: arXiv:2606.19348, as listed on its Hugging Face card).
- **Delta-rule hybrids (2025-09/10).** Qwen3-Next (3 Gated DeltaNet : 1 gated attention) reports >10× prefill throughput over Qwen3-32B beyond 32K; Kimi Linear (arXiv:2510.26692) reports up to 75% less KV cache and up to 6× decode throughput at 1M. The counter-evidence: MiniMax M2 dropped linear/SWA variants because they hurt multi-hop reasoning and were fragile under low-precision state storage.
- **Attention sinks are now engineered.** Output gating (arXiv:2505.06708) removes the first-token sink (46.7% → 4.8% mass) and improves RULER by >10 points; gpt-oss instead learns an explicit per-head sink logit in the softmax denominator. Activation spikes in GDN hybrids cluster just before full-attention layers (arXiv:2608.12149, single source).
- **Linearizing pretrained models.** STILL (arXiv:2602.02180) routes salient tokens to softmax and summarizes the rest linearly with ~0.04B training tokens; MiniCPM-SALA (arXiv:2602.11761, secondary) converts a Transformer into a 1:3 sparse:linear hybrid at ~25% of from-scratch cost.
- **Serving consequences.** DSA-style indexers add an "indexer K cache" that complicates prefill/decode KV transfer; KV transform coding (PCA + adaptive quantization + entropy coding, ICLR 2026) reports up to 20× compression; attention-FFN disaggregation (arXiv:2605.28302) shows models with cheap attention can give ≥90% of GPUs to FFN experts.

**Nov → Dec 2026 update:**
- **DSA replaces MLA as the full-attention layer in hybrids (2026-11).** Kimi K3.1 Pro's open weights (2026-11-05; 2.8T/104B, 1M context) keep 69 Kimi Delta Attention layers but swap K3's 24 Gated MLA layers for 24 Gated DSA layers — a linear + sparse hybrid. Tencent Hy4 (770B/49B; weights on HF by early Dec) runs Gated DSA with an IndexCache on top of MLA (64 heads; the indexer selects the top 2,048 tokens), and ERNIE-5.5-Flash-Base (280B/14B) mixes 37 "Heavily Compressed Attention" layers with 6 MLA+DSA layers, with QK-norm in every layer. GLM-5.4's looped second pass reuses the first pass's sparse KV cache and indexer selections and adds only a 128-token sliding window, so looping costs no extra indexing (HF model cards; GLM-5.4 via Raschka's architecture gallery).
- **Delta-rule state stability (2026-11; abstract-level).** Stable Gated DeltaNet-2 (arXiv:2611.34051) traces GDN-2's long-context training failures to asymmetric read and modify directions in erasure: the resulting non-normal erase operators compound into exponential state growth even without writes; symmetric erasure plus decay-regulated residual writes gives an $O(T)$ state-norm bound and keeps chunkwise parallelism. Muir (arXiv:2611.08376) finds GDN-style updates far less sensitive to erasure than to writes, so the erase gate can be low-rank, and reweights the readout ("matched-filter readout") because slow-decaying state rows dominate the norm.
- **Sparse attention needs its own positions and conversion recipes (2026-11; abstract-level).** Tencent Hunyuan's Native Position Reindexing (arXiv:2611.37952) gives each query's selected keys consecutive positions, so relative distances are bounded by the attention budget rather than the sequence length (see [Positional Encoding](03_positional_encoding.md)). FlashMorph2 (ByteDance Seed, arXiv:2611.24809) decides which layers keep full attention when converting a pretrained Transformer into a hybrid, scoring sampled discrete hybrids end to end and optimizing the selection jointly with model adaptation.
- **FP8/FP4 attention for training (2026-11-02; abstract-level).** FLAMIA (Yandex, arXiv:2611.03344) provides MXFP8 and mixed NVFP4/FP8 attention kernels for Blackwell training: token-block scaling reuses quantized operands across matrix orientations, safeguards stop causal information leaking through shared scales, forward and backward numerics stay consistent, and packed variable-length documents are supported — the FlashAttention-3 FP8 line extended toward 4-bit.

## Interview Angles
> 💡 **What labs actually ask:**
- **"Why does GQA reduce memory, and what does it trade off?"** KV-cache factor of $h/g$; minor quality loss vs MQA's larger loss.
- **"Explain how FlashAttention avoids the $O(n^2)$ memory."** Online softmax + tiling in SRAM; it's IO-aware, exact, memory-bound reasoning.
- **"How big is the KV cache for a given model/context?"** Compute $2\cdot \text{layers}\cdot g\cdot d_k\cdot n\cdot \text{bytes}$ — show you can size it.
- **"How would you serve a 1M-token context model?"** Ring/sequence parallelism, paged + quantized KV, prefix caching — and, in 2026, an architecture whose KV is sub-linear in practice (3:1 linear hybrid or compressed top-*k* sparse attention).
- **"Derive the gated DeltaNet update and say why it beats additive linear attention."** $S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$: it overwrites the slot for $k_t$ instead of accumulating, so recall improves, and with L2-normalized keys and a decay $\alpha_t<1$ the state stays bounded.
- **"DSA vs a 3:1 delta-rule hybrid — which would you pick?"** DSA keeps exact softmax over a selected subset (good retrieval, but an $O(n^2)$ indexer and an extra cache); hybrids give $O(1)$-state layers and tiny KV but risk multi-hop/recall gaps (MiniMax's argument).

## Open Problems
Whether sub-quadratic attention (linear attention, SSMs) can fully match softmax attention on retrieval/in-context tasks remains open — 2025–26 hybrids match benchmarks but MiniMax's multi-hop results and the precision sensitivity of recurrent state keep the question alive. Optimal hybrid ratios of global vs local attention, and trainable sparsity that matches dense quality, are active research. KV-cache compression without recall degradation is not solved.

## References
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
- DeepSeek-AI (2025). *DeepSeek-V3.2* (DeepSeek Sparse Attention). arXiv:2512.02556.
