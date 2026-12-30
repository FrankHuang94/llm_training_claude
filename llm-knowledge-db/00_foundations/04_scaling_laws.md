# Scaling Laws

> **Last Updated:** 2026-12-30
> **Related Files:** [Compute & Memory Efficiency](../02_pretraining/05_compute_and_memory_efficiency.md) · [Data Mixing & Curriculum](../01_data/03_data_mixing_and_curriculum.md) · [Model Architecture Variants](05_model_architecture_variants.md)
> **Key Papers:** Kaplan et al. 2020 ([arXiv:2001.08361](https://arxiv.org/abs/2001.08361)) · Hoffmann et al. 2022 Chinchilla ([arXiv:2203.15556](https://arxiv.org/abs/2203.15556)) · Schaeffer et al. 2023 "Emergent Abilities a Mirage?" ([arXiv:2304.15004](https://arxiv.org/abs/2304.15004)) · Wei et al. 2022 Emergent Abilities ([arXiv:2206.07682](https://arxiv.org/abs/2206.07682))

## Overview
Scaling laws are the empirical regularities relating model loss to compute $C$, parameters $N$, and data $D$. Their discovery — that test loss falls as a smooth **power law** across many orders of magnitude — transformed LLM development from craft into a predictable engineering discipline: you can forecast a large model's loss from small-scale runs and allocate a fixed compute budget optimally. Scaling laws are the intellectual justification for spending hundreds of millions of dollars on a single training run.

Two landmark results frame the field. **Kaplan et al. (2020, OpenAI)** established the power-law form and argued model size should grow faster than data. **Hoffmann et al. (2022, DeepMind "Chinchilla")** corrected this, showing compute-optimal training requires scaling $N$ and $D$ roughly *equally*, and that prior models (GPT-3, Gopher) were badly under-trained on data.

## Core Concepts
**Power-law form.** Loss decomposes into a reducible term plus an irreducible entropy floor $E$:
$$L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}$$
with $\alpha\approx0.34$, $\beta\approx0.28$ in Chinchilla's parametric fit (its "Approach 3"; 0.339 and 0.285 before rounding). Each term is a power law; the irreducible $E$ reflects the entropy of language.

**Compute-optimal allocation.** Training compute is $C\approx 6ND$ (forward+backward, 6 FLOPs/param/token). Minimizing $L$ subject to fixed $C$ yields optimal $N^\star\propto C^{a}$, $D^\star\propto C^{b}$ with $a=\frac{\beta}{\alpha+\beta}$ and $b=\frac{\alpha}{\alpha+\beta}$. Chinchilla's two direct estimates give $a\approx b\approx0.5$ and the famous heuristic of **~20 tokens per parameter** at the compute-optimal point. Its parametric fit instead implies $a\approx0.46$ and ~60 tokens per parameter at $10^{24}$ FLOPs; that gap was later traced mainly to an optimizer that stopped early, and a refit on data reconstructed from the paper's figure agrees with ~20 (Besiroglu et al. 2024). Chinchilla (70B params, 1.4T tokens) outperformed Gopher (280B, 300B tokens) using the *same* compute — a 4× smaller, better-trained model.

**Figure 1-4. With a fixed budget, how big should the model be?** At a fixed $C=6ND$, loss against model size is a bowl, and its lowest point is the compute-optimal model. The bowl is flat: at $10^{24}$ FLOPs the 20:1 choice, a model 1.8× as large, costs only 0.2% in loss. At that budget the paper's own parametric fit asks for about three times as many tokens per parameter as the rule. A later refit, on data read off the paper's own figure, agrees with the rule.

![Figure 1-4: constant-compute curves from the Chinchilla fit](../figures/chinchilla.svg)

| In the drawing | Meaning | Key numbers |
|---|---|---|
| Four blue curves | Loss against parameter count at $10^{21}$ to $10^{24}$ FLOPs, light to dark | from $L(N,D)$ with $D=C/6N$, α = 0.339, β = 0.285 |
| Filled dots | The optimum of the paper's fit | 52B parameters and 3.2T tokens at $10^{24}$ |
| Open circles | The point chosen by 20 tokens per parameter | 91B parameters and 1.8T tokens at $10^{24}$ |
| Right, blue line | Tokens per parameter at the optimum of the paper's fit | rises with compute: 34 at $10^{21}$, 62 at $10^{24}$ |
| Right, teal line | The same for Epoch AI's refit, on 240 runs read off the paper's figure | stays near 20: 22 at $10^{21}$, 18 at $10^{24}$ |
| Right, dashed line | The 20 tokens per parameter rule | constant |

*Basis:* Documented: the form of the law and the Approach 3 constants (Hoffmann et al.), the 20:1 rule from Approaches 1 and 2, and the refit (Besiroglu et al., Table 1), which traces the gap to rounding and to an optimizer that stopped early. The paper prints the exponents as 0.34 and 0.28; plugging those in gives 41B and 98 tokens per parameter at $10^{24}$, so the drawing uses the unrounded values from the paper's TeX source, which also reproduce its statement that Gopher's budget calls for a 40B model. Computed, not measured. Sources: arXiv:2203.15556; arXiv:2404.10102.

**Kaplan vs Chinchilla discrepancy.** Kaplan's analysis under-counted because it (a) didn't tune the learning-rate schedule to each horizon and (b) excluded embedding parameters inconsistently, biasing toward "bigger models, less data." Chinchilla's corrected methodology gave the equal-scaling result that the field adopted.

**Overtraining (the LLaMA paradigm).** Compute-optimal minimizes *training* cost, but for a model you will *serve* billions of times, **inference cost dominates**. So labs deliberately "overtrain" smaller models far past 20 tokens/param (Llama 3 8B saw ~15T tokens — ~1800 tokens/param) to get a small, cheap-to-serve model that is strong for its size. The optimum shifts when you optimize total (train + inference) cost.

## Key Challenges
- **Methodology sensitivity.** Results depend critically on LR schedules, parameter counting, and fitting procedure — small errors flip conclusions (Kaplan vs Chinchilla).
- **Data exhaustion.** At Chinchilla ratios, frontier models are running out of high-quality public text ("the data wall"), pushing toward synthetic data and repeated epochs.
- **Downstream vs loss.** Scaling laws predict *loss*, not *capabilities*; the loss→benchmark mapping is noisy.
- **Transfer of laws.** Laws differ by architecture (MoE, SSM), data quality, and modality; each regime needs re-fitting.

## Solutions & Current Best Practices
Labs fit **their own** scaling laws on their data/architecture, run IsoFLOP sweeps (vary $N$ at fixed $C$, find the loss-minimizing model), and extrapolate. For deployment, they optimize **inference-adjusted** scaling (overtrain). MoE has its own laws relating *active* vs *total* parameters; for MoE, use $C\approx6N_{\text{active}}D$ (e.g., Kimi K2: $6\times32\text{B}\times15.5\text{T}\approx3\times10^{24}$ FLOPs despite 1T total parameters). 2025–26 open MoEs sit at roughly 500–700 tokens per *active* parameter (K2 15.5T/32B; GLM-5 28.5T/40B) — heavily overtrained by Chinchilla standards. Data-constrained scaling laws (Muennighoff et al. 2023) quantify the value of repeating data: up to ~4 epochs is nearly as good as fresh data, then returns diminish.

## Lab Perspectives
- **OpenAI** originated scaling laws (Kaplan) and o-series "inference scaling laws" — loss/accuracy improving with test-time compute (see [Reasoning Models](../04_reasoning_and_agents/01_reasoning_models_o1_r1.md)). It attributes GPT-6 Astra's (2026-09) gains to large-scale pretraining plus long-horizon RL, i.e., pretraining scale is back alongside RL scale. In Nov 2026 Jakub Pachocki proposed perplexity thresholds as a cross-lab capability limit (below).
- **DeepMind** produced Chinchilla and continues IsoFLOP-driven design (Gemini, Gemma).
- **Meta** epitomized the overtraining paradigm with the Llama series; its closed Muse Spark (2026-04) is pitched on compute efficiency (Llama-4-Maverick-level reasoning "using far less compute", vendor claim).
- **Moonshot** reports optimizer-level efficiency gains (Muon ≈2× compute efficiency vs AdamW in Moonlight; Kimi K3 claims ~2.5× scaling efficiency over K2) — claims that careful third-party benchmarks temper (below).
- **DeepSeek** publishes MoE scaling laws and hyperparameter scaling laws (batch size, LR vs compute).

## Latest Developments (2023–Dec 2026)
Three shifts dominate. **(1) Inference-time scaling**: o1/o3/R1 show accuracy scaling with reasoning tokens at test time, a new axis beyond train compute. **(2) Data-constrained scaling**: with the public-text wall, work focuses on repetition, synthetic data, and quality-adjusted "effective data." **(3) Distillation scaling laws** (2024–2025) characterizing when training a small model on a large teacher's outputs beats training from scratch. Precision scaling laws (training in fp8/int4) are also emerging.

**Mid-2025 → Nov 2026 update:**
- **RL compute has a predictable (sigmoidal) law (2025-10; arXiv:2510.13786, ICLR 2026 oral).** ScaleRL (>400K GPU-hours) fits performance vs RL compute with a saturating sigmoid — asymptote $A$ and efficiency exponent $B$ — and early-run fits extrapolate to 100K-GPU-hour runs. Most design choices move the efficiency $B$ rather than the ceiling $A$. Unlike pretraining power laws, the RL curve saturates, so the asymptote is the quantity to compare.
- **Optimizer "speedups" shrink with scale (2025-09; arXiv:2509.02046).** Benchmarking 11 optimizers with per-optimizer tuning, no speedup over well-tuned AdamW exceeds 1.4×, and it decreases with model size; with muP and $1/\text{width}$ weight decay Muon keeps ~1.4× from 190M to 1.4B (arXiv:2512.05620), but the gain vanishes with wrong hyperparameter scaling. Speedup claims must be stated as a function of scale.
- **MoE allocation laws (2026-03; arXiv:2603.10379).** The compute-optimal expert:attention compute ratio grows as a power law in total compute and depends on sparsity. Related ICLR 2026 work (secondary) finds optimal sparsity differs for memorization vs reasoning, with reasoning sometimes preferring denser models.
- **Precision enters the law as an effective-token tax (2025-09; arXiv:2509.25149).** A 12B model pretrained in NVFP4 on 10T tokens tracked FP8 loss, while MXFP4 needed ~36% more tokens to match — i.e., number format changes $D_{\text{eff}}$. Nemotron 3 Super (120B-A12B) was pretrained in NVFP4 on ~25T tokens.
- **Effective data beyond repetition (2026-04/05).** SynPro (arXiv:2605.17849) reports 3.7–5.2× the effective tokens of plain repetition in a 10%-of-Chinchilla data regime via RL-trained rephrasers; FinePhrase (arXiv:2604.13977) finds rephrasing generators above ~1B parameters add nothing.
- **Midtraining sets post-RL ceilings (2026-03; arXiv:2603.17074).** Adding science data at midtraining yields +17–28 points GPQA-Diamond after RL, while changing the RL data mix moves results <2 points; midtraining restructures >90% of weights while RL sparsely updates ~5%.
- **Capability trend lines.** METR's 50% time horizon originally doubled every ~7 months (arXiv:2503.14499); the Jan 2026 TH1.1 suite puts post-2023 doubling at ~4–4.5 months, with frontier horizons ≥16 h by mid-2026 where the suite saturates (secondary).

**Nov → Dec 2026 update:**
- **Perplexity as a capability coordinate — and a proposed limit (2026-11-22).** Jakub Pachocki's "Perplexity and Intelligence" (OpenAI) tracks log-perplexity on a fixed held-out snapshot of OpenAI's internal codebase, used since GPT-3.5: GPT-3.5 ≈0.99, GPT-4 ≈0.91; emergent cyber and math capabilities appear below ≈0.8, a model at ≈0.76 produced novel results on open math problems, and the next window of expected capability jumps is ≈0.68–0.70. He proposes that labs commit not to cross a perplexity limit until a monitoring milestone (e.g., a successor to CoT monitors) is met and forecasts an "avalanche" of pretraining advances as early as 2027; his own caveats are that perplexity is not comparable across labs and misses post-training gains. A companion OpenAI post reports no-CoT (latent) capability rising smoothly as base-model perplexity falls, with one architecture beating its perplexity prediction on multi-hop and planning tasks.
- **Time horizons: new suite, same doubling (2026-11-20).** METR's Q4 update says TH1.1 (tasks up to ~30 h) saturated within about a year and adds TH2 (36 harder tasks in 12 families, many scored at several score/time thresholds; human times mostly researcher estimates). Pooled 50% horizons are ~40 h for GPT-6 Astra (95% CI 13–2645 h) and ~39 h for Opus 5.5 (12–1253 h); the doubling time is ~3.6 months (2.08–4.94), close to the prior ~105-day trend; and horizons are ~2.9× shorter on tasks that are costly to turn into RL environments — RL-environment coverage now visibly shapes the curve.
- **Tokens per active parameter keep climbing (2026-11).** ERNIE-5.5-Flash-Base used 33.5T tokens for 14B active parameters (≈2,400 tokens per active parameter), Reflection's Beam 23.8T for 23.4B active (≈1,000; arXiv:2611.26358) and NVIDIA's Dory1.0-4B 6T tokens at 4B (≈1,500; arXiv:2611.03998), versus ~500–700 for K2 and GLM-5. On objectives, a ~1,700-model study (arXiv:2610.17590) finds the diffusion-vs-AR "16× compute gap" smaller under modern practice: 12.8× with exact likelihood, and 7.8× / 4.6× / 3.0× for encoder-decoder block diffusion at block sizes 32 / 8 / 4.

## Interview Angles
> 💡 **What labs actually ask:**
- **"State and explain the Chinchilla scaling law."** The $L(N,D)$ form, ~20 tokens/param, and the Gopher-was-undertrained punchline.
- **"Why did Kaplan and Chinchilla disagree?"** LR schedule per horizon + parameter counting.
- **"You have $10^{24}$ FLOPs — how big a model and how much data?"** Use $C=6ND$ and $N\approx D/20$ to solve: about 91B parameters and 1.8T tokens.
- **"Why overtrain a small model past compute-optimal?"** Inference cost dominates lifetime cost.
- **"Estimate training FLOPs for a 1T-total / 32B-active MoE on 15.5T tokens."** $6\cdot N_{\text{active}}\cdot D\approx3\times10^{24}$; note memory and communication scale with *total* parameters.
- **"How would you decide whether an RL recipe is worth scaling?"** Fit a sigmoid to early compute–reward points (ScaleRL); compare asymptotes $A$, not just early slopes.
- **"Could a perplexity threshold work as a safety limit?"** For: it is smooth, measurable during pretraining and, on OpenAI's internal code set, tied to capability jumps (≈0.8; next ≈0.68–0.70). Against (Pachocki's own caveats plus the obvious one): it depends on the tokenizer and held-out set so it is not comparable across labs, it misses post-training and RL gains, and a fixed held-out set can be Goodharted.

## Open Problems
The **emergence debate** is unsettled: Wei et al. (2022) report capabilities appearing abruptly at scale, while Schaeffer et al. (2023) argue these are artifacts of discontinuous/nonlinear metrics — under smooth metrics the improvement is gradual. Whether truly discontinuous capability jumps exist matters for safety forecasting; OpenAI's Nov 2026 perplexity markers (capabilities appearing below ≈0.8 on an internal code set) are a new but not independently reproducible data point. Also open: scaling laws for reasoning/agentic capability (RL asymptotes, environment-count scaling), the true value of synthetic data, joint laws over total vs active parameters and precision, and whether the data wall caps the current paradigm.

## References
- Kaplan, J. et al. (2020). *Scaling Laws for Neural Language Models.* arXiv:2001.08361.
- Hoffmann, J. et al. (2022). *Training Compute-Optimal LLMs (Chinchilla).* arXiv:2203.15556.
- Besiroglu, T. et al. (2024). *Chinchilla Scaling: A Replication Attempt.* arXiv:2404.10102.
- Wei, J. et al. (2022). *Emergent Abilities of LLMs.* arXiv:2206.07682.
- Schaeffer, R. et al. (2023). *Are Emergent Abilities a Mirage?* arXiv:2304.15004.
- Muennighoff, N. et al. (2023). *Scaling Data-Constrained LMs.* arXiv:2305.16264.
- Kwa, T. et al. (2025). *Measuring AI Ability to Complete Long Tasks.* arXiv:2503.14499.
- Wen, K. et al. (2025). *Fantastic Pretraining Optimizers and Where to Find Them.* arXiv:2509.02046.
- NVIDIA (2025). *Pretraining Large Language Models with NVFP4.* arXiv:2509.25149.
- Khatri, D. et al. (2025). *The Art of Scaling Reinforcement Learning Compute for LLMs.* arXiv:2510.13786.
- Pachocki, J. (2026). *Perplexity and Intelligence.* OpenAI blog, 2026-11-22.
- METR (2026). *Q4 2026 capability update* (time horizons, TH2). METR blog, 2026-11-20.
