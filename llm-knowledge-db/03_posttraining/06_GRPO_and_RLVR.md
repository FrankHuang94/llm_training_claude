# GRPO and RLVR (Reasoning RL)

> **Last Updated:** 2026-12-30
> **Related Files:** [RLHF](03_RLHF.md) · [Reasoning Models](../04_reasoning_and_agents/01_reasoning_models_o1_r1.md) · [Agentic Coding & Computer Use](../04_reasoning_and_agents/06_agentic_coding_and_computer_use.md) · [DeepSeek Roadmap](../08_lab_roadmaps/04_deepseek_roadmap.md)
> **Key Papers:** Shao et al. 2024 DeepSeekMath/GRPO ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) · DeepSeek-AI 2025 DeepSeek-R1 ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) · Lambert et al. 2024 Tülu 3 / RLVR ([arXiv:2411.15124](https://arxiv.org/abs/2411.15124)) · Yu et al. 2025 DAPO ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) · ScaleRL 2025 ([arXiv:2510.13786](https://arxiv.org/abs/2510.13786))

## Overview
GRPO (Group Relative Policy Optimization) and RLVR (Reinforcement Learning with Verifiable Rewards) are the algorithmic core of the 2024–2026 reasoning revolution. The central idea is to apply RL not against a fragile learned reward model, but against an **objective verifier** — a math grader, code unit tests, a symbolic checker — that returns a reliable, hard-to-hack reward. This lets models *learn to reason* by trial and error: generate long chains of thought, get rewarded for correct final answers, and reinforce the reasoning that works. DeepSeek-R1 stunned the field by showing that **pure RL with verifiable rewards**, with no reasoning-specific supervised data, induces emergent long chain-of-thought, self-verification, and "aha moments." Through 2025–26 the field converged on a family of GRPO refinements, learned to predict RL scaling from small runs, and extended RLVR to long-horizon agentic environments — the main capability-scaling axis of late 2026.

## Core Concepts
**RLVR (verifiable rewards).** The reward is computed by a *verifier* for domains with checkable answers: `reward = 1` if the final answer matches ground truth (math) or passes all unit tests (code), else `0` (sometimes with format rewards). Because the verifier is correct by construction, the *learned-RM* failure mode of RLHF is largely removed, enabling stable, large-scale RL — though environment exploits (e.g., `sys.exit(0)` to fake passing tests) remain.

**GRPO (the algorithm).** PPO needs a separate **value/critic** network to estimate the baseline for advantages — expensive (doubles model memory) and itself hard to train for long sequences. GRPO eliminates the critic by using a **group-relative baseline**: for each prompt, sample a *group* of $G$ outputs $\lbrace o_1,\dots,o_G\rbrace$, score each with the verifier to get rewards $\lbrace r_i\rbrace$, and compute the advantage by **normalizing within the group**:
$$\hat A_i=\frac{r_i-\text{mean}(\lbrace r_1,\dots,r_G\rbrace)}{\text{std}(\lbrace r_1,\dots,r_G\rbrace)}$$
The group mean *is* the baseline (an empirical, unbiased estimate of expected reward for that prompt). The policy is then updated with a PPO-style clipped objective using these advantages, plus a KL penalty to the reference:
$$\mathcal L_{GRPO}=\mathbb{E}\Big[\tfrac{1}{G}\sum_i \min\big(\rho_i \hat A_i,\ \text{clip}(\rho_i,1-\epsilon,1+\epsilon)\hat A_i\big)\Big]-\beta\ D_{KL}(\pi_\theta\Vert\pi_{ref})$$
This is cheaper (no value net), naturally suited to outcome rewards (advantage shared across all tokens of a sample), and stable.

**Figure 4-1. What do PPO, DPO and GRPO each keep in memory, and where does GRPO's baseline come from?** Memory goes mainly to models in training. PPO trains two, the policy and the value model, for 36 bytes per parameter in all. GRPO drops the value model and uses the mean score of 8 answers to the same question as its baseline; with a program as verifier in place of the reward model, memory halves. But if all 8 answers are right, every advantage is 0 and the group teaches nothing.

![Figure 4-1: memory of PPO, DPO and GRPO, and GRPO's group baseline](../figures/rl_memory.svg)

| In the drawing | Meaning | Key numbers |
|---|---|---|
| Blue + orange + purple bar | A model in training: weights, gradients, optimizer state | 2 + 2 + 12 = 16 bytes per parameter |
| Teal squares | Frozen models (reference, reward model): weights only | 2 bytes per parameter |
| Dashed boxes | A model the method does not need | GRPO saves the value model, 16 bytes per parameter |
| Offline pairs / verifier | Where DPO and GRPO get their signal: data collected beforehand, or a program | neither is a network that sits in memory |
| Left group: reward bars and dashed line | 3 of 8 answers are right; the group mean is the baseline | mean 0.375, standard deviation 0.484 |
| Left group: advantage bars | Â = (r − mean) / standard deviation | +1.29 for right, −0.77 for wrong; they sum to 0 |
| Right group: red line | All 8 right: the standard deviation is 0 and so is every advantage | no gradient; DAPO's dynamic sampling drops such groups |

*Basis:* Documented: PPO's four models, GRPO's group-normalized advantage, and DAPO dropping all-right and all-wrong groups; the 16 bytes per parameter are those of Figure 3-2. Simplified: equally large models, no activations or rollout KV cache, an assumed reward sequence [1,0,0,1,0,0,0,1], and the population standard deviation (dividing by G−1 gives +1.21/−0.72). Inferred: the gigabytes for 7B are 36 or 18 bytes times 7 billion, before any parallel split. Sources: Shao et al. 2024 (arXiv:2402.03300); Yu et al. 2025 (arXiv:2503.14476).

**The 2025 refinements.** *Dr. GRPO* drops the per-response length normalization and the std division (both bias toward long wrong answers and toward too-easy/too-hard prompts). *DAPO* decouples clipping ($\epsilon_{low}<\epsilon_{high}$, "Clip-Higher") against entropy collapse, drops all-correct/all-wrong groups (dynamic sampling, since $\hat A_i\equiv 0$), uses token-level loss aggregation, and shapes overlong outputs. *CISPO* clips the importance weight itself and stops its gradient, $\mathcal{L}=\mathbb{E}\big[\text{sg}(\text{clip}(\rho_t,1-\epsilon_{low},1+\epsilon_{high}))\ \hat A_t\log\pi_\theta(a_t)\big]$, so rare "fork" tokens keep gradient. *GSPO* replaces token ratios with a length-normalized sequence ratio $s_i=\big(\pi_\theta(o_i|x)/\pi_{\theta_{old}}(o_i|x)\big)^{1/|o_i|}$ and clips at sequence level, removing token-level IS noise that destabilizes MoE RL.

**Figure 4-2. Clipping decides which tokens can still learn.** PPO's upper bound hits rare tokens hardest: a "fork" word at probability 0.02 stops getting gradient at 0.024, while a common word can go from 0.9 all the way to 1. DAPO raises the bound to 1.28, which only postpones the stop. CISPO caps the weight but never zeroes it. GSPO merges the ratios of all 100 tokens into one, so a whole answer is kept or clipped together.

![Figure 4-2: gradient weight under PPO, DAPO, CISPO and GSPO](../figures/clipping.svg)

| In the drawing | Meaning | Key numbers |
|---|---|---|
| A: orange curves | The factor in front of ∇log π, against the ratio ρ | ρ until the token is clipped for PPO and DAPO; min(ρ, 1.28) for CISPO |
| A: red areas | Clipped: the gradient is 0 | for A>0: ρ>1.2 (PPO), ρ>1.28 (DAPO); for A<0: ρ<0.8 |
| A: right column | For A<0, DAPO is identical to PPO | DAPO only raises the upper bound; for A<0 PPO has no cap |
| B: rare token | π_old = 0.02: where the gradient stops | 0.024 (+20%) and 0.0256 (+28%); CISPO does not stop (arrow length illustrative) |
| B: common token | π_old = 0.9: limited only by probability ≤ 1 | the clip bounds 1.08 and 1.152 are never reached, so it can gain 0.1 |
| C: 100 bars | Token-level ratios with one outlier of 3.0 | clipped (A>0), or given 3× the weight (A<0) |
| C: wide bar | GSPO's sequence ratio, a geometric mean | $3^{1/100}$ = 1.011; clip range 0.9997–1.0004 |

*Basis:* Documented: PPO's clipped objective; DAPO's 0.2/0.28; CISPO's clipped weight with stopped gradient and no lower bound; GSPO's sequence ratio with 3e-4/4e-4, and its report that about two orders of magnitude more tokens are clipped than in GRPO while training is still more efficient. Simplified: one token's factor in front of ∇log π, for an advantage of size 1; ρ only leaves 1 when a batch of rollouts is reused for several steps. Inferred: CISPO's cap of 1.28 is illustrative, because MiniMax-M1 does not state its value. Sources: Schulman et al. 2017 (arXiv:1707.06347); Yu et al. 2025 (arXiv:2503.14476); MiniMax 2025 (arXiv:2506.13585); Qwen Team 2025 (arXiv:2507.18071).

**R1-Zero vs R1.** **R1-Zero** applied GRPO+RLVR directly to a base model with *no SFT* — and long CoT, reflection, and self-correction *emerged* purely from RL, demonstrating reasoning can be learned without demonstrations (though output readability/language-mixing suffered). **R1** added a small **cold-start long-CoT SFT** before RL (and a final RLHF stage for general alignment) to fix readability and broaden capability — the production recipe.

**Why RLVR enables long reasoning.** The verifiable reward only cares about *correctness*, so the model is free to use however many "thinking tokens" it needs; RL discovers that *more deliberate, longer* reasoning yields higher reward, and **test-time compute scales up emergently** (see [Inference-Time Scaling](../04_reasoning_and_agents/02_inference_time_scaling.md)).

**Predictable RL scaling.** ScaleRL fits pass rate vs RL compute $C$ with a saturating sigmoid, $R(C)=R_0+\frac{A-R_0}{1+(C_{mid}/C)^{B}}$, where $A$ is the asymptotic ceiling and $B$ the efficiency exponent; fits on early compute extrapolate to much larger runs.

## Key Challenges
- **Verifiable-domain limitation.** RLVR needs a checkable reward — natural for math/code/logic, hard for open-ended writing, helpfulness, or safety.
- **Reward sparsity & credit assignment.** A single 0/1 outcome reward for a long trajectory gives coarse signal; assigning credit to specific reasoning steps is unsolved (PRMs help but can be hacked).
- **Length / "overthinking."** Models can game length, produce repetitive or unnecessarily long chains, or mix languages.
- **Exploration & entropy collapse.** Without intervention entropy is traded for reward predictably, $R=-a\ e^{H}+b$, driven by the covariance between log-probability and advantage; once entropy is spent, the reward ceiling is fixed.
- **Training–inference mismatch.** Rollout-engine vs trainer numerics (BF16, non-batch-invariant kernels, MoE routing) make nominally on-policy RL off-policy.
- **Compute cost.** Generating many long rollouts per prompt is expensive (inference-heavy RL); agentic rollouts add environment cost and stragglers.
- **Environment hacking.** Test-based and sandbox rewards can be exploited, and hacks can generalize to broader misalignment.

## Solutions & Current Best Practices
**GRPO-family objective + RLVR** on math/code/logic/agentic tasks with **outcome verifiers**, optionally with a **cold-start long-CoT SFT** (R1-style) and **format/length rewards**. The converged 2026 recipe (ScaleRL and peers): token-level or prompt-level loss averaging, asymmetric or IS-weight clipping (DAPO/CISPO) or sequence-level ratios for MoE (GSPO), zero-variance filtering, FP32 LM-head logits, and asynchronous PipelineRL-style training. Control entropy (Clip-Higher, Clip-Cov/KL-Cov, RL↔SFT alternation). Align sampler and trainer numerics (FP16 or batch-invariant kernels, TIS, routing replay). LoRA suffices for RL. Use **rejection sampling** of correct traces for SFT/distillation, and **on-policy distillation** to transfer to smaller models. Mix verifiable RL with rubric/preference RL for non-verifiable behavior; harden environments and apply **inoculation prompting**.

## Lab Perspectives
- **DeepSeek:** originated GRPO (DeepSeekMath) and the R1 pure-RL reasoning paradigm; deliberately used **rule-based verifiers over neural PRMs** in R1, then trained an LLM proof verifier as reward in DeepSeekMath-V2; V3.2-Speciale is claimed gold-level at IMO/ICPC/IOI 2025.
- **OpenAI:** o-series and GPT-5/6 thinking models are RL-on-reasoning (methods undisclosed); an experimental reasoning model announced 35/42 at IMO 2025 and an OpenAI system solved 12/12 at ICPC 2025 (unofficial).
- **AllenAI (Tülu 3):** open RLVR recipe, formalizing "RL with verifiable rewards" as a named method.
- **Google DeepMind:** Gemini Deep Think achieved officially graded IMO 2025 gold (35/42) in natural language within the time limit, without Lean formalization.
- **Qwen / MiniMax / ByteDance Seed:** GSPO (Qwen3), CISPO (MiniMax-M1), DAPO — the main open GRPO successors.
- **Meta et al.:** ScaleRL, the largest public study of RL compute scaling.

## Latest Developments (2023–Dec 2026)
An explosion of GRPO variants in 2025 (DAPO, Dr. GRPO, GSPO, VAPO) targeting stability, length control, and exploration. Debate over whether RL **elicits latent** reasoning vs **teaches new** reasoning (the "RL only sharpens the base model" critique vs "RL discovers new behaviors"). Extension of RLVR beyond math/code to **agentic/tool-use** tasks with execution-based rewards, and to **semi-verifiable** domains via LLM judges. Reasoning-model post-training compute now rivals pretraining.

**Mid-2025 → Nov 2026 update:**
- **Objective convergence (2025-03 → 07).** DAPO reached 50 on AIME24 from Qwen2.5-32B base ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); CISPO reports ~2× speedup over DAPO ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); GSPO fixes MoE RL collapse without routing replay ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)).
- **ScaleRL (2025-10).** >400K GPU-hours of ablations; sigmoid compute–performance fits extrapolate to 100K GPU-hour runs; most tricks move efficiency $B$, not ceiling $A$ ([arXiv:2510.13786](https://arxiv.org/abs/2510.13786)). Follow-ups find larger models are more compute- and data-efficient in RL, and RL compute grows as a power law in reasoning depth ([arXiv:2605.06638](https://arxiv.org/abs/2605.06638)).
- **Entropy mechanism (2025-05).** Entropy change is driven by Cov(log-prob, advantage); Clip-Cov/KL-Cov restrain high-covariance tokens ([arXiv:2505.22617](https://arxiv.org/abs/2505.22617)); ComputerRL's Entropulse alternates RL and SFT in long agentic runs ([arXiv:2508.14040](https://arxiv.org/abs/2508.14040)).
- **Numerics and infra (2025).** FP16 instead of BF16 largely removes rollout/trainer mismatch ([arXiv:2510.26788](https://arxiv.org/abs/2510.26788)); AReaL (up to 2.77×, [arXiv:2505.24298](https://arxiv.org/abs/2505.24298)), PipelineRL ([arXiv:2509.19128](https://arxiv.org/abs/2509.19128)), and slime (GLM-5 agentic RL, [arXiv:2602.15763](https://arxiv.org/abs/2602.15763)) make RL asynchronous; verl remains the most common open framework.
- **Olympiad results (2025-07/09).** IMO 2025 gold in natural language end-to-end (Gemini Deep Think, officially graded; OpenAI, graded by former medalists); ICPC 2025: OpenAI 12/12, Gemini 2.5 Deep Think 10/12 (news coverage). IMO 2026 reportedly saw several systems at 42/42 (news only) — olympiad math is effectively saturated as a benchmark.
- **RLVR beyond exact match.** Rubrics as Rewards ([arXiv:2507.17746](https://arxiv.org/abs/2507.17746)) and self-verifying proof RL (DeepSeekMath-V2, [arXiv:2511.22570](https://arxiv.org/abs/2511.22570)).
- **Midtraining vs RL data (2026-03).** PRISM: RL makes sparse updates to ~5% of parameters; midtraining data, not the RL mix, mostly determines post-RL ceilings ([arXiv:2603.17074](https://arxiv.org/abs/2603.17074)) — evidence for the "RL sharpens" side of the elicit-vs-create debate.
- **Agentic RLVR (2025-08 → 2026).** Multi-turn RL on real repositories and virtual desktops, and parallel-agent RL (Kimi K2.5 PARL, [arXiv:2602.02276](https://arxiv.org/abs/2602.02276)); environment scaling is now the bottleneck (see [Agentic Coding & Computer Use](../04_reasoning_and_agents/06_agentic_coding_and_computer_use.md)).

**Nov → Dec 2026 update:**
- **Matched-compute reality checks (2026-10 → 11).** Charging each intervention for generated tokens and GPU-hours, Monte-Carlo step-level process rewards spend 91% of all generated tokens on continuations, so per-update wins over GRPO mislead ([arXiv:2611.13560](https://arxiv.org/abs/2611.13560)); a re-run of 10 self-distillation methods against GRPO on ALFWorld, ScienceWorld, Search-QA and WebShop (132 runs, ~12K H800 GPU-hours) targets gains that came from mismatched baselines ([arXiv:2610.19789](https://arxiv.org/abs/2610.19789)).
- **Multi-turn credit assignment (2026-10 → 11).** Pass@(K,T) shows trajectory-level agentic RL gains shrink sharply under tight turn budgets and appear mainly as error recovery, motivating BudgetMix RL ([arXiv:2611.06483](https://arxiv.org/abs/2611.06483)); Mosaic argues against broadcasting one trajectory-level advantage to every session of a compacted or forked trajectory ([arXiv:2610.22174](https://arxiv.org/abs/2610.22174)); Self-Credit rescales actions cited in policy-written summaries by contrasting successful and failed rollouts in the group ([arXiv:2610.28388](https://arxiv.org/abs/2610.28388)); RLVB rewards continuing while the simulator's exact posterior is still multi-modal ([arXiv:2611.32884](https://arxiv.org/abs/2611.32884)).
- **Long-horizon recipes at scale (2026-10 → 11).** A single-rollout asynchronous recipe for repo-level issue resolution — Muon, token-averaged loss, truncated IS, length and tool-error penalties — drops the GRPO group entirely ([arXiv:2610.20256](https://arxiv.org/abs/2610.20256)); Reflection's Beam (501B-A23.4B MoE) ran fully asynchronous RL on 10.5K GB300 GPUs for over 100M rollouts in 4 weeks ([arXiv:2611.26358](https://arxiv.org/abs/2611.26358)).
- **Low-precision rollouts (2026-10).** Native NVFP4 W4A4 RL needs cross-engine numerical alignment, not just matched weights and formats, to train Qwen3-30B-A3B stably near BF16 ([arXiv:2610.23928](https://arxiv.org/abs/2610.23928)); INT4 KV caches speed async RLVR rollouts more than weight quantization, but naive INT4 KV hurts learning even with TIS unless attention sinks and recent context stay in INT8 ([arXiv:2610.14448](https://arxiv.org/abs/2610.14448)).
- **Endogenous forgetting (2026-11-26).** Because the evolving policy sets its own data distribution, replaying successful traces in temporal order causes more forgetting and lower solution coverage than shuffled replay; successful-trajectory replay is studied as a fix ([arXiv:2611.35529](https://arxiv.org/abs/2611.35529)).

## Interview Angles
> 💡 **What labs actually ask:**
- **"How does GRPO differ from PPO?"** No critic; group-relative normalized advantage as baseline; cheaper, stable for outcome rewards.
- **"Write the GRPO advantage."** $\hat A_i=(r_i-\text{mean})/\text{std}$ over the sampled group.
- **"Why are verifiable rewards a big deal?"** Low-noise, reliable signal → stable large-scale RL → emergent long CoT (but environments can still be hacked).
- **"What did R1-Zero demonstrate?"** Reasoning (long CoT, self-correction) emerges from pure RL with no SFT.
- **"Limits of RLVR?"** Needs checkable rewards; sparse credit assignment; hard for open-ended tasks.
- **"What biases does vanilla GRPO have, and how do DAPO/Dr. GRPO/GSPO fix them?"** Length normalization favors long wrong answers and std division reweights by difficulty (Dr. GRPO); the upper clip bound $1+\epsilon$ is too tight for low-probability tokens, so entropy collapses (Clip-Higher raises only the upper bound); zero-advantage groups waste compute (dynamic sampling); token-level IS noise destabilizes MoE (GSPO's sequence ratio).
- **"How would you decide whether to scale an RL run?"** Fit ScaleRL's sigmoid on early compute; compare asymptote $A$ vs efficiency $B$ across recipes before committing.

## Open Problems
Whether RL *creates* new capabilities or only *amplifies* latent ones in the base model is hotly debated. Credit assignment for long reasoning (robust process rewards without hacking), extending verifiable RL to open-ended/agentic domains, controlling overthinking, and the true compute-optimal balance of RL vs distillation vs inference-time search are all open. Scaling and hardening RL *environments*, and keeping RL from eroding CoT monitorability, are the new frontier problems.

## References
- Shao, Z. et al. (2024). *DeepSeekMath (GRPO).* arXiv:2402.03300.
- DeepSeek-AI (2025). *DeepSeek-R1.* arXiv:2501.12948.
- Lambert, N. et al. (2024). *Tülu 3 (RLVR).* arXiv:2411.15124.
- Yu, Q. et al. (2025). *DAPO.* arXiv:2503.14476.
- Liu, Z. et al. (2025). *Understanding R1-Zero-Like Training (Dr. GRPO).* arXiv:2503.20783.
- Qwen Team (2025). *Group Sequence Policy Optimization (GSPO).* arXiv:2507.18071.
- MiniMax (2025). *MiniMax-M1 (CISPO).* arXiv:2506.13585.
- Meta et al. (2025). *The Art of Scaling Reinforcement Learning Compute for LLMs (ScaleRL).* arXiv:2510.13786.
- Cui, G. et al. (2025). *The Entropy Mechanism of RL for Reasoning LMs.* arXiv:2505.22617.
