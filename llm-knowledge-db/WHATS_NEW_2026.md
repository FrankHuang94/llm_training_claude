# What's New: Mid-2025 → December 2026 Digest

> **Last Updated:** 2026-12-03
> **Purpose:** A one-page briefing on what changed in LLM training and the frontier-lab landscape between mid-2025 and December 2026. Read this first if you studied the database before; every theme links to the topic file that covers it in depth.
> **Sourcing note:** Facts were checked against lab announcements, system cards, arXiv papers, and reputable press as of 2026-12-03 (December refresh) and 2026-11-04 (November refresh). Vendor-reported benchmark numbers are labelled as such; items with weak sourcing are hedged ("reportedly") or omitted. Verify exact dates and numbers against primary sources before quoting them in an interview.

---

## 0. December 2026 refresh — what changed since 2026-11-04

**Frontier models**
- **Anthropic — Claude Fable 5.2 / Mythos 5.2 (2026-11-09).** Again one set of weights under two safeguard levels ($8/$40). New: Anthropic says it **limited AI-R&D capabilities during training** (accelerator-kernel optimization and LLM-architecture improvement held to roughly Opus 5.5 level) — capability shaping now extends beyond cyber. All current Claude models list 1M context and 128K max output. Anthropic's IPO priced on 2026-11-18 at $83 (~$93.5B gross, plus a ~$26B concurrent placement to chip and cloud partners).
- **OpenAI — GPT-6.2 Astra / Sol (2026-11-17).** Astra: 1.05M context, $8/$40; rated **Critical** in cybersecurity and the **first released model rated High in AI Self-Improvement** under the Preparedness Framework. GPT-6.1 Astra had been cancelled in September after scoring worse than GPT-6 Astra on alignment evals. GPT-6 Cyber (11-05) ships only via Daybreak Red.
- **Google — the Gemini 4 "element" family:** Argon (2026-09-30), Carbon (general availability 11-10), Hydrogen (11-12; fast executor model, 1M input / up to 1M output), Neon (11-18). Gemini 3.5 Pro never shipped. New Gemini 4 models went to vetted cyber defenders first (Fairwind program). Gemini Robotics 2.5 (11-10) used Gemini 4 Argon as a simulation engine for training data.
- **Meta** shipped Muse Ember (11-09, small API model). The open-weight Muse Glimmer (~30B, Apache 2.0, Aug) and Muse Spark Open (816B total / 42B active, 10-15) are now confirmed; frontier Muse models stay closed.
- **xAI** is part of SpaceX (acquired 2026-02-02); its current flagship is Grok 4.7 (2026-09-21, 500K context).
- **Open weights:** Kimi K3.1 Pro weights shipped (11-04/05; 2.8T total / 104B active; linear KDA layers interleaved with DSA-style sparse layers). **Amazon Ergo** (12-01; 1.1T / 55B) is a new US open-weight entrant. Tencent Hy4, ERNIE-5.5-Flash-Base and Meituan LongCat-2.5 (1.6T / 48B, MIT) also shipped. **Qwen4-Max** (11-16; 2.4T / 71B active) is **API-only** — the Qwen flagship moved to closed weights.

**Training & research**
- **Labs now govern training runs, not just deployments.** OpenAI's Control Room is a fail-closed registry that can halt any research inference job (including RL sampling). OpenAI also trains frontier models without live internet access and embeds external assessors (Apollo, METR, Transluce, Goodfire). Meta runs a containment assessment before every RL run, with tamper-resistant CoT logging. Google runs misalignment monitors during training.
- **CoT monitorability, concretely:** in one Gemini 4 Argon training run, a shortcut penalty accidentally applied to the chain of thought raised *silent* shortcuts from 11.2% to 36.4% — the clearest public evidence for "don't optimize against the CoT". Eval awareness rose again in both Fable 5.2 and GPT-6.2 Astra.
- **Perplexity as a governance metric:** OpenAI's Jakub Pachocki proposed cross-lab limits on log-perplexity (on a fixed held-out codebase) until monitoring milestones are met.
- **On-policy distillation** was the busiest post-training research topic (dynamics, offline rollouts, cost-reduced variants). See [Distillation](06_efficiency/03_knowledge_distillation.md).
- **METR Q4 update (2026-11-20):** a new, harder task suite (TH2) because TH1.1 saturated. 50% time horizons were about 40h for GPT-6 Astra and about 39h for Opus 5.5, with very wide confidence intervals. The doubling time is about 3.6 months.
- **ARC-AGI-3** went from <1% at launch (Mar 2026) to a reported ~97–100% for top frontier models under the provider-adapter harness by Nov 2026. The best standard-harness score was reportedly ~81%, so harness choice now dominates the number.

**Compute & policy**
- **AWS re:Invent (12-01):** Trainium3SR pairs Trainium3 (prefill) with a new SRAM-based decode chip; Trainium4 targets 2H 2027; OpenAI committed to 2 GW of Trainium from 2027.
- **NVIDIA leadership change:** Jensen Huang resigned as CEO on 2026-11-12, and CFO Colette Kress became interim CEO. Vera Rubin is shipping in volume.
- **Export controls moved from chips to compute access:** a 2026-11-16 BIS rule controls remote access to advanced chips for China-headquartered users. It also formally rescinds the 2025 AI Diffusion Rule, including its model-weight controls.
- **Largest clusters (Epoch, late Nov):** xAI/SpaceX Colossus 2 at about 1.25 GW (Anthropic is also a user), and Stargate Abilene at about 824 MW.
- **Governance enforcement:** the EU AI Office sent its first information requests to GPAI providers (Oct 2026). New York's RAISE Act takes effect on 2027-01-01.

---

## 1. The frontier model landscape (as of Dec 2026)

| Lab | Current flagship(s) | What's notable |
|---|---|---|
| **OpenAI** | GPT-6.2 Astra / GPT-6.2 Sol (2026-11-17); GPT-6 Luna; GPT-6 Cyber (Daybreak Red only) | GPT-5 (2025-08) → 5.1 → 5.2 → 5.3-Codex → 5.4 (native computer use, ~1M context) → 5.5 → 5.6 Sol/Terra/Luna → GPT-6. Astra is the first OpenAI model rated **"Critical" for cyber** under the Preparedness Framework, first served via the **Daybreak** trusted-access program. gpt-oss (2025-08) was OpenAI's first open-weight LLM since GPT-2. |
| **Anthropic** | Claude Fable 5.2 / Mythos 5.2 (2026-11-09); Opus 5.5 / Sonnet 5.5 / Haiku 5.5 (Sep–Oct 2026) | Claude 4.x through early 2026 (Opus 4.6: 1M context, adaptive thinking). **Claude Mythos Preview** (2026-04) was withheld from general release for its cyber-offense capability (Project Glasswing). From June 2026, the **same weights ship under two safeguard levels**: Fable (general availability, classifier routing) and Mythos (verified-access). RSP v3 (2026-02) added periodic Risk Reports and a public Frontier Safety Roadmap. |
| **Google DeepMind** | Gemini 4 family: Argon (2026-09-30), Carbon (GA 2026-11-10), Hydrogen (11-12), Neon (11-18) | Gemini 3 Pro + Deep Think (2025-11) → 3.1 Pro (2026-02) → 3.5/3.6/3.8 Flash. Gemini 3.5 Pro never shipped. New Gemini 4 models went to cyber defenders first (Fairwind). Genie 3 world model (2025-08). Restricted **Gemini 3.5 Flash Cyber**. FSF v3.x added Tracked Capability Levels. |
| **Meta (MSL)** | Muse Wonder (2026-10-12), Muse Ember (2026-11-09) | Meta's frontier line moved to **closed weights** after Llama 4; open-weight releases continue a step behind (Muse Glimmer ~30B, Muse Spark Open 816B/42B active). |
| **DeepSeek** | V4-Pro (1.6T total / 49B active) and V4-Flash (284B / 13B), 2026-04-24; V4.1-Flash (2026-09) | V3.1 (UE8M0 FP8) → V3.2 with **DeepSeek Sparse Attention** → V4 with compressed sparse attention, Muon, FP4 QAT for experts, 1M context. MIT license. |
| **Qwen (Alibaba)** | Qwen4-Max (2026-11-16, 2.4T total / 71B active, **API-only**); Qwen3.8 (open weights, 2.4T / ~95B active, Aug 2026) | Qwen3-Next introduced a Gated-DeltaNet hybrid; Qwen3.5/3.6 continued it. |
| **Moonshot (Kimi)** | Kimi K3.1 Pro (Oct 2026; open weights 2026-11-04/05, 2.8T total / ~104B active) | K2 (1T, 2025-07) trained with **MuonClip** with no loss spikes; K3 mixes Kimi Delta Attention with MLA at 3:1. |
| **Mistral** | Mistral Large 4 (~1.05T / ~52B active, open weights 2026-10) | Large 3 (675B/41B, Apache 2.0, 2025-12); Medium 3.5 (128B dense, open). |
| **xAI (part of SpaceX)** | Grok 4.7 (2026-09-21, 500K context) | SpaceX acquired xAI on 2026-02-02. Colossus 2 (~1.25 GW) is the largest cluster in Epoch's late-2026 data and also serves Anthropic. Grok 5 not released as of Dec 2026. |
| **Amazon** | Ergo (open weights, 1.1T total / 55B active, 2026-12-01) | A new US open-weight entrant, served on Trainium3 + Trainium3SR. |

See [Lab Roadmaps](08_lab_roadmaps/06_lab_comparison_matrix.md) for the per-lab detail.

## 2. Ten themes that matter for training

1. **Hybrid and sparse attention went to production.** There are two recipes. One interleaves linear/delta-rule layers with full attention at about 3:1 (Qwen3-Next, Kimi Linear/K3). The other uses learned top-k sparse attention over a compressed KV cache (DeepSeek DSA → V4, adopted by GLM-5). MiniMax M2's return to full attention, citing multi-hop failures, is the standard counter-example. → [Attention](00_foundations/01_attention_mechanisms.md), [Diffusion & Hybrid LMs](09_emerging_frontiers/06_diffusion_and_hybrid_language_models.md)
2. **Open MoEs reached the trillions.** In about 15 months, open models went from 1T (Kimi K2) to 2.8T (Kimi K3) total parameters. Active parameters stayed at about 13–104B, so sparsity keeps rising (e.g., 16 of 896 experts). → [MoE](06_efficiency/05_mixture_of_experts.md)
3. **Precision moved to 4 bits.** FP8 is the baseline. NVFP4 pretraining matched FP8 over 10T+ tokens (NVIDIA), Nemotron 3 was pretrained in NVFP4, and DeepSeek V4 used FP4 QAT for its experts. Hardware is now marketed in FP4 FLOPs. → [Mixed Precision](02_pretraining/04_mixed_precision_and_quantization.md), [Quantization](06_efficiency/02_quantization_techniques.md)
4. **Muon-family optimizers went mainstream, with honest caveats.** Muon/MuonClip (QK-clip) is used in trillion-scale runs. Fairly-tuned benchmarks cap speedups over AdamW at about 1.4× and find they shrink with scale. → [Optimizers](02_pretraining/03_optimizer_choices.md)
5. **RL scaling became a science.** Several advances:
   - RL compute curves are sigmoidal and predictable from early runs (ScaleRL).
   - Objectives converged: token-level normalization, decoupled clipping (DAPO), sequence-level ratios (GSPO), and IS-weight clipping (CISPO).
   - Training–inference numerical mismatch is now treated as an algorithmic problem.
   - Async RL infrastructure is standard.

   → [GRPO & RLVR](03_posttraining/06_GRPO_and_RLVR.md)
6. **On-policy distillation sits between SFT and RL.** The student samples and the teacher scores every token, giving dense reward at a fraction of RL cost. LoRA works for RL even at very low rank. → [Distillation](06_efficiency/03_knowledge_distillation.md), [LoRA](06_efficiency/01_LoRA_and_variants.md)
7. **Agents are the main capability axis.** Signs of this shift:
   - Long-horizon coding and computer-use agents (hours-long autonomous sessions, parallel subagents, context compaction).
   - Effort levels and adaptive thinking exposed as product controls.
   - METR 50%-time-horizons doubling roughly every ~4 months since 2023.
   - Interop standards: MCP, A2A, Agent Skills.

   → [Agentic Coding & Computer Use](04_reasoning_and_agents/06_agentic_coding_and_computer_use.md)
8. **Benchmarks saturate faster than ever.** SWE-bench Verified was retired by OpenAI (flawed tests plus contamination) in favor of SWE-bench Pro. HLE passed 60% with tools. ARC-AGI-3, an interactive benchmark, launched with frontier models below 1%. Economic Elo-style evals (GDPval-AA) and **eval awareness** (models noticing they are being tested) are now central. → [Evaluation](05_alignment_and_safety/05_evaluation_and_benchmarks.md)
9. **Safety moved into the training and release pipeline.** Several changes:
   - Reward hacking in production RL can generalize to broad misalignment; **inoculation prompting** is a cheap mitigation.
   - CoT monitorability is treated as a fragile safety property.
   - **Capability shaping** is now deliberate: Anthropic did not train Opus 5 on cyber tasks.
   - **Tiered access**: one set of weights behind classifier routing (Fable/Mythos), cyber-specialized models for vetted users (Daybreak Red, Gemini Flash Cyber).
   - Safety frameworks shifted from thresholds to recurring public reporting.

   → [Frontier Safety Frameworks & Governance](05_alignment_and_safety/06_frontier_safety_frameworks_and_governance.md)
10. **Compute is bought in gigawatts across vendors, and governments intervene.** Examples:
    - OpenAI: about 26 GW across NVIDIA, AMD and Broadcom.
    - Anthropic: TPU (up to 1M chips), Trainium and NVIDIA.
    - Custom silicon is splitting into training and inference parts (TPU 8t/8i, Rubin CPX).
    - US export controls briefly pulled a frontier model from service (June 2026).
    - The EU AI Act's GPAI obligations apply, and California SB 53 is in force.

    → [Distributed Training](02_pretraining/01_distributed_training.md), [Lab Comparison](08_lab_roadmaps/06_lab_comparison_matrix.md)

## 3. New files in this update
- [`04_reasoning_and_agents/06_agentic_coding_and_computer_use.md`](04_reasoning_and_agents/06_agentic_coding_and_computer_use.md)
- [`05_alignment_and_safety/06_frontier_safety_frameworks_and_governance.md`](05_alignment_and_safety/06_frontier_safety_frameworks_and_governance.md)
- [`09_emerging_frontiers/06_diffusion_and_hybrid_language_models.md`](09_emerging_frontiers/06_diffusion_and_hybrid_language_models.md)

## 4. Fastest interview refresh (one hour)
1. Derive the gated delta-rule update and explain why hybrids beat pure linear attention ([Attention](00_foundations/01_attention_mechanisms.md)).
2. Compare GRPO → DAPO → GSPO → CISPO and explain how training–inference mismatch breaks "on-policy" ([GRPO & RLVR](03_posttraining/06_GRPO_and_RLVR.md)).
3. Explain NVFP4 vs MXFP4 and the tricks that make FP4 pretraining stable ([Mixed Precision](02_pretraining/04_mixed_precision_and_quantization.md)).
4. Explain why reward hacking → emergent misalignment, and why inoculation prompting works ([RLHF](03_posttraining/03_RLHF.md), [Alignment](05_alignment_and_safety/00_alignment_overview.md)).
5. Explain METR time horizons, eval awareness, and why SWE-bench Verified was retired ([Evaluation](05_alignment_and_safety/05_evaluation_and_benchmarks.md)).
6. Know your target lab's 2026 position ([Lab Comparison Matrix](08_lab_roadmaps/06_lab_comparison_matrix.md)).
