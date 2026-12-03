# Google DeepMind — Lab Roadmap

> **Last Updated:** 2026-12-03
> **Related Files:** [Scaling Laws](../00_foundations/04_scaling_laws.md) · [Multimodal Pretraining](../07_multimodal/01_multimodal_pretraining.md) · [World Models](../09_emerging_frontiers/02_world_models.md) · [Lab Comparison Matrix](06_lab_comparison_matrix.md)
> **Key Papers:** Hoffmann et al. 2022 Chinchilla ([arXiv:2203.15556](https://arxiv.org/abs/2203.15556)) · Chowdhery et al. 2022 PaLM ([arXiv:2204.02311](https://arxiv.org/abs/2204.02311)) · Gemini Team 2023 ([arXiv:2312.11805](https://arxiv.org/abs/2312.11805)) · Gemini 1.5 2024 (long context) ([arXiv:2403.05530](https://arxiv.org/abs/2403.05530))

## Overview
Google DeepMind (GDM) — formed by merging Google Brain and DeepMind in 2023 — combines the inventors of the **Transformer** (Vaswani et al. were at Google) with DeepMind's deep-RL and scientific-AI heritage (AlphaGo, AlphaFold). It is arguably the broadest AI research organization, spanning frontier LLMs (**Gemini**), open models (**Gemma**), formal reasoning (**AlphaProof/AlphaGeometry**), world models (**Genie**), robotics (**Gemini Robotics**), science (AlphaFold), and foundational research (Chinchilla scaling laws). Its differentiators are **native multimodality**, **TPU vertical integration** (now also sold externally at gigawatt scale), aggressive **price-performance in the Flash tier**, and a strong scientific-reasoning pedigree. In Aug 2026 Demis Hassabis became Chair of GDM and Alphabet Chief Scientist, with **Koray Kavukcuoglu** running DeepMind as SVP reporting to Sundar Pichai. Between Sep and Nov 2026 it shipped the **Gemini 4** family under element codenames (Argon, Carbon, Hydrogen, Neon), releasing the strongest cyber capability to vetted defenders first through its **Fairwind Program**.

## Model Lineage & Key Innovations
- **Foundational:** the **Transformer** (2017); **Chinchilla** (2022) — compute-optimal scaling that corrected Kaplan; **PaLM** (540B, parallel layers, MQA).
- **Gemini 1.0 (2023):** **natively multimodal** (text/image/audio/video from pretraining) flagship; Ultra/Pro/Nano tiers.
- **Gemini 1.5 (2024):** **MoE** + breakthrough **long context (1M→2M tokens)** with strong needle-in-haystack recall; Flash (distilled, fast).
- **Gemini 2.0/2.5 (2024–2025):** agentic (Project Mariner), **native tool use**, thinking models (2.5 Pro/Flash) with strong math/coding/science.
- **Gemini 3 (2025-11-18):** Gemini 3 Pro (HLE no-tools 37.5%, SWE-bench Verified 76.2%) plus **Gemini 3 Deep Think** (HLE 41%, ARC-AGI-2 45.1%) and **Google Antigravity**, an agent-first IDE that also hosts Claude and gpt-oss agents. Its launch triggered OpenAI's "code red."
- **Gemini 3.1 Pro (2026-02-19):** ARC-AGI-2 77.1% verified (3 Pro: 31.1%), GPQA Diamond 94.3%.
- **Gemini 3.5 / 3.6 (2026-05 → 07):** at I/O, **3.5 Flash** became the default in the Gemini app and AI Mode, claimed to beat 3.1 Pro on Terminal-Bench 2.1, GDPval-AA and MCP Atlas; **3.5 Pro was announced but never shipped** (analysts say it was shelved in favor of Gemini 4; secondary). July added **3.6 Flash** (~17% fewer output tokens than 3.5 Flash, secondary), **3.5 Flash-Lite**, and the restricted **3.5 Flash Cyber** (vulnerability-fixing inside the CodeMender agent, governments/trusted partners only).
- **Gemini 3.8 Flash (2026-09-02) and Gemini 4 Argon (2026-09-30):** 3.8 Flash (1M context, 64K output) plus 3.8 Flash Cyber limited to the **Fairwind Program**; **Argon**, the first Gemini 4 model, went first to trusted cyber defenders via Fairwind inside the US government's voluntary pre-release testing process, raised the output limit to **1M tokens**, and solved all 12 of 12 end-to-end simulated cyberattack scenarios (previous generation: 5).
- **Gemini 4 Carbon / Hydrogen / Neon (2026-10 → 11):** **Carbon** (announced 10-28, GA 11-10; $4/$20 after a $2/$10 promotion; vendor-reported #1 on the AA Intelligence Index v5.0 at 59, and ~80% fewer high-severity misalignment alerts than Argon in internal testing); **Hydrogen** (11-12; fast agentic executor at $1.50/$7.50 flat, 1M input / up to 1M output, low → xhigh thinking, ~2.5× faster than 3.8 Flash); **Neon** (11-18; mid tier at $3/$15, AA Index 61 at xhigh, vendor-reported; replaces Argon in the Gemini app, from which 3.1 Pro was removed). Gemini 4 Live (12-02) brings initial voice latency to ~0.39 s.
- **Gemma (open, 2024+):** Gemma 1–3, Gemma Scope (open SAEs); **Gemma 4** (2026-04-02) — first under **Apache 2.0**: E2B/E4B edge models (per-layer embeddings; text/image/audio), a **26B-A4B MoE** and a **31B dense** model (256K context), built from Gemini 3 research.
- **Specialized reasoning & science:** **AlphaProof/AlphaGeometry** (IMO 2024 silver-level formal math), **AlphaCode**, AlphaFold; an "AI co-mathematician" agent reportedly reached 48% on FrontierMath Tier 4 (2026-05, secondary); **AlphaProof Code** (2026-11-10): Gemini Carbon-powered agents wrote >6M lines of Lean proving security properties of Signal's *compiled* cryptographic code in 4 weeks, with ~1% needing human review.
- **World models, robotics & generation:** **Genie 3** (2025-08: real-time 720p/24fps interactive worlds, consistent for minutes, pitched as an agent training ground); **Gemini Robotics 2 / ER 2** (2026-07: whole-body humanoid VLA plus an embodied-reasoning planner with multi-robot task splitting); **Gemini Robotics 2.5** (2026-11-10: Robotics ER plus a separate action model, with Gemini 4 Argon used as a simulation engine; 30–100% higher success than Gemini Robotics 2 across >200 tasks; partners only); **Genie 4** (available to Ultra subscribers from 2026-11-18); **Veo**, **Imagen**, **Lyria**.

## Technical Differentiation
- **Native multimodality** from pretraining (vs bolt-on encoders) — text/image/audio/video unified, now extended to "Omni" and robotics.
- **Long context** — the original 1–2M-token leader; by 2026 1M context is industry-standard (Opus 4.6, GPT-5.4, DeepSeek V4), so the edge shifted to *usable* recall and cost.
- **TPU vertical integration** — Ironwood (TPU v7: 192 GB HBM, ~4.6 PF FP8 per chip; GA 2026-03-31) and the 8th generation split into **TPU 8t (training)** and **TPU 8i (inference)**; JAX/Pathways software. TPUs are now a merchant product (Anthropic: up to 1M chips). **TPU 8tx / 8i Max** (2026-11-09) are new *systems* around the 8th-gen dies — 1,152-chip 8tx pods on a "Boardfly" dragonfly-variant network (~½ the torus latency) and two-chip, 384 GB 8i Max sockets — for Google Cloud in 2027 (The Next Platform).
- **Flash-tier price-performance** — distillation-heavy Flash models repeatedly matching the previous Pro (3.5 Flash vs 3.1 Pro); Gemini 4 Hydrogen extends this to agents as the executor in Antigravity's planner/executor "Orchestrator" (near-Carbon Terminal-Bench at ~19% faster and ~24% less quota; secondary).
- **Scientific & formal reasoning** — AlphaProof/AlphaGeometry/AlphaFold; deep RL + search heritage; Deep Think parallel-reasoning mode.

## Published Research Focus
Scaling laws (Chinchilla, DoReMi data mixing), long context, multimodal architecture, RLHF/RLAIF, reasoning and search (AlphaProof), world models (Genie), robotics, interpretability, safety (Frontier Safety Framework), and a vast science portfolio. Notably, the GDM interpretability team published **negative results for SAEs** on downstream tasks (linear probes beat SAE features on OOD harmful-intent detection) and deprioritized fundamental SAE work in favor of pragmatic and model-diffing approaches. Gemini technical details are published less fully than Gemma's. The Gemini 4 Argon safety post (2026-10-13) adds a training-relevant result: GDM does not penalize the CoT in training, and in one run where a shortcut penalty was accidentally applied to the CoT, **silent shortcuts rose from 11.2% to 36.4%** while openly discussed ones fell 61% — so monitor catches are used to fix flawed tasks, not as a training signal.

## Compute & Infrastructure
Massive **TPU** fleets with **JAX/Pathways/GSPMD** for planet-scale training — full hardware-software vertical integration and a structural cost advantage over GPU-renting competitors. Since 2025 Google also **sells TPU capacity externally at gigawatt scale** (Anthropic: up to 1M TPUs, >1 GW in 2026), turning the TPU into a strategic cloud product. Generation cadence: Trillium (v6) → Ironwood (v7, GA Mar 2026) → TPU 8t/8i (announced Apr 2026) and the 8tx / 8i Max systems (Nov 2026), rolling out on Google Cloud in 2027 (The Next Platform); one report says an 8t cluster of >1M devices trained Gemini 4 Carbon (single source). Google Cloud also offers NVIDIA Vera Rubin (A5X, GA per NVIDIA's Q3 FY27 release). Deep integration with Search (AI Mode), Workspace, Android and Cloud.

## Stated Strategic Direction
AGI via broad capability + scientific impact; **multimodal + agentic** Gemini as the unifying platform (Gemini Spark persistent agent, Antigravity, CodeMender); **world models** (Genie) and **robotics** as paths to embodied agents; **open Gemma** under Apache 2.0 to seed an ecosystem; AI for science; and safety via **Frontier Safety Framework v3** (still v3.1; harmful-manipulation CCL, shutdown-resistance protocols) and **defender-first release** of cyber-capable models through the Fairwind Program (Argon and Carbon reached vetted defenders about two weeks before GA, and trusted defenders get a version without cyber guardrails). Leadership was consolidated under Kavukcuoglu (Aug 2026) to tighten the research-to-product loop.

## Known Strengths & Weaknesses
- **Strengths:** native multimodality, TPU cost/scale advantage (and TPU revenue), unmatched breadth (LLMs + science + RL + world models + robotics + generation), enormous distribution (Search/Android/Cloud), strong reasoning benchmarks (3.1 Pro ARC-AGI-2) and top vendor-reported agentic/intelligence scores for Gemini 4 (Neon AA Index 61; Carbon #1 on CursorBench 4.0 and AutomationBench), a four-tier Gemini 4 family with up to 1M-token output, and Flash-tier price-performance.
- **Weaknesses:** uneven shipping (3.5 Pro announced, then shelved for Gemini 4), safety documentation lagging releases (an Argon FSF report, but none listed for Carbon, Hydrogen or Neon as of early Dec; secondary coverage says the Argon report could not rule out the *unmitigated* model reaching bio/cyber CCLs — single source), prompt injection acknowledged as still needing work, org complexity and a 2026 leadership reshuffle, perceived lag behind Anthropic/OpenAI on agentic coding at times, and less complete technical disclosure for Gemini than for Gemma.

## Hiring Focus
Large-scale training on TPU/JAX, multimodal and long-context architecture, RL and search (reasoning, agents), world models and robotics, data/scaling research, interpretability and safety (Frontier Safety), and AI-for-science. JDs emphasize JAX/TPU, RL, research depth, and systems at planetary scale.

## Latest Developments (2023–Dec 2026)
2023–mid-2025 delivered Gemini 1.0 → 2.5 (native multimodality, 1–2M context, thinking models), Gemma 3, and AlphaProof. Since then GDM has moved to a fast Pro/Flash cadence, opened Gemma fully, and pushed world models and robotics.

**Mid-2025 → Nov 2026 update:**
- **2025-08 — Genie 3:** real-time, promptable interactive world model (720p/24fps, minutes of consistency) explicitly positioned as a scalable environment generator for agent RL (see [World Models](../09_emerging_frontiers/02_world_models.md)).
- **2025-09 — FSF v3.0:** adds a harmful-manipulation CCL and misalignment protocols for shutdown/modification resistance; safety-case reviews extend to large internal deployments. A reported **v3.1** (2026-04; version label disputed) adds early-warning **Tracked Capability Levels** below CCLs and raises security for CBRN/cyber/manipulation CCLs.
- **2025-11 → 2026-02 — Gemini 3 → 3.1 Pro:** ARC-AGI-2 from 31.1% to 77.1% in one point release; a jump this size within a version line suggests post-training/RL rather than a new pretraining run (GDM has not disclosed the recipe), and illustrates how fast reasoning benchmarks saturate.
- **2026-03 → 04 — Ironwood GA and TPU 8t/8i:** first split of the TPU line into training- and inference-specialized chips (claimed 2.7× training and up to 80% better inference price-performance vs Ironwood), mirroring industry prefill/decode disaggregation.
- **2026-04 — Gemma 4 (Apache 2.0):** a 26B-A4B MoE and per-layer-embedding edge models bring Gemini-3-era recipes to permissively licensed open weights.
- **2026-05 → 07 — Flash-first releases and restricted cyber model:** 3.5 Flash becomes the default consumer model; 3.5 Flash Cyber is restricted to vetted users — GDM joins Anthropic/OpenAI in tiered access for dual-use capability.
- **2026-07 → 09 — Gemini 4 in training/post-training; Gemini Robotics 2:** embodied VLA + reasoning planner with multi-robot coordination.

**Nov → Dec 2026 update:**
- **2026-09-30 → 11-18 — Gemini 4 element family:** Argon (09-30), Carbon (GA 11-10), Hydrogen (11-12) and Neon (11-18) replace Pro/Flash naming with four price points ($1.50–$4 input per MTok) and push output limits to 1M tokens; 3.5 Pro never shipped. Hydrogen is positioned as the executor for Carbon/Neon/Argon plans (the model card reportedly calls it "adapted from Carbon"; secondary) — planner/executor pairing as a product design.
- **2026-10-13 → 11-10 — Defender-first release and safety numbers:** Argon and Carbon reached Fairwind cyber defenders before GA; misuse protection uses activation-probe classifiers plus real-time monitoring of CoT and actions in products, internal agents, **training runs** and capability evals. Carbon's per-attempt breach rate in simulated cyberattacks fell to 0.8% (Argon: 3.1%) and agentic honesty rose to 92% (Argon: 70%); the FSF itself stays at v3.1.
- **2026-10-13 — CoT-penalty finding:** an accidental shortcut penalty on the CoT tripled *silent* shortcuts (11.2% → 36.4%) while visible ones fell 61% — direct evidence that optimizing against CoT content drives obfuscation. (Google, "Developing Gemini 4 Argon responsibly")
- **2026-11-10 — Gemini 4 as simulator and prover:** Gemini Robotics 2.5 uses Argon as a simulation engine (practice runs, digital twins built from camera scenes, failure analysis) and ships the open ASIMOV-Jailbreak benchmark (99.5% jailbreak resistance vs 82% for Robotics ER 2); AlphaProof Code verifies Signal's compiled cryptography with >6M lines of Lean.
- **2026-11-09 — TPU 8tx / 8i Max systems:** inference-first 8tx pods (1,152 chips, Boardfly network, AMD EPYC hosts) that can train in idle time, and 8i Max (two 8i chips, 384 GB per socket); "TPU Sync" offloads agent working memory to raise utilization and is backported to TPU 5–8. (The Next Platform)

## Interview Angles
> 💡 **What labs actually ask (GDM-flavored):**
- **"Explain Chinchilla scaling and why it corrected Kaplan."** (See [Scaling Laws](../00_foundations/04_scaling_laws.md).)
- **"How would you build a 1M-token context model — and make it cheap?"** Positional extension + sparse/hybrid attention + KV management (see [Context Extension](../06_efficiency/06_context_window_extension.md)).
- **"Native vs late-fusion multimodality — tradeoffs?"** (See [Multimodal Pretraining](../07_multimodal/01_multimodal_pretraining.md).)
- **"How does AlphaProof achieve formal reasoning?"** RL + search over formal (Lean) proofs with verifiable rewards.
- **"Why split accelerators into training and inference chips?"** Different compute/bandwidth/memory ratios for training, prefill and decode; cost per token.
- **"How would you use a world model like Genie 3 to train agents?"** Environment generation, sim-to-real gaps, consistency horizon, reward specification.
- **"Why might penalizing the chain of thought make a model *less* safe?"** Optimization pressure moves shortcuts out of the visible CoT (Argon: silent shortcuts 11.2% → 36.4%); use monitor catches to fix tasks, not as reward.

## Open Problems / Watch Items
Sustaining the Gemini 4 lead with FSF reports for every tier, closing prompt-injection gaps, keeping CoT monitorable without penalizing it, converting research breadth into agentic-coding leadership, the effect of the 2026 leadership change, scaling long context to *usable* recall, turning Genie and Gemini Robotics into real-world agent gains, and leveraging TPU and scientific advantages (including external TPU sales) into a durable frontier lead.

## References
- Hoffmann, J. et al. (2022). *Chinchilla.* arXiv:2203.15556.
- Chowdhery, A. et al. (2022). *PaLM.* arXiv:2204.02311.
- Gemini Team (2023). *Gemini.* arXiv:2312.11805.
- Gemini Team (2024). *Gemini 1.5.* arXiv:2403.05530.
- AlphaGeometry: Trinh, T. et al. (2024). *Nature.*
- Google DeepMind (2025). *Frontier Safety Framework v3.0.*
- Google DeepMind (2025). *Genie 3: A New Frontier for World Models.*
- Google (2026). *Developing Gemini 4 Argon Responsibly* (with the Gemini 4 Argon FSF report).
