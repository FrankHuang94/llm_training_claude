# 第14章　公式与关键数字速查

> **本章要点**
> - 估算三件套：$C\approx6ND$、$16\Psi$ 字节、KV 缓存公式。
> - 两条公式链：Bradley–Terry → RLHF → DPO；PPO → GRPO → DAPO/GSPO/CISPO。
> - 说清每个符号的含义比背公式更重要。

## 架构与注意力

- 注意力：$\text{softmax}(QK^\top/\sqrt{d_k})V$
- KV 缓存：$2\cdot n_{\text{layers}}\cdot g\cdot d_k\cdot n\cdot\text{bytes}$（GQA 缩小 $h/g$）
- RoPE：$\theta_i=10000^{-2i/d}$，$\langle R_mq,R_nk\rangle=g(q,k,m-n)$
- 门控 delta 规则（gated delta rule）：$S_t=\alpha_tS_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$，$o_t=S_tq_t$
- MoE 负载均衡：$\mathcal{L}_{aux}=\alpha E\sum_{i=1}^{E}f_iP_i$

**深入阅读：** `00_foundations/01_attention_mechanisms.md`

## 信息论、缩放与优化

- $H(p,q)=H(p)+D_{KL}(p\|q)$；$\text{PPL}=\exp\big(-\frac1N\sum_i\log q(x_i|x_{<i})\big)$
- KL 低方差估计（$k_3$，无偏且非负）：$k_3=(r-1)-\log r$，$r=\pi_{ref}(x)/\pi_\theta(x)$
- $L(N,D)=E+A/N^{\alpha}+B/D^{\beta}$（$\alpha\approx0.339$，$\beta\approx0.285$，取整会明显改变最优点）；$C\approx6ND$，MoE 用 $6N_{\text{active}}D$
- AdamW：$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$，$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$，$\theta_t=\theta_{t-1}-\eta\,\hat m_t/(\sqrt{\hat v_t}+\epsilon)-\eta\lambda\theta_{t-1}$
- LoRA：$W=W_0+BA$，$r\ll\min(d,k)$，参数 $dk\to r(d+k)$

**深入阅读：** `00_foundations/04_scaling_laws.md`

## 后训练与强化学习

- Bradley–Terry：$\mathcal{L}_{RM}=-\log\sigma\big(r(x,y_w)-r(x,y_l)\big)$
- RLHF：$\max_{\pi_\theta}\mathbb{E}[r_\phi(x,y)]-\beta D_{KL}(\pi_\theta\|\pi_{ref})$
- PPO：$\mathbb{E}_t\big[\min(\rho_t\hat A_t,\ \text{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)\big]$，$\rho_t=\pi_\theta/\pi_{\theta_{old}}$
- DPO：$-\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\Big)$
- GRPO：$\hat A_i=(r_i-\text{mean}\{r\})/\text{std}\{r\}$；DAPO：$\epsilon_{low}<\epsilon_{high}$
- GSPO：$s_i=\big(\pi_\theta(o_i|x)/\pi_{\theta_{old}}(o_i|x)\big)^{1/|o_i|}$
- CISPO：$\text{sg}\big(\text{clip}(\rho_t,1-\epsilon_{low},1+\epsilon_{high})\big)\hat A_t\log\pi_\theta(a_t)$
- ScaleRL：$R(C)=R_0+\frac{A-R_0}{1+(C_{mid}/C)^{B}}$

**深入阅读：** `03_posttraining/06_GRPO_and_RLVR.md`

## 推断与评测

- 投机解码：以 $\min(1,p/q)$ 接受，拒绝时从 $(p-q)_+$ 采样；每次目标前向期望产出 $\frac{1-\alpha^{\gamma+1}}{1-\alpha}$ 个 token，上限 $\frac{1}{1-\alpha}$
- METR：$P=\sigma\big(\beta(\ln h_{50}-\ln t)\big)$，$\beta>0$；$h_{80}=h_{50}\cdot4^{-1/\beta}$
- 弃答：答错扣 $k$ 分时，仅当 $p>k/(1+k)$ 作答

> 💡 **面试提示：** 1T/32B MoE 训练 15.5T token：$6\times32\text{B}\times15.5\text{T}\approx3\times10^{24}$ FLOPs；内存随总参数增长。

**深入阅读：** `06_efficiency/04_speculative_decoding.md`

## 必须记住的数字

| 数字 | 含义 |
|---|---|
| 约 20 token/参数 | Chinchilla 计算最优 |
| $6N$ FLOPs/token | 前向 $2N$ + 反向 $4N$ |
| $16\Psi$ 字节 | 混合精度 Adam；70B 约 1.1 TB |
| $g=8$ | 常见 GQA 的 KV 头数 |
| ≤1.4× | Muon 公平调参加速 |
| 16 / 32 元素 | NVFP4 / MXFP4 块大小 |
| 约 3–5% | 开放 MoE 激活比例 |
| 100 万 token | 前沿模型上下文标配 |
| 约 3.6–4.3 月 | METR 时间跨度翻倍 |

**深入阅读：** `WHATS_NEW_2026.md`
