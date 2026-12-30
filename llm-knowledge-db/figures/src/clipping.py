"""Clipping decides which tokens can still learn: PPO, DAPO Clip-Higher, CISPO and GSPO.
Everything drawn is computed below:
  Gradient of each objective with respect to log pi(a_t), per unit |A|, as a function of rho = pi/pi_old:
    PPO   L = min(rho*A, clip(rho, 1-e, 1+e)*A), e = 0.2         -> weight rho where the unclipped term is the min, else 0
    DAPO  same with e_low = 0.2, e_high = 0.28 (Yu et al. 2025, arXiv:2503.14476)
    CISPO L = sg(clip(rho, 1-e_low, 1+e_high)) * A * log pi        -> weight = clipped rho, never 0
          (MiniMax-M1, arXiv:2506.13585: no lower bound in practice, only e_high tuned, value not given; 0.28 is illustrative)
    GSPO  s = (prod rho_t)^(1/|o|), clipped at sequence level with 3e-4 / 4e-4 (Qwen, arXiv:2507.18071; section 5.2:
          two orders of magnitude more tokens clipped than in GRPO, yet higher training efficiency)
  Worked example: largest probability a token can reach in one round before its gradient stops = pi_old*(1+e_high), capped at 1."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

E_PPO, E_LO, E_HI = 0.2, 0.2, 0.28
CISPO_HI = 0.28                          # illustrative
GSPO_LO, GSPO_HI = 3e-4, 4e-4


def weight(method, rho, sign):
    """|d L / d log pi| per unit |A| (the factor in front of grad log pi)."""
    if method == "CISPO":
        return min(rho, 1 + CISPO_HI)    # no lower bound, as in MiniMax-M1
    lo, hi = (E_PPO, E_PPO) if method == "PPO" else (E_LO, E_HI)
    if sign > 0:
        return rho if rho <= 1 + hi else 0.0
    return rho if rho >= 1 - lo else 0.0


# worked example (A > 0)
p_rare, p_common = 0.02, 0.9
stop = {m: p_rare * (1 + e) for m, e in (("PPO", E_PPO), ("DAPO", E_HI))}
cap_common = {m: min(1.0, p_common * (1 + e)) for m, e in (("PPO", E_PPO), ("DAPO", E_HI))}
# GSPO inset
rho_tok = np.ones(100)
rho_tok[80] = 3.0
s_seq = float(np.exp(np.log(rho_tok).mean()))

W, H = 1000, 1000
S = Fig(W, H, "clp", tr("裁剪决定谁还能学：PPO、DAPO、CISPO 与 GSPO", "Clipping decides who can still learn: PPO, DAPO, CISPO and GSPO"),
        tr("A：三种目标函数下，一个 token 的梯度权重随概率比 ρ 的变化，分优势为正和为负两种情况；红色区域表示梯度为 0。B：概率 0.02 的稀有 token 与 0.9 的常见 token 在一轮更新中最多能涨到多少。C：GSPO 把 100 个 token 的比率合成一个序列比率。",
           "A: gradient weight of one token against the probability ratio ρ under three objectives, for positive and negative advantage; red areas have zero gradient. B: how far a rare token (probability 0.02) and a common one (0.9) can rise in one round. C: GSPO merges the ratios of 100 tokens into one sequence ratio."))
S.heading(tr("裁剪决定谁还能学：PPO、DAPO、CISPO 与 GSPO", "Clipping decides who can still learn: PPO, DAPO, CISPO, GSPO"),
          tr("ρ = π新/π旧：这一轮更新把某个 token 的概率放大了几倍。被推过裁剪界之后，PPO 就不再给它梯度。",
             "ρ = π_new/π_old: how far this round moved a token's probability. Once pushed past the clip bound, it gets no gradient."))
org, gray, blue = C["signal"], C["idle"], C["weights"]

# ================= A: small multiples
S.text(28, 112, tr("A　每个 token 的梯度权重（∇log π 前的系数，取 |A| = 1）", "A. Gradient weight of one token (the factor in front of ∇log π, with |A| = 1)"), 19, 700)
cols = [(150, 1, tr("A > 0：想把这个 token 推高", "A > 0: push this token up")), (590, -1, tr("A < 0：想把它压低", "A < 0: push it down"))]
CW, CH, RHO0, RHO1, WMAX = 390, 86, 0.5, 1.6, 1.7
rows = [("PPO", "ε = 0.2", 160), ("DAPO", "ε 0.2 / 0.28", 280), ("CISPO", tr("封顶为示意", "cap illustrative"), 400)]
X = lambda x0, r: x0 + CW * (r - RHO0) / (RHO1 - RHO0)
for x0, sg, t in cols:
    S.text(x0, 144, t, 17, 700)
for m, sub, y0 in rows:
    S.text(28, y0 + 34, m, 21, 700)
    S.text(28, y0 + 58, sub, 16, 400, fill=SOFT)
    Y = lambda w: y0 + CH - CH * w / WMAX
    for x0, sg, _ in cols:
        S.rect(x0, y0, CW, CH, "#FBFCFD", "#CBD2D9", 1, 0)
        S.line(x0, Y(1), x0 + CW, Y(1), "#E3E7EB", 1)
        S.text(x0 - 6, Y(1) + 5, "1", 16, 400, "end", SOFT)
        S.text(x0 - 6, Y(0) + 2, "0", 16, 400, "end", SOFT)
        S.line(X(x0, 1), y0, X(x0, 1), y0 + CH, "#D5DAE0", 1, "3 3")
        rr = np.linspace(RHO0, RHO1, 1101)
        ww = np.array([weight(m, r, sg) for r in rr])
        zero = ww == 0
        if zero.any():                                   # the clipped region: no gradient
            za, zb = rr[zero].min(), rr[zero].max()
            S.rect(X(x0, za), y0, X(x0, zb) - X(x0, za), CH, FORCE, "none", 0, 0, 'fill-opacity=".09"')
            S.line(X(x0, za), Y(0), X(x0, zb), Y(0), FORCE, 4)
            S.text((X(x0, za) + X(x0, zb)) / 2, y0 + 26, tr("梯度 = 0", "gradient = 0"), 16, 700, "middle", FORCE)
            edge = za if sg > 0 else zb
            S.line(X(x0, edge), y0, X(x0, edge), y0 + CH, MOVE, 1.2, "5 4")
            cut = 1 + (E_PPO if m == "PPO" else E_HI) if sg > 0 else 1 - E_LO
            S.text(X(x0, cut) + (-7 if sg > 0 else 7), Y(0) - 7, f"{cut:g}", 16, 600, "end" if sg > 0 else "start", MOVE)
        # the curve itself, broken where it jumps
        seg = []
        for r, w, z in zip(rr, ww, zero):
            if z:
                if seg:
                    S.raw('<path d="M' + "L".join(f"{X(x0, a):.1f} {Y(b):.1f}" for a, b in seg) +
                          f'" fill="none" stroke="{org[2]}" stroke-width="2.6"/>')
                    a, b = seg[-1]
                    S.raw(f'<circle cx="{X(x0, a):.1f}" cy="{Y(b):.1f}" r="3.5" fill="#fff" stroke="{org[2]}" stroke-width="2"/>')
                seg = []
            else:
                seg.append((r, w))
        if seg:
            S.raw('<path d="M' + "L".join(f"{X(x0, a):.1f} {Y(b):.1f}" for a, b in seg) +
                  f'" fill="none" stroke="{org[2]}" stroke-width="2.6"/>')
            if sg < 0 and zero.any():
                a, b = seg[0]
                S.raw(f'<circle cx="{X(x0, a):.1f}" cy="{Y(b):.1f}" r="3.5" fill="#fff" stroke="{org[2]}" stroke-width="2"/>')
        if m == "CISPO":
            S.line(X(x0, 1 + CISPO_HI), y0, X(x0, 1 + CISPO_HI), y0 + CH, MOVE, 1.2, "5 4")
            S.text(X(x0, 1 + CISPO_HI) + 8, Y(1 + CISPO_HI) + 22, tr("封顶 1.28", "cap 1.28"), 16, 600, fill=org[3])
            S.text(X(x0, 0.52), y0 + 22, tr("从不为 0", "never 0"), 16, 600, fill=org[3])
        if m == "PPO" and sg < 0:
            S.text(X(x0, 1.57), Y(1.6) + 22, tr("无上限", "no cap"), 16, 500, "end", org[3])
        if m == "DAPO" and sg < 0:
            S.text(X(x0, 1.57), Y(1.6) + 22, tr("同 PPO", "as PPO"), 16, 500, "end", org[3])
# x ticks under the last row
yb = 400 + CH
for x0, sg, _ in cols:
    for r in (0.5, 0.8, 1.0, 1.2, 1.6) if sg < 0 else (0.5, 0.8, 1.0, 1.2, 1.28, 1.6):
        lab = f"{r:g}"
        dx = 6 if r == 1.28 else (-6 if r == 1.2 and sg > 0 else 0)
        S.text(X(x0, r) + dx, yb + 22, lab, 16, 400, "start" if dx > 0 else "end" if dx < 0 else "middle", SOFT)
    S.text(x0 + CW / 2, yb + 46, tr("比率 ρ = π新 / π旧", "ratio ρ = π_new / π_old"), 16, 500, "middle")

# ================= B: worked example
S.raw(f'<path d="M0 548H{W}" stroke="#CBD2D9" stroke-width="1.5"/>')
S.text(28, 582, tr("B　一轮更新里，A > 0 的 token 最多涨到多少", "B. How far can a token with A > 0 rise in one round?"), 19, 700)
ax0, ax1 = 112, 492
# rare token, zoomed scale
lo_, hi_ = 0.018, 0.030
XR = lambda p: ax0 + (ax1 - ax0) * (p - lo_) / (hi_ - lo_)
S.text(28, 614, tr("稀有 token，π旧 = 0.02（放大刻度）", "rare token, π_old = 0.02 (zoomed scale)"), 16, 600)
tracks = [("PPO", stop["PPO"]), ("DAPO", stop["DAPO"]), ("CISPO", None)]
for k, (m, p_end) in enumerate(tracks):
    ty = 628 + k * 30
    S.text(28, ty + 13, m, 16, 600)
    if p_end:
        S.rect(XR(p_rare), ty, XR(p_end) - XR(p_rare), 16, org[0], org[2], 1, 2)
        S.line(XR(p_end), ty - 4, XR(p_end), ty + 20, FORCE, 3)
        S.text(XR(p_end) + 8, ty + 14, tr(f"{p_end:.4g}（+{100*(p_end/p_rare-1):.0f}%）后梯度停", f"stops at {p_end:.4g} (+{100*(p_end/p_rare-1):.0f}%)"), 16, 500)
    else:
        S.rect(XR(p_rare), ty - 3, XR(0.0294) - XR(p_rare), 22, "#fff", org[2], 1.2, 2, 'stroke-dasharray="5 3"')
        S.arrow((XR(0.0290), ty + 8), (XR(0.0299), ty + 8), org[2], 6, 14, px=True)
        S.text(XR(p_rare) + 8, ty + 14, tr("梯度不停，只是权重封顶", "never stops, only capped"), 16, 500)
ay = 628 + 3 * 30 + 4
S.line(ax0, ay, ax1, ay, INK, 1.2)
for p in (0.018, 0.020, 0.022, 0.024, 0.026, 0.028, 0.030):
    S.line(XR(p), ay, XR(p), ay + 5, INK, 1.2)
    S.text(XR(p), ay + 22, f"{p:.3f}", 16, 400, "middle", SOFT)
# common token, 0-1.2
XC = lambda p: ax0 + (ax1 - ax0) * p / 1.2
S.text(28, 776, tr("常见 token，π旧 = 0.9（0–1.2 刻度）", "common token, π_old = 0.9 (scale 0–1.2)"), 16, 600)
ty = 790
S.text(28, ty + 13, tr("三者相同", "all three"), 16, 600)
S.rect(XC(1.0), ty - 6, XC(1.2) - XC(1.0), 28, S.hatch("idle", 6, 45, "#F3F5F7", 0.8), "none", 0, 0)
S.rect(XC(p_common), ty, XC(1.0) - XC(p_common), 16, org[0], org[2], 1, 2)
for m, e in (("PPO", E_PPO), ("DAPO", E_HI)):
    S.line(XC(p_common * (1 + e)), ty - 6, XC(p_common * (1 + e)), ty + 22, MOVE, 1.4, "3 3")
S.text(XC(p_common) - 8, ty + 14, tr("0.9 → 1：+0.1", "0.9 → 1: +0.1"), 16, 600, "end")
S.line(ax0, ty + 30, ax1, ty + 30, INK, 1.2)
for p in (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
    S.line(XC(p), ty + 30, XC(p), ty + 35, INK, 1.2)
    S.text(XC(p), ty + 52, f"{p:g}", 16, 400, "middle", SOFT)
S.text(28, 878, tr(f"灰色斜线：概率 > 1 不可能；虚线是裁剪界 {p_common*(1+E_PPO):.2f} 与 {p_common*(1+E_HI):.3f}，碰不到",
                   f"hatched: probability > 1 is impossible, so the clip bounds"), 16, 400, fill=SOFT)
S.text(28, 904, tr(f"梯度停前最多涨：稀有 +{stop['PPO']-p_rare:.3f}（PPO）/ +{stop['DAPO']-p_rare:.4f}（DAPO），常见 +{1-p_common:.1f}",
                   f"(dashed, {p_common*(1+E_PPO):.2f} and {p_common*(1+E_HI):.3f}) are never reached"),
       16, tr(700, 400), fill=tr(FORCE, SOFT))
S.text(28, 928, tr("→ 稀有的“分叉”词涨得太慢，熵被耗尽", f"→ rare +{stop['PPO']-p_rare:.3f}, common +{1-p_common:.1f}: rare tokens starve, entropy drains"), 16, 700, fill=FORCE)

# ================= C: GSPO
S.line(560, 562, 560, 935, "#CBD2D9", 1.2)
cx0 = 590
S.text(cx0, 582, tr("C　GSPO：100 个 token 的比率合成一个", "C. GSPO: one ratio for all 100 tokens"), 19, 700)
bw, base, ph = 3.7, 712, 30
S.text(cx0, 614, tr("token 级（PPO/GRPO）：每个 token 自己一个 ρ", "token level (PPO, GRPO): each token has its own ρ"), 16, 600)
for i, r in enumerate(rho_tok):
    hot = r > 1.5
    S.rect(cx0 + i * bw, base - r * ph, bw - 0.8, r * ph, FORCE if hot else org[0], "none", 0, 0)
S.rect(cx0, base - 1.2 * ph, 100 * bw, 0.4 * ph, gray[2], "none", 0, 0, 'fill-opacity=".28"')
for q in (0.8, 1.2):
    S.line(cx0, base - q * ph, cx0 + 100 * bw, base - q * ph, gray[2], 1, "3 2")
S.line(cx0, base, cx0 + 100 * bw, base, INK, 1.2)
xh = cx0 + 80 * bw + bw / 2
S.text(xh - 10, base - 3 * ph + 14, tr("这个 token ρ = 3.0", "this token has ρ = 3.0"), 16, 700, "end", FORCE)
S.text(xh - 10, base - 3 * ph + 36, tr("A>0 被裁掉；A<0 独占 3 倍权重", "A > 0: clipped; A < 0: 3× weight"), 16, 500, "end")
S.text(cx0 + 100 * bw + 6, base - 1.0 * ph + 5, "1.0", 16, 400, fill=SOFT)
S.text(cx0, base + 22, tr("灰带：token 级裁剪区 0.8–1.2", "gray band: token-level clip range 0.8–1.2"), 16, 400, fill=SOFT)
S.text(cx0, 770, tr("序列级（GSPO）：取几何平均，整条共用一个 ρ", "sequence level (GSPO): the geometric mean"), 16, 600)
sb = 822
S.rect(cx0, sb - s_seq * ph, 100 * bw, s_seq * ph, org[0], org[2], 1, 2)
S.text(cx0 + 50 * bw, sb - 9, tr(f"s = 3 的 1/100 次方 = {s_seq:.3f}", f"s = 3^(1/100) = {s_seq:.3f}"), 16, 700, "middle", org[3])
S.line(cx0, sb, cx0 + 100 * bw, sb, INK, 1.2)
S.text(cx0, 850, tr("一个离群 token 只把共用比率推高 1.1%", "one outlier moves the shared ratio by only 1.1%"), 16, 500)
S.text(cx0, 876, tr(f"论文的序列裁剪区只有 {1-GSPO_LO:.4f}–{1+GSPO_HI:.4f}：", f"the paper's clip range is just {1-GSPO_LO:.4f}–{1+GSPO_HI:.4f}, so a"), 16, 500)
S.text(cx0, 900, tr("整条一起留或一起裁（此例 A>0 整条裁掉）", "whole answer is kept or cut (here cut if A > 0)"), 16, 500)
S.text(cx0, 924, tr("被裁 token 比 GRPO 多两个数量级，训练效率仍更高", "~100× more clipped than GRPO, still more efficient"), 16, 500, fill=SOFT)

S.foot(tr("计算所得，不是训练记录。DAPO 的 0.2/0.28 与 GSPO 的 3e-4/4e-4 取自各自论文；CISPO 的封顶 1.28 为示意，MiniMax-M1",
          "Computed, not a training log. DAPO's 0.2/0.28 and GSPO's 3e-4/4e-4 are from their papers. CISPO's cap of 1.28 is illustrative:"), H - 42)
S.foot(tr("不设下界、只调上界。ρ 只在同一批 rollout 上多步更新时偏离 1；稀有 token 每轮最多涨 ×(1+ε)，下一轮再以新概率为基准。",
          "MiniMax-M1 has no lower bound and tunes only the upper one. ρ leaves 1 only when a batch of rollouts is reused for several steps."))

if __name__ == "__main__":
    for m in ("PPO", "DAPO", "CISPO"):
        print(m, "A>0:", [round(weight(m, r, 1), 2) for r in (0.5, 0.8, 1.2, 1.25, 1.3, 1.6)],
              "A<0:", [round(weight(m, r, -1), 2) for r in (0.5, 0.79, 0.8, 1.3, 1.6)])
    print("rare 0.02 stops at", stop, "common 0.9 cap", cap_common, "bounds", p_common * 1.2, p_common * 1.28)
    print("GSPO s =", round(s_seq, 5), "clip upper", 1 + GSPO_HI, "-> clipped for A>0:", s_seq > 1 + GSPO_HI)
    save(S, "clipping")
