"""Loss at a fixed compute budget: where is the optimum, and how many tokens per parameter does it want?
L(N,D) = E + A/N^a + B/D^b with 6ND = C, for two published parameter sets:
  PAPER  Chinchilla "Approach 3" (Hoffmann et al. 2022, arXiv:2203.15556). The paper prints the exponents rounded to
         0.34 and 0.28; the values used here are the unrounded ones in a comment of its arXiv TeX source. Check: they put
         the optimum at Gopher's budget (5.76e23 FLOPs) at 40B parameters, the number the paper states. With the rounded
         exponents the same formula gives 32B there, and 41B / 98 tokens per parameter at 1e24.
  REFIT  Besiroglu et al. 2024 (Epoch AI, arXiv:2404.10102), Table 1: same form, fitted to convergence on 240 runs that
         they read off the paper's Figure 4 (the paper used more than 400).
The 20-tokens-per-parameter rule (Approaches 1 and 2 of the paper) is drawn for comparison."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

PAPER = (math.exp(.5267228), math.exp(6.0073404), math.exp(6.0179186), .33917084, .2849083)     # E, A, B, a, b
REFIT = (1.8172, 482.01, 2085.43, .3478, .3658)
ROUNDED = (1.69, 406.4, 410.7, .34, .28)


def loss(N, D, p=PAPER):
    E, A, B, a, b = p
    return E + A / N**a + B / D**b


def opt(C, p=PAPER):
    """Closed form of the N that minimizes loss(N, C/6N)."""
    _, A, B, a, b = p
    return (a * A / (b * B)) ** (1 / (a + b)) * (C / 6) ** (b / (a + b))


ratio = lambda C, p=PAPER: C / 6 / opt(C, p) ** 2             # tokens per parameter at the optimum
rule = lambda C: math.sqrt(C / 120)                          # D = 20 N
Cs = [1e21, 1e22, 1e23, 1e24]

W, H = 1000, 712
S = Fig(W, H, "chi", tr("按 Chinchilla 拟合公式计算等算力曲线", "Constant-compute curves from the Chinchilla fit"),
        tr("左图：固定算力下损失随参数量变化的四条曲线，实心点为论文拟合公式的最优点，空心圈为 20 token/参数经验法则的位置。右图：论文拟合给出的最优 token/参数比随算力上升，而 Epoch AI 重新拟合后约为 20。",
           "Left: loss against parameter count for four fixed compute budgets; dots mark the optimum of the paper's fit, open circles the 20 tokens per parameter rule. Right: the optimal ratio of tokens to parameters rises with compute under the published fit but stays near 20 under Epoch AI's refit."))
S.heading(tr("固定算力，模型该多大？", "With a fixed budget, how big should the model be?"),
          tr("L(N,D) = E + A/N^α + B/D^β，约束 6ND = C。左图用 Chinchilla 论文方法 3 的拟合：α = 0.339、β = 0.285。",
             "L(N,D) = E + A/N^α + B/D^β with 6ND = C. Left: Chinchilla's own fit (Approach 3), α = 0.339, β = 0.285."))
BLUE, TEAL = C["weights"], C["teacher"]

# ---- left: loss vs N (log x)
px0, py0, pw, ph = 96, 126, 470, 400
nmin, nmax, lmin, lmax = 3e8, 1e12, 1.85, 2.75
X = lambda N: px0 + pw * (math.log10(N) - math.log10(nmin)) / (math.log10(nmax) - math.log10(nmin))
Y = lambda l: py0 + ph * (lmax - l) / (lmax - lmin)
S.rect(px0, py0, pw, ph, "#FBFCFD", "#CBD2D9", 1, 0)
for e in range(9, 13):
    xx = X(10**e)
    S.line(xx, py0, xx, py0 + ph, "#E3E7EB", 1)
    S.text(xx, py0 + ph + 22, {9: "1B", 10: "10B", 11: "100B", 12: "1T"}[e], 16, 400, "middle", SOFT)
for l in (1.9, 2.1, 2.3, 2.5, 2.7):
    S.line(px0, Y(l), px0 + pw, Y(l), "#E3E7EB", 1)
    S.text(px0 - 10, Y(l) + 5, f"{l:.1f}", 16, 400, "end", SOFT)
S.text(px0 + pw / 2, py0 + ph + 48, tr("参数量 N（对数刻度）", "parameters N (log scale)"), 17, 500, "middle")
S.text(30, py0 - 14, tr("损失 L", "loss L"), 17, 500)
shades = [mix(BLUE[1], "#ffffff", .42), BLUE[1], mix(BLUE[1], BLUE[2], .6), mix(BLUE[2], "#000000", .3)]    # small -> large budget
for C_, col in zip(Cs, shades):
    Ns = np.logspace(math.log10(nmin), math.log10(nmax), 240)
    S.curve([(X(N), Y(loss(N, C_ / 6 / N))) for N in Ns if lmin <= loss(N, C_ / 6 / N) <= lmax], col, 2.4)
    No, Nr = opt(C_), rule(C_)
    yo = Y(loss(No, C_ / 6 / No))
    S.dot(X(No), yo, 6, col)
    S.dot(X(Nr), Y(loss(Nr, 20 * Nr)), 7, "#fff", INK, 2.2)
    S.text(X(No) - 4, yo - 14, f"C = {pow10(round(math.log10(C_)))}", 16, 600, "middle", BLUE[3], halo=True)
ky = py0 + ph + 80
S.dot(px0 + 8, ky - 5, 6, BLUE[2])
S.text(px0 + 22, ky, tr("公式的最优点", "optimum of the fit"), 16, 400)
S.dot(px0 + 188, ky - 5, 7, "#fff", INK, 2.2)
S.text(px0 + 204, ky, tr("20 token/参数法则", "20 tokens per parameter"), 16, 400)

# ---- right: tokens per parameter at the optimum vs C
qx0, qy0, qw, qh, rmax = 650, 126, 320, 250, 100
QX = lambda C_: qx0 + qw * (math.log10(C_) - 20) / 6
QY = lambda r: qy0 + qh * (1 - r / rmax)
S.rect(qx0, qy0, qw, qh, "#FBFCFD", "#CBD2D9", 1, 0)
for e in range(20, 27, 2):
    S.text(QX(10**e), qy0 + qh + 22, pow10(e), 16, 400, "middle", SOFT)
for r in (0, 20, 40, 60, 80, 100):
    S.line(qx0, QY(r), qx0 + qw, QY(r), "#E3E7EB", 1)
    S.text(qx0 - 8, QY(r) + 5, str(r), 16, 400, "end", SOFT)
S.text(qx0 + qw / 2, qy0 + qh + 48, tr("训练算力 C（FLOPs）", "training compute C (FLOPs)"), 17, 500, "middle")
S.text(qx0 - 30, qy0 - 14, tr("最优点的 token / 参数", "tokens per parameter at the optimum"), 17, 500)
cs = np.logspace(20, 26, 60)
S.line(qx0, QY(20), qx0 + qw, QY(20), INK, 1.8, "7 5")
S.curve([(QX(c), QY(ratio(c, REFIT))) for c in cs], TEAL[1], 2.8)
S.curve([(QX(c), QY(ratio(c))) for c in cs], BLUE[2], 2.8)
r24, f24 = ratio(1e24), ratio(1e24, REFIT)
S.dot(QX(1e24), QY(r24), 5.5, BLUE[2])
S.dot(QX(1e24), QY(f24), 5.5, TEAL[1])
S.text(QX(1e24) + 2, QY(r24) + 24, f"{r24:.0f}", 17, 700, "start", BLUE[3], halo=True)
S.text(QX(1e24) + 2, QY(f24) + 24, f"{f24:.0f}", 17, 700, "start", TEAL[3], halo=True)
S.text(qx0 + 10, qy0 + 24, tr("论文方法 3 的拟合", "published fit (Approach 3)"), 16, 600, fill=BLUE[3], halo=True)
S.text(qx0 + 10, QY(20) + 40, tr("Epoch AI 重新拟合（2024）", "refit, Epoch AI 2024"), 16, 600, fill=TEAL[3], halo=True)
S.text(qx0 + 10, QY(20) - 9, "20", 16, 600, fill=INK, halo=True)

# ---- worked example
bx, by = 610, 478
S.text(bx, by, tr(f"例：C = {pow10(24)} FLOPs", f"Example: C = {pow10(24)} FLOPs"), 18, 700)
for k, (lab, N, col) in enumerate(((tr("论文拟合", "published fit"), opt(1e24), BLUE[3]), (tr("重新拟合", "refit"), opt(1e24, REFIT), TEAL[3]),
                                   (tr("20 法则", "20 rule"), rule(1e24), INK))):
    D = 1e24 / 6 / N
    S.text(bx, by + 28 + 26 * k, lab, 17, 600, fill=col)
    S.text(bx + tr(92, 126), by + 28 + 26 * k, tr(f"{N/1e9:.0f}B 参数、{D/1e12:.1f}T token", f"{N/1e9:.0f}B parameters, {D/1e12:.1f}T tokens"), 17, 500, fill=col)
No, Nr = opt(1e24), rule(1e24)
gap = 100 * (loss(Nr, 20 * Nr) / loss(No, 1e24 / 6 / No) - 1)
S.text(bx, by + 112, tr(f"碗底很平：20 法则的损失只高 {gap:.1f}%。", f"Flat bowl: the 20 rule costs {gap:.1f}% in loss."), 17, 500)
S.text(bx, by + 140, tr("论文的拟合过早停止，", "The published fit stopped too early and"), 17, 700, fill=FORCE)
S.text(bx, by + 164, tr(f"token/参数比高估了约 {r24 / f24:.0f} 倍。", f"overstates tokens per parameter ~{r24 / f24:.0f}×."), 17, 700, fill=FORCE)
S.foot(tr("计算所得，非实验数据。论文正文把指数印成 0.34 与 0.28；直接代入会得到 41B、98 token/参数，所以这里用其 TeX 源文件中未取整的值。",
          "Computed, not measured. The paper prints the exponents as 0.34 and 0.28; those give 41B and 98 tokens per parameter, so the"), H - 36)
S.foot(tr("来源：Hoffmann et al. 2022（arXiv:2203.15556，方法 3）；Besiroglu et al. 2024（Epoch AI，arXiv:2404.10102，表 1）。",
          "unrounded values from its TeX source are used. Sources: Hoffmann et al. 2022; Besiroglu et al. 2024 (Epoch AI), Table 1."))

if __name__ == "__main__":
    for nm, p in (("paper", PAPER), ("rounded", ROUNDED), ("refit", REFIT)):
        print(nm, [f"C={c:.2g}: {opt(c, p)/1e9:.1f}B {ratio(c, p):.0f}/param" for c in (*Cs[:3], 5.76e23, 1e24, 1e26)])
    print(f"20 rule at 1e24: +{gap:.2f}% loss on the published fit; ratio overstated {r24 / f24:.2f}x")
    save(S, "chinchilla")
