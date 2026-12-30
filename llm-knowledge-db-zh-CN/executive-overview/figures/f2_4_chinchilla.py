"""图 2-4 等算力曲线：按报告给出的 L(N,D) 公式算，最优点在哪？
Computed from L(N,D) = E + A/N^a + B/D^b with the Chinchilla "Approach 3" fit
(E=1.69, A=406.4, B=410.7, a=0.34, b=0.28; Hoffmann et al. 2022), D = C/(6N).
The 20-tokens-per-parameter rule (Approaches 1-2) is drawn for comparison."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from zh import *

E, A, B, a, b = 1.69, 406.4, 410.7, 0.34, 0.28
L = lambda N, D: E + A / N**a + B / D**b
Cs = [1e21, 1e22, 1e23, 1e24]
G = (a * A / (b * B)) ** (1 / (a + b))
opt = {C: G * (C / 6) ** (b / (a + b)) for C in Cs}           # closed form N*
rule = {C: math.sqrt(C / 120) for C in Cs}                    # D = 20 N

W, H = 1000, 700
S = ZSvg(W, H, "f24", "按 Chinchilla 拟合公式计算等算力曲线",
         "左图：固定算力下损失随参数量变化的四条曲线，实心点为公式的最优点，空心圈为 20 token/参数经验法则的位置。右图：最优点的 token/参数比随算力上升，而非恒为 20。")
S.heading("固定算力，模型该多大？按 Chinchilla 拟合公式算一遍",
          "公式 L(N,D)=E+A/N^0.34+B/D^0.28（Chinchilla 方法 3 拟合），约束 6ND = C。")

# ---- left: loss vs N (log x)
px0, py0, pw, ph = 96, 120, 470, 400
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
S.text(px0 + pw / 2, py0 + ph + 48, "参数量 N（对数刻度）", 17, 500, "middle")
S.text(30, py0 - 14, "损失 L", 17, 500)
hues = ["teal", "green", "blue", "purple"]
for C, hue in zip(Cs, hues):
    col = svgkit.C[hue]
    Ns = np.logspace(math.log10(nmin), math.log10(nmax), 240)
    pts = [(X(N), Y(L(N, C / (6 * N)))) for N in Ns if lmin <= L(N, C / (6 * N)) <= lmax]
    S.raw('<path d="M' + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + f'" fill="none" stroke="{col[2]}" stroke-width="2.4"/>')
    No, Nr = opt[C], rule[C]
    yo = Y(L(No, C / (6 * No)))
    S.raw(f'<circle cx="{X(No):.1f}" cy="{yo:.1f}" r="6" fill="{col[2]}" stroke="#fff" stroke-width="1.5"/>')
    S.raw(f'<circle cx="{X(Nr):.1f}" cy="{Y(L(Nr, 20*Nr)):.1f}" r="7" fill="#fff" stroke="{FORCE}" stroke-width="2.2"/>')
    S.text(X(No) - 4, yo + 26, f"C={pow10(round(math.log10(C)))}", 16, 600, "middle", col[3], halo=True)
# key
ky = py0 + ph + 80
S.raw(f'<circle cx="{px0+8}" cy="{ky-5}" r="6" fill="{svgkit.C["blue"][2]}"/>')
S.text(px0 + 22, ky, "公式的最优点", 16, 400)
S.raw(f'<circle cx="{px0+158}" cy="{ky-5}" r="7" fill="#fff" stroke="{FORCE}" stroke-width="2.2"/>')
S.text(px0 + 172, ky, "20 token/参数法则", 16, 400)

# ---- right: tokens per parameter at the optimum vs C
qx0, qy0, qw, qh = 650, 120, 320, 260
cmin, cmax, rmax = 1e20, 1e26, 140
QX = lambda C: qx0 + qw * (math.log10(C) - 20) / 6
QY = lambda r: qy0 + qh * (1 - r / rmax)
S.rect(qx0, qy0, qw, qh, "#FBFCFD", "#CBD2D9", 1, 0)
for e in range(20, 27, 2):
    S.text(QX(10**e), qy0 + qh + 22, pow10(e), 16, 400, "middle", SOFT)
for r in (0, 20, 60, 100, 140):
    S.line(qx0, QY(r), qx0 + qw, QY(r), "#E3E7EB", 1)
    S.text(qx0 - 8, QY(r) + 5, str(r), 16, 400, "end", SOFT)
S.text(qx0 + qw / 2, qy0 + qh + 48, "训练算力 C（FLOPs）", 17, 500, "middle")
S.text(qx0 - 30, qy0 - 14, "最优 token / 参数", 17, 500)
cs = np.logspace(20, 26, 60)
ratio = [(C / (6 * G * (C / 6) ** (b / (a + b)))) / (G * (C / 6) ** (b / (a + b))) for C in cs]
S.raw('<path d="M' + "L".join(f"{QX(c):.1f} {QY(r):.1f}" for c, r in zip(cs, ratio)) + f'" fill="none" stroke="{svgkit.C["blue"][2]}" stroke-width="2.6"/>')
S.line(qx0, QY(20), qx0 + qw, QY(20), FORCE, 2.2, "7 5")
S.text(qx0 + qw - 4, QY(20) - 8, "20 token/参数", 16, 600, "end", FORCE)
r24 = (1e24 / (6 * opt[1e24])) / opt[1e24]
S.raw(f'<circle cx="{QX(1e24):.1f}" cy="{QY(r24):.1f}" r="5.5" fill="{svgkit.C["blue"][2]}"/>')
S.text(QX(1e24) - 8, QY(r24) - 12, f"{r24:.0f}", 16, 700, "end", svgkit.C["blue"][3])
S.text(qx0 + 8, QY(rmax) + 24, "公式：随算力上升（指数 0.45/0.55）", 16, 500, fill=svgkit.C["blue"][3])

# ---- worked example box
No, Nr = opt[1e24], rule[1e24]
lo, lr = L(No, 1e24 / (6 * No)), L(Nr, 20 * Nr)
bx, by = 640, 500
S.text(bx, by, f"例：C = {pow10(24)} FLOPs", 18, 700)
S.text(bx, by + 28, f"公式最优：{No/1e9:.0f}B 参数、{1e24/(6*No)/1e12:.1f}T token", 17, 500, fill=svgkit.C["blue"][3])
S.text(bx, by + 54, f"20 法则：{Nr/1e9:.0f}B 参数、{20*Nr/1e12:.1f}T token", 17, 500, fill=FORCE)
S.text(bx, by + 80, f"损失只差 {100*(lr-lo)/lo:.1f}%：曲线底部很平", 17, 500)
S.text(bx, by + 106, "→ 两组数不能同时成立", 17, 700, fill=FORCE)
S.foot("计算所得，非实验数据。E、A、B 取自 Chinchilla 论文方法 3；20 token/参数来自其方法 1、2。", H - 36)
S.foot("2024 年 Epoch AI 的复现指出方法 3 的已发表拟合与另两种方法不一致；实践中普遍采用约 20 token/参数。")

if __name__ == "__main__":
    for C in Cs:
        print(f"C={C:.0e} N*={opt[C]/1e9:.1f}B ratio={(C/(6*opt[C]))/opt[C]:.1f}")
    save(S, os.path.join(os.path.dirname(os.path.abspath(__file__)), "f2_4_chinchilla.svg"))
