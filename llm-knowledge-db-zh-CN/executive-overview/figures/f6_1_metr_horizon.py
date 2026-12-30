"""图 6-1 METR 时间跨度：50% 与 80% 之差，以及"翻倍"意味着什么。
Left: P(success | t) = σ(α − β·ln t), t = skilled-human task time in hours, β illustrative (0.9; a steeper 2.0 for
comparison), α = β·ln h50 so that h50 = 40 h (GPT-6 Astra, METR TH2, 2026-11-20). Then h80 = h50 · 4^(−1/β).
Right: h(t) = 40 h · 2^(months / d) for d = 3.6 months (TH2 trend, 95% CI 2.08–4.94) and d = 7 months
(2019–2025 trend), 12 months forward; the start point's 95% CI is 13–2,645 h. All values from the knowledge base
(llm-knowledge-db/05_alignment_and_safety/05_evaluation_and_benchmarks.md). Extrapolation, not a forecast."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from zh import *

H50, CI = 40.0, (13.0, 2645.0)
BETA, BETA_STEEP = 0.9, 2.0                       # illustrative slopes
D_FAST, D_FAST_CI, D_SLOW = 3.6, (2.08, 4.94), 7.0
sig = lambda x: 1 / (1 + math.exp(-x))
P = lambda t, b: sig(b * math.log(H50) - b * math.log(t))      # α = β ln h50
h_at = lambda p, b: H50 * math.exp(-math.log(p / (1 - p)) / b)  # task length with success p
h80, h80s = h_at(0.8, BETA), h_at(0.8, BETA_STEEP)
grow = lambda m, d: H50 * 2 ** (m / d)
WEEK, MONTH, YEAR = 40, 167, 2000                 # working hours

W, H = 1000, 730
S = ZSvg(W, H, "f62", "METR 时间跨度：50% 与 80% 之差，以及翻倍意味着什么",
         "左：智能体成功率随人类任务耗时下降的逻辑曲线，50% 跨度 40 小时，80% 跨度约 8.6 小时。右：从 40 小时出发按 3.6 个月和 7 个月翻倍外推 12 个月，并画出起点 13 到 2645 小时的置信区间。")
S.heading("METR 时间跨度：50% 与 80% 差多远？\"翻倍\"意味着什么？",
          "左：成功率随任务长度下降，读出 50%、80% 两个跨度（斜率为示意）。右：从 2026-11 的 40 小时向后外推一年。")

# ---- left: logistic curve
lx0, ly0, lw, lh = 86, 130, 410, 330
tmin, tmax = 1 / 60, 600.0          # plot runs past 1 work-month so labels fit inside
LX = lambda t: lx0 + lw * (math.log10(t) - math.log10(tmin)) / (math.log10(tmax) - math.log10(tmin))
LY = lambda p: ly0 + lh * (1 - p)
S.text(28, ly0 - 26, "① 成功率 vs 熟练人类完成任务所需时间", 19, 700)
S.rect(lx0, ly0, lw, lh, "#FBFCFD", "#CBD2D9", 1, 0)
for p in (0, .2, .5, .8, 1):
    S.line(lx0, LY(p), lx0 + lw, LY(p), "#E3E7EB", 1)
    S.text(lx0 - 10, LY(p) + 5, f"{p*100:.0f}%", 16, 400, "end", SOFT)
ticks = [(1 / 60, "1 分钟", ""), (1, "1 小时", ""), (8, "8 h", "工作日"), (WEEK, "40 h", "工作周"), (MONTH, "167 h", "工作月")]
for t, a, b in ticks:
    S.line(LX(t), ly0, LX(t), ly0 + lh, "#E3E7EB", 1)
    S.text(LX(t), ly0 + lh + 22, a, 16, 400, "middle", SOFT)
    if b:
        S.text(LX(t), ly0 + lh + 42, b, 16, 400, "middle", SOFT)
S.text(lx0 + lw / 2, ly0 + lh + 70, "任务长度 t（对数刻度，按工作时间）", 17, 500, "middle")
ts = np.logspace(math.log10(tmin), math.log10(tmax), 200)
for b, col, w, dash in ((BETA_STEEP, C["idle"][2], 2, "6 4"), (BETA, C["weights"][2], 3, None)):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    S.raw('<path d="M' + "L".join(f"{LX(t):.1f} {LY(P(t, b)):.1f}" for t in ts) + f'" fill="none" stroke="{col}" stroke-width="{w}"{d}/>')
# h50 and h80 drop lines
for t, p, lab, col in ((H50, .5, f"h50 = {H50:.0f} h", C["weights"][3]), (h80, .8, f"h80 ≈ {h80:.1f} h", C["weights"][3])):
    S.line(lx0, LY(p), LX(t), LY(p), col, 1.3, "4 4")
    S.line(LX(t), LY(p), LX(t), ly0 + lh, col, 1.3, "4 4")
    S.raw(f'<circle cx="{LX(t):.1f}" cy="{LY(p):.1f}" r="5.5" fill="{col}" stroke="#fff" stroke-width="1.5"/>')
S.text(LX(H50) + 10, LY(.5) - 10, f"h50 = {H50:.0f} h", 17, 700, fill=C["weights"][3], halo=True)
S.text(LX(h80) - 10, LY(.8) + 24, f"h80 ≈ {h80:.1f} h", 17, 700, "end", C["weights"][3], halo=True)
S.raw(f'<circle cx="{LX(h80s):.1f}" cy="{LY(.8):.1f}" r="4.5" fill="#fff" stroke="{C["idle"][2]}" stroke-width="2"/>')
S.text(LX(h80s) + 10, LY(.8) - 12, f"{h80s:.0f} h", 16, 600, fill=C["idle"][3], halo=True)
S.text(lx0 + 12, LY(.2) + 28, f"实线 β = {BETA}：h80 短 {H50/h80:.1f} 倍", 16, 600, fill=C["weights"][3], halo=True)
S.text(lx0 + 12, LY(.2) + 52, f"虚线 β = {BETA_STEEP:g}（更陡）：只短 {H50/h80s:.0f} 倍", 16, 500, fill=C["idle"][3], halo=True)
S.text(28, ly0 + lh + 104, "h80 = h50 · 4^(−1/β)：曲线越平，两者差得越多。", 17, 600)
S.text(28, ly0 + lh + 134, "本图写法：P = σ(β·(ln h50 − ln t))，β > 0，", 16, 400, fill=SOFT)
S.text(28, ly0 + lh + 158, "即 σ(α − β ln t)，α = β ln h50。", 16, 400, fill=SOFT)

# ---- right: extrapolation
rx0, ry0, rw, rh = 600, 130, 340, 330
mmax, hmin, hmax = 12, 10, 4000
RX = lambda m: rx0 + 22 + (rw - 34) * m / mmax          # month 0 sits inside the frame
RY = lambda h: ry0 + rh * (1 - (math.log10(h) - math.log10(hmin)) / (math.log10(hmax) - math.log10(hmin)))
S.text(540, ry0 - 26, "② 若趋势延续：50% 跨度一年后多长", 19, 700)
S.rect(rx0, ry0, rw, rh, "#FBFCFD", "#CBD2D9", 1, 0)
for h in (10, 100, 1000):
    S.line(rx0, RY(h), rx0 + rw, RY(h), "#E3E7EB", 1)
    S.text(rx0 - 10, RY(h) + 5, f"{h:,} h", 16, 400, "end", SOFT)
for h, lab in ((WEEK, "1 周"), (MONTH, "1 月"), (YEAR, "1 年")):
    S.line(rx0, RY(h), rx0 + rw, RY(h), C["idle"][1], 1, "2 4")
    S.text(rx0 + rw + 8, RY(h) + 5, lab, 16, 400, fill=SOFT)
for m, lab in ((0, "2026-11"), (6, "2027-05"), (12, "2027-11")):
    S.text(RX(m), ry0 + rh + 22, lab, 16, 400, "middle", SOFT)
S.text(rx0 + rw / 2, ry0 + rh + 48, "距 2026-11 的月数（0–12）", 17, 500, "middle")
ms = np.linspace(0, mmax, 49)
band = [(RX(m), RY(grow(m, D_FAST_CI[0]))) for m in ms] + [(RX(m), RY(grow(m, D_FAST_CI[1]))) for m in ms[::-1]]
S.raw('<path d="M' + "L".join(f"{x:.1f} {y:.1f}" for x, y in band) + f'Z" fill="{C["weights"][0]}" fill-opacity=".45" stroke="none"/>')
for d, dash, w in ((D_SLOW, "7 5", 2.4), (D_FAST, None, 3)):
    dd = f' stroke-dasharray="{dash}"' if dash else ""
    S.raw('<path d="M' + "L".join(f"{RX(m):.1f} {RY(grow(m, d)):.1f}" for m in ms) + f'" fill="none" stroke="{C["weights"][2]}" stroke-width="{w}"{dd}/>')
    S.raw(f'<circle cx="{RX(mmax):.1f}" cy="{RY(grow(mmax, d)):.1f}" r="4.5" fill="{C["weights"][2]}"/>')
# CI at the start
cx = RX(0)
S.rect(cx - 7, RY(CI[1]), 14, RY(CI[0]) - RY(CI[1]), mix(FORCE, "#ffffff", .8), FORCE, 1.4, 3)
S.raw(f'<circle cx="{cx:.1f}" cy="{RY(H50):.1f}" r="5.5" fill="{C["weights"][2]}" stroke="#fff" stroke-width="1.5"/>')
S.text(cx + 14, RY(CI[1]) + 14, f"起点 95% CI：{CI[0]:.0f}–{CI[1]:,.0f} h", 16, 700, fill=FORCE, halo=True)
S.text(cx + 14, RY(CI[0]) + 2, f"{CI[0]:.0f} h", 16, 600, fill=FORCE, halo=True)
S.text(cx + 14, RY(H50) + 22, f"{H50:.0f} h（GPT-6 Astra）", 16, 600, fill=C["weights"][3], halo=True)
# end labels
f12, s12 = grow(mmax, D_FAST), grow(mmax, D_SLOW)
S.text(RX(mmax) - 8, RY(f12) - 12, f"每 {D_FAST} 月翻倍：{f12:.0f} h", 16, 700, "end", C["weights"][3], halo=True)
S.text(RX(mmax) - 4, RY(s12) + 40, f"每 {D_SLOW:g} 月翻倍：{s12:.0f} h", 16, 600, "end", C["weights"][3], halo=True)
ty = ry0 + rh + 82
S.text(540, ty, f"一年后：{f12:.0f} h ≈ {f12/WEEK:.0f} 个工作周（每 {D_FAST} 月翻倍）", 16, 600)
S.text(540, ty + 24, f"　　或 {s12:.0f} h ≈ {s12/WEEK:.1f} 个工作周（每 {D_SLOW:g} 月翻倍）", 16, 600)
S.text(540, ty + 48, f"浅蓝带：倍增时间 95% CI {D_FAST_CI[0]}–{D_FAST_CI[1]} 月", 16, 400, fill=SOFT)
S.text(540, ty + 76, "外推而非预测：起点的不确定范围", 17, 700, fill=FORCE)
S.text(540, ty + 100, f"（{CI[1]/CI[0]:.0f} 倍）比一年的增幅（{f12/H50:.0f} 倍）还宽。", 17, 700, fill=FORCE)
S.foot("β 为示意值；h50、置信区间与倍增时间来自 METR TH2（2026-11-20）与 2019–2025 趋势（Kwa et al. 2025，arXiv:2503.14499）。", H - 40)
S.foot("任务长度按熟练人类的工作时间计：1 周 = 40 h，1 月 ≈ 167 h，1 年 ≈ 2,000 h（右图灰色点线）。")

if __name__ == "__main__":
    print(f"h80(beta={BETA}) = {h80:.2f} h  ratio {H50/h80:.2f};  h80(beta={BETA_STEEP}) = {h80s:.2f} h")
    for d in (D_FAST, *D_FAST_CI, D_SLOW):
        print(f"doubling {d} mo: 12 months -> {grow(12, d):.1f} h ({grow(12, d)/WEEK:.1f} work weeks)")
    save(S, os.path.join(os.path.dirname(os.path.abspath(__file__)), "f6_1_metr_horizon.svg"))
