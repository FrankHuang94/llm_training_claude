"""METR time horizons: the gap between 50% and 80% success, and what "doubling" means.
All data are METR's, from the figures of its Q4 2026 capability update (metr.org, 2026-11-20), pooled TH1.1 + TH2 suite:
  Left: the published logistic fit for GPT-6 Astra, logit P = 5.0203 - 0.6445 ln(t in minutes), t = time a skilled human
  needs. Setting P = 0.5 and 0.8 gives h50 = 40.3 h and h80 = 4.7 h; in general h80 = h50 * 4^(-1/slope). The same formula
  reproduces the 80% horizons METR lists for its two sub-suites. The steeper curve (slope 2) is illustrative; METR's fits
  on MirrorCode, a set of similar tasks, have slopes of 1.4 to 2.9.
  Right: 50% horizon by release date for 15 models with 95% intervals, METR's trend through the frontier models
  (8.09 min on 2024-05-13 to 1,643 min on 2026-09-03, doubling every 3.61 months, 95% CI 2.08-4.94), continued for
  12 months. The 7-month doubling is the 2019-2025 trend (Kwa et al. 2025, arXiv:2503.14499). An extrapolation, not a forecast."""
import math, os, sys
from datetime import date, timedelta
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

INTERCEPT, SLOPE, STEEP = 5.0203, 0.6445, 2.0
MODELS = [  # name, release date, on the frontier, h50 and 95% interval in minutes
    ("GPT-4o", "2024-05-13", 1, 7.1124, 3.8181, 13.529), ("o1", "2024-12-05", 1, 35.2501, 15.6642, 66.0704),
    ("GPT-5", "2025-08-07", 1, 180.559, 97.8775, 334.456), ("Claude Opus 4.5", "2025-11-24", 1, 275.373, 144.68, 510.983),
    ("Claude Opus 4.6", "2026-02-05", 1, 384.048, 193.378, 729.588), ("GPT-5.4", "2026-03-05", 0, 356.668, 199.457, 592.046),
    ("Claude Opus 4.7", "2026-04-16", 1, 502.97, 257.936, 937.606), ("GPT-5.5", "2026-04-23", 1, 664.343, 365.901, 1116.4),
    ("Claude Opus 4.8", "2026-05-28", 1, 710.613, 366.906, 1268.14), ("Claude Fable 5", "2026-06-09", 1, 934.74, 534.843, 1939.3),
    ("GPT-5.6 Sol", "2026-07-09", 0, 716.592, 393.39, 1239.23), ("Claude Opus 5", "2026-07-24", 1, 1194.81, 566.788, 5174.83),
    ("Claude Fable 5.1", "2026-09-01", 1, 1812.89, 718.743, 18464.1), ("GPT-6 Astra", "2026-09-03", 1, 2416.33, 791.513, 158701.0),
    ("Claude Opus 5.5", "2026-09-22", 0, 2337.38, 714.87, 75176.6)]
TREND = (date(2024, 5, 13), 8.0897, date(2026, 9, 3), 1643.2)
D, D_CI, D_OLD = 3.6128, (2.0827, 4.9351), 7.0            # doubling time in months
LONGEST = 200                                              # hours, longest task in the pooled suite
WEEK, WMONTH = 40, 167                                     # working hours

sig = lambda x: 1 / (1 + math.exp(-x))
P = lambda h: sig(INTERCEPT - SLOPE * math.log(60 * h))
h50 = math.exp(INTERCEPT / SLOPE) / 60
h_at = lambda p, b: h50 * math.exp(-math.log(p / (1 - p)) / b)
h80, h80s = h_at(.8, SLOPE), h_at(.8, STEEP)
astra = next(m for m in MODELS if m[0] == "GPT-6 Astra")
ci = (astra[4] / 60, astra[5] / 60)
assert abs(h50 - astra[3] / 60) < .05                      # the fit and the data table agree
end = TREND[3] / 60
after = lambda months, d: end * 2 ** (months / d)
months_to_longest = D * math.log2(LONGEST / end)

W, H = 1000, 764
S = Fig(W, H, "met", tr("METR 时间跨度：50% 与 80% 之差，以及翻倍意味着什么", "METR time horizons: 50% vs 80%, and what doubling means"),
        tr("左：METR 为 GPT-6 Astra 拟合的逻辑曲线，50% 跨度 40 小时，80% 跨度约 4.7 小时。右：15 个模型的 50% 跨度与 95% 置信区间随发布日期的变化，METR 的 3.6 个月倍增趋势线，以及向后外推一年。",
           "Left: METR's logistic fit for GPT-6 Astra; the 50% horizon is 40 hours, the 80% horizon about 4.7 hours. Right: 50% horizons of 15 models with 95% intervals by release date, METR's trend line with a 3.6-month doubling time, and its continuation for one year."))
S.heading(tr("METR 时间跨度：50% 与 80% 差多远？“翻倍”意味着什么？", "METR time horizons: 50% vs 80%, and what “doubling” means"),
          tr("左：成功率随任务长度下降，读出 50%、80% 两个跨度。右：15 个模型的 50% 跨度，按 METR 的趋势线向后外推一年。",
             "Left: success falls as tasks get longer. Right: 15 models, METR's trend line, and the same line one year on."))
BLUE, GRAY = C["weights"], C["idle"]

# ---- left: logistic curve
lx0, ly0, lw, lh = 86, 130, 400, 330
tmin, tmax = 1 / 60, 600.0          # plot runs past 1 work-month so labels fit inside
LX = lambda t: lx0 + lw * (math.log10(t) - math.log10(tmin)) / (math.log10(tmax) - math.log10(tmin))
LY = lambda p: ly0 + lh * (1 - p)
S.text(28, ly0 - 26, tr("① GPT-6 Astra：成功率 vs 任务长度（METR 的拟合）", "① GPT-6 Astra: success vs task length"), 19, 700)
S.rect(lx0, ly0, lw, lh, "#FBFCFD", "#CBD2D9", 1, 0)
for p in (0, .2, .5, .8, 1):
    S.line(lx0, LY(p), lx0 + lw, LY(p), "#E3E7EB", 1)
    S.text(lx0 - 10, LY(p) + 5, f"{p*100:.0f}%", 16, 400, "end", SOFT)
for t, a, b in ((1 / 60, tr("1 分钟", "1 min"), ""), (1, tr("1 小时", "1 h"), ""), (8, "8 h", tr("工作日", "workday")),
                (WEEK, "40 h", tr("工作周", "week")), (WMONTH, "167 h", tr("工作月", "month"))):
    S.line(LX(t), ly0, LX(t), ly0 + lh, "#E3E7EB", 1)
    S.text(LX(t), ly0 + lh + 22, a, 16, 400, "middle", SOFT)
    if b:
        S.text(LX(t), ly0 + lh + 42, b, 16, 400, "middle", SOFT)
S.text(lx0 + lw / 2, ly0 + lh + 70, tr("熟练人类完成任务所需的工作时间 t（对数刻度）", "working time t a skilled human needs (log scale)"), 17, 500, "middle")
ts = np.logspace(math.log10(tmin), math.log10(tmax), 200)
S.curve([(LX(t), LY(sig(STEEP * math.log(h50 / t)))) for t in ts], GRAY[2], 2, "6 4")
S.curve([(LX(t), LY(P(t))) for t in ts], BLUE[2], 3)
for t, p in ((h50, .5), (h80, .8)):          # drop lines for h50 and h80
    S.line(lx0, LY(p), LX(t), LY(p), BLUE[3], 1.3, "4 4")
    S.line(LX(t), LY(p), LX(t), ly0 + lh, BLUE[3], 1.3, "4 4")
    S.dot(LX(t), LY(p), 5.5, BLUE[3])
S.text(LX(h50) + 10, LY(.5) - 10, f"h50 = {h50:.0f} h", 17, 700, fill=BLUE[3], halo=True)
S.text(LX(h80) - 10, LY(.8) + 24, f"h80 ≈ {h80:.1f} h", 17, 700, "end", BLUE[3], halo=True)
S.dot(LX(h80s), LY(.8), 4.5, "#fff", GRAY[2], 2)
S.text(LX(h80s) + 10, LY(.8) - 12, f"{h80s:.0f} h", 16, 600, fill=GRAY[3], halo=True)
S.text(lx0 + 12, LY(.2) + 28, tr(f"实线 β = {SLOPE:.2f}：h80 短 {h50/h80:.1f} 倍", f"solid, β = {SLOPE:.2f}: h80 is {h50/h80:.1f}× shorter"), 16, 700, fill=FORCE, halo=True)
S.text(lx0 + 12, LY(.2) + 52, tr(f"虚线 β = {STEEP:g}（示意）：只短 {h50/h80s:.0f} 倍", f"dashed, β = {STEEP:g} (illustrative): only {h50/h80s:.0f}×"), 16, 500, fill=GRAY[3], halo=True)
yn = ly0 + lh + 104
S.text(28, yn, tr("h80 = h50 · 4^(−1/β)：曲线越平，两者差得越多。", "h80 = h50 · 4^(−1/β): a flatter curve, a wider gap."), 17, 600)
for k, s in enumerate(tr(["P = σ(α − β ln t)，α = β ln h50，β > 0。在任务彼此相似的", "MirrorCode 上，METR 拟合的 β 为 1.4–2.9，差距只有 1.6–2.7 倍。"],
                         ["P = σ(α − β ln t), with α = β ln h50 and β > 0.", "On MirrorCode, a set of similar tasks, METR's fits", "have β = 1.4–2.9 and a gap of only 1.6–2.7×."])):
    S.text(28, yn + 28 + 24 * k, s, 16, 400, fill=SOFT)

# ---- right: measured horizons, trend and extrapolation
rx0, ry0, rw, rh = 584, 130, 346, 330
d0, d1, hmin, hmax = date(2024, 4, 1), date(2027, 10, 1), 5 / 60, 4000
RX = lambda d: rx0 + rw * (d - d0).days / (d1 - d0).days
RY = lambda h: ry0 + rh * (1 - (math.log10(h) - math.log10(hmin)) / (math.log10(hmax) - math.log10(hmin)))
S.text(524, ry0 - 26, tr("② 50% 跨度 vs 模型发布日期", "② 50% horizon vs release date"), 19, 700)
S.rect(rx0, ry0, rw, rh, "#FBFCFD", "#CBD2D9", 1, 0)
for h, lab in ((1 / 6, tr("10 分", "10 min")), (1, "1 h"), (10, "10 h"), (100, "100 h"), (1000, "1,000 h")):
    S.line(rx0, RY(h), rx0 + rw, RY(h), "#E3E7EB", 1)
    S.text(rx0 - 8, RY(h) + 5, lab, 16, 400, "end", SOFT)
for h, lab in ((8, tr("1 天", "day")), (WEEK, tr("1 周", "week")), (WMONTH, tr("1 月", "month"))):
    S.line(rx0, RY(h), rx0 + rw, RY(h), GRAY[1], 1, "2 4")
    S.text(rx0 + rw + 8, RY(h) + 5, lab, 16, 400, fill=SOFT)
for y in (2025, 2026, 2027):
    S.line(RX(date(y, 1, 1)), ry0, RX(date(y, 1, 1)), ry0 + rh, "#E3E7EB", 1)
    S.text(RX(date(y, 1, 1)), ry0 + rh + 22, f"{y}-01", 16, 400, "middle", SOFT)
S.text(rx0 + rw / 2, ry0 + rh + 48, tr("模型发布日期", "model release date"), 17, 500, "middle")
plus = lambda m: TREND[2] + timedelta(days=m * 365.25 / 12)
ms = np.linspace(0, 12, 25)
band = [(RX(plus(m)), RY(after(m, D_CI[0]))) for m in ms] + [(RX(plus(m)), RY(after(m, D_CI[1]))) for m in ms[::-1]]
S.raw('<path d="M' + "L".join(f"{x:.1f} {y:.1f}" for x, y in band) + f'Z" fill="{BLUE[0]}" fill-opacity=".5"/>')
S.line(RX(TREND[0]), RY(TREND[1] / 60), RX(TREND[2]), RY(end), BLUE[2], 2.6)
S.curve([(RX(plus(m)), RY(after(m, D))) for m in ms], BLUE[2], 2.6, "7 5")
S.curve([(RX(plus(m)), RY(after(m, D_OLD))) for m in ms], GRAY[2], 2, "3 4")
for name, rel, front, h, lo, hi in MODELS:
    x = RX(date.fromisoformat(rel))
    if name != "GPT-6 Astra":
        S.line(x, RY(lo / 60), x, RY(min(hi / 60, hmax)), mix(BLUE[1], "#ffffff", .35) if front else GRAY[1], 1.4)
for name, rel, front, h, lo, hi in MODELS:
    if name != "GPT-6 Astra":
        S.dot(RX(date.fromisoformat(rel)), RY(h / 60), 4.2, BLUE[1] if front else "#fff", BLUE[2] if front else GRAY[2], 1.3)
xa = RX(date.fromisoformat(astra[1]))
S.line(xa, RY(ci[0]), xa, RY(ci[1]), FORCE, 4)
S.dot(xa, RY(h50), 5.5, BLUE[2])
S.text(xa - 12, RY(ci[1]) + 12, "GPT-6 Astra", 16, 700, "end", FORCE, halo=True)
S.text(xa - 12, RY(ci[1]) + 33, tr(f"{h50:.0f} h，95% CI {ci[0]:.0f}–{ci[1]:,.0f} h", f"{h50:.0f} h, 95% CI {ci[0]:.0f}–{ci[1]:,.0f} h"), 16, 600, "end", FORCE, halo=True)
S.text(RX(date(2024, 5, 10)), RY(36), tr(f"趋势：每 {D:.1f} 个月翻倍", f"doubles every {D:.1f} months"), 16, 700, "start", BLUE[3], halo=True)
S.text(RX(date(2024, 6, 25)), RY(TREND[1] / 60) + 4, "GPT-4o", 16, 400, "start", SOFT, halo=True)
S.text(RX(date(2025, 8, 7)) - 9, RY(180.559 / 60) - 6, "GPT-5", 16, 400, "end", SOFT, halo=True)
f12, s12 = after(12, D), after(12, D_OLD)
for v, col in ((f12, BLUE[2]), (s12, GRAY[2])):              # end of an extrapolation: a diamond, not a model's dot
    x, y = RX(plus(12)), RY(v)
    S.raw(f'<path d="M{x:.1f} {y-6:.1f}L{x+6:.1f} {y:.1f}L{x:.1f} {y+6:.1f}L{x-6:.1f} {y:.1f}Z" fill="{col}" stroke="#fff" stroke-width="1"/>')

ty = ry0 + rh + 82
S.text(524, ty, tr(f"再过一年：趋势线到 {f12:.0f} h（约 {f12/WEEK:.0f} 个工作周）；", f"One year on, the trend reaches {f12:.0f} h (about {f12/WEEK:.0f} work weeks);"), 16, 600)
S.text(524, ty + 24, tr(f"若回到每 7 月翻倍（灰点线）则约 {s12:.0f} h。", f"at the older 7-month doubling (gray) about {s12:.0f} h."), 16, 500)
S.text(524, ty + 48, tr(f"浅蓝带：倍增时间 95% CI {D_CI[0]:.2f}–{D_CI[1]:.2f} 月。最长任务 {LONGEST} h，", f"Band: 95% CI of the doubling time, {D_CI[0]:.2f}–{D_CI[1]:.2f} months. The"), 16, 400, fill=SOFT)
S.text(524, ty + 72, tr(f"趋势线约 {months_to_longest:.0f} 个月后（{plus(months_to_longest):%Y-%m}）到达，与 METR 所述一致。",
                        f"suite's longest task, {LONGEST} h, is reached in {plus(months_to_longest):%B %Y}."), 16, 400, fill=SOFT)
S.text(524, ty + 102, tr("外推而非预测：最新模型的不确定范围", "Not a forecast: today's uncertainty for one"), 17, 700, fill=FORCE)
S.text(524, ty + 126, tr(f"（约 {round(ci[1]/ci[0], -1):.0f} 倍）比一年的增幅（{2**(12/D):.0f} 倍）还宽。", f"model (~{round(ci[1]/ci[0], -1):.0f}×) exceeds a year of growth ({2**(12/D):.0f}×)."), 17, 700, fill=FORCE)
S.foot(tr("数据：METR 2026 年第四季度更新（2026-11-20，TH1.1 + TH2 合并任务集）的图表数据；7 个月倍增来自 Kwa et al. 2025（arXiv:2503.14499）。",
          "Data: METR's Q4 2026 update (2026-11-20), pooled TH1.1 + TH2 suite. 7-month doubling: Kwa et al. 2025 (arXiv:2503.14499)."), H - 40)
S.foot(tr("实心点为当时的前沿模型，空心点不是；竖线为 95% 置信区间。1 天 = 8 h，1 周 = 40 h，1 月 ≈ 167 h，均为工作时间。",
          "Filled dots: frontier models at release; open dots: not. Vertical lines: 95% intervals. Day, week, month = 8, 40, 167 working hours."))

if __name__ == "__main__":
    print(f"h50 {h50:.2f} h, h80 {h80:.2f} h ({h50/h80:.2f}x); steep: {h80s:.1f} h ({h50/h80s:.1f}x); CI {ci[0]:.1f}-{ci[1]:.0f} ({ci[1]/ci[0]:.0f}x)")
    print(f"trend end {end:.1f} h; +12 mo {f12:.0f} h (CI of doubling: {after(12, D_CI[1]):.0f}-{after(12, D_CI[0]):.0f}), 7-mo {s12:.0f} h; growth/yr {2**(12/D):.1f}x; {LONGEST} h at {plus(months_to_longest)}")
    save(S, "metr_horizon")
