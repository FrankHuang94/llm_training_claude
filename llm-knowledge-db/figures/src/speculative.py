"""Speculative decoding: how many tokens does one verification pass gain?
Model: each drafted token is accepted independently with probability α (i.i.d. simplification of
min(1, p/q) acceptance). A round drafts γ tokens; the target accepts the prefix up to the first rejection and
then adds one token of its own (the corrected token on a rejection, a bonus token if all γ pass).
Expected tokens per target pass E = (1 - α^(γ+1)) / (1 - α)   (Leviathan et al. 2023, arXiv:2211.17192).
Top panel: one seeded draw (numpy default_rng(6)) of 6 rounds at γ = 4, α = 0.8 (illustrative).
Bottom panel: E vs γ against the common shortcut α·γ."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

ALPHA, GAMMA, ROUNDS, SEED = 0.8, 4, 6, 6
E = lambda a, g: (1 - a ** (g + 1)) / (1 - a)

rng = np.random.default_rng(SEED)
rounds = []
for _ in range(ROUNDS):
    u = rng.random(GAMMA)
    k = 0
    while k < GAMMA and u[k] < ALPHA:
        k += 1
    rounds.append(k)                      # accepted drafted tokens this round
N = sum(k + 1 for k in rounds)            # output tokens after ROUNDS target passes

W, H = 1000, 922
S = Fig(W, H, "spec", tr("投机解码：一次验证平均能前进几个 token", "Speculative decoding: tokens gained per verification pass"),
        tr("上：产出同样多的 token，普通解码每次目标前向只得 1 个，投机解码每次验证 4 个草稿并收下被接受的前缀再补 1 个。下：每次前向期望产出的 token 数随草稿长度增长而饱和，与接受率乘草稿长度的直线不同。",
           "Top: for the same number of tokens, normal decoding needs one target pass each, while speculative decoding verifies 4 drafted tokens per pass, keeps the accepted prefix and adds one of its own. Bottom: expected tokens per pass saturate as the draft gets longer, unlike the straight line acceptance rate times draft length."))
S.heading(tr("投机解码：目标模型每前向一次，平均前进几个 token？", "Speculative decoding: how many tokens per target pass?"),
          tr("草稿模型先猜 γ 个 token，目标模型一次前向全部验证：收下第一个错误之前的部分，再补上自己的 1 个。",
             "A draft model guesses γ tokens; one target pass checks them all, keeps those before the first miss and adds one."))

# ---- panel 1: timelines (x = target forward passes)
S.text(28, 116, tr(f"① 产出同样 {N} 个 token，要几次目标模型前向？（γ = {GAMMA}，α = {ALPHA}，一次随机抽样）", f"① How many target passes for {N} tokens? (γ = {GAMMA}, α = {ALPHA}, one random draw)"), 20, 700)
x0, pitch, cw = 136, 41.5, 35
draft, target, idle = C["weights"], C["teacher"], C["idle"]
disc = S.hatch("idle", gap=6, bg=idle[0])
# normal decoding
ny = 140
S.text(28, ny + 19, tr("普通解码", "normal"), 19, 700)
for i in range(N):
    S.rect(x0 + i * pitch, ny, cw, 26, target[1], stroke=target[2], sw=1, rx=3)
S.text(x0 + N * pitch - (pitch - cw), ny + 50, tr(f"{N} 次前向 → {N} 个 token", f"{N} passes → {N} tokens"), 17, 700, "end", target[3])
# speculative decoding
sy, ch, cg = 210, 22, 3
S.text(28, sy + 20, tr("投机解码", "speculative"), tr(19, 17), 700)
S.text(28, sy + 44, tr("每列 = 1 次", "one column ="), 16, 400, fill=SOFT)
S.text(28, sy + 64, tr("目标前向", "one pass"), 16, 400, fill=SOFT)
for r, k in enumerate(rounds):
    cx = x0 + r * pitch
    for d in range(GAMMA):
        yy = sy + d * (ch + cg)
        if d < k:
            S.rect(cx, yy, cw, ch, draft[1], stroke=draft[2], sw=1, rx=3)
            S.text(cx + cw / 2, yy + 17, "✓", 16, 700, "middle", "#fff")
        elif d == k:
            S.rect(cx, yy, cw, ch, FORCE, stroke="#8E1520", sw=1, rx=3)
            S.text(cx + cw / 2, yy + 17, "✗", 16, 700, "middle", "#fff")
        else:
            S.rect(cx, yy, cw, ch, disc, stroke=idle[2], sw=0.8, rx=3)
    ty = sy + GAMMA * (ch + cg) + 5
    S.rect(cx, ty, cw, ch + 2, target[1], stroke=target[2], sw=1.2, rx=3)
    S.text(cx + cw / 2, ty + 18, "+1", 16, 700, "middle", "#fff")
    S.text(cx + cw / 2, ty + ch + 26, f"+{k+1}", 17, 700, "middle")
end_x = x0 + ROUNDS * pitch - (pitch - cw)
# legend + result to the right of the speculative columns
lx, ly = end_x + 34, sy + 8
leg = [(draft[1], draft[2], "✓", tr("草稿 token，被接受", "drafted token, accepted")), (FORCE, "#8E1520", "✗", tr("第一个被拒的草稿 token", "first rejected draft")),
       (disc, idle[2], "", tr("其后的草稿：直接丢弃", "drafts after it: thrown away")),
       (target[1], target[2], "+1", tr("目标模型自己的 1 个 token（拒绝处的修正，或全部接受时的奖励）", "the target's own token (the correction, or a bonus if all pass)"))]
for i, (fill, st, mark, lab) in enumerate(leg):
    yy = ly + i * 27
    S.rect(lx, yy - 15, 22, 20, fill, stroke=st, sw=1, rx=3)
    S.text(lx + 34, yy, lab, 16, 400)
S.text(lx, ly + 4 * 27 + 12, tr(f"{ROUNDS} 次前向 → {N} 个 token：平均 {N/ROUNDS:.2f} 个/次（期望 E = {E(ALPHA, GAMMA):.2f}）", f"{ROUNDS} passes → {N} tokens: {N/ROUNDS:.2f} per pass (expected E = {E(ALPHA, GAMMA):.2f})"),
       17, 700, fill=target[3])
# shared time axis
ay = sy + GAMMA * (ch + cg) + ch + 52
S.line(x0, ay, x0 + N * pitch, ay, INK, 1.2)
for i in range(0, N + 1, 5):
    S.line(x0 + i * pitch - (3 if i else 0), ay, x0 + i * pitch - (3 if i else 0), ay + 6, INK, 1.2)
    S.text(x0 + i * pitch - (3 if i else 0), ay + 24, str(i), 16, 400, "middle", SOFT)
S.text(x0 + N * pitch, ay - 8, tr("目标模型前向次数 →", "target passes →"), 16, 500, "end", SOFT)

# ---- panel 2: E vs gamma
p2 = ay + 52
S.line(0, p2 - 22, W, p2 - 22, "#CBD2D9", 1.5)
S.text(28, p2 + 10, tr("② 草稿越长越好吗？每次前向期望产出 E 个 token，很快就饱和", "② Are longer drafts better? Expected tokens per pass, E, soon saturate"), 20, 700)
cx0, cy0, cw2, ch2 = 92, p2 + 62, 480, 300
gmax, emax = 10, 10
X = lambda g: cx0 + cw2 * g / gmax
Y = lambda e: cy0 + ch2 * (1 - e / emax)
S.rect(cx0, cy0, cw2, ch2, "#FBFCFD", "#CBD2D9", 1, 0)
for e in range(0, emax + 1, 2):
    S.line(cx0, Y(e), cx0 + cw2, Y(e), "#E3E7EB", 1)
    S.text(cx0 - 10, Y(e) + 5, str(e), 16, 400, "end", SOFT)
for g in range(0, gmax + 1, 2):
    S.text(X(g), cy0 + ch2 + 22, str(g), 16, 400, "middle", SOFT)
S.text(cx0 + cw2 / 2, cy0 + ch2 + 46, tr("草稿长度 γ", "draft length γ"), 17, 500, "middle")
S.text(28, cy0 - 14, tr("每次前向产出的 token", "tokens per pass"), 16, 500)
B = C["weights"]
hues = {0.6: mix(B[1], "#ffffff", .3), 0.8: B[1], 0.9: B[2]}
gs = np.arange(1, gmax + 1)
for a, col in hues.items():
    # asymptote 1/(1-α)
    lim = 1 / (1 - a)
    if lim < emax:
        S.line(cx0, Y(lim), cx0 + cw2, Y(lim), col, 1.1, "2 4")
    # heuristic α·γ (dashed) and true E (solid)
    hv = [(g, a * g) for g in np.linspace(0, gmax, 41) if a * g <= emax]
    S.raw('<path d="M' + "L".join(f"{X(g):.1f} {Y(v):.1f}" for g, v in hv) + f'" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="7 5"/>')
    S.raw('<path d="M' + "L".join(f"{X(g):.1f} {Y(E(a, g)):.1f}" for g in gs) + f'" fill="none" stroke="{col}" stroke-width="2.8"/>')
    for g in gs:
        S.raw(f'<circle cx="{X(g):.1f}" cy="{Y(E(a, g)):.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="1"/>')
    S.text(cx0 + cw2 + 10, Y(E(a, gmax)) + 6, f"α = {a}", 17, 700, fill=col if a != 0.6 else B[1])
S.text(cx0 + cw2 - 8, Y(1 / (1 - 0.6)) - 8, tr("上限 2.5", "limit 2.5"), 16, 500, "end", SOFT)
S.text(cx0 + 10, Y(1 / (1 - 0.8)) - 8, tr("上限 1/(1−α) = 5", "limit 1/(1−α) = 5"), 16, 500, "start", SOFT)
# the gap at α=0.6, γ=8
g8, a6 = 8, 0.6
S.line(X(g8), Y(E(a6, g8)) - 7, X(g8), Y(a6 * g8) + 7, FORCE, 1.8)
for v in (E(a6, g8), a6 * g8):
    S.raw(f'<circle cx="{X(g8):.1f}" cy="{Y(v):.1f}" r="7" fill="none" stroke="{FORCE}" stroke-width="2.2"/>')
S.text(X(g8) + 10, (Y(E(a6, g8)) + Y(a6 * g8)) / 2 + 2, tr(f"高估 {a6*g8/E(a6, g8):.1f} 倍", f"{a6*g8/E(a6, g8):.1f}× too high"), 16, 700, fill=FORCE, halo=True)
# key
kx, ky = 690, cy0 + 14
S.line(kx, ky - 5, kx + 34, ky - 5, B[1], 2.8)
S.text(kx + 44, ky, tr("实际：E = (1−α^(γ+1))/(1−α)", "true: E = (1−α^(γ+1))/(1−α)"), 16, 500)
S.line(kx, ky + 23, kx + 34, ky + 23, B[1], 2, "7 5")
S.text(kx + 44, ky + 28, tr("误算：接受率 × 草稿长度 = α·γ", "wrong shortcut: α·γ"), 16, 500)
S.line(kx, ky + 51, kx + 34, ky + 51, B[1], 1.1, "2 4")
S.text(kx + 44, ky + 56, tr("上限：γ 再长也到不了", "limit, never reached"), 16, 500)
# worked numbers
wy = ky + 104
for i, (a, g) in enumerate(((0.8, 4), (0.6, 8), (0.9, 10))):
    S.text(kx, wy + i * 52, tr(f"α = {a}，γ = {g}：", f"α = {a}, γ = {g}:"), 17, 700)
    S.text(kx, wy + i * 52 + 24, tr(f"E = {E(a, g):.2f}，α·γ = {a*g:.1f}", f"E = {E(a, g):.2f}, α·γ = {a*g:.1f}"), 17, 500,
           fill=FORCE if a * g / E(a, g) > 1.5 else INK)
S.text(kx, wy + 166, tr("第 k 个草稿要连过 k 关（概率 α^k），", "Draft k only counts if the first k all"), 16, 500, fill=SOFT)
S.text(kx, wy + 190, tr("所以越往后贡献越小。", "pass (α^k), so later ones add less."), 16, 500, fill=SOFT)
S.foot(tr("i.i.d. 接受是简化；上图为一次随机抽样（种子 6）。墙钟加速还要除以草稿开销：E ÷ (γc + 1)，c = 草稿与目标单次前向耗时之比。",
          "Independent acceptance is a simplification; top: one draw (seed 6). Wall-clock speedup = E ÷ (γc + 1), c = draft/target pass time."), H - 40)
S.foot(tr("公式：Leviathan et al. 2023（arXiv:2211.17192）。α = 0.6 / 0.8 / 0.9 为示意取值。", "Formula: Leviathan et al. 2023 (arXiv:2211.17192). α = 0.6, 0.8 and 0.9 are illustrative values."))

if __name__ == "__main__":
    print("rounds (accepted per pass):", rounds, "-> tokens", N, "in", ROUNDS, "passes =", round(N / ROUNDS, 3))
    for a in (0.6, 0.8, 0.9):
        print(f"alpha={a}: " + "  ".join(f"g{g}:{E(a, g):.2f}/{a*g:.1f}" for g in gs), f" limit {1/(1-a):.1f}")
    save(S, "speculative")
