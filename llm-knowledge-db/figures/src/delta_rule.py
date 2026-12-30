"""Additive linear attention vs the gated delta rule: writing twice to the same key.
Both rows are computed with the Gated DeltaNet update (Yang et al. 2024, arXiv:2412.06464, eq. 10):
    S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   read o = S q
    additive linear attention: S_t = S_{t-1} + v_t k_t^T
Top: d_k = d_v = 4, keys = standard basis (orthonormal) so every key owns one column; alpha = beta = 1.
Bottom: d = 16, 200 writes of seeded random unit-norm keys (not orthogonal) and unit-norm values;
recall error of the latest write ||S_t k_t - v_t|| and the Frobenius norm of S_t.
Equilibrium for isotropic unit keys, unit values, alpha = 1:  E||S||_F^2 -> beta*d/(2-beta).
Without key normalization the size varies widely between runs, so the text quotes the median of 2,000 runs."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

# ---------------- model 1: three writes, one read
d4 = 4
E = np.eye(d4)
v1, v2, v1p = np.array([1., 2, 0, 1]), np.array([0., 1, 2, 1]), np.array([2., 0, 1, -1])
writes = [(E[0], v1), (E[1], v2), (E[0], v1p)]


def frames(delta):
    S, out = np.zeros((d4, d4)), []
    for n, (k, v) in enumerate(writes):
        if n == 2:                                       # split the third write into erase, then write
            S = S @ (np.eye(d4) - np.outer(k, k)) if delta else S.copy()
            out.append(S.copy())
            S = S + np.outer(v, k)
        else:
            S = (S @ (np.eye(d4) - np.outer(k, k)) if delta else S) + np.outer(v, k)
        out.append(S.copy())
    return out, S @ E[0]


F_add, o_add = frames(False)
F_del, o_del = frames(True)

# ---------------- model 2: 200 random writes, d = 16
d, T = 16, 200
rng = np.random.default_rng(7)
K = rng.normal(size=(T, d)); K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.normal(size=(T, d)); V /= np.linalg.norm(V, axis=1, keepdims=True)


def run(beta=None, alpha=1.0, keys=K):
    S, err, fro = np.zeros((d, d)), [], []
    for k, v in zip(keys, V):
        S = S + np.outer(v, k) if beta is None else alpha * S @ (np.eye(d) - beta * np.outer(k, k)) + beta * np.outer(v, k)
        err.append(np.linalg.norm(S @ k - v)); fro.append(np.linalg.norm(S))
    return np.array(err), np.array(fro)


R = {"add": run(None), "d1": run(1.0), "d5": run(0.5)}
eq = {b: math.sqrt(b * d / (2 - b)) for b in (1.0, 0.5)}
raw20 = []                                                # keys NOT normalized: ||S||_F after 20 writes, 2,000 runs
for s in range(2000):
    r_, S_ = np.random.default_rng(10_000 + s), np.zeros((d, d))
    for _ in range(20):
        k_, v_ = r_.normal(size=d), r_.normal(size=d)
        S_ = S_ - 0.5 * np.outer(S_ @ k_, k_) + 0.5 * np.outer(v_ / np.linalg.norm(v_), k_)
    raw20.append(np.linalg.norm(S_))
raw20 = float(np.median(raw20))
Sa = np.zeros((d, d)); adv = []                           # adversarial keys, alpha = beta = 1
for t in range(T):
    U, s, Vt = np.linalg.svd(Sa)
    Sa = Sa @ (np.eye(d) - np.outer(Vt[-1], Vt[-1])) + np.outer(U[:, 0], Vt[-1]); adv.append(np.linalg.norm(Sa, 2))

# ---------------- drawing
W, H = 1000, 1000
S = Fig(W, H, "del", tr("加性线性注意力与 delta 规则：同一把钥匙写两次", "Additive linear attention and the delta rule: writing twice to one key"),
        tr("上：4×4 状态矩阵在三次写入后的样子。加性规则把第二次写到同一键下的值叠加上去，读出 v1+v1′；delta 规则先擦掉旧值再写，读出正好是 v1′。下：16 维、200 次随机写入时最近一次写入的召回误差与状态范数。",
           "Top: a 4×4 state matrix after three writes. The additive rule piles the second value for the same key on top of the first and reads back v1+v1′; the delta rule erases the old value first and reads back exactly v1′. Bottom: recall error of the latest write and size of the state over 200 random writes in 16 dimensions."))
S.heading(tr("同一把钥匙写两次：加性线性注意力 vs delta 规则", "Writing twice to the same key: additive rule vs delta rule"),
          tr("状态 S 是一块可写的存储：写 = 把值 v 存到键 k 下，读 = o = S·q。键取正交基，每个键占一列。",
             "S is writable storage: write = store value v under key k, read = o = S·q. Orthonormal keys: one column each."))

GREEN, GRAY = C["cache"], C["idle"]
cs = 30                                     # cell size
fx = [150, 316, 482, 648, 830]              # frame x
rowy = [196, 392]                           # matrix top per row
heads = tr(["① 写 v₁ 到 k₁", "② 写 v₂ 到 k₂", "③a 擦掉旧值", "③b 写 v₁′ 到 k₁", "④ 用 q = k₁ 读"],
           ["① write v₁ to k₁", "② write v₂ to k₂", "③a erase old", "③b write v₁′ to k₁", "④ read q = k₁"])
for x, h in zip(fx, heads):
    S.text(x - 6, 124, h, 17, 700)
S.text((fx[2] + fx[3] + 112) / 2, 148, tr("（③ = 同一把钥匙 k₁ 第二次写入）", "(③ = second write to the same key k₁)"), 16, 400, "middle", fill=SOFT)


def matrix(x, y, M, hi=None, ghost=None):
    for a in range(d4):
        for b in range(d4):
            val = M[a, b]
            col = "#F6F7F9" if val == 0 else mix(GREEN[0], GREEN[1], min(1, abs(val) / 3))
            S.rect(x + b * cs, y + a * cs, cs - 2, cs - 2, col, stroke="#D5DAE0", sw=.8, rx=2)
            S.text(x + b * cs + (cs - 2) / 2, y + a * cs + 20, f"{val:g}".replace("-", "−"), 16, 600 if val else 400, "middle",
                   fill=INK if val else "#A0A8B0")
    for b in range(d4):
        S.text(x + b * cs + (cs - 2) / 2, y - 8, f"k{'₁₂₃₄'[b]}", 16, 400, "middle", fill=SOFT)
    if hi is not None:
        S.rect(x + hi * cs - 3, y - 3, cs + 4, d4 * cs + 4, "none", stroke=INK if not ghost else GRAY[2], sw=2,
               rx=3, extra='stroke-dasharray="5 3"' if ghost else "")


labels = [(tr("加性", "additive"), "S ← S + v·kᵀ"), ("delta", "S ← S(I − k·kᵀ) + v·kᵀ")]
for r, (Fr, o, (nm, fm)) in enumerate(((F_add, o_add, labels[0]), (F_del, o_del, labels[1]))):
    y = rowy[r]
    S.text(28, y + 46, nm, 21, 700)
    S.text(28, y + 70, tr("α = 1，β = 1", "α = 1, β = 1") if r else tr("只累加", "only adds"), 16, 400, fill=SOFT)
    S.text(fx[0] - 6, y + 4 * cs + 30, fm, 17, 500, fill=GREEN[3])
    for n in range(4):
        hi = {0: 0, 1: 1, 2: 0 if r else None, 3: 0}[n]
        matrix(fx[n], y, Fr[n], hi, ghost=(n == 2))
        if n:
            S.path_arrow([(fx[n] - 34, y + 60), (fx[n] - 14, y + 60)], col=MOVE, w=2.5, head=9, px=True)
    if r == 0:
        S.text(fx[2] + 60, y + 4 * cs + 30, tr("没有擦除这一步", "no erase step"), 16, 400, "middle", fill=SOFT)
    else:
        S.text(fx[2] + 60, y + 4 * cs + 30, tr("旧的 v₁ 被清零", "old v₁ set to 0"), 16, 400, "middle", fill=GRAY[3])
    # read: output column vs the value written last
    x = fx[4]
    wrong = not np.allclose(o, v1p)
    for a in range(d4):
        S.rect(x, y + a * cs, cs - 2, cs - 2, "#FDECEC" if wrong else GREEN[0], stroke=FORCE if wrong else GREEN[2], sw=1.2, rx=2)
        S.text(x + (cs - 2) / 2, y + a * cs + 20, f"{o[a]:g}".replace("-", "−"), 16, 700, "middle", fill=FORCE if wrong else INK)
        S.rect(x + 54, y + a * cs, cs - 2, cs - 2, "#F6F7F9", stroke="#D5DAE0", sw=.8, rx=2)
        S.text(x + 54 + (cs - 2) / 2, y + a * cs + 20, f"{v1p[a]:g}".replace("-", "−"), 16, 400, "middle", fill=SOFT)
    S.text(x + 14, y - 8, "o", 16, 600, "middle")
    S.text(x + 68, y - 8, "v₁′", 16, 400, "middle", fill=SOFT)
    S.path_arrow([(fx[4] - 34, y + 60), (fx[4] - 14, y + 60)], col=MOVE, w=2.5, head=9, px=True)
    if wrong:
        S.text(x - 6, y + 4 * cs + 30, tr("✗ 读出 v₁ + v₁′", "✗ got v₁ + v₁′"), 17, 700, fill=FORCE)
    else:
        S.text(x - 6, y + 4 * cs + 30, tr("✓ 正好是 v₁′", "✓ exactly v₁′"), 17, 700, fill=GREEN[3])
S.line(28, 352, W - 28, 352, "#E3E7EB", 1.2)
S.line(0, 568, W, 568, "#CBD2D9", 1.5)

# ---------------- charts
S.text(28, 606, tr(f"换成 d = {d}、{T} 次随机写入（键不正交、均已单位化；值也为单位长度）：",
                   f"Now d = {d} and {T} random writes (unit-length keys, not orthogonal; unit-length values):"), 20, 700)
cy0, ch, cw = 660, 210, 350
panels = [(80, tr("最近一次写入的召回误差 ‖S·k − v‖", "Recall error of the latest write, ‖S·k − v‖"), 0, 5, [0, 1, 2, 3, 4, 5], 0),
          (610, tr("状态大小 ‖S‖（Frobenius 范数）", "Size of the state, ‖S‖ (Frobenius)"), 0, 15, [0, 5, 10, 15], 1)]
cols = {"add": FORCE, "d1": GREEN[2], "d5": C["teacher"][1]}
for x0, title, y0v, y1v, ticks, idx in panels:
    X = lambda t: x0 + cw * (t - 1) / (T - 1)
    Y = lambda v: cy0 + ch * (1 - (v - y0v) / (y1v - y0v))
    S.rect(x0, cy0, cw, ch, "#FBFCFD", "#CBD2D9", 1, 0)
    S.text(x0 - 40, cy0 - 16, title, 17, 600)
    for v in ticks:
        S.line(x0, Y(v), x0 + cw, Y(v), "#E3E7EB", 1)
        S.text(x0 - 8, Y(v) + 5, str(v), 16, 400, "end", SOFT)
    for t in (1, 50, 100, 150, 200):
        S.text(X(t), cy0 + ch + 22, str(t), 16, 400, "middle", SOFT)
    S.text(x0 + cw / 2, cy0 + ch + 46, tr("第 t 次写入", "write number t"), 16, 500, "middle")
    if idx == 1:
        for b in (1.0, 0.5):
            S.line(x0, Y(eq[b]), x0 + cw, Y(eq[b]), cols["d1" if b == 1 else "d5"], 1.4, "6 4")
        S.curve([(X(t), Y(math.sqrt(t))) for t in np.arange(1, T + 1)], FORCE, 1.2, "3 3")
    for key in ("add", "d5", "d1"):
        S.curve([(X(t + 1), Y(min(y1v, v))) for t, v in enumerate(R[key][idx])], cols[key], 2.2)
    if idx == 0:
        S.text(X(8), Y(4.4), tr("加性：误差越积越大", "additive: the error keeps growing"), 16, 700, "start", FORCE, halo=True)
        S.text(x0 + cw + 8, Y(R["d5"][0][150:].mean()) + 2, tr(f"β=0.5：{R['d5'][0][100:].mean():.2f}", f"β=0.5: {R['d5'][0][100:].mean():.2f}"), 16, 600, fill=C["teacher"][3])
        S.text(x0 + cw + 8, Y(0) + 5, tr("β=1：0", "β=1: 0"), 16, 600, fill=GREEN[3])
    else:
        S.text(X(8), Y(13.4), tr(f"加性 ≈ √t，t=200 时 {R['add'][1][-1]:.1f}", f"additive ≈ √t: {R['add'][1][-1]:.1f} at t=200"), 16, 700, "start", FORCE, halo=True)
        S.text(X(196), Y(eq[1.0]) - 12, tr(f"delta β=1：稳定在 ≈{eq[1.0]:.0f} = √d", f"delta β=1: settles at ≈{eq[1.0]:.0f} = √d"), 16, 600, "end", GREEN[3], halo=True)
        S.text(X(196), Y(eq[0.5]) + 24, tr(f"β=0.5：≈{eq[0.5]:.1f}", f"β=0.5: ≈{eq[0.5]:.1f}"), 16, 600, "end", C["teacher"][3], halo=True)

e10 = math.floor(math.log10(raw20))
raw = f"{raw20 / 10**e10:.0f}×{pow10(e10)}"
S.text(28, 950, tr(f"有界的条件：键要 L2 归一化（不归一化时 β=0.5、20 步后 ‖S‖ ≈ {raw}）；α = 1 时，刻意挑选的键仍能让 ‖S‖ 按 √t 涨，",
                   f"To stay bounded: L2-normalize the keys (else ‖S‖ ≈ {raw} after 20 writes at β=0.5) and decay with α < 1,"), 16, 500)
S.text(28, 972, tr("严格有界要靠衰减 α < 1（此时 ‖S‖ ≤ β·max‖v‖ /(1−α)）。虚线为平衡值 √(βd/(2−β))。随机种子 7，计算所得。",
                   "then ‖S‖ ≤ β·max‖v‖/(1−α); at α = 1 adversarial keys still grow it as √t. Dashed: equilibrium √(βd/(2−β)). Seed 7."), 16, 500)

if __name__ == "__main__":
    print("additive read:", o_add, " delta read:", o_del, " target v1':", v1p)
    print(f"adversarial keys alpha=beta=1: ||S||_2 at t=200 {adv[-1]:.2f} (sqrt t = {math.sqrt(200):.2f})")
    save(S, "delta_rule")
