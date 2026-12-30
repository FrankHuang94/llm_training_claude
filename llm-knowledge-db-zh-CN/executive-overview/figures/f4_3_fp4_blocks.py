"""图 4-3 MXFP4 与 NVFP4：同一组 32 个数怎么量化。
Both formats store FP4 E2M1 elements (magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6). They differ in the scale:
  MXFP4 (OCP MX v1.0): one shared scale per 32 elements, X = 2^(floor(log2 amax) - 2), stored as E8M0;
          elements = round-to-nearest-even(x / X) with saturation at +-6.
  NVFP4: one scale per 16 elements, s = amax_block / 6 rounded to FP8 E4M3 (3 mantissa bits), plus one FP32
          scale per tensor (= 1 here); elements quantized the same way.
Storage: MXFP4 4 + 8/32 = 4.25 bit/element; NVFP4 4 + 8/16 = 4.5 bit/element (+ one FP32 per tensor).
Input (illustrative): 32 draws from N(0,1), element 6 replaced by an outlier 9.0. The seed is the one of
2,000 seeds whose result is closest to the median of all 2,000 (searched below), so the example is typical."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from zh import *

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
OUT_POS, OUT_VAL = 5, 9.0


def q_e2m1(y):
    """Round to nearest E2M1 magnitude, ties to even mantissa (even index), saturate at 6."""
    m = np.minimum(np.abs(y), 6.0)
    d = np.abs(m[:, None] - E2M1[None, :])
    best = d.min(1, keepdims=True)
    cand = np.isclose(d, best)
    idx = np.array([next((j for j in np.flatnonzero(c) if j % 2 == 0), np.flatnonzero(c)[0]) for c in cand])
    return np.sign(y) * E2M1[idx]


def e4m3(s):
    e = math.floor(math.log2(s))
    return round(s / 2**e * 8) / 8 * 2**e


def quantize(x):
    smx = 2.0 ** (math.floor(math.log2(np.abs(x).max())) - 2)
    qmx = q_e2m1(x / smx) * smx
    snv = [e4m3(np.abs(x[16 * b:16 * b + 16]).max() / 6) for b in range(2)]
    qnv = np.concatenate([q_e2m1(x[16 * b:16 * b + 16] / snv[b]) * snv[b] for b in range(2)])
    return smx, qmx, snv, qnv


def sample(seed):
    x = np.random.default_rng(seed).normal(size=32)
    x[OUT_POS] = OUT_VAL
    return x


stats = []
for seed in range(2000):
    x = sample(seed)
    _, qmx, _, qnv = quantize(x)
    stats.append((((qmx - x) ** 2).mean(), ((qnv - x) ** 2).mean(), (qmx == 0).sum(), (qnv == 0).sum()))
stats = np.array(stats)
med = np.median(stats, 0)
SEED = int(np.argmin(np.abs(stats / med - 1).sum(1)))
x = sample(SEED)
smx, qmx, snv, qnv = quantize(x)
mse = lambda q, sl=slice(None): float(((q[sl] - x[sl]) ** 2).mean())
zero = lambda q, sl=slice(None): int(((q[sl] == 0) & (x[sl] != 0)).sum())
bits_mx, bits_nv = 4 + 8 / 32, 4 + 8 / 16

# ---------------- drawing
W, H = 1000, 1000
S = ZSvg(W, H, "f43", "MXFP4 与 NVFP4 量化同一组 32 个数",
         "同一组 32 个数（含一个离群值 9.0）分别用 MXFP4（32 个数共用一个 2 的幂缩放）和 NVFP4（每 16 个数一个 E4M3 缩放）量化。MXFP4 的粗网格让 12 个数变成 0，NVFP4 只有 5 个，误差约小 4 倍。")
S.heading("MXFP4 与 NVFP4：同一组 32 个数怎么量化",
          f"两者都只存 4 位 E2M1 数，再乘一个块缩放 s。输入：32 个 N(0,1) 随机数，第 {OUT_POS + 1} 个换成离群值 {OUT_VAL:g}（示意）。")

# E2M1 strip
BL = C["weights"]
S.text(28, 122, "E2M1 一个数 = 4 位：", 17, 600)
bits = [("符号", 1, C["other"]), ("指数", 2, C["optim"]), ("尾数", 1, C["weights"])]
bx = 28
for lab, n, col in bits:
    for k in range(n):
        S.rect(bx, 134, 30, 30, col[0], stroke=col[2], sw=1, rx=3)
        bx += 32
    S.text(bx - 32 * n / 2 - 2, 186, lab, 16, 400, "middle", fill=col[3])
    bx += 8
nl0, nl1 = 360, 960
NX = lambda v: nl0 + (nl1 - nl0) * v / 6
S.text(nl0 - 16, 122, "只能取这 8 个幅度（再加正负号）：", 17, 600)
S.line(nl0, 156, nl1, 156, INK, 1.4)
for v in E2M1:
    S.raw(f'<circle cx="{NX(v):.1f}" cy="156" r="5.5" fill="{BL[1]}" stroke="{BL[2]}" stroke-width="1.2"/>')
    S.text(NX(v), 184, f"{v:g}", 16, 500, "middle")
S.text(nl1, 122, "16 个编码 = 15 个值（±0）", 16, 400, "end", fill=SOFT)
S.line(0, 204, W, 204, "#CBD2D9", 1.5)

# ---------------- two panels
px0, colw = 128, 26
CX = lambda i: px0 + (i + .5) * colw
lo, hi, ob0, ob1 = -2.5, 2.5, 7.7, 9.5
DATA = C["data"]


def panel(top, title, sub, q, scales, notes):
    S.text(28, top, title, 19, 700)
    S.text(28, top + 24, sub, 16, 400, fill=SOFT)
    oy0, oy1 = top + 40, top + 80          # outlier band
    my0, my1 = top + 92, top + 256         # main band
    Yo = lambda v: oy1 - (oy1 - oy0) * (v - ob0) / (ob1 - ob0)
    Ym = lambda v: my1 - (my1 - my0) * (v - lo) / (hi - lo)
    Y = lambda v: Yo(v) if v > 5 else Ym(v)
    for y0, y1 in ((oy0, oy1), (my0, my1)):
        S.rect(px0, y0, 32 * colw, y1 - y0, "#FBFCFD", "#CBD2D9", 1, 0)
    # representable levels, per block
    for b, s in enumerate(scales):
        i0, i1 = (0, 32) if len(scales) == 1 else (16 * b, 16 * b + 16)
        for m in E2M1:
            for sg in (1, -1):
                v = sg * m * s
                if lo <= v <= hi or ob0 <= v <= ob1:
                    S.line(px0 + i0 * colw + 1, Y(v), px0 + i1 * colw - 1, Y(v), BL[0], 1.6)
    # axis ticks
    for v in (-2, -1, 0, 1, 2):
        S.line(px0 - 5, Ym(v), px0, Ym(v), SOFT, 1)
        S.text(px0 - 9, Ym(v) + 5, f"{v:g}".replace("-", "−"), 16, 400, "end", SOFT)
    for v in (8, 9):
        S.line(px0 - 5, Yo(v), px0, Yo(v), SOFT, 1)
        S.text(px0 - 9, Yo(v) + 5, str(v), 16, 400, "end", SOFT)
    S.raw(f'<path d="M{px0 - 7} {oy1 + 9}l7 -4M{px0 - 7} {my0 - 4}l7 -4" stroke="{SOFT}" stroke-width="1.4"/>')
    # block divider
    S.line(px0 + 16 * colw, oy0 - 6, px0 + 16 * colw, my1 + 6, INK if len(scales) == 2 else "#9AA4AE", 1.6, None if len(scales) == 2 else "5 4")
    # values
    for i in range(32):
        xv, qv = x[i], q[i]
        flushed = qv == 0 and xv != 0
        ec = FORCE if flushed else INK
        S.line(CX(i), Y(xv), CX(i), Y(qv), ec, 1.6)
        S.line(CX(i) - 8, Y(qv), CX(i) + 8, Y(qv), FORCE if flushed else BL[2], 3.2)
        S.raw(f'<circle cx="{CX(i):.1f}" cy="{Y(xv):.1f}" r="4.6" fill="{DATA[1]}" stroke="{FORCE if flushed else DATA[2]}" stroke-width="{2 if flushed else 1.2}"/>')
    # per-half stats under the panel
    for b in range(2):
        sl = slice(16 * b, 16 * b + 16)
        S.text(px0 + 16 * colw * b + 8, my1 + 24,
               f"第 {16 * b + 1}–{16 * b + 16} 个：均方误差 {mse(q, sl):.3f}，{zero(q, sl)} 个变成 0", 16, 500,
               fill=FORCE if zero(q, sl) >= 5 else INK)
    yo = (oy0 + oy1) / 2 + 6
    S.text(CX(OUT_POS) + 14, yo, f"{OUT_VAL:g} → {q[OUT_POS]:g}", 16, 700, fill=INK)
    for k, (col, lab) in enumerate(notes):
        S.text(px0 + col * colw, yo, lab, 16, 500, fill=SOFT)
    return Y


panel(226, f"MXFP4：32 个数共用 1 个缩放 s = 2^(⌊log₂ 9⌋ − 2) = {smx:g}",
      "缩放存成 E8M0，只能是 2 的幂；网格（浅蓝线）由离群值决定，整块都很粗",
      qmx, [smx], [(16.5, "虚线只为与下图对照：MXFP4 一块 = 32 个数")])
panel(548, f"NVFP4：每 16 个数 1 个缩放 s = amax / 6，存成 E4M3",
      f"块 1 s = {snv[0]:g}（离群值正好落在 6×s = {6 * snv[0]:g}）；块 2 s = {snv[1]:g}，网格细得多",
      qnv, snv, [(9.5, f"块 1：s = {snv[0]:g}"), (16.5, f"块 2：没有离群值，s = {snv[1]:g}")])

# ---------------- summary
ty = 880
S.line(0, ty - 32, W, ty - 32, "#CBD2D9", 1.5)
S.text(28, ty, f"本例：MXFP4 {bits_mx:g} bit/元素（4 + 8/32），均方误差 {mse(qmx):.3f}，{zero(qmx)}/32 个变成 0", 17, 600)
S.text(28, ty + 26, f"NVFP4 {bits_nv:g} bit/元素（4 + 8/16，另加每张量 1 个 FP32），均方误差 {mse(qnv):.3f}，{zero(qnv)}/32 个变成 0", 17, 600, fill=BL[3])
S.text(28, ty + 52, f"2,000 组随机输入的中位数：{med[0]:.3f} vs {med[1]:.3f}（约 {med[0] / med[1]:.1f} 倍），变成 0 的个数 {med[2]:.0f} vs {med[3]:.0f}。", 16, 400, fill=SOFT)

# legend (top-right of panel 1)
lx, ly = 600, 250
S.raw(f'<circle cx="{lx}" cy="{ly - 5}" r="4.6" fill="{DATA[1]}" stroke="{DATA[2]}" stroke-width="1.2"/>')
S.text(lx + 10, ly, "原值", 16, 400)
S.line(lx + 52, ly - 5, lx + 68, ly - 5, BL[2], 3.2)
S.text(lx + 74, ly, "量化后", 16, 400)
S.line(lx + 136, ly - 5, lx + 152, ly - 5, FORCE, 3.2)
S.text(lx + 158, ly, "被压成 0", 16, 400, fill=FORCE)
S.line(lx + 236, ly - 5, lx + 256, ly - 5, BL[0], 2)
S.text(lx + 262, ly, "可表示值", 16, 400)

S.foot(f"计算所得；输入为示意（种子 {SEED}，2,000 组中最接近中位数）；每张量 FP32 缩放取 1；就近舍入、平局取偶、超出 ±6 饱和。", H - 18)

if __name__ == "__main__":
    print(f"seed {SEED}; MXFP4 scale {smx}; NVFP4 scales {snv}")
    print(f"outlier: MXFP4 -> {qmx[OUT_POS]}, NVFP4 -> {qnv[OUT_POS]}")
    print(f"MSE mx {mse(qmx):.4f} (blk1 {mse(qmx, slice(0,16)):.4f}, blk2 {mse(qmx, slice(16,32)):.4f}); "
          f"nv {mse(qnv):.4f} (blk1 {mse(qnv, slice(0,16)):.4f}, blk2 {mse(qnv, slice(16,32)):.4f})")
    print(f"flushed to zero: mx {zero(qmx)} ({zero(qmx, slice(0,16))}+{zero(qmx, slice(16,32))}), nv {zero(qnv)} ({zero(qnv, slice(0,16))}+{zero(qnv, slice(16,32))})")
    print(f"bits/element: MXFP4 {bits_mx}, NVFP4 {bits_nv}; 2000-seed medians {med}")
    save(S, os.path.join(os.path.dirname(os.path.abspath(__file__)), "f4_3_fp4_blocks.svg"))
