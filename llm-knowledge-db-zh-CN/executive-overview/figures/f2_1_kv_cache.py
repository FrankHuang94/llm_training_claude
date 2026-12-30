"""图 2-1 同一个 70B 模型、四种注意力的 KV 缓存。
Numbers come from the model below, not typed in:
  Llama 2 70B: 80 layers, 64 query heads, head dim 128, GQA with 8 KV heads, bf16 (Touvron et al. 2023).
  MLA: one cached latent of d_c=512 plus a 64-dim decoupled RoPE key per layer (DeepSeek-V2, arXiv:2405.04434),
  applied here to the same 80-layer model for comparison (illustrative)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from zh import *

LAYERS, HQ, DH, BYTES, CTX = 80, 64, 128, 2, 128 * 1024
VARIANTS = [  # name, cached numbers per layer per token, kv-heads (None = latent)
    ("MHA", 2 * HQ * DH, HQ), ("GQA（8 组）", 2 * 8 * DH, 8), ("MQA", 2 * 1 * DH, 1), ("MLA", 512 + 64, None)]
per_tok = {n: c * LAYERS * BYTES for n, c, _ in VARIANTS}
total = {n: v * CTX for n, v in per_tok.items()}
GiB, KiB = 2**30, 2**10

W, H = 1000, 850
S = ZSvg(W, H, "f21", "同一模型、四种注意力的 KV 缓存",
         "对一个 80 层、64 个查询头的模型，比较 MHA、GQA、MQA 与 MLA 每层每 token 需要缓存的向量，以及 128K 上下文下的总 KV 缓存。")
S.heading("每生成一个 token，要把什么留在显存里？", "同一个 80 层、64 个查询头的模型（Llama 2 70B 配置），只换注意力方式。")
S.text(28, 96, "上：一层里为一个 token 缓存的向量；下：128K 上下文的总量。", 17, 400, fill=SOFT)

colw, x0, ytop = 236, 28, 146
qcol, kcol, vcol = C["weights"], C["cache"], C["teacher"]
for i, (name, cnt, g) in enumerate(VARIANTS):
    X = x0 + i * colw
    S.text(X + 4, ytop, name, 21, 700)
    S.text(X + 4, ytop + 24, f"缓存 {cnt:,} 个数/层/token", 16, 400, fill=SOFT)
    # 64 query heads as a comb
    qy, bw, gap = ytop + 70, 2.6, 0.75
    for h in range(HQ):
        S.rect(X + 6 + h * (bw + gap), qy, bw, 20, qcol[1], stroke="none", rx=0.5)
    S.text(X + 6, qy - 10, "64 个查询头（不缓存）", 16, 400, fill=SOFT)
    ky = qy + 92
    if g:
        n = g
        cw = min(2.6, 200 / (2 * n)) if n > 8 else 18 if n == 8 else 40
        if n == 64:
            # one K and one V per query head
            for h in range(n):
                xx = X + 6 + h * (bw + gap)
                S.rect(xx, ky, bw, 26, kcol[1], stroke="none", rx=0.5)
                S.rect(xx, ky + 34, bw, 26, vcol[1], stroke="none", rx=0.5)
            for h in range(0, n, 9):
                S.line(X + 7 + h * (bw + gap), qy + 21, X + 7 + h * (bw + gap), ky, MOVE, 0.8)
        else:
            span = 64 * (bw + gap)
            step = span / n
            for j in range(n):
                cx = X + 6 + step * (j + .5)
                ww = min(step - 6, 40)
                S.rect(cx - ww / 2, ky, ww, 26, kcol[1], stroke=kcol[2], sw=1, rx=3)
                S.rect(cx - ww / 2, ky + 34, ww, 26, vcol[1], stroke=vcol[2], sw=1, rx=3)
                # fan: each KV head serves 64/n query heads
                q0 = X + 6 + (64 // n) * j * (bw + gap)
                q1 = q0 + (64 // n) * (bw + gap) - gap
                S.raw(f'<path d="M{q0:.1f} {qy+21}L{cx:.1f} {ky}L{q1:.1f} {qy+21}" fill="{kcol[0]}" fill-opacity=".35" stroke="{MOVE}" stroke-width=".8"/>')
        S.text(X + 6, ky + 84, f"{g} 个 K 头 + {g} 个 V 头", 16, 500)
        S.text(X + 6, ky + 106, f"每个服务 {64 // g} 个查询头", 16, 400, fill=SOFT)
    else:
        # one latent c (512) + rope key (64), drawn to scale against a 128-dim head (= 40 px)
        unit = 40 / 128
        S.rect(X + 6, ky + 14, 512 * unit, 30, C["cache"][0], stroke=C["cache"][2], sw=1.2, rx=3)
        S.rect(X + 6 + 512 * unit + 3, ky + 14, 64 * unit, 30, C["other"][1], stroke=C["other"][2], sw=1, rx=3)
        S.text(X + 6 + 512 * unit / 2, ky + 35, "潜变量 c（512）", 16, 600, "middle")
        S.text(X + 6, ky + 84, "1 个潜变量 + RoPE 键（64）", 16, 500)
        S.text(X + 6, ky + 106, "计算时再上投影为各头 K/V", 16, 400, fill=SOFT)
        S.raw(f'<path d="M{X+70} {ky+12}C{X+70} {ky-30},{X+40} {qy+40},{X+40} {qy+24}" fill="none" stroke="{MOVE}" stroke-width="1.4" stroke-dasharray="5 4"/>')
    if i:
        S.line(X - 10, ytop - 18, X - 10, ytop + 270, "#CBD2D9", 1.2)

# legend for K / V
ly = ytop + 300
for k, (lab, col) in enumerate((("K（键）向量", kcol), ("V（值）向量", vcol), ("查询头", qcol))):
    S.rect(28 + k * 190, ly - 14, 18, 18, col[1], stroke=col[2], sw=1, rx=3)
    S.text(54 + k * 190, ly, lab, 16, 400)
S.text(28 + 3 * 190, ly, "MLA 条按比例：128 维 = 40 像素", 16, 400, fill=SOFT)

# ---- bottom: totals at 128K context, linear bars
by, bh, bx, bmax = ly + 50, 44, 190, 760
S.text(28, by - 8, f"128K 上下文、单条序列、bf16 的 KV 缓存总量（{LAYERS} 层）", 20, 700)
hbm = 80 * 1e9 / GiB
scale = bmax / (total["MHA"] / GiB)
xh_ = bx + hbm * scale
for i, (name, _, _) in enumerate(VARIANTS):
    y = by + 18 + i * (bh + 14)
    v = total[name] / GiB
    S.text(bx - 14, y + 29, name, 18, 600, "end")
    S.rect(bx, y, max(v * scale, 2.5), bh, C["cache"][1] if name != "MHA" else C["cache"][0], stroke=C["cache"][2], sw=1, rx=3)
    pt_ = per_tok[name]
    per = f"{pt_ / 2**20:.1f} MiB" if pt_ >= 2**20 else f"{pt_ / KiB:.0f} KiB"
    lab = f"{v:,.2f}".rstrip("0").rstrip(".") + f" GiB（每 token {per}）"
    if v * scale > 560:
        S.text(bx + v * scale - 14, y + 29, lab, 17, 600, "end")
    else:
        S.text(max(bx + v * scale + 12, xh_ + 14), y + 29, lab, 17, 600)
xh = bx + hbm * scale
S.line(xh, by + 8, xh, by + 18 + 4 * (bh + 14) - 4, FORCE, 2.2, "6 4")
S.text(xh + 8, by + 18 + 4 * (bh + 14) + 14, "一张 80 GB H100 的全部显存", 16, 600, fill=FORCE)
S.foot("MHA、MQA 为同一模型的假想变体；MLA 尺寸取自 DeepSeek-V2，套用到 80 层仅作比较。", H - 40)
S.foot("公式：KV 字节 = 2 × 层数 × KV 头数 × 128 × token 数 × 2 字节（bf16）。MLA 每层只缓存 576 个数，无 ×2。")

if __name__ == "__main__":
    for n in total:
        print(n, f"{per_tok[n]/KiB:.0f} KiB/token", f"{total[n]/GiB:.2f} GiB @128K")
    save(S, os.path.join(os.path.dirname(os.path.abspath(__file__)), "f2_1_kv_cache.svg"))
