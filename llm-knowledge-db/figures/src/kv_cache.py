"""KV cache of one 70B model under four attention types.
Numbers come from the model below, not typed in:
  Llama 3 70B: 80 layers, 64 query heads, model width 8,192 (head dim 128), GQA with 8 KV heads, 128K context
  (Llama Team 2024, arXiv:2407.21783, Table 3; Llama 2 70B has the same shape), stored in bf16.
  MLA: one cached latent of d_c = 512 plus a 64-dim RoPE key per layer (DeepSeek-V2, arXiv:2405.04434),
  applied here to the same 80-layer model for comparison (illustrative).
Top panel: every small square is 128 cached numbers, so the areas compare directly.
An "80 GB" H100 carries 5 x 16 GiB = 80 GiB of HBM, which is where the red line sits."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

LAYERS, HQ, DH, BYTES, CTX = 80, 64, 128, 2, 128 * 1024
VARIANTS = [  # name, cached numbers per layer per token, KV heads (None = latent)
    ("MHA", 2 * HQ * DH, HQ), (tr("GQA（8 组）", "GQA (8 groups)"), 2 * 8 * DH, 8), ("MQA", 2 * DH, 1), ("MLA", 512 + 64, None)]
per_tok = {n: c * LAYERS * BYTES for n, c, _ in VARIANTS}
total = {n: v * CTX for n, v in per_tok.items()}
GiB, KiB, HBM = 2**30, 2**10, 80

W, H = 1000, 884
S = Fig(W, H, "kv", tr("同一模型、四种注意力的 KV 缓存", "KV cache of one model under four attention types"),
        tr("对一个 80 层、64 个查询头的模型，比较 MHA、GQA、MQA 与 MLA 每层每 token 需要缓存的向量，以及 128K 上下文下的总 KV 缓存。",
           "For a model with 80 layers and 64 query heads: the vectors that MHA, GQA, MQA and MLA cache per layer and token, and the total KV cache at 128K context."))
S.heading(tr("每生成一个 token，要把什么留在显存里？", "What has to stay in memory for every token?"),
          tr("同一个 80 层、64 个查询头的模型（Llama 3 70B 配置），只换注意力方式。",
             "One model with 80 layers and 64 query heads (the Llama 3 70B shape); only the attention type changes."))
S.text(28, 96, tr("上：一层里为一个 token 缓存的数，每个小方块 = 128 个数；下：128K 上下文的总量。",
                  "Top: what one layer caches for one token; every small square is 128 numbers. Bottom: the total at 128K context."),
       17, 400, fill=SOFT)

colw, x0, ytop = 236, 28, 146
qcol, kcol, vcol, rope = C["weights"], C["cache"], C["teacher"], C["other"]
bw, gap = 2.6, .75
u = 4 * (bw + gap)                      # one square (128 numbers) spans four query heads
sq = u - 2.2
qy = ytop + 70
ky = qy + 62
vrow = 4 * u + 6                        # V squares sit below the K squares
yt = ky + 8 * u + 32
for i, (name, cnt, g) in enumerate(VARIANTS):
    X = x0 + i * colw
    S.text(X + 4, ytop, name, 21, 700)
    S.text(X + 4, ytop + 24, tr(f"缓存 {cnt:,} 个数", f"caches {cnt:,} numbers"), 16, 400, fill=SOFT)
    for h in range(HQ):                 # 64 query heads as a comb
        S.rect(X + 6 + h * (bw + gap), qy, bw, 20, qcol[1], stroke="none", rx=0.5)
    S.text(X + 6, qy - 10, tr("64 个查询头", "64 query heads"), 16, 400, fill=SOFT)
    if g:
        per = HQ // g
        for j in range(g):
            if g == HQ:                 # 4 rows of 16
                cx, dy = X + 6 + (j % 16) * u, (j // 16) * u
            else:                       # under the middle of the query heads it serves
                q0 = X + 6 + per * j * (bw + gap)
                q1 = q0 + per * (bw + gap) - gap
                cx, dy = (q0 + q1 - sq) / 2, 0
                S.raw(f'<path d="M{q0:.1f} {qy+21}L{cx + sq/2:.1f} {ky - 1}L{q1:.1f} {qy+21}" fill="{kcol[0]}" fill-opacity=".45" stroke="{MOVE}" stroke-width=".8"/>')
            S.rect(cx, ky + dy, sq, sq, kcol[1], stroke=kcol[2], sw=.7, rx=2)
            S.rect(cx, ky + dy + (vrow if g == HQ else u + 4), sq, sq, vcol[1], stroke=vcol[2], sw=.7, rx=2)
        S.text(X + 6, yt, tr(f"{g} 个 K 头 + {g} 个 V 头", f"{g} K head{'s' * (g > 1)} + {g} V head{'s' * (g > 1)}"), 16, 500)
        S.text(X + 6, yt + 22, tr(f"每个服务 {per} 个查询头", f"each serves {per} query head{'s' * (per > 1)}") if g > 1 else
               tr("供全部 64 个查询头共用", "shared by all 64 heads"), 16, 400, fill=SOFT)
    else:                               # latent c (512 = 4 squares) + RoPE key (64 = half a square), same scale
        S.rect(X + 6, ky, 4 * u - 2.2, sq, kcol[0], stroke=kcol[2], sw=1.1, rx=2)
        S.rect(X + 6, ky + u + 4, sq / 2, sq, rope[1], stroke=rope[2], sw=.8, rx=1)
        S.text(X + 6 + 4 * u + 6, ky + 11, tr("潜变量 c（512）", "latent c (512)"), 16, 500)
        S.text(X + 6 + 4 * u + 6, ky + u + 17, tr("RoPE 键（64）", "RoPE key (64)"), 16, 500)
        S.raw(f'<path d="M{X+33} {ky-2}V{qy+24}" fill="none" stroke="{MOVE}" stroke-width="1.4" stroke-dasharray="5 4"/>')
        S.text(X + 6, yt, tr("1 个潜变量 + 1 个 RoPE 键", "1 latent + 1 RoPE key"), 16, 500)
        S.text(X + 6, yt + 22, tr("用时再展开成各头 K/V", "expanded to K/V when used"), 16, 400, fill=SOFT)
    if i:
        S.line(X - 10, ytop - 18, X - 10, yt + 30, "#CBD2D9", 1.2)

# legend
ly, lx = yt + 58, 28
for lab, col in ((tr("K（键）", "K (keys)"), kcol), (tr("V（值）", "V (values)"), vcol),
                 (tr("RoPE 键", "RoPE key"), rope), (tr("查询头：用完即弃，不缓存", "query heads: used once, never cached"), qcol)):
    S.rect(lx, ly - 13, 16, 16, col[1], stroke=col[2], sw=1, rx=3)
    S.text(lx + 24, ly, lab, 16, 400)
    lx += 24 + text_width(lab, 16) + 30

# ---- bottom: totals at 128K context, linear bars
by, bh, bx, bmax = ly + 48, 44, tr(150, 176), tr(800, 774)
S.text(28, by - 8, tr(f"128K 上下文、单条序列、bf16 的 KV 缓存总量（{LAYERS} 层）",
                      f"KV cache for one sequence at 128K context, bf16, all {LAYERS} layers"), 20, 700)
scale = bmax / (total["MHA"] / GiB)
xh = bx + HBM * scale
for i, (name, _, _) in enumerate(VARIANTS):
    y = by + 18 + i * (bh + 14)
    v = total[name] / GiB
    S.text(bx - 14, y + 29, name, 18, 600, "end")
    S.rect(bx, y, max(v * scale, 2.5), bh, C["cache"][1] if name != "MHA" else C["cache"][0], stroke=C["cache"][2], sw=1, rx=3)
    pt_ = per_tok[name]
    per = f"{pt_ / 2**20:.1f} MiB" if pt_ >= 2**20 else f"{pt_ / KiB:.0f} KiB"
    num = f"{v:,.2f}".rstrip("0").rstrip(".")
    lab = tr(f"{num} GiB（每 token {per}）", f"{num} GiB ({per} per token)")
    if v * scale > 560:
        S.text(bx + v * scale - 14, y + 29, lab, 17, 600, "end")
    else:
        S.text(max(bx + v * scale + 12, xh + 14), y + 29, lab, 17, 600)
S.line(xh, by + 8, xh, by + 18 + 4 * (bh + 14) - 4, FORCE, 2.2, "6 4")
S.text(xh + 8, by + 18 + 4 * (bh + 14) + 14, tr("一张 80 GB H100 的全部显存", "all the memory of one 80 GB H100"), 16, 600, fill=FORCE)
S.foot(tr("MHA、MQA 是同一模型的假想变体；MLA 的尺寸取自 DeepSeek-V2，套用到 80 层只为比较。",
          "MHA and MQA are hypothetical variants of the model; the MLA sizes are DeepSeek-V2's, applied to 80 layers for comparison."), H - 40)
S.foot(tr("KV 字节 = 2（K 与 V）× 层数 × KV 头数 × 128 × token 数 × 2 字节（bf16）；MLA 每层只存 576 个数，没有前面的 ×2。",
          "KV bytes = 2 (K and V) × layers × KV heads × 128 × tokens × 2 bytes (bf16). MLA stores 576 numbers per layer instead."))

if __name__ == "__main__":
    for n in total:
        print(n, f"{per_tok[n]/KiB:.0f} KiB/token", f"{total[n]/GiB:.2f} GiB @128K")
    save(S, "kv_cache")
