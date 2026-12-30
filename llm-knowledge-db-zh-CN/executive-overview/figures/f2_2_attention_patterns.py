"""图 2-2 四种注意力怎样"看"过去：同一段 24 个 token 的因果序列，四种方法各读哪些键。
Every count printed on the picture is computed below.
  Full causal attention: query i reads keys 1..i.
  Sliding window (SWA): query i reads itself and the previous w keys (positions i-w..i, as in the Mistral
    reference code), so each layer reaches w further back and L layers reach L*w (Mistral 7B: w = 4,096).
  Learned top-k sparse (DSA-like): a light indexer scores every past key, then main attention reads only the
    k best. The scores here are seeded random numbers plus a bonus for three "important" tokens (illustrative).
    k = 2,048 at 128K is the value the knowledge base records for Tencent Hy4's DSA indexer.
  Linear / delta attention: no keys are read; every token updates a fixed d_v x d_k state.
  3:1 hybrid: 3 of 4 layers keep no growing KV, so KV -> 1/4 of full attention as n grows."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from zh import *

T, W_SWA, K_TOP, D_STATE = 24, 6, 6, 6
N_CTX, W_MISTRAL, K_DSA = 128 * 1024, 4096, 2048

full = np.array([[j <= i for j in range(T)] for i in range(T)])
swa = np.array([[i - W_SWA <= j <= i for j in range(T)] for i in range(T)])
rng = np.random.default_rng(3)
score = rng.random((T, T))
for imp in (2, 9, 15):                       # tokens 3, 10, 16 carry "content" many queries want (illustrative)
    score[:, imp] += 0.9
score += 0.5 * (np.subtract.outer(np.arange(T), np.arange(T)) <= 2)   # mild recency preference
topk = np.zeros((T, T), bool)
for i in range(T):
    cand = np.arange(i + 1)
    topk[i, cand[np.argsort(-score[i, :i + 1])[:K_TOP]]] = True
n_full, n_swa, n_top = int(full.sum()), int(swa.sum()), int(topk.sum())

# receptive field of token 24 (index 23) through stacked SWA layers
reach = []
lo = T - 1
for layer in range(3):
    lo = max(0, lo - W_SWA)
    reach.append(lo)                           # earliest input index visible after layer+1 layers

W, H = 1000, 1000
S = ZSvg(W, H, "f22", "四种注意力怎样看过去",
         "同一段 24 个 token 的因果序列：全注意力读全部过去的键，滑动窗口只读最近 7 个，top-k 稀疏先让索引器给全部打分再读 6 个，线性注意力不读键、只更新一个固定大小的状态。下方给出 128K 上下文时每个新 token 读取的键数和必须保留的缓存。")
S.heading("四种注意力：生成每个 token 时，各读哪些过去的键？",
          "每个方格 = 第 i 个查询（行，自上而下）读取第 j 个键（列，自左向右）；同一段 T = 24 个 token。")

cell, pitch = 7, 8
gy = 152
GREEN, TEAL, GRAY = C["cache"], C["teacher"], C["idle"]


def grid(x0, fillfn):
    paths = {}
    for i in range(T):
        for j in range(T):
            col = fillfn(i, j)
            if col:
                paths.setdefault(col, []).append(f"M{x0 + j * pitch:.1f} {gy + i * pitch:.1f}h{cell}v{cell}h-{cell}Z")
    for col, ps in paths.items():
        S.raw(f'<path d="{"".join(ps)}" fill="{col}"/>')
    S.raw(f'<path d="M{x0 - 2} {gy - 2}h{T * pitch + 3}v{T * pitch + 3}h-{T * pitch + 3}Z" fill="none" stroke="#CBD2D9" stroke-width="1"/>')


FUT = "#F4F6F8"
px = [40, 284, 528, 772]
titles = [("(a) 全注意力", "读全部过去的键"), ("(b) 滑动窗口", f"自身 + 前 w={W_SWA} 个"),
          ("(c) top-k 稀疏", f"DSA 类，只读 k={K_TOP} 个"), ("(d) 线性 / delta", "不读键，只更新状态")]
for x0, (t, s) in zip(px, titles):
    S.text(x0 - 4, 110, t, 20, 700)
    S.text(x0 - 4, 135, s, 16, 400, fill=SOFT)

grid(px[0], lambda i, j: GREEN[1] if full[i, j] else FUT)
grid(px[1], lambda i, j: GREEN[1] if swa[i, j] else GRAY[0] if j <= i else FUT)
grid(px[2], lambda i, j: GREEN[2] if topk[i, j] else TEAL[0] if j <= i else FUT)

yb = gy + T * pitch + 28
S.text(px[0] - 4, yb, f"读取 {n_full} 次", 17, 600)
S.text(px[0] - 4, yb + 22, f"= 24×25/2，随 T² 增长", 16, 400, fill=SOFT)
S.text(px[1] - 4, yb, f"读取 {n_swa} 次", 17, 600)
S.text(px[1] - 4, yb + 22, f"每行至多 {W_SWA + 1} 个，随 T·w 增长", 16, 400, fill=SOFT)
S.text(px[2] - 4, yb, f"读取 {n_top} 次 + 打分 {n_full} 次", 17, 600)
S.text(px[2] - 4, yb + 22, "打分仍随 T² 增长，但很便宜", 16, 400, fill=SOFT)
S.text(px[2] + 150, gy + 40, "选择为示意", 16, 600, "middle", fill=SOFT, halo=True)

# (d) token strip -> fixed state
x0 = px[3]
for j in range(T):
    S.rect(x0 + j * pitch, gy, cell, 14, C["data"][1], stroke="none", rx=1)
sx, sy, sc = x0 + 4, gy + 58, 20
S.path_arrow([(x0 + 60, gy + 20), (x0 + 60, sy - 6)], col=MOVE, w=3, head=11, px=True)
S.text(x0 + 70, gy + 42, "逐个写入", 16, 400, fill=SOFT)
vals = np.random.default_rng(5).normal(size=(D_STATE, D_STATE))
for a in range(D_STATE):
    for b in range(D_STATE):
        t = min(1, abs(vals[a, b]) / 2)
        S.rect(sx + b * sc, sy + a * sc, sc - 2, sc - 2, mix(GREEN[0], GREEN[2], t * .7), stroke="none", rx=2)
S.text(sx + D_STATE * sc + 10, sy + 30, f"S：{D_STATE}×{D_STATE}", 16, 600)
S.text(sx + D_STATE * sc + 10, sy + 54, "固定大小", 16, 400, fill=SOFT)
S.text(sx + D_STATE * sc + 10, sy + 90, "读取：", 16, 400, fill=SOFT)
S.text(sx + D_STATE * sc + 10, sy + 112, "o = S·q", 16, 400, fill=SOFT)
S.text(x0 - 4, yb, "读取 0 个键", 17, 600)
S.text(x0 - 4, yb + 22, f"状态 {D_STATE * D_STATE} 个数，与 T 无关", 16, 400, fill=SOFT)

# legend
ly = yb + 58
lg = [(GREEN[1], "读取的键"), (GREEN[2], "top-k 选中的键"), (TEAL[0], "只被索引器打分"), (GRAY[0], "过去但不读（可丢弃）"), (FUT, "未来位置（因果遮蔽）")]
lx = 40
for col, lab in lg:
    S.rect(lx, ly - 14, 16, 16, col, stroke="#9AA4AE", sw=.8, rx=2)
    S.text(lx + 24, ly, lab, 16, 400)
    lx += 24 + text_width(lab, 16) + 26
S.line(0, ly + 20, W, ly + 20, "#CBD2D9", 1.5)

# ---- middle left: stacked SWA layers, receptive field of token 24
my = ly + 56
S.text(40, my, "(b) 的叠层：第 24 个 token 能看多远？", 20, 700)
tw, tx0 = 16, 118
rows = ["第 3 层输出", "第 2 层", "第 1 层", "输入 token"]
spans = [(T - 1, T - 1), (T - 1 - W_SWA, T - 1), (reach[1], T - 1), (reach[2], T - 1)]
for r, (lab, (a, b)) in enumerate(zip(rows, spans)):
    yy = my + 16 + r * 30
    S.text(tx0 - 10, yy + 15, lab, 16, 400, "end", fill=SOFT)
    for j in range(T):
        on = a <= j <= b
        S.rect(tx0 + j * tw, yy, tw - 3, 20, GREEN[1] if on else GRAY[0], stroke="none", rx=2)
    if r:
        pa, pb = spans[r - 1]
        S.raw(f'<path d="M{tx0 + pa * tw:.1f} {yy - 10:.1f}L{tx0 + a * tw:.1f} {yy - 1:.1f}" stroke="{GREEN[2]}" stroke-width="1.2" fill="none"/>')
        back = T - 1 - a
        S.text(tx0 + T * tw + 8, yy + 16, f"往回 {back}" + (f" = 3×{W_SWA}" if r == 3 else ""), 16, 600 if r == 3 else 400,
               fill=GREEN[3])
S.text(tx0 + T * tw + 8, my + 16 + 16, "← 第 24 个 token", 16, 400, fill=SOFT)
S.text(40, my + 16 + 4 * 30 + 22, f"L 层感受野 = L·w：Mistral 32 层 × 4,096 ≈ 131K", 16, 500)

# ---- middle right: 3:1 hybrid KV
hx, hy = 676, my
S.line(hx - 24, my - 22, hx - 24, my + 150, "#CBD2D9", 1.2)
S.text(hx, hy, "3:1 混合：KV 剩几成？", 20, 700)
lay = [("线性", False), ("线性", False), ("线性", False), ("全注意力", True)]
for r, (lab, kv) in enumerate(lay):
    yy = hy + 16 + r * 30
    S.text(hx + 66, yy + 15, lab, 16, 400, "end", fill=SOFT)
    if kv:
        S.rect(hx + 76, yy, 220, 20, GREEN[1], stroke=GREEN[2], sw=1, rx=2)
        S.text(hx + 186, yy + 16, "KV ∝ n", 16, 600, "middle", fill="#fff")
    else:
        S.rect(hx + 76, yy + 2, 16, 16, GREEN[0], stroke=GREEN[2], sw=1, rx=2)
        S.text(hx + 100, yy + 15, "固定状态", 16, 400, fill=SOFT)
S.text(hx, hy + 16 + 4 * 30 + 22, "4 层只 1 层存 KV → 最多少 75%", 16, 600, fill=GREEN[3])

# ---- bottom: per new token at n = 128K
S.line(0, my + 176, W, my + 176, "#CBD2D9", 1.5)
by = my + 210
S.text(40, by, f"上下文 n = 128K（{N_CTX:,} 个 token）时，生成下一个 token：", 20, 700)
bx, bw = 210, 470
S.text(bx, by + 28, "主注意力读取的键（线性刻度）", 16, 500, fill=SOFT)
S.text(730, by + 28, "必须一直保留的缓存", 16, 500, fill=SOFT)
rowsB = [("全注意力", N_CTX, 0, f"{N_CTX:,}", f"全部 {N_CTX:,} 条 KV"),
         ("滑动窗口", W_MISTRAL + 1, 0, f"{W_MISTRAL + 1:,}（w = {W_MISTRAL:,}）", f"窗口内 {W_MISTRAL + 1:,} 条"),
         ("top-k 稀疏", K_DSA, N_CTX, f"{K_DSA:,}（k）", "全部 KV + 索引器键"),
         ("线性 / delta", 0, 0, "0：只读状态 S", "S，大小与 n 无关")]
ys = [by + 40, by + 82, by + 124, by + 178]
for r, (lab, nread, nidx, txt, cache) in enumerate(rowsB):
    yy = ys[r]
    S.text(bx - 14, yy + 21, lab, 17, 600, "end")
    S.rect(bx, yy, bw, 28, "#FBFCFD", stroke="#E3E7EB", sw=1, rx=2)
    if nread:
        S.rect(bx, yy, max(bw * nread / N_CTX, 2.5), 28, GREEN[1] if nread == N_CTX else GREEN[2], stroke=GREEN[2], sw=1, rx=1)
    if nread == N_CTX:
        S.text(bx + bw - 10, yy + 20, txt, 17, 600, "end")
    else:
        S.text(bx + 30, yy + 20, txt, 17, 600)
    S.text(730, yy + 20, cache, 17, 500 if r != 2 else 600, fill=INK if r != 2 else FORCE)
    if nidx:
        S.rect(bx, yy + 31, bw * nidx / N_CTX, 22, TEAL[0], stroke=TEAL[2], sw=.8, rx=2)
        S.text(bx + 30, yy + 48, f"另：索引器给全部 {N_CTX:,} 个键打分（少头、FP8，很便宜）", 16, 500, fill=TEAL[3])

S.foot("T=24、w=6、k=6 与 (c) 的选择为示意（随机种子生成）。窗口 = 自身 + 前 w 个（Mistral 参考实现）；w=4,096 取自 Mistral 7B，", H - 40)
S.foot("k=2,048 为知识库记载的 Hy4 DSA 索引器取值；线性注意力的状态 S 实为每头 d_v×d_k。线性层的固定状态在 n 大时可忽略。")

if __name__ == "__main__":
    print(f"cells read: full={n_full} swa={n_swa} topk={n_top} (indexer scores {n_full}); state={D_STATE*D_STATE}")
    print("token-24 reach back per layer:", [T - 1 - r for r in reach])
    print(f"per token @n={N_CTX}: full {N_CTX}, swa {W_MISTRAL+1}, topk {K_DSA} (+{N_CTX} indexer scores), linear 0")
    print(f"Mistral receptive field 32*4096 = {32*4096}; 3:1 hybrid KV share = 1/4 -> {75}% less")
    save(S, os.path.join(os.path.dirname(os.path.abspath(__file__)), "f2_2_attention_patterns.svg"))
