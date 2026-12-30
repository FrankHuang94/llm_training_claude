"""16 bytes per parameter, and how ZeRO splits them.
Numbers come from the model below, not typed in:
  mixed-precision Adam keeps, per parameter, 2 B fp16/bf16 weights + 2 B grads + K = 12 B optimizer state
  (4 B fp32 master weights + 4 B Adam m + 4 B Adam v)  ->  16 B  (Rajbhandari et al. 2019, ZeRO, arXiv:1910.02054).
  Per-GPU memory for ZeRO-1/2/3: 4Ψ+KΨ/N, 2Ψ+(2+K)Ψ/N, (4+K)Ψ/N, using the paper's example Ψ = 7.5B, N_d = 64.
  Communication per step in units of Ψ (paper, section 7): DP 2Ψ, ZeRO-1/2 2Ψ, ZeRO-3 3Ψ.
  The red line is an "80 GB" H100: 80 GiB of HBM = 85.9e9 bytes on this 1 GB = 1e9 B axis."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

# ---- the model -------------------------------------------------------------
BYTES = [("weights", tr("权重", "weights"), 2), ("signal", tr("梯度", "gradients"), 2), ("optim", tr("fp32 主权重", "fp32 master weights"), 4),
         ("optim", tr("Adam 动量 m", "Adam momentum m"), 4), ("optim", tr("Adam 方差 v", "Adam variance v"), 4)]
K = sum(b for r, _, b in BYTES if r == "optim")          # 12
PER = sum(b for *_, b in BYTES)                            # 16
PSI, ND, DRAWN = 7.5e9, 64, 4                               # ZeRO paper example; 4 GPUs drawn
GB, CARD = 1e9, 80 * 2**30
# which byte-columns are split across GPUs in each strategy (column roles in order of BYTES)
cols = [r for r, _, b in BYTES for _ in range(b)]           # 16 role names, one per byte
STRATS = [  # name, sub, split roles, memory formula (bytes per GPU), formula text, comm (units of Ψ), comm text
    (tr("数据并行 DP", "Data parallel"), tr(["每张卡存全套"], ["full copy per GPU"]), set(), lambda N: PER * PSI, "16Ψ", 2,
     tr("2Ψ（梯度 all-reduce）", "2Ψ (all-reduce)")),
    ("ZeRO-1", tr(["切开优化器状态"], ["splits the", "optimizer state"]), {"optim"}, lambda N: 4 * PSI + K * PSI / N, "4Ψ + 12Ψ/N", 2,
     tr("2Ψ，与 DP 相同", "2Ψ, same as DP")),
    ("ZeRO-2", tr(["再切开梯度"], ["also splits", "the gradients"]), {"optim", "signal"}, lambda N: 2 * PSI + (2 + K) * PSI / N, "2Ψ + 14Ψ/N", 2,
     tr("2Ψ，与 DP 相同", "2Ψ, same as DP")),
    ("ZeRO-3 / FSDP", tr(["连权重也切开"], ["also splits", "the weights"]), {"optim", "signal", "weights"}, lambda N: (4 + K) * PSI / N, "16Ψ/N", 3,
     tr("3Ψ（≈1.5×）", "3Ψ (≈1.5×)")),
]
mem = [s[3](ND) for s in STRATS]
# bytes per GPU split by role (weights, grads, optimizer state)
parts = [[b * PSI / (ND if role in s[2] else 1) for role, b in (("weights", 2), ("signal", 2), ("optim", K))] for s in STRATS]
assert all(abs(sum(p) - m) < 1 for p, m in zip(parts, mem))
held_cells = [sum(DRAWN if c not in s[2] else 1 for c in cols) for s in STRATS]   # filled cells of the 16x4 grid

# ---- page ------------------------------------------------------------------
W, H = 1000, 884
S = Fig(W, H, "zer", tr("每参数 16 字节，以及 ZeRO 怎样把它切开", "16 bytes per parameter, and how ZeRO splits them"),
        tr("上：混合精度 Adam 训练中一个参数占用的 16 个字节，其中 12 个是优化器状态。下：数据并行与 ZeRO 1、2、3 级中，每张 GPU 保存哪些分片，以及 75 亿参数、64 张卡时每卡显存与通信量。",
           "Top: the 16 bytes one parameter takes in mixed-precision Adam training, 12 of them optimizer state. Bottom: which shards each GPU stores under data parallelism and ZeRO stages 1 to 3, with memory per GPU and traffic for 7.5 billion parameters on 64 GPUs."))
S.heading(tr("每个参数 16 字节：谁占了显存，ZeRO 又切掉了谁", "16 bytes per parameter: what they are, and what ZeRO splits"),
          tr("混合精度 + Adam 训练；下半部分用 ZeRO 论文的例子：Ψ = 75 亿参数，64 张卡做数据并行。",
             "Mixed precision with Adam. The lower half uses the ZeRO paper's example: Ψ = 7.5B parameters on 64 GPUs."))

# ---- panel A: one parameter, 16 bytes
S.text(28, 116, tr("① 一个参数要存 16 个字节", "① One parameter takes 16 bytes"), 21, 700)
cw, gap, rx0, ry, rh = 44, 3, 60, 176, 40
x = rx0
spans = []
for role, name, b in BYTES:
    x_start = x
    for _ in range(b):
        S.rect(x, ry, cw, rh, C[role][1] if role != "optim" else C[role][0], stroke=C[role][2], sw=1.2, rx=3)
        x += cw + gap
    spans.append((x_start, x - gap, role, name, b))
row_end = x - gap
for x0, x1, role, name, b in spans:                       # brackets under each group
    yb = ry + rh + 8
    S.raw(f'<path d="M{x0+2} {yb}V{yb+7}H{x1-2}V{yb}" fill="none" stroke="{C[role][2]}" stroke-width="1.6"/>')
    S.text((x0 + x1) / 2, yb + 30, tr(f"{name} {b} B", name), 17, 600, "middle", C[role][3])
if LANG == "zh":
    for k in (0, 1):
        S.text((spans[k][0] + spans[k][1]) / 2, ry + rh + 60, "bf16", 16, 400, "middle", SOFT)
    S.text((spans[2][0] + spans[4][1]) / 2, ry + rh + 60, "fp32，每个 4 字节", 16, 400, "middle", SOFT)
else:
    for k, (x0, x1, *_, b) in enumerate(spans):
        S.text((x0 + x1) / 2, ry + rh + 60, f"{b} B, {'bf16' if k < 2 else 'fp32'}", 16, 400, "middle", SOFT)
# bracket over the optimizer state
ox0, ox1 = spans[2][0], spans[4][1]
S.raw(f'<path d="M{ox0+2} {ry-8}V{ry-15}H{ox1-2}V{ry-8}" fill="none" stroke="{C["optim"][2]}" stroke-width="1.8"/>')
S.text((ox0 + ox1) / 2, ry - 24, tr(f"优化器状态 K = {K} 字节，占 {100*K/PER:.0f}%", f"optimizer state K = {K} bytes, {100*K/PER:.0f}% of the total"),
       18, 700, "middle", C["optim"][3])
S.text(row_end + 18, ry + 28, f"= {PER} B", 22, 700)
S.text(row_end + 18, ry + 58, tr(f"70B 模型：{PER*70e9/1e12:.2f} TB", f"70B model: {PER*70e9/1e12:.2f} TB"), 16, 600, fill=SOFT)
S.text(row_end + 18, ry + 82, tr("（不含激活）", "(no activations)"), 16, 400, fill=SOFT)

# ---- panel B: who holds what
by = 340
S.line(0, by - 26, W, by - 26, "#CBD2D9", 1.5)
S.text(28, by + 12, tr("② 数据并行时每张卡存什么（实际 64 张，图中只画 4 张）", "② What each GPU stores (64 GPUs in the example, 4 drawn)"), 21, 700)
S.text(28, by + 40, tr("方格：16 列 = 上面的 16 个字节，4 行 = 参数平均分成 4 段。实心 = 本卡保存；空心 = 存在别的卡上。",
                       "Columns = the 16 bytes above, rows = the parameters cut into 4 shards. Filled = stored here; empty = kept on another GPU."),
       16, 400, fill=SOFT)
gx0, cardw, cardgap = 178, 132, 8
gw, gh = 7.2, 13             # one grid cell
hy = by + 82
for k in range(DRAWN):
    S.text(gx0 + k * (cardw + cardgap) + cardw / 2, hy, f"GPU {k+1}", 17, 600, "middle")
mx0 = gx0 + DRAWN * (cardw + cardgap) + 10
S.text(mx0, hy - 20, tr("每卡显存", "memory per GPU"), 17, 700)
S.text(mx0, hy, tr(f"Ψ = 75 亿，N = {ND}", f"Ψ = 7.5B, N = {ND}"), 16, 400, fill=SOFT)
scale = 150 / (mem[0] / GB)     # px per GB: 150 px for 120 GB
rowh = 98
for i, (name, sub, split, _, ftxt, comm, ctxt) in enumerate(STRATS):
    y = hy + 20 + i * rowh
    S.text(28, y + 30 - 9 * (len(sub) - 1), name, 19, 700)
    for k, s in enumerate(sub):
        S.text(28, y + 54 - 9 * (len(sub) - 1) + 20 * k, s, 16, 400, fill=SOFT)
    for k in range(DRAWN):
        cx = gx0 + k * (cardw + cardgap)
        S.rect(cx, y + 4, cardw, 4 * gh + 16, "#F6F8FA", "#B9C1CA", 1.2, 6)
        for c, role in enumerate(cols):
            for r in range(DRAWN):
                xx, yy = cx + 8.5 + c * gw, y + 12 + r * gh
                mine = role not in split or r == k
                if mine:
                    fill = C[role][1] if role != "optim" else C[role][0]
                    S.rect(xx, yy, gw - 1.2, gh - 1.8, fill, stroke=C[role][2], sw=0.7, rx=1)
                else:
                    S.rect(xx, yy, gw - 1.2, gh - 1.8, "#fff", stroke="#C9D0D7", sw=0.7, rx=1)
    xb = mx0                    # memory bar, stacked by role, to scale
    for role, part in zip(("weights", "signal", "optim"), parts[i]):
        wpx = part / GB * scale
        S.rect(xb, y + 8, wpx, 16, C[role][1] if role != "optim" else C[role][0], stroke="none", sw=0, rx=0)
        xb += wpx
    S.rect(mx0, y + 8, xb - mx0, 16, "none", stroke=C["optim"][2], sw=0.8, rx=1)
    v = mem[i] / GB
    S.text(xb + 8, y + 22, f"{v:.1f} GB" if v < 100 else f"{v:.0f} GB", 18, 700)
    S.text(mx0, y + 46, ftxt, 16, 500, fill=SOFT)
    if mem[i] > CARD:
        xc = mx0 + CARD / GB * scale
        S.line(xc, y + 1, xc, y + 31, FORCE, 2.2)
        S.text(mx0 + 52, y + 46, tr("红线 = 一张 80 GB 卡", "red: one 80 GB card"), 16, 600, fill=FORCE)
    S.text(mx0, y + 70, tr("通信 ", "traffic ") + ctxt, 16, 400)
S.foot(tr("方格按 4 张卡画，右侧显存按 64 张卡算；只算模型状态，未计激活、临时缓冲与碎片。GB = 10⁹ 字节；80 GB 卡的 HBM 为 80 GiB ≈ 86 GB。",
          "Grids drawn for 4 GPUs, memory computed for 64. Model states only: no activations or buffers. GB = 10⁹ bytes; an 80 GB card"), H - 40)
S.foot(tr("通信按每步每卡收发的元素数计（ZeRO 论文第 7 节）。数字由脚本计算：Rajbhandari et al. 2019，arXiv:1910.02054。",
          "has 80 GiB ≈ 86 GB. Traffic = elements each GPU sends per step (ZeRO paper, section 7: Rajbhandari et al. 2019, arXiv:1910.02054)."))

if __name__ == "__main__":
    print(f"K={K}, per-param={PER} B, 70B -> {PER*70e9/1e12:.3f} TB")
    for s, m, h in zip(STRATS, mem, held_cells):
        print(f"{s[0]:<14} {m/GB:7.2f} GB/GPU   drawn grid: {h}/64 cells = {h/64*16:.2f} B/param at N=4   comm {s[5]}Ψ")
    save(S, "zero_memory")
