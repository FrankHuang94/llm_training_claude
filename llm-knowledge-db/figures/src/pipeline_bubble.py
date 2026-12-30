"""The pipeline-parallel "bubble".
Every cell is placed by a small list-scheduling simulator, not by hand:
  p = 4 stages (GPUs), m = 8 micro-batches, forward = 1 slot, backward = 2 slots (illustrative ratio).
  Each GPU runs its ops in a fixed order; an op starts when the GPU is free and its inputs are ready
  (forward needs the previous stage's forward, backward needs the next stage's backward).
  Orders: GPipe (all F then all B), 1F1B / PipeDream-Flush (p-r-1 warm-up forwards, then alternate),
  interleaved 1F1B with v = 2 model chunks per GPU (Megatron-LM order: (p-r-1)*2 + (v-1)*p warm-up forwards on
  rank r; Narayanan et al. 2021, arXiv:2104.04473, and megatron/core/pipeline_parallel/schedules.py).
  Communication time is ignored."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

P, M, V = 4, 8, 2
FU, BU = 2, 4            # half-slots: forward 1 slot, backward 2 slots (whole stage)


def simulate(orders, dur, deps):
    end, start = {}, {}
    ptr, free = [0] * len(orders), [0] * len(orders)
    left = sum(len(o) for o in orders)
    while left:
        moved = False
        for r, ops in enumerate(orders):
            while ptr[r] < len(ops):
                op = ops[ptr[r]]
                ds = deps(op)
                if not all(d in end for d in ds):
                    break
                start[op] = max([free[r]] + [end[d] for d in ds])
                end[op] = free[r] = start[op] + dur(op)
                ptr[r] += 1
                left -= 1
                moved = True
        assert moved, "deadlock"
    return start, end


def gpipe():
    return [[("F", r, j, 0) for j in range(M)] + [("B", r, j, 0) for j in range(M)] for r in range(P)]


def one_f_one_b():
    orders = []
    for r in range(P):
        w = min(P - r - 1, M)
        ops, f, b = [("F", r, j, 0) for j in range(w)], w, 0
        while f < M:
            ops += [("F", r, f, 0), ("B", r, b, 0)]
            f, b = f + 1, b + 1
        ops += [("B", r, j, 0) for j in range(b, M)]
        orders.append(ops)
    return orders


def interleaved():
    tot = M * V
    fid = lambda k: ((k % (P * V)) // P, (k // (P * V)) * P + k % P)
    bid = lambda k: (V - 1 - (k % (P * V)) // P, (k // (P * V)) * P + k % P)
    orders = []
    for r in range(P):
        w = min((P - r - 1) * 2 + (V - 1) * P, tot)
        ops = [("F", r, fid(k)[1], fid(k)[0]) for k in range(w)]
        for i in range(tot - w):
            ops += [("F", r, fid(w + i)[1], fid(w + i)[0]), ("B", r, bid(i)[1], bid(i)[0])]
        ops += [("B", r, bid(i)[1], bid(i)[0]) for i in range(tot - w, tot)]
        orders.append(ops)
    return orders


def deps_for(v):
    last = P * v - 1

    def deps(op):
        kind, r, j, c = op
        vs = c * P + r                                   # virtual stage index
        if kind == "F":
            return [] if vs == 0 else [("F", (vs - 1) % P, j, (vs - 1) // P)]
        d = [("F", r, j, c)]
        if vs < last:
            d.append(("B", (vs + 1) % P, j, (vs + 1) // P))
        return d
    return deps


RUNS = []
for key, title, note, orders, v in [
        ("gpipe", "GPipe", tr("先让 8 个微批次全部前向，再全部反向", "all 8 micro-batches forward first, then all backward"), gpipe(), 1),
        ("1f1b", "1F1B", tr("预热后一前一后交替：空闲不变，激活少了", "after warm-up, forward and backward alternate: same idle time, fewer activations"), one_f_one_b(), 1),
        ("int", tr("交错 1F1B（v = 2）", "Interleaved 1F1B (v = 2)"), tr("每卡分管两块不相邻的层：空闲减半", "each GPU holds two separate chunks of layers: half the idle time"), interleaved(), V)]:
    fu, bu = FU // v, BU // v
    st, en = simulate(orders, lambda op: fu if op[0] == "F" else bu, deps_for(v))
    T = max(en.values())
    busy = sum(fu if o[0] == "F" else bu for o in orders[0])
    # activations held on GPU 1 over time, in whole-stage units (a chunk holds 1/v of the layers)
    ev = sorted([(en[o], 1 if o[0] == "F" else -1) for o in orders[0]], key=lambda e: (e[0], e[1]))
    trace, cur = [(0, 0)], 0
    for t, d in ev:
        cur += d
        trace.append((t, cur / v))
    peak = max(c for _, c in trace)
    RUNS.append(dict(key=key, title=title, note=note, orders=orders, v=v, st=st, en=en, T=T, busy=busy,
                     idle=T - busy, trace=trace, peak=peak, fu=fu, bu=bu))

# ---- page ------------------------------------------------------------------
W, H = 1000, 990
S = Fig(W, H, "pip", tr("流水线并行的气泡", "The pipeline-parallel bubble"),
        tr("4 张卡、8 个微批次的三种流水线调度时间表：GPipe、1F1B 与交错 1F1B。灰色斜线格为空闲。GPipe 与 1F1B 的总时长相同，1F1B 只减少了第 1 张卡同时保存的激活；交错调度把空闲减半。",
           "Timelines of three pipeline schedules for 4 GPUs and 8 micro-batches: GPipe, 1F1B and interleaved 1F1B. Hatched gray is idle time. GPipe and 1F1B take equally long and 1F1B only reduces the activations GPU 1 has to hold; the interleaved schedule halves the idle time."))
S.heading(tr("流水线并行的“气泡”：卡在等什么？", "The pipeline “bubble”: what are the GPUs waiting for?"),
          tr(f"p = {P} 张卡各管一段层，m = {M} 个微批次；前向 1 格、反向 2 格（示意）。数字格 = 微批次编号。",
             f"p = {P} GPUs hold one stage each, m = {M} micro-batches (numbered). Forward = 1 slot, backward = 2 (illustrative)."))
x0, unit = 112, 10.7                 # unit = px per half-slot
rh, rg = 24, 4
y = 98
fwd, bwd = C["cache"], C["signal"]
idle_fill = S.hatch("idle", gap=6, bg=C["idle"][0])
for R in RUNS:
    v = R["v"]
    S.text(28, y + 22, R["title"], 21, 700)
    S.text(28 + text_width(R["title"], 21) + 16, y + 22, R["note"], 17, 400, fill=SOFT)
    gy = y + 38
    for r in range(P):
        yy = gy + r * (rh + rg)
        S.text(x0 - 12, yy + 18, f"GPU {r+1}", 16, 500, "end")
        S.rect(x0, yy, R["T"] * unit, rh, idle_fill, stroke=C["idle"][2], sw=0.8, rx=2)
        for op in R["orders"][r]:
            kind, _, j, c = op
            hue = fwd if kind == "F" else bwd
            fill = hue[1] if c == 0 else hue[0]
            xs, xe = x0 + R["st"][op] * unit, x0 + R["en"][op] * unit
            S.rect(xs, yy, xe - xs, rh, fill, stroke=hue[2], sw=0.9, rx=2)
            if v == 1:
                S.text((xs + xe) / 2, yy + 18, str(j + 1), 16, 600, "middle", "#fff" if c == 0 else INK)
    # end-of-step marker
    xe = x0 + R["T"] * unit
    S.line(xe, gy - 6, xe, gy + P * (rh + rg) - rg + 6, INK, 1.6)
    S.text(xe + 8, gy + 19, tr(f"{R['T']/2:g} 格", f"{R['T']/2:g} slots"), 17, 700)
    S.text(xe + 8, gy + 42, tr("完成一步", "per step"), 16, 400, fill=SOFT)
    if v > 1:   # where GPipe / 1F1B finished
        xg = x0 + RUNS[0]["T"] * unit
        S.line(xg, gy - 6, xg, gy + P * (rh + rg) - rg + 6, MOVE, 1.4, "5 4")
        S.text(xg + 8, gy + 74, tr(f"1F1B 在 {RUNS[0]['T']/2:g} 格结束", f"1F1B ends at {RUNS[0]['T']/2:g}"), 16, 500, fill=SOFT)
    # activation trace for GPU 1
    ty, th, tmax = gy + P * (rh + rg) + 4, 32, 8
    S.text(x0 - 12, ty + 24, tr("GPU 1 激活", "activations"), 16, 500, "end", C["cache"][3])
    S.line(x0, ty + th, x0 + R["T"] * unit, ty + th, "#CBD2D9", 1)
    pts = []
    for (t0, c0), (t1, _) in zip(R["trace"], R["trace"][1:] + [(R["T"], 0)]):
        pts += [(x0 + t0 * unit, ty + th - c0 / tmax * th), (x0 + t1 * unit, ty + th - c0 / tmax * th)]
    S.raw('<path d="M' + "L".join(f"{a:.1f} {b:.1f}" for a, b in pts) + f'L{pts[-1][0]:.1f} {ty+th}L{x0} {ty+th}Z" '
          f'fill="{C["cache"][0]}" stroke="{C["cache"][2]}" stroke-width="1.4"/>')
    S.text(xe + 8, ty + 28, tr(f"峰值 {R['peak']:g} 份", f"peak {R['peak']:g}"), 17, 700, fill=C["cache"][3])
    # stats line
    sy = ty + th + 26
    S.text(28, sy, tr(f"每张卡空闲 {R['idle']/2:g} 格 = 总时长的 {100*R['idle']/R['T']:.1f}%（= 有效计算的 {100*R['idle']/R['busy']:.4g}%）",
                      f"Each GPU idles {R['idle']/2:g} slots = {100*R['idle']/R['T']:.1f}% of the step (= {100*R['idle']/R['busy']:.4g}% of useful compute)"), 17, 600)
    y = sy + 16
    S.line(0, y, W, y, "#E3E7EB", 1.2)
    y += 4

# legend
ly = y + 22
items = [(tr("前向（产生激活）", "forward (makes activations)"), fwd[1], fwd[2], None), (tr("反向（产生梯度）", "backward (makes gradients)"), bwd[1], bwd[2], None),
         (tr("空闲（气泡）", "idle (the bubble)"), idle_fill, C["idle"][2], None), (tr("浅色 = 每卡的第 2 块层", "light: 2nd chunk"), fwd[0], fwd[2], None)]
lx = 28
for lab, fill, st_, _ in items:
    S.rect(lx, ly - 15, 18, 18, fill, stroke=st_, sw=1, rx=3)
    S.text(lx + 26, ly, lab, 16, 400)
    lx += 26 + text_width(lab, 16) + 30

# formulas
fy = ly + 38
S.text(28, fy, tr(f"常写的 (p−1)/m = {P-1}/{M} = {100*(P-1)/M:.1f}% 是“空闲 ÷ 有效计算”；占总时长为 (p−1)/(m+p−1) = {100*(P-1)/(M+P-1):.1f}%。",
                  f"The usual (p−1)/m = {P-1}/{M} = {100*(P-1)/M:.1f}% is idle ÷ useful compute; as a share of the step it is (p−1)/(m+p−1) = {100*(P-1)/(M+P-1):.1f}%."),
       tr(17, 16), 600, fill=FORCE)
S.text(28, fy + 27, tr(f"1F1B 不缩短气泡，只把 GPU 1 的在存激活从 m = {M} 份降到 p = {P} 份。",
                       f"1F1B does not shrink the bubble; it cuts the activations GPU 1 holds from m = {M} to p = {P}."), 17, 400)
S.text(28, fy + 54, tr(f"交错 v = {V} 块：气泡降到 (p−1)/(v·m) = {100*(P-1)/(V*M):.2f}%，代价是段间通信 ×{V}，激活略增（{RUNS[2]['peak']:g} 份）。",
                       f"Interleaving with v = {V} chunks: bubble (p−1)/(v·m) = {100*(P-1)/(V*M):.2f}%, at {V}× the traffic between stages and slightly more activations."), 17 if LANG == "zh" else 16, 400)
S.foot(tr("模拟所得：固定顺序列表调度，忽略通信时间；前向:反向 = 1:2 为示意；交错按 Megatron-LM 的顺序。",
          "Simulated with a fixed-order list schedule that ignores communication time; the interleaved order is Megatron-LM's."), H - 40)
S.foot(tr("“份” = 一个微批次流过整段层留下的激活。来源：Huang et al. 2019（GPipe）；Narayanan et al. 2021（1F1B、交错）。",
          "Activations: GPU 1, in units of one micro-batch through its whole stage. Sources: Huang et al. 2019; Narayanan et al. 2021."))

if __name__ == "__main__":
    for R in RUNS:
        print(f"{R['key']:<6} T={R['T']/2:g} slots  busy={R['busy']/2:g}  idle={R['idle']/2:g}  "
              f"idle/T={R['idle']/R['T']:.4f}  idle/busy={R['idle']/R['busy']:.4f}  peak acts GPU1={R['peak']:g}")
    print(f"formulas: (p-1)/(m+p-1)={(P-1)/(M+P-1):.4f}  (p-1)/m={(P-1)/M:.4f}  (p-1)/(vm)={(P-1)/(V*M):.4f}")
    save(S, "pipeline_bubble")
