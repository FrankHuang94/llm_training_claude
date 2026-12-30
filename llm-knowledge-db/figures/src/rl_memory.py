"""What PPO, DPO and GRPO each keep in memory, and where GRPO gets its baseline.
Numbers come from the model below, not typed in:
  Memory per parameter, Adam + mixed precision: bf16 weights 2 B, bf16 gradients 2 B, fp32 master weights 4 B
  + Adam m 4 B + v 4 B = 12 B of optimizer state -> 16 B for a model being trained, 2 B for a frozen bf16 model
  (same account as zero_memory.py). All models are drawn the same size (illustrative); activations and the
  rollout KV cache are left out.
  GRPO advantage A_i = (r_i - mean) / std over one group (Shao et al. 2024, arXiv:2402.03300); the rewards are an
  illustrative group of G = 8 pass/fail results. DAPO dynamic sampling drops groups whose rewards are all equal
  (Yu et al. 2025, arXiv:2503.14476)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

# ---------------- model: bytes per parameter
WB, GB_, OB, FB = 2, 2, 12, 2            # weights, grads, optimizer state (trainable); frozen weights
TRAIN = WB + GB_ + OB                    # 16
METHODS = [  # name, slots: (policy, value, reference, reward) -> "train" | "frozen" | None | special
    ("PPO", ["train", "train", "frozen", "frozen"]),
    ("DPO", ["train", None, "frozen", "pairs"]),
    ("GRPO", ["train", None, "frozen", "verifier"]),
]
per_param = {n: sum(TRAIN if s == "train" else FB if s == "frozen" else 0 for s in sl) for n, sl in METHODS}
NPAR = 7e9                               # example model size for the GB figure (illustrative)

# ---------------- model: GRPO group statistics
r_mix = np.array([1, 0, 0, 1, 0, 0, 0, 1], float)
r_all = np.ones(8)
EPS = 1e-4                               # small constant implementations add to std


def adv(r, ddof=0):
    s = r.std(ddof=ddof)
    return (r - r.mean()) / (s + EPS), r.mean(), s


A_mix, m_mix, s_mix = adv(r_mix)
A_mix1, _, s_mix1 = adv(r_mix, 1)
A_all, m_all, s_all = adv(r_all)

W, H = 1000, 1000
S = Fig(W, H, "rlm", tr("PPO、DPO、GRPO 的显存占用与 GRPO 的组内基线", "Memory of PPO, DPO and GRPO, and GRPO's group baseline"),
        tr("上：三种方法在同一张卡上常驻的模型，按每参数字节数按比例画出；训练中的模型带梯度与优化器状态，冻结模型只有权重。下：GRPO 对同一 prompt 采样 8 个回答，用组内均值作基线、除以标准差得到优势；全对组的优势全为 0。",
           "Top: the models each method keeps in memory, drawn to scale in bytes per parameter; a model in training carries gradients and optimizer state, a frozen one only weights. Bottom: GRPO samples 8 answers to one prompt, uses the group mean as baseline and divides by the standard deviation; if all answers are correct, every advantage is 0."))
S.heading(tr("PPO、DPO、GRPO 各要把什么放进显存？", "What do PPO, DPO and GRPO each keep in memory?"),
          tr("四个模型一样大（示意）。训练中的模型每参数 16 字节，冻结的只要 2 字节。",
             "All models drawn the same size (illustrative). In training a model takes 16 bytes per parameter, frozen only 2."))

# ================= top: memory rows
x0, u, gap, bh = 150, 40, 10, 44         # u px per 2 bytes
slot_x = [x0, x0 + 8 * u + gap, x0 + 16 * u + 2 * gap, x0 + 17 * u + 2 * gap + 6]
blue, org, pur, teal, tan, gray = C["weights"], C["signal"], C["optim"], C["teacher"], C["data"], C["idle"]
rows_y = [150, 250, 350]
S.text(28, 112, tr("① 显存里常驻什么（宽度 ∝ 每参数字节数）", "① What stays in memory (width ∝ bytes per parameter)"), 19, 700)


def trainable(x, y, name):
    S.rect(x, y, u, bh, blue[1], blue[2], 1)
    S.text(x + u / 2, y + 28, tr("权重", "wts"), 16, 600, "middle", "#fff")
    S.rect(x + u, y, u, bh, org[1], org[2], 1)
    S.text(x + 1.5 * u, y + 28, tr("梯度", "grad"), 16, 600, "middle", "#fff")
    S.rect(x + 2 * u, y, 6 * u, bh, pur[0], pur[2], 1)
    S.text(x + 5 * u, y + 28, tr("优化器状态 12 B", "optimizer state 12 B"), 16, 500, "middle", pur[3])
    S.text(x, y - 10, name, 17, 700, fill=blue[3])


def ghost(x, y, w, lines):
    S.rect(x, y, w, bh, "#fff", gray[2], 1.3, extra='stroke-dasharray="6 4"')
    for k, t in enumerate(lines):
        S.text(x + w / 2, y + (28 if len(lines) == 1 else 19 + 19 * k), t, 16, 500, "middle", gray[3])


for (name, slots), y in zip(METHODS, rows_y):
    b = per_param[name]
    S.text(28, y + 17, name, 22, 700)
    S.text(28, y + 40, tr(f"{b} B/参数", f"{b} B/param"), 16, 600)
    S.text(28, y + 60, tr(f"7B：{b * NPAR / 1e9:.0f} GB", f"7B: {b * NPAR / 1e9:.0f} GB"), 16, 400, fill=SOFT)
    trainable(slot_x[0], y, tr("策略（训练）", "policy (training)"))
    if slots[1] == "train":
        trainable(slot_x[1], y, tr("价值模型（训练）", "value model (training)"))
    elif name == "DPO":
        ghost(slot_x[1], y, 8 * u, [tr("无价值模型、训练中不采样", "no value model, no sampling")])
    else:
        ghost(slot_x[1], y, 8 * u, tr(["无价值模型：省 16 B/参数", "基线改用组内均值（见下）"], ["no value model: 16 B/param saved,", "baseline = group mean (see below)"]))
    S.rect(slot_x[2], y, u, bh, teal[1], teal[2], 1)
    S.text(slot_x[2] + u / 2, y + 28, tr("参考", "ref"), 16, 600, "middle", "#fff")
    S.text(slot_x[2], y - 10, tr("冻结", "frozen"), 17, 700, fill=teal[3])
    rx = slot_x[3]
    if slots[3] == "frozen":
        S.rect(rx, y, u, bh, teal[1], teal[2], 1)
        S.text(rx + u / 2, y + 28, tr("奖励", "RM"), 16, 600, "middle", "#fff")
    elif slots[3] == "pairs":
        for k, t in enumerate(tr(("更好 y_w", "更差 y_l"), ("better y_w", "worse y_l"))):
            S.rect(rx, y + k * 23, 124, 21, tan[0], tan[2], 1, 3)
            S.text(rx + 8, y + 15 + k * 23, t, 16, 500, fill=tan[3])
        S.text(rx + tr(0, 12), y - 10, tr("离线偏好对", "offline pairs"), 17, 700, fill=tan[3])
    else:  # rule-based verifier: a small program, not a model
        S.rect(rx, y, 130, bh, "#F6F8FA", gray[2], 1.2, 4)
        S.rect(rx, y, 130, 10, gray[0], gray[2], 1, 2)
        for k in range(3):
            S.raw(f'<circle cx="{rx + 8 + 7 * k}" cy="{y + 5}" r="2" fill="{gray[2]}"/>')
        S.raw(f'<text x="{rx + 8}" y="{y + 33}" font-size="16" font-family="DejaVu Sans Mono, monospace" '
              f'fill="{INK}">ans==42→1/0</text>')
        S.text(rx + tr(0, 12), y - 10, tr("验证器（程序）", "verifier (code)"), 17, 700, fill=gray[3])

# legend
ly = 448
items = [(blue[1], blue[2], tr("权重 2 B（bf16）", "weights 2 B (bf16)")), (org[1], org[2], tr("梯度 2 B", "gradients 2 B")),
         (pur[0], pur[2], tr("优化器 12 B（fp32 主权重 + m + v）", "optimizer 12 B (fp32 master + m + v)")), (teal[1], teal[2], tr("冻结模型 2 B", "frozen model 2 B"))]
lx = 28
for fill, edge, t in items:
    S.rect(lx, ly - 14, 18, 18, fill, edge, 1, 3)
    S.text(lx + 26, ly, t, 16, 400)
    lx += 26 + text_width(t, 16) + tr(24, 16)
S.rect(lx, ly - 14, 18, 18, "#fff", gray[2], 1.3, 3, 'stroke-dasharray="4 3"')
S.text(lx + 26, ly, tr("不需要", "not needed"), 16, 400)

# ================= bottom: GRPO group
S.raw(f'<path d="M0 478H{W}" stroke="#CBD2D9" stroke-width="1.5"/>')
S.text(28, 514, tr("② GRPO 的基线从哪来：同一道题采 G = 8 个回答，彼此比较", "② Where GRPO's baseline comes from: G = 8 answers to one question, compared with each other"), 19, 700)
base_r, rs = 704, 56                      # reward bars: baseline y, px per reward unit
zero_a, sa = 818, 44                      # advantage bars: zero line y, px per unit


def group(xl, cw, r, A, mean, std, title, narrow=False):
    n = len(r)
    xr = xl + n * cw
    S.text(xl, 548, title, 17, 700)
    S.rect(xl, 560, n * cw - 6, 22, tan[0], tan[2], 1, 3)
    S.text(xl + (n * cw - 6) / 2, 577, tr("prompt（同一道题）", "prompt (one question)"), 16, 500, "middle", tan[3])
    for i in range(n):
        cx = xl + i * cw + (cw - 6) / 2
        S.line(cx, 582, cx, 592, MOVE, 1)
        bw = cw - 18
        for k in range(4):            # the sampled answer: a short strip of policy tokens
            S.rect(cx - bw / 2, 592 + k * 6, bw, 4, blue[0] if k % 2 else blue[1], "none", 0, 1)
        ok = r[i] > .5
        my = 630
        if ok:
            S.raw(f'<path d="M{cx-7:.1f} {my:.1f}L{cx-2:.1f} {my+6:.1f}L{cx+8:.1f} {my-7:.1f}" stroke="{INK}" '
                  f'stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
        else:
            S.raw(f'<path d="M{cx-6:.1f} {my-6:.1f}L{cx+6:.1f} {my+6:.1f}M{cx+6:.1f} {my-6:.1f}L{cx-6:.1f} {my+6:.1f}" '
                  f'stroke="{gray[2]}" stroke-width="2.6" stroke-linecap="round"/>')
        # reward bar
        h = r[i] * rs
        if h:
            S.rect(cx - bw / 2, base_r - h, bw, h, org[0], org[2], 1, 2)
        S.text(cx, base_r + 20, f"{r[i]:.0f}", 16, 700, "middle", org[3])
        # advantage bar
        a = A[i]
        if abs(a) > 1e-9:
            y0, hh = (zero_a - a * sa, a * sa) if a > 0 else (zero_a, -a * sa)
            S.rect(cx - bw / 2, y0, bw, hh, org[1], org[2], 1, 2)
            S.text(cx, zero_a - a * sa - 8 if a > 0 else zero_a - a * sa + 20, f"{a:+.2f}".replace("-", "−"),
                   16, 600, "middle")
    # baseline line and zero line
    ym = base_r - mean * rs
    S.line(xl - 4, base_r, xr - 2, base_r, INK, 1.2)
    S.line(xl - 4, ym, xr - 2, ym, INK, 1.6, "6 4")
    S.line(xl - 4, zero_a, xr - 2, zero_a, INK, 1.2)
    return ym


# left: mixed group
xl, cw = 150, 62
ym = group(xl, cw, r_mix, A_mix, m_mix, s_mix, tr("3 对 5 错：有对比，有信号", "3 right, 5 wrong: contrast, so there is a signal"))
S.text(28, 606, tr("回答", "answer"), 16, 500, fill=SOFT)
S.text(28, 636, tr("验证", "check"), 16, 500, fill=SOFT)
S.text(28, 690, tr("奖励 r", "reward r"), 16, 500, fill=SOFT)
S.text(28, zero_a + 6, tr("优势 Â", "advantage Â"), 16, 500, fill=SOFT)
S.text(xl + 5.5 * cw - 3, ym - 7, tr(f"均值 {m_mix:.3f} = 基线", f"mean {m_mix:.3f} = baseline"), 16, 700, "middle", halo=True)
S.text(xl, 902, tr(f"Â = (r − {m_mix:.3f}) / {s_mix:.3f}（标准差）；8 个优势之和 = 0", f"Â = (r − {m_mix:.3f}) / {s_mix:.3f} (standard deviation); the 8 sum to 0"), 16, 500)
S.text(xl, 926, tr("对的回答被推高、错的被压低，不需要价值模型来估基线", "right answers go up, wrong ones down; no value model needed"), 16, 400, fill=SOFT)

# right: all-correct group
xr0, cw2 = 694, 36
ym2 = group(xr0, cw2, r_all, A_all, m_all, s_all, tr("8 对 0 错：没有对比", "8 right, 0 wrong: no contrast"))
S.line(xr0 - 4, zero_a, xr0 + 8 * cw2 - 2, zero_a, FORCE, 3)
S.text(xr0, zero_a - 16, tr("8 个优势全为 0", "all 8 advantages are 0"), 16, 700, fill=FORCE)
S.text(xr0, 856, tr(f"均值 = 1，标准差 = {s_all:.0f}", f"mean = 1, std = {s_all:.0f}"), 16, 600, fill=FORCE)
S.text(xr0, 880, tr("Â = 0 /（0 + ε）= 0：没有学习信号", "Â = 0 / (0 + ε) = 0: nothing to learn"), 16, 600, fill=FORCE)
S.text(xr0, 904, tr("DAPO 动态采样：丢弃全对/全错组", "DAPO drops all-right and all-wrong"), 16, 500)
S.text(xr0, 928, tr("并补采，直到批次装满", "groups and samples more"), 16, 500)
S.line(672, 540, 672, 935, "#CBD2D9", 1.2)

alt = f"{A_mix1[0]:+.2f}/{A_mix1[1]:+.2f}".replace("-", "−")
S.foot(tr(f"示意：模型等大、奖励序列为假设；不含激活与生成用的 KV 缓存。标准差取总体标准差，若除以 G−1 则为 {alt}。",
          f"Illustrative: equal model sizes, assumed rewards; no activations or KV cache. Population std; dividing by G−1 gives {alt}."), H - 42)
S.foot(tr("实现中分母加小量 ε 防 0/0。DPO 的参考 log-prob 可预先算好；DAPO 去掉 KL 项后可不载入参考模型。",
          "ε avoids 0/0. DPO can precompute the reference log-probs; without a KL term (DAPO) no reference model is needed."))

if __name__ == "__main__":
    for n, _ in METHODS:
        print(n, per_param[n], "B/param", f"{per_param[n]*NPAR/1e9:.0f} GB @7B")
    print("mixed: mean", m_mix, "std", round(s_mix, 4), "A", np.round(A_mix, 3), "sum", round(A_mix.sum(), 6))
    print("mixed ddof=1: std", round(s_mix1, 4), "A", np.round(A_mix1, 3))
    print("all-correct: mean", m_all, "std", s_all, "A", A_all)
    save(S, "rl_memory")
