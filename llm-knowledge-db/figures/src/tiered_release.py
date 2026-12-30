"""One set of weights behind two levels of safeguards: how requests are routed.
Facts (Anthropic, "Claude Fable 5.2 and Claude Mythos 5.2", 2026-11-09):
  Same underlying model under two names. Fable is generally available; its classifiers block high-risk cyber requests (answered
  by Opus 4.8 instead) and most tasks in research biology (Opus 5), about 55% fewer blocks than Fable 5.1.
  Mythos is open to organizations in the Cyber and Life Sciences Verification Programs and runs "without certain
  cybersecurity or biology safeguards".
  Both fall back to Opus 5 for a small set of AI R&D topics, such as kernels for certain nonstandard accelerators.
  Training-time limit: accelerator-kernel optimization and LLM-architecture improvement held at about Opus 5.5 level during
  training, not at inference; agentic coding, hardware development and traditional ML research not affected.
  Routing rule: y = M_frontier(x) 1[c(x) < tau] + M_fallback(x) 1[c(x) >= tau].
Bar lengths in the training panel are illustrative; there are no numbers to compute in this picture."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

W, H = 1000, 820
S = Fig(W, H, "tier", tr("同一套权重、两档防护：请求怎样被路由", "One set of weights, two levels of safeguards"),
        tr("上：训练时把 AI 研发技能限制在约 Opus 5.5 水平，这个限制写进权重。下：同一套权重以两个名字发布；Fable 5.2 的请求要过网络安全、生物与部分 AI 研发分类器，被拦下的改由 Opus 4.8 或 Opus 5 回答；Mythos 5.2 只对验证计划内的机构开放，部分网络安全与生物防护放开，但部分 AI 研发话题同样回退到 Opus 5。",
           "Top: during training, AI R&D skills are held at about Opus 5.5 level, and that limit is part of the weights. Bottom: the same weights are released under two names. Fable 5.2 requests pass cyber, biology and AI R&D classifiers, and blocked ones are answered by Opus 4.8 or Opus 5. Mythos 5.2 is open only to verified organizations with some cyber and biology safeguards lifted, but a few AI R&D topics still fall back to Opus 5."))
S.heading(tr("同一套权重、两档防护：请求怎样被路由", "One set of weights, two levels of safeguards: who gets what?"),
          tr("Claude Fable 5.2 / Mythos 5.2（2026-11-09）：一次训练、一套权重，按“谁在问、问什么”分流。",
             "Claude Fable 5.2 / Mythos 5.2 (2026-11-09): trained once, then routed by who asks and what they ask."))
blue, teal, gray, pink, tan = C["weights"], C["teacher"], C["idle"], C["other"], C["data"]

# ---------------- the one set of weights (right), shared by both bands
WX, WY, WW, WH = 806, 150, 166, 554
S.rect(WX, WY, WW, WH, blue[1], blue[2], 1.4, 8)
for k in range(1, 12):                                    # a stack of layers
    S.line(WX + 10, WY + k * WH / 12, WX + WW - 10, WY + k * WH / 12, mix(blue[1], "#ffffff", .35), 1)
S.rect(WX + 6, WY + 196, WW - 12, 96, blue[2], "none", 0, 6)
S.text(WX + WW / 2, WY + 228, tr("同一套权重", "same weights"), 20, 700, "middle", "#fff")
S.text(WX + WW / 2, WY + 254, "Fable 5.2", 16, 600, "middle", "#fff")
S.text(WX + WW / 2, WY + 276, "= Mythos 5.2", 16, 600, "middle", "#fff")
S.rect(WX + 6, WY + 318, WW - 12, 56, blue[2], "none", 0, 6)
S.text(WX + WW / 2, WY + 341, tr("训练时的上限", "the training cap"), 16, 500, "middle", "#fff")
S.text(WX + WW / 2, WY + 363, tr("两扇门都带着", "applies to both"), 16, 500, "middle", "#fff")

# ---------------- ① training
S.text(28, 112, tr("① 训练时：有的限制直接写进权重", "① In training: one limit goes into the weights"), 19, 700)
TX0, TY0, TX1, TY1 = 28, 126, 724, 266
S.rect(TX0, TY0, TX1 - TX0, TY1 - TY0, "#FBFCFD", "#CBD2D9", 1.2, 6)
S.text(TX0 + 14, TY0 + 26, tr("训练运行", "training run"), 17, 700)
BX0, BX1, CAP = 330, 700, 530
S.text(TX0 + 14, TY0 + 58, tr("智能体编码、硬件、传统 ML 研究等", "agentic coding, hardware, ML ..."), 16, 500)
S.rect(BX0, TY0 + 42, BX1 - BX0, 22, blue[0], blue[2], 1, 3)
S.text(TX0 + 14, TY0 + 112, tr("AI 研发：加速器算子优化、", "AI R&D: accelerator kernels,"), 16, 500)
S.text(TX0 + 14, TY0 + 132, tr("LLM 架构改进", "LLM architecture improvement"), 16, 500)
S.rect(BX0, TY0 + 104, CAP - BX0, 22, blue[0], blue[2], 1, 3)
S.rect(CAP, TY0 + 104, BX1 - CAP, 22, S.hatch("idle", 7, 45, "#F3F5F7", 0.9), gray[2], 1, 3, 'stroke-dasharray="4 3"')
S.line(CAP, TY0 + 96, CAP, TY0 + 134, INK, 3)
S.text(CAP - 8, TY0 + 92, tr("约 Opus 5.5 水平", "about Opus 5.5 level"), 16, 700, "end")
S.text(CAP + 12, TY0 + 121, tr("训练中不让它学上去", "held back in training"), 16, 500, fill=gray[3], halo=True)
S.arrow((TX1, TY0 + 59), (WX - 4, TY0 + 59), MOVE, 6, 15, px=True)
S.text(TX1 + 6, TY0 + 46, tr("产出", "yields"), 16, 500, fill=SOFT)

# ---------------- ② serving
S.raw(f'<path d="M0 284H{WX - 20}" stroke="#CBD2D9" stroke-width="1.5"/>')
S.text(28, 316, tr("② 推断时：请求从左往右，按“谁在问、问什么”分流", "② When serving: requests are routed on their way in"), 19, 700)


def person(x, y, col):
    S.raw(f'<circle cx="{x}" cy="{y - 14}" r="9" fill="{col[0]}" stroke="{col[2]}" stroke-width="1.3"/>'
          f'<path d="M{x - 15} {y + 16}Q{x - 15} {y - 3} {x} {y - 3}Q{x + 15} {y - 3} {x + 15} {y + 16}Z" '
          f'fill="{col[0]}" stroke="{col[2]}" stroke-width="1.3"/>')


def door(x, y, name, sub):
    S.rect(x, y - 30, 176, 60, "#fff", INK, 1.6, 6)
    S.text(x + 88, y - 6, name, 17, 700, "middle")
    S.text(x + 88, y + 18, sub, 16, 500, "middle", SOFT)


# lane A: Fable
ya, GW = 392, 100
person(52, ya + 2, tan)
S.text(52, ya + 40, tr("所有用户", "everyone"), 16, 500, "middle")
S.arrow((72, ya), (106, ya), MOVE, 5, 12, px=True)
door(110, ya, "Claude Fable 5.2", tr("正式开放（GA）", "generally available"))
S.arrow((286, ya), (WX - 4, ya), MOVE, 6, 15, px=True)
S.text(738, ya - 12, tr("放行", "pass"), 16, 500, "middle", SOFT)
gates = [(tr("网络安全", "cyber"), 320), (tr("生物", "biology"), 440), (tr("部分 AI 研发", "some AI R&D"), 560)]
S.text(320, ya - 42, tr("分类器：c(x) ≥ τ 就改道", "classifiers: reroute if c(x) ≥ τ"), 16, 700, fill=teal[3])
for name, gx in gates:
    S.rect(gx, ya - 26, GW, 52, teal[0], teal[2], 1.4, 6)
    S.text(gx + GW / 2, ya + 6, name, tr(16, 15), 700, "middle", teal[3])
# fallbacks
fy, RD = 492, 664                                         # RD: x of the AI R&D gate in the Mythos lane
S.text(306, fy + 23, tr("由较弱的旧模型", "answered by a"), 16, 500, "end", gray[3])
S.text(306, fy + 44, tr("回答：", "weaker model:"), 16, 500, "end", gray[3])
S.rect(320, fy, GW, 54, gray[0], gray[2], 1.3, 6)
S.text(370, fy + 23, "Claude", 16, 600, "middle", gray[3])
S.text(370, fy + 44, "Opus 4.8", 16, 700, "middle", gray[3])
S.rect(440, fy, RD + GW - 440, 54, gray[0], gray[2], 1.3, 6)
S.text((440 + RD + GW) / 2, fy + 33, "Claude Opus 5", 16, 700, "middle", gray[3])
for name, gx in gates:
    S.arrow((gx + GW / 2, ya + 28), (gx + GW / 2, fy - 3), FORCE, 4, 11, px=True)
S.text(320, fy + 80, tr("红箭头 = 被拦下的请求", "red arrows = blocked requests"), 16, 600, fill=FORCE)
S.text(320, fy + 104, tr("5.2 的分类器拦截比 5.1 少约 55%", "about 55% fewer blocks than 5.1"), 16, 400, fill=SOFT)

# lane B: Mythos
yb = 662
person(52, yb + 2, pink)
S.text(52, yb + 40, tr("认证机构", "vetted"), 16, 500, "middle")
if LANG == "en":
    S.text(52, yb + 59, "groups", 16, 500, "middle")
S.arrow((72, yb), (106, yb), MOVE, 5, 12, px=True)
door(110, yb, "Claude Mythos 5.2", tr("仅限验证计划", "verified access"))
S.rect(304, yb - 34, 196, 68, pink[0], pink[2], 1.4, 6)
S.text(402, yb - 10, tr("身份验证：网络安全 /", "identity check: Cyber or"), tr(16, 15), 700, "middle", pink[3])
S.text(402, yb + 14, tr("生命科学验证计划", "Life Sciences program"), tr(16, 15), 700, "middle", pink[3])
S.rect(518, yb - 34, 128, 68, "#fff", teal[2], 1.4, 6, 'stroke-dasharray="6 4"')
S.text(582, yb - 10, tr("部分网络、生物", "some cyber and"), tr(16, 15), 600, "middle", teal[3])
S.text(582, yb + 14, tr("防护放开", "bio limits lifted"), tr(16, 15), 600, "middle", teal[3])
S.rect(RD, yb - 26, GW, 52, teal[0], teal[2], 1.4, 6)
S.text(RD + GW / 2, yb + 6, gates[2][0], tr(16, 15), 700, "middle", teal[3])
S.arrow((286, yb), (304, yb), MOVE, 6, 12, px=True)
S.arrow((500, yb), (518, yb), MOVE, 6, 12, px=True)
S.arrow((646, yb), (RD, yb), MOVE, 6, 12, px=True)
S.arrow((RD + GW, yb), (WX - 4, yb), MOVE, 6, 15, px=True)
S.arrow((RD + GW / 2, yb - 28), (RD + GW / 2, fy + 57), FORCE, 4, 11, px=True)
S.text(RD + GW / 2 - 12, fy + 92, tr("同样回退", "same here"), 16, 600, "end", FORCE)
S.text(WX + WW / 2, WY + WH + 24, tr("两扇门进同一个模型", "two doors, one model"), 16, 600, "middle")

S.foot(tr("示意：条长无数值含义；分类器画成串联，实际级联结构未公开。来源：Anthropic，Claude Fable 5.2 与 Mythos 5.2 发布文（2026-11-09）。",
          "Schematic: bar lengths carry no numbers; the real classifier cascade is not public. Source: Anthropic, Claude Fable 5.2 and"), H - 42)
S.foot(tr("类似做法：OpenAI Daybreak（Red 档另用网络安全专用模型）、Google Fairwind（Gemini 4 先给经审核的防御方）。",
          "Claude Mythos 5.2 (2026-11-09). Similar: OpenAI's Daybreak tiers and Google's Fairwind Program (defenders first)."))

if __name__ == "__main__":
    save(S, "tiered_release")
