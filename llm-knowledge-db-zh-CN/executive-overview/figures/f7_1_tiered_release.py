"""图 7-1 同一套权重、两档防护：请求怎样被路由。
Facts (KB 08_lab_roadmaps/01_anthropic_roadmap.md line 20 and 59; 05_alignment_and_safety/06_frontier_safety_frameworks_and_governance.md
lines 15, 47, 53, 54):
  Claude Fable 5.2 / Mythos 5.2 (2026-11-09): the same underlying model under two safeguard levels.
  Fable: generally available on all platforms; cyber/bio classifiers block ~55% fewer requests than on 5.1;
         blocked cyber requests fall back to Opus 4.8, bio and a few AI R&D topics to Opus 5.
  Mythos: limited to the Cyber and Life Sciences Verification Programs (Mythos 5 lifted cyber safeguards for vetted partners).
  Training-time limit: accelerator-kernel optimization and LLM-architecture improvement held to roughly Opus 5.5 level
         during training, not at inference.
  Routing rule (report ch07): y = M_frontier(x) 1[c(x) < tau] + M_fallback(x) 1[c(x) >= tau].
Bar lengths in the training panel are illustrative; there are no numbers to compute in this picture."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from zh import *

FALLBACK = {"网络安全": "Claude Opus 4.8", "生物": "Claude Opus 5", "部分 AI 研发": "Claude Opus 5"}

W, H = 1000, 820
S = ZSvg(W, H, "f71", "同一套权重、两档防护：请求怎样被路由",
         "上：训练时把 AI 研发技能限制在约 Opus 5.5 水平，这个限制写进权重。下：同一套权重以两个名字发布；"
         "Fable 5.2 的请求要过网络安全、生物与部分 AI 研发分类器，被拦下的改由 Opus 4.8 或 Opus 5 回答；"
         "Mythos 5.2 只对网络安全与生命科学验证计划内的机构开放，网络安全防护放开。")
S.heading("同一套权重、两档防护：请求怎样被路由",
          "Claude Fable 5.2 / Mythos 5.2（2026-11-09）：一次训练、一套权重，按“谁在问、问什么”分流。")
blue, teal, gray, pink, tan = C["weights"], C["teacher"], C["idle"], C["other"], C["data"]

# ---------------- the one set of weights (right), shared by both bands
WX, WY, WW, WH = 806, 150, 160, 554
S.rect(WX, WY, WW, WH, blue[1], blue[2], 1.4, 8)
for k in range(1, 12):                                    # a stack of layers
    S.line(WX + 10, WY + k * WH / 12, WX + WW - 10, WY + k * WH / 12, mix(blue[1], "#ffffff", .35), 1)
S.rect(WX + 14, WY + 196, WW - 28, 96, blue[2], "none", 0, 6)
S.text(WX + WW / 2, WY + 228, "同一套权重", 20, 700, "middle", "#fff")
S.text(WX + WW / 2, WY + 254, "Fable 5.2", 16, 600, "middle", "#fff")
S.text(WX + WW / 2, WY + 276, "= Mythos 5.2", 16, 600, "middle", "#fff")
S.rect(WX + 14, WY + 318, WW - 28, 56, blue[2], "none", 0, 6)
S.text(WX + WW / 2, WY + 341, "训练时的上限", 16, 500, "middle", "#fff")
S.text(WX + WW / 2, WY + 363, "两扇门都带着", 16, 500, "middle", "#fff")

# ---------------- ① training
S.text(28, 112, "① 训练时：有的限制直接写进权重", 19, 700)
TX0, TY0, TX1, TY1 = 28, 126, 724, 266
S.rect(TX0, TY0, TX1 - TX0, TY1 - TY0, "#FBFCFD", "#CBD2D9", 1.2, 6)
S.text(TX0 + 14, TY0 + 26, "训练运行", 17, 700)
BX0, BX1, CAP = 330, 700, 530
S.text(TX0 + 14, TY0 + 58, "编码、智能体等其他能力", 16, 500)
S.rect(BX0, TY0 + 42, BX1 - BX0, 22, blue[0], blue[2], 1, 3)
S.text(TX0 + 14, TY0 + 112, "AI 研发：加速器算子优化、", 16, 500)
S.text(TX0 + 14, TY0 + 132, "LLM 架构改进", 16, 500)
S.rect(BX0, TY0 + 104, CAP - BX0, 22, blue[0], blue[2], 1, 3)
S.rect(CAP, TY0 + 104, BX1 - CAP, 22, S.hatch("idle", 7, 45, "#F3F5F7", 0.9), gray[2], 1, 3, 'stroke-dasharray="4 3"')
S.line(CAP, TY0 + 96, CAP, TY0 + 134, INK, 3)
S.text(CAP - 8, TY0 + 92, "约 Opus 5.5 水平", 16, 700, "end")
S.text(CAP + 12, TY0 + 121, "训练中不让它学上去", 16, 500, fill=gray[3], halo=True)
S.arrow((TX1, TY0 + 59), (WX - 4, TY0 + 59), MOVE, 6, 15, px=True)
S.text(TX1 + 6, TY0 + 46, "产出", 16, 500, fill=SOFT)

# ---------------- ② serving
S.raw(f'<path d="M0 284H{WX - 20}" stroke="#CBD2D9" stroke-width="1.5"/>')
S.text(28, 316, "② 推断时：请求从左往右，按“谁在问、问什么”分流", 19, 700)


def person(x, y, col):
    S.raw(f'<circle cx="{x}" cy="{y - 14}" r="9" fill="{col[0]}" stroke="{col[2]}" stroke-width="1.3"/>'
          f'<path d="M{x - 15} {y + 16}Q{x - 15} {y - 3} {x} {y - 3}Q{x + 15} {y - 3} {x + 15} {y + 16}Z" '
          f'fill="{col[0]}" stroke="{col[2]}" stroke-width="1.3"/>')


def door(x, y, name, sub):
    S.rect(x, y - 30, 176, 60, "#fff", INK, 1.6, 6)
    S.text(x + 88, y - 6, name, 17, 700, "middle")
    S.text(x + 88, y + 18, sub, 16, 500, "middle", SOFT)


# lane A: Fable
ya = 382
person(52, ya + 2, tan)
S.text(52, ya + 40, "所有用户", 16, 500, "middle")
S.arrow((72, ya), (106, ya), MOVE, 5, 12, px=True)
door(110, ya, "Claude Fable 5.2", "正式开放（GA）")
S.arrow((286, ya), (WX - 4, ya), MOVE, 6, 15, px=True)
S.text(740, ya - 12, "放行", 16, 500, "middle", SOFT)
gates = [("网络安全", 320), ("生物", 440), ("部分 AI 研发", 560)]
GW = 100
S.text(320, ya - 46, "分类器：c(x) ≥ τ 就改道", 16, 700, fill=teal[3])
for name, gx in gates:
    S.rect(gx, ya - 26, GW, 52, teal[0], teal[2], 1.4, 6)
    S.text(gx + GW / 2, ya + 6, name, 16, 700, "middle", teal[3])
# fallbacks
fy = 492
S.rect(320, fy, GW, 54, gray[0], gray[2], 1.3, 6)
S.text(370, fy + 23, "Claude", 16, 600, "middle", gray[3])
S.text(370, fy + 44, "Opus 4.8", 16, 700, "middle", gray[3])
S.rect(440, fy, 220, 54, gray[0], gray[2], 1.3, 6)
S.text(550, fy + 33, "Claude Opus 5", 16, 700, "middle", gray[3])
for name, gx in gates:
    tx_ = gx + GW / 2
    S.arrow((tx_, ya + 28), (tx_, fy - 3), FORCE, 4, 11, px=True)
S.text(320, fy + 80, "被拦下的请求改由较弱的旧模型回答", 16, 600, fill=FORCE)
S.text(320, fy + 104, "5.2 的分类器拦截比 5.1 少约 55%", 16, 400, fill=SOFT)
S.text(672, fy + 23, "较弱的", 16, 500, fill=gray[3])
S.text(672, fy + 44, "回退模型", 16, 500, fill=gray[3])

# lane B: Mythos
yb = 662
person(52, yb + 2, pink)
S.text(52, yb + 40, "认证机构", 16, 500, "middle")
S.arrow((72, yb), (106, yb), MOVE, 5, 12, px=True)
door(110, yb, "Claude Mythos 5.2", "仅限验证计划")
S.rect(320, yb - 34, 220, 68, pink[0], pink[2], 1.4, 6)
S.text(430, yb - 10, "身份验证：网络安全 /", 16, 700, "middle", pink[3])
S.text(430, yb + 14, "生命科学验证计划", 16, 700, "middle", pink[3])
S.rect(560, yb - 26, GW, 52, "#fff", teal[2], 1.4, 6, 'stroke-dasharray="6 4"')
S.text(560 + GW / 2, yb - 4, "网络安全", 16, 600, "middle", teal[3])
S.text(560 + GW / 2, yb + 17, "防护放开", 16, 600, "middle", teal[3])
S.arrow((286, yb), (320, yb), MOVE, 6, 15, px=True)
S.arrow((540, yb), (560, yb), MOVE, 6, 12, px=True)
S.arrow((660, yb), (WX - 4, yb), MOVE, 6, 15, px=True)

# right-side caption under the weights
S.text(WX + WW / 2, WY + WH + 24, "两扇门进同一个模型", 16, 600, "middle")

S.foot("示意：训练框条长无数值含义；Mythos 是否也放开生物类防护资料未写明，图中不画。来源：Anthropic 发布文（知识库）。", H - 42)
S.foot("类似做法：OpenAI Daybreak（Red 档另用网络安全专用模型）、Google Fairwind（Gemini 4 先给经审核的防御方）。")

if __name__ == "__main__":
    for k, v in FALLBACK.items():
        print(k, "->", v)
    save(S, os.path.join(os.path.dirname(os.path.abspath(__file__)), "f7_1_tiered_release.svg"))
