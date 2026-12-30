"""Where the training signal comes from: SFT, on-policy distillation, RL.
One toy question (3x4+5=?) and one 10-token answer; the student miscopies 4 as 5 at token 3 (illustrative).
Computed below:
  OPD per-token reward r_t = log pi_T(y_t | y_<t) - log pi_S(y_t | y_<t) (Agarwal et al. 2023 GKD; Thinking Machines 2025),
      from illustrative teacher/student probabilities of the student's own tokens.
  RL: verifier gives r = 0 (20 != 17); the GRPO advantage of this answer in the group of rl_memory.py
      (3 of 8 correct, population std) is (0 - 0.375)/0.484 = -0.77, shared by every token.
  Cost: Qwen3 technical report (arXiv:2505.09388), Table 21, Qwen3-8B: on-policy distillation 1,800 GPU-hours and 74.4 on
      AIME'24; RL 17,920 GPU-hours and 67.6. Thinking Machines (2025) replicated the idea: 60 to 70 in about 150 steps."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from style import *

teacher = ["3", "×", "4", "=", "12", "+", "5", "=", "17", tr("。", ".")]
student = ["3", "×", "5", "=", "15", "+", "5", "=", "20", tr("。", ".")]
ERR = 2                                               # index of the miscopied token
p_S = np.array([.90, .95, .40, .98, .90, .90, .95, .98, .85, .90])   # student prob of its own token (illustrative)
p_T = np.array([.95, .97, .02, .99, .97, .95, .97, .99, .95, .95])   # teacher prob of the same token, same prefix
r_opd = np.log(p_T / p_S)
g = np.array([1, 0, 0, 1, 0, 0, 0, 1], float)        # the group of rl_memory.py
A_this = (0 - g.mean()) / g.std()

W, H = 1000, 862
S = Fig(W, H, "sig", tr("训练信号从哪来：SFT、同策略蒸馏、强化学习", "Where the training signal comes from: SFT, on-policy distillation, RL"),
        tr("同一道题、同一个 10 个 token 的回答。SFT 在教师写的 token 上学，推断时学生一旦抄错就进入没练过的前缀；同策略蒸馏让学生自己写，教师对每个 token 打分，只重罚抄错的那个；强化学习也让学生自己写，但最后只得到一个分数，平摊给所有 token。",
           "One question and one 10-token answer. SFT learns from tokens the teacher wrote, so one slip at inference leads into prefixes the student never practiced. In on-policy distillation the student writes and the teacher scores every token, penalizing only the slip. In RL the student also writes but gets a single score, spread over all tokens."))
S.heading(tr("训练信号从哪来：SFT、同策略蒸馏、强化学习", "Where the signal comes from: SFT, on-policy distillation, RL"),
          tr("同一道题 3×4+5=?、同一个 10 个 token 的回答；学生在第 3 个 token 把 4 抄成 5（示意）。",
             "One question, 3×4+5=?, one 10-token answer; the student miscopies 4 as 5 at token 3 (illustrative)."))
tan, blue, teal, org, gray = C["data"], C["weights"], C["teacher"], C["signal"], C["idle"]
ERR_FILL, DRIFT = mix(FORCE, "#ffffff", .86), mix(FORCE, "#ffffff", .93)

PX, PW, TX, TW, TP, TH = 110, 82, 204, 42, 48, 34      # prompt box, token x0, width, pitch, height
tx = lambda i: TX + i * TP
RC = tr(768, 760)                                                 # right column: what the signal is


def prompt(y):
    S.rect(PX, y, PW, TH, tan[0], tan[2], 1, 4)
    S.text(PX + PW / 2, y + 23, "3×4+5=?", 16, 600, "middle", tan[3])


def strip(y, toks, style):
    """style(i) -> (fill, stroke, text color, dash)"""
    for i, t in enumerate(toks):
        fill, stroke, col, dash = style(i)
        S.rect(tx(i), y, TW, TH, fill, stroke, 1.6 if stroke == FORCE else 1, 4,
               f'stroke-dasharray="{dash}"' if dash else "")
        S.text(tx(i) + TW / 2, y + 23, t, 17, 700 if stroke == FORCE else 600, "middle", col)


def side(y, lines):
    for k, (t, w, c) in enumerate(lines):
        S.text(RC, y + k * 24, t, 16, w, fill=c)


teacher_style = lambda i: (tan[0], tan[2], tan[3], None)
student_style = lambda i: (ERR_FILL, FORCE, FORCE, None) if i == ERR else (blue[0], blue[2], blue[3], None)
drift_style = lambda i: ((blue[0], blue[2], blue[3], None) if i < ERR else (ERR_FILL, FORCE, FORCE, None) if i == ERR
                         else (DRIFT, FORCE, INK, "4 3"))
S.line(RC - 12, 100, RC - 12, 764, "#CBD2D9", 1.2)

# ---------------- ① SFT
S.text(28, 112, tr("① SFT（离线蒸馏）：照抄教师写好的答案", "① SFT (offline distillation): copy what the teacher wrote"), 20, 700)
y1 = 128
S.text(28, y1 + 23, tr("训练时", "training"), 16, 500, fill=SOFT)
prompt(y1)
strip(y1, teacher, teacher_style)
for i in range(10):                                     # every token has a target to copy
    S.line(tx(i) + TW / 2, y1 + TH + 2, tx(i) + TW / 2, y1 + TH + 10, tan[2], 1.6)
S.line(tx(0) + TW / 2, y1 + TH + 10, tx(9) + TW / 2, y1 + TH + 10, tan[2], 1.6)
S.text(TX, y1 + TH + 32, tr("教师写的 10 个 token，每个都是可抄的标准答案；前缀永远是教师的", "10 teacher tokens, each a target to copy, on the teacher's own prefix"), 16, 400, fill=SOFT)
y2 = 214
S.text(28, y2 + 23, tr("推断时", "inference"), 16, 500, fill=SOFT)
prompt(y2)
strip(y2, student, drift_style)
S.text(TX, y2 + TH + 26, tr("学生一抄错，后面全是训练里没见过的前缀 → 一路错到 20", "after one slip, every prefix is one it never saw in training → 20"), 16, 600, fill=FORCE)
S.text(TX, y2 + TH + 50, tr("暴露偏差：从没练过从自己的错误里恢复", "exposure bias: it never practiced recovering from its own mistakes"), 16, 400, fill=SOFT)
side(y1 + 10, [(tr("谁写的：教师", "written by: the teacher"), 600, INK), (tr("信号：每 token 1 个目标", "signal: 1 target per token"), 400, INK), (tr("异策略：学的不是自己的轨迹", "off-policy: not its own path"), 400, SOFT)])

# ---------------- ② OPD
S.raw(f'<path d="M0 316H{W}" stroke="#CBD2D9" stroke-width="1.5"/>')
S.text(28, 346, tr("② 同策略蒸馏（OPD）：学生自己写，教师逐 token 打分", "② On-policy distillation: student writes, teacher scores each token"), 20, 700)
y3 = 362
S.text(28, y3 + 23, tr("学生写", "student"), 16, 500, fill=SOFT)
prompt(y3)
strip(y3, student, student_style)
z3, sc3 = y3 + TH + 30, 16                              # zero line for teacher scores, px per nat
S.text(28, z3 + 5, tr("教师打分", "teacher's score"), 16, 500, fill=SOFT)
S.line(TX - 6, z3, tx(9) + TW + 6, z3, INK, 1.2)
for i, r in enumerate(r_opd):
    h = max(abs(r) * sc3, 2)
    yy = z3 - h if r > 0 else z3
    S.rect(tx(i) + 6, yy, TW - 12, h, teal[1], teal[2], 1, 1)
S.text(tx(ERR) + TW + 8, z3 + abs(r_opd[ERR]) * sc3 - 4, f"{r_opd[ERR]:.1f}".replace("-", "−"), 16, 700, fill=teal[3])
lo9, hi9 = r_opd[np.arange(10) != ERR].min(), r_opd[np.arange(10) != ERR].max()
S.text(tx(4), z3 + 24, tr(f"其余 9 个在 {lo9:+.2f}～{hi9:+.2f}，近乎 0", f"the other 9: {lo9:+.2f} to {hi9:+.2f}, almost 0"),
       16, 400, fill=SOFT)
S.text(TX, z3 + 72, tr("教师在学生自己的前缀上打分：只重罚抄错的 5，后面算对的 15、20 不罚", "Scored on the student's own prefix: only the slip is punished"), 16, 600)
side(y3 + 10, [(tr("谁写的：学生自己", "written by: the student"), 600, INK), (tr("信号：每 token 1 个打分", "signal: 1 score per token"), 400, INK), (tr("需要教师的逐 token 概率", "needs teacher probabilities"), 400, SOFT)])

# ---------------- ③ RL
S.raw(f'<path d="M0 534H{W}" stroke="#CBD2D9" stroke-width="1.5"/>')
S.text(28, 564, tr("③ 强化学习（RLVR）：学生自己写，最后只得一个分数", "③ RL (verifiable reward): the student writes and gets one score"), 20, 700)
y4 = 580
S.text(28, y4 + 23, tr("学生写", "student"), 16, 500, fill=SOFT)
prompt(y4)
strip(y4, student, student_style)
rx = tx(9) + TW + 10
S.rect(rx, y4, 40, TH, org[1], org[2], 1, 4)
S.text(rx + 20, y4 + 23, "r=0", 16, 700, "middle", "#fff")
S.text(rx - 2, y4 - 8, "20≠17", 16, 600, fill=org[3])
z4, sc4 = y4 + TH + 34, 20
S.text(28, z4 + 12, tr("每 token", "advantage"), 16, 500, fill=SOFT)
S.text(28, z4 + 32, tr("分到的优势", "per token"), 16, 500, fill=SOFT)
S.path_arrow([(rx + 20, y4 + TH), (rx + 20, z4 - 12), (tx(0) + TW / 2, z4 - 12)], org[2], 2.2, 9, px=True)
S.line(TX - 6, z4, tx(9) + TW + 6, z4, INK, 1.2)
for i in range(10):
    S.rect(tx(i) + 6, z4, TW - 12, abs(A_this) * sc4, org[1], org[2], 1, 1)
S.text(tx(9) + TW + 10, z4 + abs(A_this) * sc4 - 1, f"{A_this:+.2f}".replace("-", "−"), 16, 700, fill=org[3])
S.text(TX, z4 + 50, tr("同组 8 条里 3 条对 → 本条 Â = −0.77，平摊给 10 个 token", "3 of the 8 answers in its group are right → Â = −0.77 for all 10 tokens"), 16, 600)
S.text(TX, z4 + 74, tr("写对的 3、×、= 也一起被压低；要靠大量样本平均才分清谁错", "correct tokens get pushed down too, until many samples average out"), 16, 400, fill=SOFT)
side(y4 + 10, [(tr("谁写的：学生自己", "written by: the student"), 600, INK), (tr("信号：整条 1 个分数", "signal: 1 score per answer"), 400, INK), (tr("对/错奖励 ≤ 1 bit/条", "right/wrong: ≤ 1 bit each"), 400, SOFT)])

# ---------------- cost line
S.raw(f'<path d="M0 772H{W}" stroke="#CBD2D9" stroke-width="1.5"/>')
S.text(28, 802, tr("代价（Qwen3-8B）：OPD 1,800 GPU 时、AIME'24 74.4 分；RL 17,920 GPU 时、67.6 分", "Cost on Qwen3-8B: on-policy distillation 1,800 GPU-hours, AIME'24 74.4; RL 17,920 GPU-hours, 67.6"), 17, 700)
S.foot(tr("示意：题目、token 与概率为假设；教师打分 = log π教师 − log π学生，由假设概率算出。代价取自 Qwen3 技术报告表 21（arXiv:2505.09388）。",
          "Assumed question, tokens and probabilities; score = log π_teacher − log π_student. Cost: Qwen3 report (arXiv:2505.09388), Table 21."), H - 18)

if __name__ == "__main__":
    print("OPD r_t:", np.round(r_opd, 3))
    print("RL advantage for this answer:", round(A_this, 3))
    save(S, "training_signal")
