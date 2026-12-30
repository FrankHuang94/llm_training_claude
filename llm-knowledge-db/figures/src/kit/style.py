"""Shared style for the knowledge-base drawings, in English and Simplified Chinese.

Each figure script draws both versions from one set of calculations: run it with `en` or `zh`
(or run draw_all.py for everything). tr("中文", "English") returns the text, or any other value such
as a position, for the language being drawn.

Color roles used by every picture in the set, so all figures read as one system:

  weights  blue    model weights / parameters / the policy being trained
  cache    green   activations, KV cache, recurrent state (memory that grows or is reused)
  optim    purple  optimizer state, master weights
  data     tan     tokens, data, prompts
  signal   orange  rewards, gradients, training signal
  teacher  teal    teacher / reference / verifier models
  idle     gray    idle time, discarded work, inactive parts
  FORCE    red     reserved: the one thing to notice (an error, a failure, a finding)
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svgkit  # noqa: E402
from svgkit import *  # noqa: E402,F401,F403

roles(weights="blue", cache="green", optim="purple", data="tan", signal="orange",
      teacher="teal", idle="gray", other="pink")

LANG = "en" if "en" in sys.argv[1:] else "zh"
KB = Path(__file__).resolve().parents[3]                       # llm-knowledge-db/
OUT = KB / "figures" if LANG == "en" else KB.parent / "llm-knowledge-db-zh-CN" / "figures"
FONT = {"en": "Inter, Helvetica, Arial, Liberation Sans, Roboto, Noto Sans, sans-serif",
        "zh": "Noto Sans CJK SC, Noto Sans SC, PingFang SC, Microsoft YaHei, Noto Sans, sans-serif"}[LANG]
CJK = re.compile(r"[\u2e80-\u9fff\uff00-\uffef\u3000-\u303f]")

# Helvetica/Arial advance widths (1/1000 em) for the printable ASCII range, used to lay out English labels.
_W = dict(zip(map(chr, range(32, 127)), [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, *[556] * 10, 278, 278, 584, 584,
    584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611,
    722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
    222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584]))


def tr(zh, en):
    return en if LANG == "en" else zh


def text_width(s, size):
    """Approximate rendered width. English: Helvetica metrics plus 6% (Inter and bold run wider).
    Chinese: CJK glyphs are 1 em, the rest about 0.56 em."""
    if LANG == "en":
        return sum(_W.get(c, 600) for c in s) / 1000 * size * 1.06
    n_cjk = len(CJK.findall(s))
    return (n_cjk * 1.0 + (len(s) - n_cjk) * 0.56) * size


class Fig(svgkit.Svg):
    def text(self, x, y, s, size=17, weight=500, anchor="start", fill=INK, halo=False, track=True):
        h = ' stroke="#fff" stroke-width="4.5" paint-order="stroke" stroke-linejoin="round"' if halo else ""
        s = str(s)
        esc = s.replace('&', '&amp;').replace('<', '&lt;')
        self.b.append(f'<text x="{f(x)}" y="{f(y)}" font-size="{size}" font-weight="{weight}" '
                      f'text-anchor="{anchor}" fill="{fill}"{h}>{esc}</text>')

    def rect(self, x, y, w, h, fill, stroke=INK, sw=1.2, rx=4, extra=""):
        """Rectangle in page pixels (y down)."""
        self.b.append(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{rx}" '
                      f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def line(self, x0, y0, x1, y1, stroke=INK, sw=1.3, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.b.append(f'<path d="M{f(x0)} {f(y0)}L{f(x1)} {f(y1)}" stroke="{stroke}" stroke-width="{sw}" fill="none"{d}/>')

    def curve(self, pts, stroke, sw, dash=None):
        """Polyline through page-pixel points."""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.b.append('<path d="M' + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) +
                      f'" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"{d}/>')

    def dot(self, x, y, r, fill, stroke="#fff", sw=1.5):
        self.b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def heading(self, s, sub=None, x=28, y=40):
        self.text(x, y, s, 25, 700)
        if sub:
            self.text(x, y + 30, sub, 17, 400, fill=SOFT)

    def foot(self, s, y=None):
        self.text(28, y or self.h - 18, s, 15, 400, fill=SOFT)

    def out(self):
        size = f'<svg width="{self.w}" height="{self.h}" '          # a natural size for viewers that ignore viewBox
        return super().out().replace("<svg ", size, 1).replace("Inter, Helvetica, Arial, sans-serif", FONT)


def save(S, name):
    """Write the drawing for the current language. Check labels afterwards with kit/look.py."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text(S.out(), encoding="utf-8")
    print(f"{LANG} {name}.svg")


SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def pow10(e):
    """'10²⁴' style label for an integer exponent."""
    return "10" + str(int(e)).translate(SUP)
