"""Shared style for the executive-overview drawings (Chinese labels).

Wraps svgkit.Svg with a CJK font, CJK-aware text widths and the color roles used by every
picture in the set, so all figures read as one system:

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svgkit  # noqa: E402
from svgkit import *  # noqa: E402,F401,F403

roles(weights="blue", cache="green", optim="purple", data="tan", signal="orange",
      teacher="teal", idle="gray", other="pink")

FONT = "Noto Sans CJK SC, Noto Sans SC, Noto Sans, sans-serif"
CJK = re.compile(r"[\u2e80-\u9fff\uff00-\uffef\u3000-\u303f]")


def text_width(s, size):
    """Approximate rendered width: CJK glyphs are ~1 em, Latin ~0.55 em."""
    n_cjk = len(CJK.findall(s))
    return (n_cjk * 1.0 + (len(s) - n_cjk) * 0.56) * size


class ZSvg(svgkit.Svg):
    def text(self, x, y, s, size=17, weight=500, anchor="start", fill=INK, halo=False, track=True):
        h = ' stroke="#fff" stroke-width="4.5" paint-order="stroke" stroke-linejoin="round"' if halo else ""
        s = str(s)
        esc = s.replace('&', '&amp;').replace('<', '&lt;')
        self.b.append(f'<text x="{f(x)}" y="{f(y)}" font-size="{size}" font-weight="{weight}" '
                      f'text-anchor="{anchor}" fill="{fill}"{h}>{esc}</text>')
        w = text_width(s, size)
        x0 = x if anchor == "start" else x - w if anchor == "end" else x - w / 2
        if track:
            self.boxes.append((s, x0, y - size * .82, x0 + w, y + size * .2))

    def rect(self, x, y, w, h, fill, stroke=INK, sw=1.2, rx=4, extra=""):
        """Rectangle in page pixels (y down)."""
        self.b.append(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{rx}" '
                      f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def line(self, x0, y0, x1, y1, stroke=INK, sw=1.3, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.b.append(f'<path d="M{f(x0)} {f(y0)}L{f(x1)} {f(y1)}" stroke="{stroke}" stroke-width="{sw}" fill="none"{d}/>')

    def heading(self, s, sub=None, x=28, y=40):
        self.text(x, y, s, 25, 700)
        if sub:
            self.text(x, y + 30, sub, 17, 400, fill=SOFT)

    def foot(self, s, y=None):
        self.text(28, y or self.h - 18, s, 15, 400, fill=SOFT)

    def out(self):
        return super().out().replace("Inter, Helvetica, Arial, sans-serif", FONT)


def save(S, path):
    """Write the SVG and print svgkit's own overlap check (look.py gives the precise one)."""
    open(path, "w", encoding="utf-8").write(S.out())
    bad = S.check()
    print(path, "ok" if not bad else "\n  " + "\n  ".join(bad))


SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def pow10(e):
    """'10²⁴' style label for an integer exponent."""
    return "10" + str(int(e)).translate(SUP)
