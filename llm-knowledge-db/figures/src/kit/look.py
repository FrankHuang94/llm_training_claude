"""Render drawings to PNG and test their labels. Run after every change, then open the PNGs and look at them.

  python3 look.py OUTDIR a.svg b.svg ...                 whole pictures + label checks
  python3 look.py OUTDIR a.svg --zoom 2.2 X Y W H        close-up of one area (picture pixels)
  python3 look.py OUTDIR a.svg --font "DejaVu Sans"      same checks with another font: an SVG shown on GitHub
                                                         uses whatever the reader's machine has

Needs playwright with Chromium.
"""
import re, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

CHECK = r"""() => {
  const s = document.querySelector('svg'), o = s.getBoundingClientRect(), out = [];
  const T = [...s.querySelectorAll('text')].filter(t => t.textContent.trim()).map(t => {
    const b = t.getBoundingClientRect(); return {n: t.textContent, x0: b.left-o.left, y0: b.top-o.top+b.height*.16, x1: b.right-o.left, y1: b.bottom-o.top-b.height*.16, fs: parseFloat(getComputedStyle(t).fontSize)}});
  for (let i = 0; i < T.length; i++) { const a = T[i];
    if (a.x0 < 1 || a.y0 < 0 || a.x1 > o.width-1 || a.y1 > o.height) out.push(`off the page (${Math.round(a.x0)}..${Math.round(a.x1)}): "${a.n}"`);
    if (a.fs < 14) out.push(`too small (${a.fs}px): "${a.n}"`);
    for (let j = i+1; j < T.length; j++) { const b = T[j];
      if (Math.min(a.x1,b.x1)-Math.max(a.x0,b.x0) > 1 && Math.min(a.y1,b.y1)-Math.max(a.y0,b.y0) > 1) out.push(`text overlaps: "${a.n}" / "${b.n}"`); } }
  const L = [...s.querySelectorAll('path.lead')].map(p => { const n = p.getTotalLength(), P = []; for (let k = 0; k <= 60; k++) { const q = p.getPointAtLength(n*k/60); P.push([q.x, q.y]); } return {n: p.dataset.n, P}});
  for (const l of L) for (const t of T) { if (t.n === l.n) continue;
    if (l.P.some(([x,y]) => x > t.x0+1 && x < t.x1-1 && y > t.y0+1 && y < t.y1-1)) out.push(`leader line ${l.n} runs through text "${t.n}"`); }
  // text that touches a legend swatch, sticks out of a labeled box, or sits on a long dividing line
  const box = el => { const b = el.getBoundingClientRect(); return {x0: b.left-o.left, y0: b.top-o.top, x1: b.right-o.left, y1: b.bottom-o.top} };
  const near = (a, b, m) => Math.min(a.x1,b.x1)-Math.max(a.x0,b.x0) > -m && Math.min(a.y1,b.y1)-Math.max(a.y0,b.y0) > (m > 1 ? 1 : 0);
  const inside = (t, b) => { const x = (t.x0+t.x1)/2, y = (t.y0+t.y1)/2; return x > b.x0 && x < b.x1 && y > b.y0 && y < b.y1 };
  for (const r of s.querySelectorAll('rect')) { const b = box(r), w = b.x1-b.x0, h = b.y1-b.y0;
    if (r.closest('defs')) continue;
    if (w >= 30 && h >= 14 && h <= 110 && w <= 420) for (const t of T)
      if (inside(t, b) && t.y0 > b.y0-2 && t.y1 < b.y1+4 && (t.x0 < b.x0-1 || t.x1 > b.x1+1)) out.push(`text sticks out of its box by ${Math.round(Math.max(b.x0-t.x0, t.x1-b.x1))} px: "${t.n}"`);
    if (w < 8 || h < 8 || w > 30 || h > 30) continue;
    for (const t of T) if (!inside(t, b) && near(t, b, 4)) out.push(`text touches a small box: "${t.n}"`); }
  for (const l of s.querySelectorAll('path')) { if (l.closest('defs') || l.classList.contains('lead') || !/^M[\d.\s-]+[HV][\d.\s-]+$/.test(l.getAttribute('d')||'')) continue;
    const b = box(l), len = Math.max(b.x1-b.x0, b.y1-b.y0); if (len < 120) continue;
    for (const t of T) if (Math.min(t.x1,b.x1+5)-Math.max(t.x0,b.x0-5) > 0 && Math.min(t.y1,b.y1+1)-Math.max(t.y0,b.y0-1) > 0) out.push(`text touches a dividing line: "${t.n}"`); }
  return [...new Set(out)];
}"""

if __name__ == "__main__":
    a = sys.argv[1:]
    zoom = font = None
    if "--zoom" in a:
        i = a.index("--zoom"); zoom = [float(v) for v in a[i + 1:i + 6]]; del a[i:i + 6]
    if "--font" in a:
        i = a.index("--font"); font = a[i + 1]; del a[i:i + 2]
    out, files = Path(a[0]), a[1:]
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        for src in files:
            src = Path(src).resolve()
            lang = "zh" if "zh-CN" in str(src) else "en"
            svg = src.read_text(encoding="utf-8")
            if font:
                svg = re.sub(r'(<svg[^>]* font-family=")[^"]*"', rf'\g<1>{font}"', svg, count=1)
            _, _, W, H = map(float, re.search(r'viewBox="(\S+) (\S+) (\S+) (\S+)"', svg).groups())
            pg = b.new_page(viewport={"width": int(W), "height": int(H)}, device_scale_factor=zoom[0] if zoom else 1)
            pg.set_content(f'<body style="margin:0"><div style="width:{W}px">{svg}</div>')
            tag = "" if not font else "_" + font.split(",")[0].replace(" ", "")
            clip = {"clip": dict(zip(("x", "y", "width", "height"), zoom[1:]))} if zoom else {}
            pg.screenshot(path=str(out / f"{src.stem}_{lang}{tag}{'_zoom' if zoom else ''}.png"), **clip)
            bad = pg.evaluate(CHECK)
            pg.close()
            print(f"{src.stem} {lang}{tag}: " + ("labels clean" if not bad else f"{len(bad)} issue(s)\n  " + "\n  ".join(bad)))
        b.close()
