"""Render a picture and test its labels. Run after every change, then open the PNG and look at it.

  python3 look.py pic.svg out.png                      whole picture + label checks
  python3 look.py pic.svg out.png --zoom 2.2 X Y W H   close-up of one area (picture pixels)

Needs playwright with Chromium. If Chromium is missing, use: rsvg-convert -w 1200 pic.svg -o out.png (no checks).
"""
import re, sys
from playwright.sync_api import sync_playwright

CHECK = r"""() => {
  const s = document.querySelector('svg'), o = s.getBoundingClientRect(), out = [];
  const T = [...s.querySelectorAll('text')].filter(t => t.textContent.trim()).map(t => {
    const b = t.getBoundingClientRect(); return {n: t.textContent, x0: b.left-o.left, y0: b.top-o.top+b.height*.16, x1: b.right-o.left, y1: b.bottom-o.top-b.height*.16, fs: parseFloat(getComputedStyle(t).fontSize)}});
  for (let i = 0; i < T.length; i++) { const a = T[i];
    if (a.x0 < 1 || a.y0 < 0 || a.x1 > o.width-1 || a.y1 > o.height) out.push(`off the page: "${a.n}"`);
    if (a.fs < 14) out.push(`too small (${a.fs}px): "${a.n}"`);
    for (let j = i+1; j < T.length; j++) { const b = T[j];
      if (Math.min(a.x1,b.x1)-Math.max(a.x0,b.x0) > 1 && Math.min(a.y1,b.y1)-Math.max(a.y0,b.y0) > 1) out.push(`text overlaps: "${a.n}" / "${b.n}"`); } }
  const L = [...s.querySelectorAll('path.lead')].map(p => { const n = p.getTotalLength(), P = []; for (let k = 0; k <= 60; k++) { const q = p.getPointAtLength(n*k/60); P.push([q.x, q.y]); } return {n: p.dataset.n, P}});
  for (const l of L) for (const t of T) { if (t.n === l.n) continue;
    if (l.P.some(([x,y]) => x > t.x0+1 && x < t.x1-1 && y > t.y0+1 && y < t.y1-1)) out.push(`leader line ${l.n} runs through text "${t.n}"`); }
  const X = (p,q,r,s) => { const d=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); return d(p,q,r)*d(p,q,s)<0 && d(r,s,p)*d(r,s,q)<0 };
  for (let i = 0; i < L.length; i++) for (let j = i+1; j < L.length; j++)
    if (X(L[i].P[0], L[i].P[60], L[j].P[0], L[j].P[60])) out.push(`leader lines cross: ${L[i].n} / ${L[j].n}`);
  // text that touches a legend swatch, another icon-sized box, or a long dividing line
  const box = el => { const b = el.getBoundingClientRect(); return {x0: b.left-o.left, y0: b.top-o.top, x1: b.right-o.left, y1: b.bottom-o.top} };
  const near = (a, b, m) => Math.min(a.x1,b.x1)-Math.max(a.x0,b.x0) > -m && Math.min(a.y1,b.y1)-Math.max(a.y0,b.y0) > (m > 1 ? 1 : 0);
  const inside = (t, b) => { const x = (t.x0+t.x1)/2, y = (t.y0+t.y1)/2; return x > b.x0 && x < b.x1 && y > b.y0 && y < b.y1 };
  for (const r of s.querySelectorAll('rect')) { const b = box(r), w = b.x1-b.x0, h = b.y1-b.y0;
    if (w < 8 || h < 8 || w > 30 || h > 30 || r.closest('defs')) continue;
    for (const t of T) if (!inside(t, b) && near(t, b, 4)) out.push(`text touches a small box: "${t.n}"`); }
  for (const l of s.querySelectorAll('path')) { if (l.closest('defs') || l.classList.contains('lead') || !/^M[\d.\s-]+[HV][\d.\s-]+$/.test(l.getAttribute('d')||'')) continue;
    const b = box(l), len = Math.max(b.x1-b.x0, b.y1-b.y0); if (len < 120) continue;
    for (const t of T) if (Math.min(t.x1,b.x1+5)-Math.max(t.x0,b.x0-5) > 0 && Math.min(t.y1,b.y1+1)-Math.max(t.y0,b.y0-1) > 0) out.push(`text touches a dividing line: "${t.n}"`); }
  return [...new Set(out)];
}"""

if __name__ == "__main__":
    src, out = sys.argv[1:3]
    z = sys.argv.index("--zoom") if "--zoom" in sys.argv else None
    sc, *clip = [float(v) for v in sys.argv[z+1:z+6]] if z else [1]
    svg = open(src, encoding="utf-8").read()
    x0, y0, W, H = map(float, re.search(r'viewBox="(\S+) (\S+) (\S+) (\S+)"', svg).groups())
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": int(W), "height": int(H)}, device_scale_factor=sc)
        pg.set_content(f'<body style="margin:0"><div style="width:{W}px">{svg}</div>')
        kw = {"clip": dict(zip(("x", "y", "width", "height"), clip))} if clip else {}
        pg.screenshot(path=out, **kw)
        bad = pg.evaluate(CHECK)
        b.close()
    print("\n".join(bad) or "labels clean")
