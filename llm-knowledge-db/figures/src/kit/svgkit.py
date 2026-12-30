"""Vector-drawing kit for labeled technical pictures.
World units are whatever suits the subject (mm, um, or plain units), y up. Output is SVG pixels, y down.
Needs: shapely."""
import math
from shapely.geometry import Polygon, MultiPolygon, Point, LineString, box
from shapely import affinity
from shapely.ops import unary_union

INK = "#20262D"
HUES = {  # light, mid, dark, label (white text on "label" is readable)
    "blue":   ("#B4CFFA", "#4A86E8", "#1F4F9E", "#1F57B8"),
    "orange": ("#FFD3A1", "#F2902F", "#A85400", "#B45A00"),
    "gray":   ("#E6EAEE", "#B9C1CA", "#6B7580", "#56606B"),
    "green":  ("#B3E6C6", "#3BAE69", "#1B7040", "#1D7A41"),
    "purple": ("#D5C5F4", "#8A66D4", "#4E2F99", "#5E3AA8"),
    "tan":    ("#FAEAD6", "#EBCBA6", "#B5875A", "#8A5A2B"),
    "teal":   ("#B5E5E6", "#36A5AA", "#17686D", "#1A7176"),
    "pink":   ("#F8CBDD", "#DB6C9B", "#91325C", "#A33B69"),
}
C = dict(HUES)      # every hue name works as a category; roles() adds your own names


def roles(**kw):
    """Name the jobs in this topic once and give each a hue: roles(memory="green", logic="purple", metal="orange").
    Use the same roles for every picture and table in a set."""
    for name, hue in kw.items():
        C[name] = HUES[hue]


STEEL = [(0, "#8D97A1"), (.3, "#F4F6F8"), (.6, "#C3CAD1"), (1, "#7E8892")]
MOVE, SOFT = "#56606B", "#46505B"     # movement arrows, secondary text
FORCE = "#C81E2B"                      # reserved for force, failure or the one thing to notice


def f(v):
    s = f"{v:.1f}"
    return s[:-2] if s.endswith(".0") else s


class Svg:
    def __init__(self, w, h, pid, title, desc):
        self.w, self.h, self.pid, self.title, self.desc = w, h, pid, title, desc
        self.b, self.defs, self.n = [], [], 0
        self.boxes = []      # label boxes, for overlap checks
        self.ts, self.br = 16, 15   # label text size, balloon radius
        self.s, self.ox, self.oy = 1, 0, 0
        self.hatches = {}

    # ---------- transforms
    def view(self, scale, ox, oy):
        self.s, self.ox, self.oy = scale, ox, oy

    def T(self, p):
        return (self.ox + self.s * p[0], self.oy - self.s * p[1])

    # ---------- defs
    def _id(self, k):
        self.n += 1
        return f"{self.pid}-{k}{self.n}"

    def lin(self, p, q, stops, px=False):
        """Linear gradient between two world points."""
        i = self._id("g")
        a, b = (p, q) if px else (self.T(p), self.T(q))
        st = "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in stops)
        self.defs.append(f'<linearGradient id="{i}" gradientUnits="userSpaceOnUse" x1="{f(a[0])}" y1="{f(a[1])}" x2="{f(b[0])}" y2="{f(b[1])}">{st}</linearGradient>')
        return f"url(#{i})"

    def tube(self, p, q, half, cat):
        """Shading for a round bar whose axis runs p->q: gradient across the axis."""
        L, M, D, _ = C[cat]
        ux, uy = q[0]-p[0], q[1]-p[1]
        l = math.hypot(ux, uy) or 1
        nx, ny = -uy/l, ux/l
        if ny < 0:
            nx, ny = -nx, -ny
        a = (p[0]+nx*half, p[1]+ny*half)
        b = (p[0]-nx*half, p[1]-ny*half)
        return self.lin(a, b, [(0, mix(M, D, .35)), (.22, L), (.36, mix(L, "#ffffff", .45)), (.62, M), (1, mix(M, D, .75))])

    def hatch(self, cat, gap=6, ang=45, bg=None, w=1):
        k = (cat, gap, ang, bg, w)
        if k not in self.hatches:
            i = self._id("h")
            L, M, D, _ = C[cat]
            self.defs.append(f'<pattern id="{i}" width="{gap}" height="{gap}" patternUnits="userSpaceOnUse" patternTransform="rotate({ang})"><rect width="{gap}" height="{gap}" fill="{bg or M}"/><path d="M0 0V{gap}" stroke="{D}" stroke-width="{w}"/></pattern>')
            self.hatches[k] = f"url(#{i})"
        return self.hatches[k]

    # ---------- raw px
    def raw(self, s):
        self.b.append(s)

    def attrs(self, fill, stroke, sw, extra):
        a = f' fill="{fill or "none"}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{f(sw) if sw >= .1 else sw}"'
        return a + (" " + extra if extra else "")

    # ---------- world shapes
    def geom(self, g, fill=None, stroke=INK, sw=1.2, extra='stroke-linejoin="round"'):
        if g.is_empty:
            return
        d = ""
        gs = g.geoms if hasattr(g, "geoms") else [g]
        for p in gs:
            if p.geom_type == "Polygon":
                for r in [p.exterior, *p.interiors]:
                    pts = [self.T(q) for q in list(r.coords)[:-1]]
                    d += "M" + "L".join(f"{f(x)} {f(y)}" for x, y in pts) + "Z"
            elif p.geom_type == "LineString":
                pts = [self.T(q) for q in p.coords]
                d += "M" + "L".join(f"{f(x)} {f(y)}" for x, y in pts)
        if d:
            self.b.append(f'<path d="{d}" fill-rule="evenodd"{self.attrs(fill, stroke, sw, extra)}/>')

    def poly(self, pts, **k):
        self.geom(Polygon(pts), **k)

    def pline(self, pts, stroke=INK, sw=1.2, extra='stroke-linejoin="round" stroke-linecap="round"'):
        q = [self.T(p) for p in pts]
        self.b.append(f'<path d="M{"L".join(f"{f(x)} {f(y)}" for x, y in q)}"{self.attrs(None, stroke, sw, extra)}/>')

    def circ(self, c, r, fill=None, stroke=INK, sw=1.2, extra=""):
        x, y = self.T(c)
        self.b.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(r*self.s)}"{self.attrs(fill, stroke, sw, extra)}/>')

    def cord(self, pts, w=3.2, col=None, edge=None, dash=None):
        """A tendon or wire: dark edge, bright core."""
        col, edge = col or C["trans"][1], edge or C["trans"][2]
        e = 'stroke-linejoin="round" stroke-linecap="round"'
        self.pline(pts, edge, w + 1.6, e)
        self.pline(pts, col, w, e)
        if w >= 3 and not dash:
            self.pline(pts, mix(col, "#ffffff", .55), max(.8, w*.28), e)

    # ---------- arrows (px sizes)
    def arrow(self, p, q, col=FORCE, w=7, head=17, px=False, halo=True):
        a, b = (p, q) if px else (self.T(p), self.T(q))
        ux, uy = b[0]-a[0], b[1]-a[1]
        l = math.hypot(ux, uy)
        ux, uy = ux/l, uy/l
        nx, ny = -uy, ux
        hl = min(head*1.15, l*.6)
        k = (b[0]-ux*hl, b[1]-uy*hl)
        P = [(a[0]+nx*w/2, a[1]+ny*w/2), (k[0]+nx*w/2, k[1]+ny*w/2), (k[0]+nx*head*.62, k[1]+ny*head*.62), b,
             (k[0]-nx*head*.62, k[1]-ny*head*.62), (k[0]-nx*w/2, k[1]-ny*w/2), (a[0]-nx*w/2, a[1]-ny*w/2)]
        d = "M" + "L".join(f"{f(x)} {f(y)}" for x, y in P) + "Z"
        h = 'stroke="#fff" stroke-width="3.4" paint-order="stroke" stroke-linejoin="round"' if halo else ""
        self.b.append(f'<path d="{d}" fill="{col}" {h}/>')

    def arc_arrow(self, c, r, a0, a1, col=INK, w=5, head=15, px_r=False):
        """Curved motion arrow about world point c. Angles in degrees, CCW positive."""
        cx, cy = self.T(c)
        R = r if px_r else r*self.s
        sg = 1 if a1 > a0 else -1
        back = math.degrees(head*1.05/R)
        ae = a1 - sg*back
        pt = lambda a, rr=R: (cx+rr*math.cos(math.radians(a)), cy-rr*math.sin(math.radians(a)))
        s, e, tip = pt(a0), pt(ae), pt(a1)
        big = 1 if abs(ae-a0) > 180 else 0
        sweep = 0 if sg > 0 else 1
        d = f"M{f(s[0])} {f(s[1])}A{f(R)} {f(R)} 0 {big} {sweep} {f(e[0])} {f(e[1])}"
        o, i = pt(ae, R+head*.62), pt(ae, R-head*.62)
        t = f"M{f(o[0])} {f(o[1])}L{f(tip[0])} {f(tip[1])}L{f(i[0])} {f(i[1])}Z"
        self.b.append(f'<path d="{d}" fill="none" stroke="#fff" stroke-width="{w+4}"/><path d="{t}" fill="#fff" stroke="#fff" stroke-width="4" stroke-linejoin="round"/>')
        self.b.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}"/><path d="{t}" fill="{col}"/>')

    def path_arrow(self, pts, col=INK, w=5, head=15, px=False):
        """Arrow along any curve: flow of a signal, a liquid, or a spinning shaft."""
        q = pts if px else [self.T(p) for p in pts]
        (bx, by), back = q[-1], len(q)-2
        while back > 0 and math.hypot(bx-q[back][0], by-q[back][1]) < head*.7:
            back -= 1                       # look back far enough on a curve, but not past a sharp corner
        ax, ay = q[back]
        l = math.hypot(bx-ax, by-ay) or 1
        ux, uy = (bx-ax)/l, (by-ay)/l
        d = "M" + "L".join(f"{f(a)} {f(b)}" for a, b in q)
        t = f"M{f(bx-uy*head*.6)} {f(by+ux*head*.6)}L{f(bx+ux*head)} {f(by+uy*head)}L{f(bx+uy*head*.6)} {f(by-ux*head*.6)}Z"
        self.b.append(f'<path d="{d}" fill="none" stroke="#fff" stroke-width="{w+4}"/><path d="{t}" fill="#fff" stroke="#fff" stroke-width="4" stroke-linejoin="round"/>'
                      f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}"/><path d="{t}" fill="{col}"/>')

    def step(self, y, n, title, note, x=28):
        """Heading for one frame of a step-by-step picture, with a divider above it."""
        if y:
            self.b.append(f'<path d="M0 {f(y)}H{self.w}" stroke="#CBD2D9" stroke-width="1.5"/>')
        self.text(x, y+38, f"Step {n}", 24, 700)
        self.text(x+90, y+38, title, 24, 600)
        self.text(x, y+66, note, 17, 400, fill=SOFT)

    # ---------- text
    def text(self, x, y, s, size=17, weight=500, anchor="start", fill=INK, halo=False, track=True):
        h = ' stroke="#fff" stroke-width="4.5" paint-order="stroke" stroke-linejoin="round"' if halo else ""
        s = str(s).replace('&', '&amp;').replace('<', '&lt;')
        self.b.append(f'<text x="{f(x)}" y="{f(y)}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}"{h}>{s}</text>')
        w = len(s)*size*.54
        x0 = x if anchor == "start" else x-w if anchor == "end" else x-w/2
        if track:
            self.boxes.append((s, x0, y-size*.78, x0+w, y+size*.22))

    def label(self, num, name, at, pos, cat, side=None, r=None, size=17, elbow=None, px=False, dot=True):
        """Numbered balloon at pos (px), leader line to the part at `at` (world mm, or px)."""
        ax, ay = at if px else self.T(at)
        x, y = pos
        r, ts = r or self.br, self.ts
        size = size if r == 15 else round(r*1.13)
        lh = ts*1.17
        side = side or ("l" if x > ax else "r")   # which side of the balloon the name sits on: text away from the part
        col = C[cat][3] if cat in C else INK
        wide = len(str(num)) > 2
        rx = r + (5 if wide else 0)
        pts = [(x, y)] + ([elbow] if elbow else []) + [(ax, ay)]
        # start the line at the balloon edge
        nx, ny = pts[1]
        l = math.hypot(nx-x, ny-y) or 1
        pts[0] = (x+(nx-x)/l*rx, y+(ny-y)/l*r)
        d = "M" + "L".join(f"{f(a)} {f(b)}" for a, b in pts)
        self.b.append(f'<path d="{d}" fill="none" stroke="#fff" stroke-width="4" stroke-opacity=".85"/><path class="lead" data-n="{num}" d="{d}" fill="none" stroke="{INK}" stroke-width="1.3"/>')
        if dot:
            self.b.append(f'<circle cx="{f(ax)}" cy="{f(ay)}" r="3.4" fill="{INK}" stroke="#fff" stroke-width="1.2"/>')
        self.b.append(f'<rect x="{f(x-rx)}" y="{f(y-r)}" width="{f(2*rx)}" height="{f(2*r)}" rx="{r}" fill="{col}" stroke="#fff" stroke-width="1.5"/>'
                      f'<text x="{f(x)}" y="{f(y+size*.35)}" font-size="{size}" font-weight="700" text-anchor="middle" fill="#fff">{num}</text>')
        self.boxes.append((f"#{num}", x-rx, y-r, x+rx, y+r))
        if name:
            lines = name.split("|")
            y0 = y + ts*.36 - (len(lines)-1)*lh/2
            for k, t in enumerate(lines):
                if side in "lr":
                    self.text(x+(rx+7)*(1 if side == "l" else -1), y0+k*lh, t, ts, 500, "start" if side == "l" else "end", halo=True)
                elif side == "b":
                    self.text(x, y+r+ts*1.06+k*lh, t, ts, 500, "middle", halo=True)
                else:
                    self.text(x, y-r-8-(len(lines)-1-k)*lh, t, ts, 500, "middle", halo=True)

    def out(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{self.desc}" '
                f'font-family="Inter, Helvetica, Arial, sans-serif"><title>{self.title}</title><defs>{"".join(self.defs)}</defs>'
                f'<rect width="{self.w}" height="{self.h}" fill="#fff"/>' + "\n".join(self.b) + "</svg>")

    def check(self):
        """Report overlapping label boxes and anything outside the page."""
        bad = []
        B = self.boxes
        for i in range(len(B)):
            n, x0, y0, x1, y1 = B[i]
            if x0 < 2 or y0 < 2 or x1 > self.w-2 or y1 > self.h-2:
                bad.append(f"outside page: {n} ({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})")
            for m, a0, b0, a1, b1 in B[i+1:]:
                if min(x1, a1)-max(x0, a0) > 1 and min(y1, b1)-max(y0, b0) > 1:
                    bad.append(f"overlap: {n!r} / {m!r}")
        return bad


def mix(a, b, t):
    a, b = a.lstrip("#"), b.lstrip("#")
    return "#" + "".join(f"{round(int(a[i:i+2],16)*(1-t)+int(b[i:i+2],16)*t):02x}" for i in (0, 2, 4))


def place(g, o=(0, 0), ang=0):
    """Rotate a local shape about its origin, then move it to o."""
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), *o)


def pt(p, o=(0, 0), ang=0):
    a = math.radians(ang)
    return (o[0]+p[0]*math.cos(a)-p[1]*math.sin(a), o[1]+p[0]*math.sin(a)+p[1]*math.cos(a))


def arc(c, r, a0, a1, n=24):
    return [(c[0]+r*math.cos(math.radians(a0+(a1-a0)*i/n)), c[1]+r*math.sin(math.radians(a0+(a1-a0)*i/n))) for i in range(n+1)]


def tangent(p, c, r, side):
    """Angle (deg) on circle (c,r) where a line from p touches it. side=+1 upper touch point, -1 lower, seen from the left."""
    dx, dy = p[0]-c[0], p[1]-c[1]
    d = math.hypot(dx, dy)
    base = math.degrees(math.atan2(dy, dx))
    return base - side*math.degrees(math.acos(r/d))


def rrect(x0, y0, x1, y1, r):
    r = min(r, (x1-x0)/2-1e-3, (y1-y0)/2-1e-3)
    return box(x0+r, y0+r, x1-r, y1-r).buffer(r, quad_segs=8)


def gear(r_out, r_root, n, phase=0):
    P = []
    for i in range(n):
        for a, r in ((-.27, r_root), (-.15, r_out), (.15, r_out), (.27, r_root)):
            t = 2*math.pi*(i+a)/n + math.radians(phase)
            P.append((r*math.cos(t), r*math.sin(t)))
    return Polygon(P)


def smooth(P, n=10):
    """Catmull-Rom curve through the given points."""
    Q = [P[0], *P, P[-1]]
    out = []
    for i in range(1, len(Q)-2):
        p0, p1, p2, p3 = Q[i-1:i+3]
        for k in range(n):
            t = k/n
            out.append(tuple(.5*((2*p1[j]) + (-p0[j]+p2[j])*t + (2*p0[j]-5*p1[j]+4*p2[j]-p3[j])*t*t + (-p0[j]+3*p1[j]-3*p2[j]+p3[j])*t**3) for j in (0, 1)))
    return out + [P[-1]]
