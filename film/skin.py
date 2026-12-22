"""CR450AF skin, v4: signed-distance livery atlas + body shader + parts that sit on the skin.

Every livery edge, window, lamp and panel gap is stored as a signed distance (metres) in side elevation
(X from the coupling reference, z above rail), so edges stay sharp at any camera distance.  Shapes were traced on
four photographs through solved cameras (docs/V4_NOTES.md).  No photograph is used as a texture.
"""
import math
import os

import numpy as np

from . import nose as N
from . import specs as S

PX = 0.002; OUT = 0.004; ZMAX = 4.0; RANGE = 0.064      # draw at 2 mm, store at 4 mm, +-64 mm range
FONT_CJK = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
FONT_B = "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"
FONT_BI = "/usr/share/fonts/truetype/freefont/FreeSansBoldOblique.ttf"
CHANNELS = ("black", "red", "orange", "white", "skirt", "glass", "screen", "lamp", "gap", "textL", "textR", "gold")

# -------------------------------------------------------------- traced shapes (X, z)
LAMP = [(x, z + .022) for x, z in [(2.78, 1.855), (3.05, 1.955), (3.89, 2.295), (4.35, 2.475), (4.66, 2.585), (4.80, 2.605), (4.95, 2.60), (5.31, 2.525), (5.30, 2.495), (5.18, 2.455), (4.62, 2.27), (3.79, 2.035), (3.03, 1.875)]]
VENT = [(6.98, 2.885), (7.45, 3.01), (7.80, 3.20), (8.04, 3.41), (7.98, 3.42), (7.20, 3.245), (7.10, 3.19)]
PANEL = [(5.36, 2.76), (5.42, 2.725), (5.86, 2.64), (5.95, 2.645), (6.66, 2.80), (6.73, 2.87), (6.93, 3.17), (6.88, 3.19), (5.40, 2.81)]
CABWIN = [(7.03, 2.36), (7.08, 2.405), (8.08, 2.565), (8.17, 2.535), (8.05, 2.03), (7.98, 1.975), (7.42, 1.975), (7.34, 2.01)]
GLASS_LOW = [(2.62, 2.262), (2.80, 2.30), (3.10, 2.335), (3.45, 2.42), (3.80, 2.55), (4.20, 2.715), (4.62, 2.885), (5.05, 3.03), (5.38, 3.12), (5.52, 3.19), (5.62, 3.30), (5.70, 3.40), (5.74, 3.60)]
HOOD = [(0.70, 1.40), (0.87, 1.445), (1.10, 1.525), (1.29, 1.545), (1.54, 1.565), (1.70, 1.60), (1.83, 1.645)]
SEAM_BILL = [(0.80, 1.50), (0.96, 1.47), (1.13, 1.435), (1.25, 1.37), (1.335, 1.29), (1.355, 1.20), (1.33, 1.05), (1.285, 0.82), (1.22, 0.65), (1.12, 0.57), (0.95, 0.50)]
WIN_FRONT = [(10.30, 11.27), (11.74, 12.70), (13.14, 14.16)]
WIN_REAR = [(18.20, 19.50), (20.00, 21.35), (21.80, 23.06), (23.58, 24.85)]
WZ = (2.09, 2.85); BAND = (1.915, 2.93); RED = (1.68, 1.79); ORG = (1.79, 1.89); WHT = (1.89, 1.915); SKIRT_Z = 0.72
CAB_DOOR = (8.62, 1.33, 9.27, 3.17); PAX_DOOR = (15.12, 1.20, 16.07, 3.52)


def rrect(x0, z0, x1, z1, r, n=8):
    p = []
    for cx, cz, a0 in ((x1 - r, z1 - r, 0), (x0 + r, z1 - r, 90), (x0 + r, z0 + r, 180), (x1 - r, z0 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n); p.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return p


def round_poly(p, r, n=5):
    """Polygon with every corner replaced by a small arc-like curve of size r."""
    p = np.asarray(p, float); out = []
    for i in range(len(p)):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        u = a - b; v = c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v); q = min(r, lu * .45, lv * .45)
        s, e = b + u / lu * q, b + v / lv * q
        for t in np.linspace(0, 1, n): out.append(tuple((1 - t) ** 2 * s + 2 * t * (1 - t) * b + t * t * e))
    return out


class Atlas:
    def __init__(self, L):
        self.L = L; self.W = int(math.ceil(L / OUT)) * 2; self.H = int(round(ZMAX / PX))
        self.m = {}

    def _im(self, k):
        if k not in self.m:
            from PIL import Image, ImageDraw
            im = Image.new("L", (self.W, self.H), 0); self.m[k] = (im, ImageDraw.Draw(im))
        return self.m[k]

    def p(self, X, z): return X / PX, (ZMAX - z) / PX

    def poly(self, k, pts, v=255): self._im(k)[1].polygon([self.p(*q) for q in pts], fill=v)

    def line(self, k, pts, w, close=False):
        pts = list(pts) + ([pts[0], pts[1]] if close else [])
        self._im(k)[1].line([self.p(*q) for q in pts], fill=255, width=max(1, round(w / PX)), joint="curve")

    def text(self, k, X, z, s, h, font, mirror=False, squeeze=1.0, shear=0.0):
        """Cap height h, left baseline corner at (X, z) as seen on that side."""
        from PIL import Image, ImageDraw, ImageFont, ImageChops
        f = ImageFont.truetype(font, int(h / PX / 0.72)); b = f.getbbox(s)
        im = Image.new("L", (b[2] - b[0] + 8, b[3] - b[1] + 8), 0); ImageDraw.Draw(im).text((4 - b[0], 4 - b[1]), s, fill=255, font=f)
        im = im.resize((max(1, int(im.width * squeeze)), im.height), Image.LANCZOS)
        if shear: im = im.transform((im.width + int(im.height * shear), im.height), Image.AFFINE, (1, shear, -im.height * shear, 0, 1, 0), Image.BICUBIC)
        if mirror: im = im.transpose(Image.FLIP_LEFT_RIGHT)
        x, y = self.p(X, z); x = int(x - (im.width if mirror else 0)); y = int(y - im.height)
        base = self._im(k)[0]; box = (x, y, x + im.width, y + im.height)
        base.paste(ImageChops.lighter(base.crop(box), im), box)
        return im.width * PX

    def sdf(self, k):
        """Signed distance (m), negative inside, at OUT resolution, row 0 = z 0."""
        from scipy.ndimage import distance_transform_edt as edt
        if k not in self.m: return np.full((self.H // 2, self.W // 2), RANGE, np.float32)
        a = np.asarray(self.m[k][0]) > 127
        ys, xs = np.nonzero(a.any(1))[0], np.nonzero(a.any(0))[0]; out = np.full(a.shape, RANGE, np.float32)
        if len(ys):
            q = int(RANGE / PX) + 4
            y0, y1, x0, x1 = max(ys[0] - q, 0), ys[-1] + q, max(xs[0] - q, 0), xs[-1] + q; c = a[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = np.clip((edt(~c) - edt(c)).astype(np.float32) * PX, -RANGE, RANGE)
        return out.reshape(self.H // 2, 2, self.W // 2, 2).mean((1, 3))[::-1]


def _row(k, dz=0.0, x0=None, x1=None, n=160):
    t = np.array(N._T[k]); X = np.linspace(x0 or t[0, 0], x1 or t[-1, 0], n)
    y, z = N._curve(k, X); w = np.clip((X - 6.5) / (N.BODY_FROM - 6.5), 0, 1); w = w * w * (3 - 2 * w)
    zb = dict(f=3.58, g=3.735)[k]
    return [(float(a), float(b + dz)) for a, b in zip(X, z * (1 - w) + zb * w)]


def _window(A, pts, r=None):
    A.poly("glass", pts)


def _door(A, x0, z0, x1, z1, wz, oval_w=0.20, lock=True):
    A.line("gap", rrect(x0, z0, x1, z1, 0.10), 0.009, close=True)
    c = (x0 + x1) / 2; A.poly("glass", rrect(c - oval_w / 2, wz[0], c + oval_w / 2, wz[1], oval_w * 0.499))
    if lock:
        A.line("gap", rrect(x1 - 0.16, 1.98, x1 - 0.07, 2.20, .012), .004, close=True); A.line("gap", rrect(x1 - 0.16, 1.50, x1 - 0.07, 1.66, .012), .004, close=True)


def _skirt(A, x0, x1, step=2.35, louvre=()):
    A.line("gap", [(x0, SKIRT_Z), (x1, SKIRT_Z)], .007); A.line("gap", [(x0, SKIRT_Z - .085), (x1, SKIRT_Z - .085)], .005)
    for k, x in enumerate(np.arange(x0 + .9, x1 - .4, step)):
        A.line("gap", [(x, .20), (x, SKIRT_Z - .085)], .006)
        A.line("gap", rrect(x + .35, .27, x + 1.05, .58, .03), .005, close=True)
        A.poly("orange", rrect(x + .62, .545, x + .74, .57, .004))         # yellow latch labels (tinted in the shader by height)
    for x in louvre:
        for k in range(7): A.line("gap", [(x + k * .055, .24), (x + k * .055 + .05, .60)], .020)


def draw_end():
    L = S.END_CAR_LENGTH; A = Atlas(L)
    # canopy above the red line, hood edge on the bill, rounded rear end
    top = _row("g", .062, 1.83, 8.95)
    end = [(9.35, 3.70), (9.30, 3.80), (9.1, 4.0)]
    A.poly("black", HOOD[:-1] + top + end + [(0.70, 4.0)])
    A.poly("red", _row("g", .062, 1.80, 9.9) + _row("g", .0, 1.86, 9.9)[::-1])
    # wedge under the red line, running out on the shoulder
    lo = [(x, z - .035 * min(max((x - 2.2) / .6, 0), 1) * min(max((11.0 - x) / 2.5, 0), 1)) for x, z in _row("f", .012, 2.20, 11.9)]; up = _row("g", -.055, 2.20, 11.9)
    A.poly("black", up + lo[::-1])
    # window band with raked front, red wedge around it, orange and white stripes
    A.poly("red", [(4.88, 1.525), (6.86, 2.50), (6.96, 2.535), (7.76, 2.685), (9.48, 2.875), (10.6, BAND[1] + .03), (13.2, BAND[1] + .022), (13.2, 2.8), (7.05, 2.35), (6.16, 1.86), (6.16, 1.60)])
    A.poly("red", [(4.88, 1.525), (7.7, 1.625), (9.4, RED[0]), (L, RED[0]), (L, RED[1]), (6.0, RED[1])])
    band = [(6.36, BAND[0]), (7.06, 2.425), (7.18, 2.465), (7.80, 2.60), (9.48, 2.81), (10.6, 2.895), (13.2, BAND[1]), (L, BAND[1]), (L, BAND[0])]
    A.poly("red", band, 0); A.poly("black", band)
    A.poly("red", [(5.9, 1.60), (6.95, 2.40), (6.40, BAND[0]), (6.0, 1.66)]); A.poly("orange", [(6.14, ORG[0]), (L, ORG[0]), (L, ORG[1]), (6.32, ORG[1])]); A.poly("white", [(6.32, WHT[0]), (L, WHT[0]), (L, WHT[1]), (6.36, WHT[1])])
    # end block: dark red, red, orange with the CR450 mark
    A.poly("black", [(25.28, BAND[0]), (26.05, BAND[1] + .01), (L, BAND[1] + .01), (L, BAND[0])], 0)
    A.poly("red", [(25.28, BAND[0]), (26.05, BAND[1]), (27.05, BAND[1]), (26.0, BAND[0])]); A.poly("orange", [(26.0, BAND[0]), (26.62, BAND[1]), (L, BAND[1]), (L, BAND[0])])
    # fin edge / skirt
    A.poly("skirt", [(5.05, SKIRT_Z), (L, SKIRT_Z), (L, 0), (5.77, 0), (5.77, .15)])
    # glass
    A.poly("screen", GLASS_LOW + [(5.70, 4.0), (2.2, 4.0), (2.45, 2.30)])
    A.poly("lamp", round_poly(LAMP, .03)); A.poly("lamp", round_poly(VENT, .06))
    A.poly("glass", round_poly(CABWIN, .07))
    for x0, x1 in WIN_FRONT + WIN_REAR: A.poly("glass", rrect(x0, WZ[0], x1, WZ[1], .11))
    A.poly("glass", rrect(18.30, 3.12, 18.95, 3.33, .015))
    A.line("gap", round_poly(PANEL, .07), .006, close=True)
    # doors, seams, hatches
    _door(A, *CAB_DOOR, (2.55, 3.02)); _door(A, *PAX_DOOR, (2.12, 2.95), .24)
    A.line("gap", SEAM_BILL, .008); A.line("gap", rrect(5.38, .47, 5.98, 1.04, .05), .005, close=True); A.line("gap", rrect(5.45, .55, 5.91, .90, .03), .004, close=True)
    for x, z in ((8.80, .93), (15.45, .93)): A.poly("glass", rrect(x, z, x + .11, z + .14, .01))
    A.line("gap", rrect(8.62, .62, 8.95, .82, .03), .005, close=True)
    for x in (12.98, 17.1, 25.05): A.line("gap", [(x, SKIRT_Z), (x, 1.66)], .003)      # shell weld lines
    _skirt(A, 5.6, L - .3, louvre=(12.4, 16.9, 18.7, 21.3))
    # bolts of the skirt rail (tiny dots)
    for x in np.arange(6.1, L - .4, .24): A.poly("gap", rrect(x, SKIRT_Z - .048, x + .012, SKIRT_Z - .036, .005))
    # lettering
    for k, m in (("textL", False), ("textR", True)):
        f = -1 if m else 1
        A.text(k, 9.75 if not m else 11.35, 1.35, "CR450AF-0201", .16, FONT_B, m, .58)
        A.text(k, 21.6 if not m else 23.1, 1.36, "ZYS 020100", .085, FONT_B, m, .62); A.text(k, 23.15 if not m else 21.5, 1.37, "一等/商务座车", .07, FONT_CJK, m)
        A.text(k, 18.9 if not m else 19.6, 1.05, "400km/h  211m", .05, FONT_B, m, .8); A.text(k, 5.52 if not m else 5.86, .70, "过渡车钩", .06, FONT_CJK, m)
        A.text("logo" + k[-1], 26.02 if not m else 28.02, 2.20, "CR", .30, FONT_BI, m, 1.0, .12); A.text("logo" + k[-1], 26.72 if not m else 27.32, 2.20, "450", .20, FONT_BI, m, 1.0, .12)
        A.text("gold" + k[-1], 20.3 if not m else 22.3, 3.08, "复 兴 号", .27, FONT_CJK, m, 1.0, .10)
    return A


def draw_mid(car_no=2, dining=False):
    L = S.MID_CAR_LENGTH; A = Atlas(L)
    A.poly("black", [(0, BAND[0]), (L, BAND[0]), (L, BAND[1]), (0, BAND[1])]); A.poly("red", [(0, RED[0]), (L, RED[0]), (L, RED[1]), (0, RED[1])])
    A.poly("orange", [(0, ORG[0]), (L, ORG[0]), (L, ORG[1]), (0, ORG[1])]); A.poly("white", [(0, WHT[0]), (L, WHT[0]), (L, WHT[1]), (0, WHT[1])])
    A.poly("black", [(0, 1.9), (0, BAND[1] + .01), (3.55, BAND[1] + .01), (2.75, BAND[0]), (2.75, 1.9)], 0); A.poly("black", [(L - 3.27, 1.9), (L - 3.27, BAND[0]), (L - 2.5, BAND[1] + .01), (L, BAND[1] + .01), (L, 1.9)], 0)
    A.poly("orange", [(0, BAND[0]), (0, BAND[1]), (2.55, BAND[1]), (1.95, BAND[0])]); A.poly("red", [(1.95, BAND[0]), (2.55, BAND[1]), (3.55, BAND[1]), (2.75, BAND[0])])
    b = L - 3.27
    A.poly("red", [(b, BAND[0]), (b + .77, BAND[1]), (b + 1.75, BAND[1]), (b + .72, BAND[0])]); A.poly("orange", [(b + .72, BAND[0]), (b + 1.34, BAND[1]), (L, BAND[1]), (L, BAND[0])])
    A.poly("skirt", [(0, 0), (L, 0), (L, SKIRT_Z), (0, SKIRT_Z)])
    for dx in ([1.20] if dining else [1.20, L - 1.20]): _door(A, dx - .475, 1.20, dx + .475, 3.52, (2.12, 2.95), .24)
    for x0 in (np.arange(4.30, L - 2.0, 2.4) if dining else np.arange(4.30, L - 4.0, 1.78)): A.poly("glass", rrect(x0, WZ[0], x0 + (1.7 if dining else 1.22), WZ[1], .11))
    A.poly("glass", rrect(3.2, 3.12, 3.85, 3.33, .015))
    for x in (3.9, L / 2, L - 3.9): A.line("gap", [(x, SKIRT_Z), (x, 1.66)], .003)
    _skirt(A, .3, L - .3, louvre=(6.2, 11.0, 14.6, 19.3))
    for x in np.arange(.5, L - .4, .24): A.poly("gap", rrect(x, SKIRT_Z - .048, x + .012, SKIRT_Z - .036, .005))
    for k, m in (("textL", False), ("textR", True)):
        A.text(k, 4.3 if not m else 5.6, 1.36, f"ZE 0{car_no}0201", .085, FONT_B, m, .62)
        A.text("logo" + k[-1], L - 2.53 if not m else L - .53, 2.20, "CR", .30, FONT_BI, m, 1.0, .12); A.text("logo" + k[-1], L - 1.83 if not m else L - 1.23, 2.20, "450", .20, FONT_BI, m, 1.0, .12)
        if car_no in (4, 5): A.text("gold" + k[-1], 5.0 if not m else 7.0, 3.08, "复 兴 号", .27, FONT_CJK, m, 1.0, .10)
    return A


MAPS = (("black", "red", "orange"), ("white", "skirt", "gap"), ("glass", "screen", "lamp"), ("textL", "logoL", "goldL"), ("textR", "logoR", "goldR"))


def bake(kind, outdir, name, **kw):
    """Write five 16-bit RGB PNGs of distances; returns their paths."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    paths = [os.path.join(outdir, f"{name}_sd{i}.png") for i in range(len(MAPS))]
    if all(os.path.exists(p) for p in paths): return paths
    os.makedirs(outdir, exist_ok=True); A = draw_end() if kind == "end" else draw_mid(**kw)
    with ThreadPoolExecutor(4) as ex: D = dict(zip([k for m in MAPS for k in m], ex.map(A.sdf, [k for m in MAPS for k in m])))
    for p, m in zip(paths, MAPS):
        a = np.dstack([D[k] for k in m[::-1]])                                   # cv2 writes BGR
        cv2.imwrite(p, ((a / (2 * RANGE) + .5) * 65535).round().astype(np.uint16)[::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
    return paths


# ---------------------------------------------------------------- shader
class G:
    """Tiny node-graph helper: math on sockets."""
    def __init__(self, nt): self.nt, self.L = nt, nt.links.new

    def n(self, t, **kw):
        x = self.nt.nodes.new(t)
        for k, v in kw.items(): setattr(x, k, v)
        return x

    def _in(self, s, v):
        if hasattr(v, "node") or hasattr(v, "links"): self.L(v, s)
        else: s.default_value = v

    def m(self, op, a, b=None, c=None, clamp=False):
        x = self.n("ShaderNodeMath", operation=op, use_clamp=clamp); self._in(x.inputs[0], a)
        if b is not None: self._in(x.inputs[1], b)
        if c is not None: self._in(x.inputs[2], c)
        return x.outputs[0]

    def rng(self, v, a, b, c=0.0, d=1.0, smooth=False):
        x = self.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR"); self._in(x.inputs[0], v)
        for i, q in zip((1, 2, 3, 4), (a, b, c, d)): self._in(x.inputs[i], q)
        return x.outputs[0]

    def mix(self, f, a, b, t="RGBA"):
        x = self.n("ShaderNodeMix", data_type=t)
        A, B = [[s for s in x.inputs if s.name == q and s.type == ("RGBA" if t == "RGBA" else "VALUE")][0] for q in "AB"]
        for s, v in ((x.inputs[0], f), (A, a), (B, b)): self._in(s, (*v, 1) if isinstance(v, tuple) and len(v) == 3 else v)
        return [o for o in x.outputs if o.type == ("RGBA" if t == "RGBA" else "VALUE")][0]

    def noise(self, vec, scale, detail=3, rough=.5, sx=(1, 1, 1)):
        mp = self.n("ShaderNodeMapping"); self.L(vec, mp.inputs[0]); mp.inputs["Scale"].default_value = sx
        x = self.n("ShaderNodeTexNoise"); self.L(mp.outputs[0], x.inputs["Vector"]); x.inputs["Scale"].default_value = scale
        x.inputs["Detail"].default_value = detail; x.inputs["Roughness"].default_value = rough
        return x.outputs[0]

    def bump(self, h, dist, normal=None, strength=1.0):
        x = self.n("ShaderNodeBump"); x.inputs["Strength"].default_value = strength; x.inputs["Distance"].default_value = dist; self.L(h, x.inputs["Height"])
        if normal is not None: self.L(normal, x.inputs["Normal"])
        return x.outputs[0]


def body_material(name, maps, L_car, X_origin, bogies, is_end):
    """maps: the five distance PNGs.  X = X_origin - x_local."""
    import bpy
    mt = bpy.data.materials.get(name)
    if mt: return mt
    mt = bpy.data.materials.new(name); mt.use_nodes = True; nt = mt.node_tree; nt.nodes.clear(); g = G(nt); L = g.L
    out = g.n("ShaderNodeOutputMaterial"); tc = g.n("ShaderNodeTexCoord"); geo = g.n("ShaderNodeNewGeometry")
    P = tc.outputs["Object"]; sp = g.n("ShaderNodeSeparateXYZ"); L(P, sp.inputs[0]); x, y, z = sp.outputs
    X = g.m("SUBTRACT", X_origin, x); uv = g.n("ShaderNodeCombineXYZ"); L(g.m("DIVIDE", X, math.ceil(L_car / OUT) * OUT), uv.inputs[0]); L(g.m("DIVIDE", z, ZMAX), uv.inputs[1])
    left = g.m("GREATER_THAN", y, 0.0); ay = g.m("ABSOLUTE", y)

    def tex(p):
        t = g.n("ShaderNodeTexImage", interpolation="Cubic", extension="EXTEND"); im = bpy.data.images.load(p, check_existing=True); im.colorspace_settings.name = "Non-Color"; t.image = im
        L(uv.outputs[0], t.inputs[0]); s = g.n("ShaderNodeSeparateColor"); L(t.outputs[0], s.inputs[0])
        return [g.m("MULTIPLY", g.m("SUBTRACT", o, .5), 2 * RANGE) for o in s.outputs]
    D = {}
    for p, m in zip(maps[:3], MAPS[:3]): D.update(zip(m, tex(p)))
    tl, tr = tex(maps[3]), tex(maps[4])
    for k, a, b in zip(("text", "logo", "gold"), tl, tr): D[k] = g.mix(left, b, a, "FLOAT")
    fill = lambda d, w=.0008: g.rng(d, -w, w, 1, 0)
    # ---- colours
    dust = g.noise(P, 1.7, 5, .6); fine = g.noise(P, 26, 4, .65); streak = g.noise(P, 5.0, 4, .6, (1, 1, .06)); run = g.noise(P, 2.2, 4, .6, (.07, 1, 1))
    col = (.47, .48, .495)
    col = g.mix(fill(D["white"]), col, (.80, .80, .78)); col = g.mix(fill(D["red"]), col, (.44, .008, .014)); org = g.mix(g.m("LESS_THAN", z, SKIRT_Z), (.80, .115, .012), (.72, .52, .03))
    sk = fill(D["skirt"]); bk = fill(D["black"]); og = fill(D["orange"])
    col = g.mix(bk, col, (.0085, .0088, .0105)); col = g.mix(sk, col, (.040, .042, .047)); col = g.mix(og, col, org)
    col = g.mix(fill(D["text"]), col, (.012, .012, .014)); col = g.mix(fill(D["logo"]), col, (.82, .82, .80)); gold = fill(D["gold"]); col = g.mix(gold, col, (.60, .37, .10))
    paint = g.m("MAXIMUM", g.m("MAXIMUM", bk, sk), g.m("MAXIMUM", g.m("MAXIMUM", og, fill(D["red"])), g.m("MAXIMUM", fill(D["white"]), g.m("MAXIMUM", fill(D["text"]), fill(D["logo"])))))
    # ---- grime: road film low down, brake dust round the bogies, rain runs, dust on the shoulders
    low = g.m("POWER", g.rng(z, 1.55, .15), 1.7); br = 0.0
    for b in bogies:
        q = g.rng(g.m("ABSOLUTE", g.m("SUBTRACT", X, b)), 3.4, .4, 0, 1, True); br = q if isinstance(br, float) else g.m("MAXIMUM", br, q)
    film = g.m("MULTIPLY", low, g.m("ADD", .20, g.m("MULTIPLY", dust, .55))); film = g.m("ADD", film, g.m("MULTIPLY", g.m("MULTIPLY", br, g.rng(z, 1.15, .2)), g.m("MULTIPLY", dust, .55)))
    film = g.m("ADD", film, g.m("MULTIPLY", g.rng(run, .52, .80), g.m("MULTIPLY", g.rng(z, 2.0, .5), .22)))
    film = g.m("ADD", film, g.m("MULTIPLY", g.rng(streak, .56, .78), .05))
    # dirt gathers along seams and gaskets
    near = g.m("MULTIPLY", g.rng(g.m("MINIMUM", D["gap"], g.m("MINIMUM", D["glass"], D["lamp"])), .030, .002), g.m("MULTIPLY", fine, .22)); film = g.m("ADD", film, near, clamp=True)
    glassy = g.m("MAXIMUM", fill(D["glass"]), g.m("MAXIMUM", fill(D["screen"]), fill(D["lamp"])))
    if is_end:       # insects and grit on forward facing skin
        nx = g.n("ShaderNodeSeparateXYZ"); L(tc.outputs["Normal"], nx.inputs[0]); fwd = g.rng(nx.outputs[0], .12, .55)
        vo = g.n("ShaderNodeTexVoronoi"); L(P, vo.inputs["Vector"]); vo.inputs["Scale"].default_value = 13; vo.inputs["Randomness"].default_value = 1
        vc = g.n("ShaderNodeSeparateColor"); L(vo.outputs["Color"], vc.inputs[0])
        bug = g.m("MULTIPLY", g.m("LESS_THAN", vo.outputs["Distance"], g.m("MULTIPLY", g.m("POWER", vc.outputs[0], 5), .10)), fwd); bug = g.m("MULTIPLY", bug, g.rng(fine, .35, .6))
        film = g.m("MAXIMUM", film, g.m("MULTIPLY", bug, .75)); film = g.m("ADD", film, g.m("MULTIPLY", fwd, g.m("MULTIPLY", fine, .05)), clamp=True)
    dirtc = g.mix(br, (.17, .145, .115), (.085, .062, .045)); col = g.mix(film, col, dirtc)
    gapm = g.rng(D["gap"], -.0005, .0012, 1, 0)
    ring = lambda d, a, b: g.m("MULTIPLY", g.rng(d, a - .0007, a + .0007), g.rng(d, b - .0007, b + .0007, 1, 0))
    rubber = g.m("MAXIMUM", ring(D["glass"], 0, .013), ring(D["screen"], 0, .045)); trim = g.m("MAXIMUM", ring(D["lamp"], .001, .013), ring(D["glass"], .013, .0165))
    col = g.mix(rubber, col, (.012, .012, .013)); col = g.mix(trim, col, (.50, .51, .52)); col = g.mix(gapm, col, (.004, .004, .005))
    # ---- relief: gaps, gasket steps, sheet waviness (clear-coat only sees the waviness)
    wav = g.noise(P, 1.15, 2, .45, (1, 1, .55)); wav2 = g.noise(P, 4.2, 2, .5, (.45, 1, 1)); peel = g.noise(P, 240, 1)
    bw = g.bump(wav, .0036); bw = g.bump(wav2, .00045, bw); bc = g.bump(peel, .00001, bw)
    hgt = g.m("SUBTRACT", g.rng(D["gap"], 0, .0025), g.m("MULTIPLY", g.rng(g.m("MINIMUM", D["glass"], D["lamp"]), .0165, .013), .6))
    hgt = g.m("ADD", hgt, g.m("MULTIPLY", g.rng(D["screen"], .048, .043), .5)); bn = g.bump(hgt, .004, bc)
    p = g.n("ShaderNodeBsdfPrincipled"); L(col, p.inputs["Base Color"])
    clean = g.m("SUBTRACT", 1.0, film); hard = g.m("SUBTRACT", 1.0, g.m("MAXIMUM", gapm, rubber))
    met = g.m("MULTIPLY", g.m("SUBTRACT", .72, g.m("MULTIPLY", paint, .72)), clean); L(g.m("MAXIMUM", g.m("MULTIPLY", met, hard), g.m("MULTIPLY", g.m("MAXIMUM", gold, trim), .95)), p.inputs["Metallic"])
    rg = g.mix(bk, .36, .22, "FLOAT"); rg = g.mix(sk, rg, .42, "FLOAT"); rg = g.m("ADD", rg, g.m("MULTIPLY", film, .5)); rg = g.m("MAXIMUM", rg, g.m("MULTIPLY", rubber, .6)); L(rg, p.inputs["Roughness"])
    L(g.m("MULTIPLY", g.m("MULTIPLY", g.m("POWER", clean, 1.5), hard), g.mix(sk, .92, .30, "FLOAT")), p.inputs["Coat Weight"]); L(g.m("ADD", .025, g.m("MULTIPLY", film, .22)), p.inputs["Coat Roughness"]); p.inputs["Coat IOR"].default_value = 1.5
    L(bn, p.inputs["Normal"]); L(bn, p.inputs["Coat Normal"])
    # ---- glass: thin pane over the real interior; each pane has its own slight distortion
    gb = g.bump(g.noise(P, 1.9, 2, .5), .0050); gb = g.bump(g.noise(P, 7, 2, .5), .0005, gb)
    fr = g.n("ShaderNodeFresnel"); L(gb, fr.inputs["Normal"]); L(g.m("ADD", 1.55, g.m("MULTIPLY", geo.outputs["Backfacing"], 1 / 1.55 - 1.55)), fr.inputs["IOR"])
    ws = fill(D["screen"]); lens = fill(D["lamp"]); frit = g.m("MULTIPLY", ws, g.rng(D["screen"], -.036, -.026)); edge = g.m("MULTIPLY", fill(D["glass"]), g.rng(D["glass"], -.026, -.020))
    tint = g.mix(ws, (.17, .185, .18), (.70, .77, .73)); tint = g.mix(lens, tint, (.93, .94, .95))
    tr_ = g.n("ShaderNodeBsdfTransparent"); L(tint, tr_.inputs[0]); inkb = g.n("ShaderNodeBsdfDiffuse"); inkb.inputs[0].default_value = (.006, .006, .007, 1)
    dustg = g.n("ShaderNodeBsdfDiffuse"); dustg.inputs[0].default_value = (.20, .18, .155, 1)
    base = g.n("ShaderNodeMixShader"); L(g.m("MAXIMUM", frit, edge), base.inputs[0]); L(tr_.outputs[0], base.inputs[1]); L(inkb.outputs[0], base.inputs[2])
    bd = g.n("ShaderNodeMixShader"); L(g.m("MULTIPLY", film, .35), bd.inputs[0]); L(base.outputs[0], bd.inputs[1]); L(dustg.outputs[0], bd.inputs[2])
    gl = g.n("ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = .008; L(gb, gl.inputs["Normal"])
    # (glass reflections seen from inside are cut to 6 %: the cab camera sits under a lens hood)
    gm = g.n("ShaderNodeMixShader"); L(g.m("MULTIPLY", g.m("MULTIPLY", fr.outputs[0], g.mix(ws, 1.75, 1.15, "FLOAT")), g.mix(geo.outputs["Backfacing"], 1.0, .06, "FLOAT"), clamp=True), gm.inputs[0]); L(bd.outputs[0], gm.inputs[1]); L(gl.outputs[0], gm.inputs[2])
    s1 = g.n("ShaderNodeMixShader"); L(glassy, s1.inputs[0]); L(p.outputs[0], s1.inputs[1]); L(gm.outputs[0], s1.inputs[2])
    # inside face of the shell: trim panels
    inn = g.n("ShaderNodeBsdfDiffuse"); L(g.mix(g.rng(X, 7.3, 7.5) if is_end else 1.0, (.03, .03, .034), (.50, .49, .46)), inn.inputs[0])
    s2 = g.n("ShaderNodeMixShader"); L(g.m("MULTIPLY", geo.outputs["Backfacing"], g.m("SUBTRACT", 1.0, g.m("MULTIPLY", glassy, g.m("SUBTRACT", 1.0, lens)))), s2.inputs[0]); L(s1.outputs[0], s2.inputs[1]); L(inn.outputs[0], s2.inputs[2]); L(s2.outputs[0], out.inputs[0])
    return mt
