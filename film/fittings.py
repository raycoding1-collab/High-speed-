"""Parts that sit on the CR450AF skin (v4): lamp housings with LED bars, emblem, wiper, deflector, door gutters and
handles, side-window blinds and passengers.  All positions come from the traced photographs (film/skin.py)."""
import math

import bpy
import numpy as np

from . import materials as M
from . import nose as N
from . import skin as K
from . import specs as S
from .bl import new_mesh_object


def skin_point(X, z, off=0.0):
    """Point on the left flank at side elevation (X, z), moved `off` along the outward normal (train design axes X, y, z)."""
    y = N.smooth_side(X, z); e = .02
    dyx = (N.smooth_side(X + e, z) - N.smooth_side(X - e, z)) / (2 * e); dyz = (N.smooth_side(X, z + e) - N.smooth_side(X, z - e)) / (2 * e)
    n = np.array([-dyx, 1.0, -dyz]); n /= np.linalg.norm(n)
    return np.array([X, y, z]) + n * off


def top_point(X, y, off=0.0):
    hs = N.half_section(X); up = hs[N.IDX["g"]:][::-1]; z = float(np.interp(abs(y), up[:, 0], up[:, 1])); e = .03
    hf = N.half_section(X - e); hb = N.half_section(X + e); s = (hb[-1, 1] - hf[-1, 1]) / (2 * e)
    n = np.array([-s, 0, 1.0]); n /= np.linalg.norm(n); return np.array([X, y, z]) + n * off


def strip(pts, w, t, up):
    """Rectangular bar (width w across, thickness t along `up`) following a polyline of design points."""
    pts = np.asarray(pts, float); T = np.gradient(pts, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); U = np.asarray(up, float)
    U = U - (U * T).sum(1, keepdims=True) * T; U /= np.linalg.norm(U, axis=1, keepdims=True); B = np.cross(T, U)
    V = np.stack([pts + B * w / 2, pts + B * w / 2 + U * t, pts - B * w / 2 + U * t, pts - B * w / 2], 1).reshape(-1, 3); F = []
    for i in range(len(pts) - 1):
        a, b = 4 * i, 4 * i + 4; F += [(a + k, a + (k + 1) % 4, b + (k + 1) % 4, b + k) for k in range(4)]
    return V, F + [(3, 2, 1, 0), tuple(len(V) - 4 + k for k in range(4))]


def tube(pts, r, n=8):
    pts = np.asarray(pts, float); T = np.gradient(pts, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); a = np.array([.13, .2, .97]); U = np.cross(T, a); U /= np.linalg.norm(U, axis=1, keepdims=True); B = np.cross(T, U)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False); V = (pts[:, None] + r * (np.cos(th)[None, :, None] * U[:, None] + np.sin(th)[None, :, None] * B[:, None])).reshape(-1, 3)
    F = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(pts) - 1) for k in range(n)]
    return V, F + [tuple(range(n))[::-1], tuple((len(pts) - 1) * n + k for k in range(n))]


class Kit:
    """Collects mesh parts per material (design axes X, y, z), then writes one object in car axes; mirrors when asked."""
    def __init__(self, X0): self.X0, self.V, self.F, self.I, self.m = X0, [], [], [], []

    def add(self, VF, mat, mirror=True, smooth=True):
        V, F = VF
        if mat not in self.m: self.m.append(mat)
        for s in ((1, -1) if mirror else (1,)):
            b = sum(len(v) for v in self.V); v = np.array(V, float) * [1, s, 1]; self.V.append(v)
            self.F += [tuple(b + i for i in (f if s > 0 else f[::-1])) for f in F]; self.I += [self.m.index(mat)] * len(F)

    def build(self, name, coll, parent, smooth=True):
        V = np.concatenate(self.V); V = np.stack([self.X0 - V[:, 0], V[:, 1], V[:, 2]], 1)     # design X runs rearwards: a reflection, so flip faces
        ob = new_mesh_object(name, V, [f[::-1] for f in self.F], coll, smooth=False)
        for m in self.m: ob.data.materials.append(m)
        ob.data.polygons.foreach_set("material_index", np.array(self.I, np.int32)); ob.parent = parent
        return ob


def lamp_material():
    m = bpy.data.materials.get("LampLED")
    if m: return m
    m = bpy.data.materials.new("LampLED"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_type = "OBJECT"; a.attribute_name = "lamp"
    e = nt.nodes.new("ShaderNodeEmission"); d = nt.nodes.new("ShaderNodeBsdfPrincipled"); d.inputs["Base Color"].default_value = (.75, .75, .76, 1); d.inputs["Roughness"].default_value = .25
    s = nt.nodes.new("ShaderNodeAddShader"); o = nt.nodes.new("ShaderNodeOutputMaterial"); L = nt.links.new
    L(a.outputs["Color"], e.inputs[0]); L(e.outputs[0], s.inputs[0]); L(d.outputs[0], s.inputs[1]); L(s.outputs[0], o.inputs[0]); return m




def _tray(poly, depth, grow):
    """Fan-shaped tray: outline ring on the skin (slightly outside the lens edge) -> floor ring -> floor spine."""
    P = np.array(poly, float); n = len(P); c = P.mean(0)
    d = np.roll(P, -1, 0) - np.roll(P, 1, 0); nn = np.stack([d[:, 1], -d[:, 0]], 1); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
    if ((P + nn * .01 - c) ** 2).sum() < ((P - c) ** 2).sum(): nn = -nn
    out = P + nn * grow
    A = [skin_point(x, z, -.006) for x, z in out]; B = [skin_point(x, z, -depth) for x, z in out]; V = A + B
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    from mathutils.geometry import tessellate_polygon
    from mathutils import Vector
    F += [tuple(n + k for k in t) for t in tessellate_polygon([[Vector((x, z, 0)) for x, z in out]])]
    return np.array(V), F


def build_nose_fittings(car, i, coll, X0):
    dark = M.principled("LampHousing", (.018, .019, .022), .35, .32); chrome = M.principled("LampReflector", (.62, .63, .65), 1.0, .12)
    black = M.principled("WiperBlack", (.014, .014, .015), .25, .38); gold = M.principled("EmblemGold", (.66, .42, .10), .85, .32)
    alu = M.principled("DeflectorPaint", (.47, .48, .495), .70, .34, coat=.8); steel = M.principled("BrightSteel", (.50, .50, .50), 1.0, .30); led = lamp_material()
    k = Kit(X0); lp = K.round_poly(K.LAMP, .03, 4); vp = K.round_poly(K.VENT, .06, 4)
    k.add(_tray(lp, .085, .012), dark); k.add(_tray(vp, .060, .012), dark)
    lampkit = Kit(X0)
    # head lamp: long DRL bars converging at the front tip, projector lenses at the back
    a, b = np.array([3.02, 1.935]), np.array([5.10, 2.555])
    for q in range(5):
        f = q / 4; p0 = a + [.10 * q, .012 + .034 * q * .2]; p1 = np.array([4.72 - .10 * abs(q - 3), 2.585 - .045 * (4 - q)]); t = np.linspace(0, 1, 14)[:, None]; pq = p0 + (p1 - p0) * t
        lampkit.add(tube([skin_point(x, z, -.045 - .004 * q) for x, z in pq], .0055 if q < 4 else .0075, 6), led)
        k.add(tube([skin_point(x, z - .013, -.060) for x, z in pq], .008, 5), chrome)
    for cx, cz, r in ((4.98, 2.525, .040), (4.80, 2.47, .042), (4.60, 2.40, .040), (4.38, 2.325, .034)):
        th = np.linspace(0, 2 * math.pi, 20, endpoint=False); ring = []
        for rr, dd in ((r, -.040), (r * .86, -.038), (r * .80, -.052), (r * .45, -.036), (.001, -.031)): ring += [skin_point(cx + rr * math.cos(q) * 1.1, cz + rr * math.sin(q) * .8, dd) for q in th]
        F = [(j * 20 + q, j * 20 + (q + 1) % 20, (j + 1) * 20 + (q + 1) % 20, (j + 1) * 20 + q) for j in range(4) for q in range(20)]; k.add((np.array(ring), F), chrome)
    # upper lamp behind the cab: stacked louvre lamps
    for q in range(8):
        z = 2.955 + q * .050; xs = [x for x in np.arange(6.95, 8.0, .02) if _inside(vp, x, z)]
        if len(xs) > 4: (lampkit if q % 4 == 1 else k).add(strip([skin_point(x, z, -.030) for x in np.linspace(xs[0] + .02, xs[-1] - .02, 8)], .030, .012, [skin_point(x, z, 1) - skin_point(x, z, 0) for x in np.linspace(xs[0] + .02, xs[-1] - .02, 8)]), led if q % 4 == 1 else chrome)
    for x in np.arange(7.05, 7.95, .075):
        zs = [z for z in np.arange(2.9, 3.42, .01) if _inside(vp, x, z)]
        if len(zs) > 6: k.add(tube([skin_point(x, z, -.022) for z in np.linspace(zs[0], zs[-1], 6)], .004, 5), dark)
    # China Railway emblem on the hood: a wheel ring, open at the bottom, over a rail section
    def flat(shape): return np.array([top_point(1.66 - v, u, .0025) for u, v in shape])
    ang = np.linspace(math.radians(-52), math.radians(232), 40); q = [(.165 * math.cos(t), .165 * math.sin(t) * .92 + .02) for t in ang]; r = [(.128 * math.cos(t), .128 * math.sin(t) * .92 + .02) for t in ang]
    k.add((flat(q + r), [(j, j + 1, 40 + j + 1, 40 + j) for j in range(39)]), gold, mirror=False)
    for x0, x1, v0, v1 in ((-.062, .062, .035, .066), (-.020, .020, -.10, .035), (-.105, .105, -.150, -.100)):
        g = [(x0 + (x1 - x0) * a_, v0 + (v1 - v0) * b_) for b_ in (0, .5, 1) for a_ in np.linspace(0, 1, 7)]; k.add((flat(g), [(a_ + 7 * b_, a_ + 1 + 7 * b_, a_ + 8 + 7 * b_, a_ + 7 + 7 * b_) for b_ in (0, 1) for a_ in range(6)]), gold, mirror=False)
    # wiper: base block, twin arm, blade resting on the glass
    base = [top_point(2.46 + d, .05, .035) for d in (0, .07, .14)]; k.add(strip(base, .15, .055, [[0, 0, 1]] * 3), black, mirror=False)
    for o in (0, .055):
        k.add(tube([top_point(2.50, .02 + o, .075), top_point(2.95, .10 + o, .105), top_point(3.5, .23 + o, .10), top_point(3.98, .36 + o * .4, .065)], .011, 8), black, mirror=False)
    bl = [top_point(x, y, .022) for x, y in zip(np.linspace(3.38, 4.62, 18), np.linspace(.58, .16, 18))]; k.add(strip(bl, .012, .034, [[-.5, 0, 1]] * 18), black, mirror=False); k.add(strip([p + np.array([-.01, 0, .034]) for p in bl[3:15]], .024, .012, [[-.5, 0, 1]] * 12), black, mirror=False)
    # obstacle deflector: flared plate under the bill, two tow points
    plan = [(1.80, 0.0), (1.83, .30), (1.95, .50), (2.35, .68), (2.80, .80), (3.20, .90), (3.30, .925)]
    top = [(1.98, 0.0), (2.00, .25), (2.10, .42), (2.45, .60), (2.85, .74), (3.20, .855), (3.30, .885)]
    V = [(x, y, .085) for x, y in plan] + [(x, y, .345) for x, y in top] + [(x + .05, max(y - .04, 0), .085) for x, y in plan]; n = 7
    k.add((np.array(V), [(j, j + 1, n + j + 1, n + j) for j in range(n - 1)] + [(2 * n + j, 2 * n + j + 1, j + 1, j) for j in range(n - 1)] + [(n - 1, 3 * n - 1, 2 * n - 1)]), alu)
    side = [(3.32, .93, .085), (3.95, 1.16, .085), (4.7, 1.27, .10), (5.70, 1.40, .115), (5.70, 1.40, .30), (4.7, 1.25, .30), (3.95, 1.10, .33), (3.32, .89, .345)]; k.add((np.array(side), [(0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)]), alu)
    for x in (2.92, 3.08): k.add(tube([(x, .80 + (x - 2.8) * .24 + .012, .245), (x + .012, .80 + (x - 2.8) * .24 + .03, .245)], .017, 10), dark)
    ob = k.build(f"Car{i}_nosefit", coll, car); lo = lampkit.build(f"Car{i}_lamps", coll, car); lo["lamp"] = (9.0, 8.7, 8.2) if i == 1 else (3.0, .05, .03)
    for o in (ob, lo):
        md = o.modifiers.new("smooth", "NODES") if False else None
        o.data.shade_smooth() if hasattr(o.data, "shade_smooth") else None
        if hasattr(o.data, "set_sharp_from_angle"): o.data.set_sharp_from_angle(angle=math.radians(40))
    return ob


def _inside(poly, x, z):
    c = False; n = len(poly)
    for i in range(n):
        (x0, z0), (x1, z1) = poly[i - 1], poly[i]
        if (z0 > z) != (z1 > z) and x < (x1 - x0) * (z - z0) / (z1 - z0) + x0: c = not c
    return c


def build_side_fittings(car, i, kind, coll, L, X0, dining=False):
    """Door gutters, handle plates and grab rails (both sides); one object per car."""
    alu = M.principled("GutterAlu", (.42, .43, .44), .8, .34); steel = M.principled("BrightSteel", (.50, .50, .50), 1.0, .30); dark = M.principled("LampHousing", (.018, .019, .022), .35, .32)
    k = Kit(X0)
    if kind == "end": doors = [K.CAB_DOOR, K.PAX_DOOR]; pt = skin_point
    else:
        doors = [(d - .475, 1.20, d + .475, 3.52) for d in ([1.20] if dining else [1.20, L - 1.20])]
        def pt(X, z, off=0.0): return skin_point(20.0, z, off) + np.array([X - 20.0, 0, 0])
    for x0, z0, x1, z1 in doors:
        xs = np.linspace(x0 - .10, x1 + .10, 10); k.add(strip([pt(x, z1 + .045, -.004) for x in xs], .016, .030, [pt(x, z1 + .045, 1) - pt(x, z1 + .045, 0) for x in xs]), alu)
        for za, zb in ((1.99, 2.19), (1.51, 1.65)):
            zz = np.linspace(za + .01, zb - .01, 4); k.add(strip([pt(x1 - .115, z, -.002) for z in zz], .078, .005, [pt(x1 - .115, z, 1) - pt(x1 - .115, z, 0) for z in zz]), steel)
            k.add(strip([pt(x1 - .115, z, .003) for z in np.linspace((za + zb) / 2 - .035, (za + zb) / 2 + .035, 3)], .022, .010, [[0, 1, 0]] * 3), dark)
        k.add(strip([pt(x1 + .075, z, -.003) for z in np.linspace(1.42, 1.60, 4)], .035, .005, [[0, 1, 0]] * 4), dark)
    return k.build(f"Car{i}_sidefit", coll, car)
