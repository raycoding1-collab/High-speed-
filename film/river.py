"""The wide river the line crosses after the cutting (shots S9 and SX): valley shape, water, banks, main bridge, planting.

Geometry in (u, v): u = chainage along the straight line at the end of the cutting, v = metres to its left (north-east).
The river comes from behind the camera of SX, runs under the bridge at 40 degrees and bends away between the peaks.
"""
import math
import os

import numpy as np

from . import alignment as A
from . import specs as S
from .noise import fbm, perlin, smoothstep

S0 = 4450.0
WATER_Z = -1.3
X0, Y0 = (float(q) for q in A.xy(S0)); TH = float(A.heading(S0)); CT, ST = math.cos(TH), math.sin(TH)
MAIN_SPANS = (4560.0, 4620.0, 4720.0, 4820.0, 4880.0)       # joints of the continuous haunched girder (60 + 100 + 100 + 60 m)

_v = np.arange(-4200., 5200., 4.0)
_sl = .35 + .84 / (1 + np.exp(-(_v + 260) / 55)) - .98 / (1 + np.exp(-(_v - 1250) / 150))
_uc = np.cumsum(_sl) * 4.0; _uc += 4705.0 - np.interp(0., _v, _uc)


def uv(x, y):
    dx, dy = np.asarray(x, float) - X0, np.asarray(y, float) - Y0; return S0 + dx * CT + dy * ST, -dx * ST + dy * CT


def xy(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float); return X0 + (u - S0) * CT - v * ST, Y0 + (u - S0) * ST + v * CT


def half_width(v): return 97 + 13 * np.sin(np.asarray(v) / 260 + 1) + 6 * np.sin(np.asarray(v) / 97)


def bank(x, y, rough=True):
    """(distance to the water's edge, negative in the river; side: -1 west bank, +1 east bank)."""
    u, v = uv(x, y); d = (u - np.interp(v, _v, _uc)) / np.sqrt(1 + np.interp(v, _v, _sl) ** 2); e = np.abs(d) - half_width(v)
    if rough: e = e + 2.6 * perlin(np.asarray(x) / 31., np.asarray(y) / 31., .3, 91) + .9 * perlin(np.asarray(x) / 7.5, np.asarray(y) / 7.5, .3, 92)
    return e, np.sign(d)


def shape(x, y, base, hills):
    """Natural ground around the river: hills only on the west side, running down to the bank; flat land east of it."""
    e, sd = bank(x, y); near = smoothstep(2600., 3400., uv(x, y)[0]); hf = np.where(sd < 0, smoothstep(5., 150., e), 0.); g = base + hills * (hf * near + (1 - near))
    rise = np.where(sd < 0, np.where(e < 3, e * .30, .9 + (e - 3) * .62), np.where(e < 26, e * .075, 1.95 + (e - 26) * .16))              # steep west bank, gravel beach on the east
    b = WATER_Z + np.where(e < 0, -3.4 * (1 - np.exp(e / 9.)), rise); return np.where(e < 220, np.minimum(np.maximum(g, WATER_Z + .5 * smoothstep(0, 30, e)), b), g)


def dist4(x, y):
    """Drop-in for the small river's centre distance: metres to the water's edge + 17."""
    e, _ = bank(x, y, False); return np.maximum(e + 17., 0.)


# ------------------------------------------------------------------ materials
def _tex(g, assets, i, tile, vec, rot=0.):
    import bpy
    mp = g.n("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / tile,) * 3; mp.inputs["Rotation"].default_value[2] = rot; g.L(vec, mp.inputs[0]); x = g.n("ShaderNodeTexImage"); x.image = bpy.data.images.load(os.path.join(assets, "tex", i, f"{i}_diff_2k.jpg"), check_existing=True); g.L(mp.outputs[0], x.inputs[0]); return x.outputs[0]


def _tint(g, c, col):
    x = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY"); x.inputs[0].default_value = 1; g.L(c, x.inputs[6]); g._in(x.inputs[7], (*col, 1)); return x.outputs[2]


def water_material():
    """Clear green karst river: mirror lanes between patches of fine wind ripples that drift and change with time."""
    import bpy
    from .skin import G
    m = bpy.data.materials.new("BigRiverWater"); m.use_nodes = True; g = G(m.node_tree); p = m.node_tree.nodes["Principled BSDF"]; P = g.n("ShaderNodeNewGeometry").outputs["Position"]
    t = g.n("ShaderNodeValue"); d = t.outputs[0].driver_add("default_value"); d.driver.expression = "frame / 24"; t = t.outputs[0]
    def drift(vx, vy, vz):
        c = g.n("ShaderNodeCombineXYZ"); [g.L(g.m("MULTIPLY", t, q), s) for q, s in zip((vx, vy, vz), c.inputs)]; a = g.n("ShaderNodeVectorMath", operation="ADD"); g.L(P, a.inputs[0]); g.L(c.outputs[0], a.inputs[1]); return a.outputs[0]
    gate = g.rng(g.noise(drift(-.5, -.35, .02), .011, 4, .62, (1, .45, 1)), .40, .62, .10, 1.0, True); far = g.rng(g.n("ShaderNodeCameraData").outputs["View Distance"], 60, 700, 1., .45)
    h = g.m("ADD", g.m("MULTIPLY", g.noise(drift(-.42, -.30, .55), 2.3, 3, .55, (1, 1.7, 1)), .55), g.m("ADD", g.m("MULTIPLY", g.noise(drift(.22, -.36, .30), .62, 3, .5, (1, 1.6, 1)), 1.5), g.m("MULTIPLY", g.noise(drift(-.3, -.2, .1), .13, 2, .5), 2.2)))
    g.L(g.bump(g.m("MULTIPLY", h, g.m("MULTIPLY", gate, far)), .075), p.inputs["Normal"])
    e = g.n("ShaderNodeAttribute", attribute_name="edge").outputs["Fac"]; g.L(g.mix(g.rng(e, 0., 16., smooth=True), (.055, .058, .030), (.010, .030, .022)), p.inputs["Base Color"]); g.L(g.rng(gate, .1, 1., .012, .05), p.inputs["Roughness"]); p.inputs["IOR"].default_value = 1.333; return m


def bank_material(assets):
    """Gravel and wet mud at the water, sand and weeds above it, grass on top; leaf litter under the west bank's trees."""
    import bpy
    from .skin import G
    m = bpy.data.materials.new("BigRiverBank"); m.use_nodes = True; g = G(m.node_tree); bs = m.node_tree.nodes["Principled BSDF"]; P = g.n("ShaderNodeNewGeometry").outputs["Position"]; z = g.n("ShaderNodeSeparateXYZ"); g.L(P, z.inputs[0]); z = z.outputs[2]; sd = g.n("ShaderNodeAttribute", attribute_name="side").outputs["Fac"]
    n = g.noise(P, .19, 5, .66); n2 = g.noise(P, .9, 5, .7); two = lambda i, a, b: g.mix(g.rng(g.noise(P, .13, 3, .6), .42, .58), _tex(g, assets, i, a, P), _tex(g, assets, i, b, P, 1.1))
    grav = _tint(g, two("gravel_floor_02", 1.7, 4.3), (.72, .69, .62)); mud = _tint(g, two("brown_mud_dry", 2.1, 5.9), (.52, .47, .39)); gr = _tint(g, two("leafy_grass", 2.3, 6.1), (.36, .42, .16)); dry = _tint(g, two("withered_grass", 2.7, 7.3), (.58, .50, .32)); lit = _tint(g, _tex(g, assets, "forest_leaves_03", 2.7, P), (.60, .58, .38))
    low = g.mix(g.rng(g.m("ADD", n, g.m("MULTIPLY", sd, .16)), .40, .56), mud, grav); top = g.mix(g.rng(n, .40, .60), gr, dry); top = g.mix(g.m("MULTIPLY", g.rng(sd, .5, -.5), .75), top, lit)
    hh = g.m("ADD", z, g.m("MULTIPLY", g.m("SUBTRACT", n, .5), 2.0)); c = g.mix(g.rng(g.m("ADD", hh, g.m("MULTIPLY", g.m("SUBTRACT", n2, .5), .9)), WATER_Z + .75, WATER_Z + 1.5), low, top)
    wet = g.rng(z, WATER_Z + .05, WATER_Z + .32, 1., 0., True); x = g.n("ShaderNodeHueSaturation"); g._in(x.inputs["Value"], g.m("MULTIPLY", g.rng(wet, 0, 1, 1, .42), g.rng(n2, .3, .7, .75, 1.2))); g.L(c, x.inputs["Color"]); g.L(x.outputs[0], bs.inputs["Base Color"]); g.L(g.rng(wet, 0, 1, .92, .62), bs.inputs["Roughness"]); bs.inputs["Specular IOR Level"].default_value = .22; g.L(g.bump(g.m("ADD", n2, g.m("MULTIPLY", g.noise(P, 7.0, 3, .6), .5)), .06), bs.inputs["Normal"]); return m


# ------------------------------------------------------------------ meshes
def build_water(coll, assets):
    """Water surface and the finely modelled banks (the coarse terrain is lowered under them)."""
    from . import world as W
    from .bl import new_mesh_object
    v = np.arange(-3000., 4400., 12.); uc = np.interp(v, _v, _uc); sl = np.interp(v, _v, _sl); nrm = np.sqrt(1 + sl ** 2); f = np.array([-1.12, -.85, -.6, 0, .6, .85, 1.12]); hw = half_width(v)
    D = hw[:, None] * f[None]; U = uc[:, None] + D / nrm[:, None]; VV = v[:, None] - D * (sl / nrm)[:, None]; X, Y = xy(U, VV); n, k = len(v), len(f); a = np.arange(n * k).reshape(n, k)
    F = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4); ob = new_mesh_object("BigRiver", np.stack([X, Y, np.full(X.shape, WATER_Z)], -1).reshape(-1, 3), F, coll, smooth=True)
    if ob.data.polygons[0].normal.z < 0: ob.data.flip_normals()
    ob.data.attributes.new("edge", "FLOAT", "POINT").data.foreach_set("value", np.clip(hw[:, None] - np.abs(D), 0, 99).ravel().astype(np.float32)); ob.data.materials.append(water_material())
    v = np.concatenate([np.arange(-1500., -560., 9.), np.arange(-560., 700., 2.2), np.arange(700., 2300., 9.)]); uc = np.interp(v, _v, _uc); sl = np.interp(v, _v, _sl); nrm = np.sqrt(1 + sl ** 2); hw = half_width(v); mt = bank_material(assets); obs = []
    d = np.concatenate([np.linspace(-14, -4, 5), np.linspace(-3, 9, 17), np.linspace(10.5, 40, 16), [46, 54, 62]])
    for sg in (-1, 1):
        D = sg * (hw[:, None] + d[None]); U = uc[:, None] + D / nrm[:, None]; VV = v[:, None] - D * (sl / nrm)[:, None]; X, Y = xy(U, VV); Z = W.ground(X, Y) + .05 + (.07 * perlin(X / 1.9, Y / 1.9, .2, 93) + .10 * fbm(X / 6., Y / 6., 0, 3, 94)) * smoothstep(-4, 4, d)[None]; Z[:, -1] -= 1.1; Z[:, -2] -= .12
        k = len(d); a = np.arange(len(v) * k).reshape(-1, k); F = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4); o = new_mesh_object(f"BigRiverBank{sg:+d}", np.stack([X, Y, Z], -1).reshape(-1, 3), F if sg > 0 else F[:, ::-1], coll, smooth=True)
        if np.mean([p.normal.z for p in list(o.data.polygons)[:200]]) < 0: o.data.flip_normals()
        o.data.attributes.new("side", "FLOAT", "POINT").data.foreach_set("value", np.full(len(v) * k, float(sg), np.float32)); o.data.materials.append(mt); obs.append(o)
    return [ob] + obs


def under_bank(x, y):
    """How far the coarse terrain is lowered below the fine bank mesh."""
    e, _ = bank(x, y, False); v = uv(x, y)[1]; return .45 * smoothstep(-14, -8, e) * smoothstep(56, 44, e) * (v > -1480) * (v < 2280)


def haunch(s):
    """Extra girder depth over the main piers (parabolic), 0 at mid-span."""
    s = np.asarray(s, float); d = np.min([np.abs(s - p) for p in MAIN_SPANS[1:-1]], 0); return 3.3 * np.clip(1 - d / 47., 0, 1) ** 1.8 * ((s > MAIN_SPANS[0]) & (s < MAIN_SPANS[-1]))


def build_bridge(coll, tex):
    """32 m spans either side of a continuous haunched box girder on four river piers, abutment at the cutting."""
    from . import infra as I
    from . import world as W
    from .bl import new_mesh_object
    b0, b1 = A.BRIDGE; top = A.RAIL_Z - I.GIRDER_TOP_BELOW_RAIL; con = I.concrete("RiverBridgeConcrete", tex.get("concrete"), (.95, .94, .90), .22, cell="uv32"); gp = [(y, z - I.GIRDER_TOP_BELOW_RAIL) for y, z in I.girder_profile()]
    spans = [(a, a + S.GIRDER_SPAN) for a in np.arange(b0, MAIN_SPANS[0] - 1, S.GIRDER_SPAN)] + [(a, a + S.GIRDER_SPAN) for a in np.arange(MAIN_SPANS[-1], b1 - 1, S.GIRDER_SPAN)]
    for k, (a, b) in enumerate(spans): I.sweep(f"RGirder{k:03d}", gp, a + .05, b - .05, 4.0 if a < 6200 else 16.0, coll=coll, mat=con, cap=True)
    ob = I.sweep("RGirderMain", gp, MAIN_SPANS[0] + .05, MAIN_SPANS[-1] - .05, 2.0, coll=coll, mat=con, cap=True); V = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get("co", V); V = V.reshape(-1, 3); s, _ = A.nearest_s(V[:, 0], V[:, 1]); w = smoothstep(top - 1.2, top - 2.6, V[:, 2]); V[:, 2] -= haunch(s) * w; ob.data.vertices.foreach_set("co", V.ravel()); ob.data.update()
    for side in (1, -1): I.sweep(f"RParapet{side}", [(y, z - I.GIRDER_TOP_BELOW_RAIL) for y, z in I.parapet_profile(side)], b0, b1, 4.0, coll=coll, mat=con)
    J = np.array([a for a, _ in spans if a > b0] + [MAIN_SPANS[0]]); I.build_piers(coll, tex, lambda x, y: float(W.natural_ground(np.array([x]), np.array([y]))[0]), J, "RPiers")
    # river piers: 9 m wide round-ended shafts on pile caps that just break the surface
    pc = I.concrete("RiverPierConcrete", tex.get("concrete"), (.90, .89, .85), .2, cell="world", hab=True); V, F, H = [], [], []; n = 14
    def ring(O, N, T, hw, hl, z):
        for h in (1, -1):
            for k in range(n + 1): q = -math.pi / 2 + math.pi * k / n; p = O + N * h * (hw - hl + hl * math.cos(q)) + T * hl * math.sin(q) * h; V.append((p[0], p[1], z)); H.append(z - WATER_Z)
    for s in MAIN_SPANS[1:-1]:
        O, T, N, _ = (q[0] for q in I._frames_flat(np.array([s]))); zt = top - S.GIRDER_DEPTH - float(haunch(s)) - .3
        for R in ([(6.6, 4.2, WATER_Z - 4), (6.6, 4.2, WATER_Z + .75), (6.3, 3.9, WATER_Z + .95), (4.7, 2.2, WATER_Z + .97)], [(4.6, 2.1, WATER_Z + .9), (4.0, 1.75, zt - 2.6), (4.4, 2.0, zt), (4.0, 1.7, zt + .02)]):
            b = len(V); m = 2 * (n + 1)
            for hw, hl, z in R: ring(O, N, T, hw, hl, z)
            F += [(b + i * m + j, b + i * m + (j + 1) % m, b + (i + 1) * m + (j + 1) % m, b + (i + 1) * m + j) for i in range(len(R) - 1) for j in range(m)]
    o = new_mesh_object("RiverPiers", np.array(V), F, coll, smooth=True); o.data.attributes.new("hab", "FLOAT", "POINT").data.foreach_set("value", np.asarray(H, np.float32)); I._box_uv(o); o.data.materials.append(pc)
    import bpy
    md = o.modifiers.new("edge", "EDGE_SPLIT"); md.split_angle = math.radians(40)
    # abutment: seat wall and wing walls at the end of the embankment
    O, T, N, _ = (q[0] for q in I._frames_flat(np.array([b0]))); V, F = [], []
    def box(s0, s1, l0, l1, z0, z1):
        b = len(V); V.extend([(*(O + T * a + N * l)[:2], z) for a in (s0, s1) for l in (l0, l1) for z in (z0, z1)]); F.extend([(b, b + 1, b + 3, b + 2), (b + 4, b + 6, b + 7, b + 5), (b, b + 4, b + 5, b + 1), (b + 2, b + 3, b + 7, b + 6), (b + 1, b + 5, b + 7, b + 3), (b, b + 2, b + 6, b + 4)])
    seat = top - S.GIRDER_DEPTH - .3; box(-1.2, 0., -6.3, 6.3, seat - 16, top - .02); box(0, 1.6, -5.2, 5.2, seat - 16, seat); box(-9., -1.2, 5.9, 6.35, seat - 9, top + .35); box(-9., -1.2, -6.35, -5.9, seat - 9, top + .35)
    o = new_mesh_object("Abutment", np.array(V), F, coll, smooth=False); I._box_uv(o); o.data.materials.append(con)


# ------------------------------------------------------------------ peaks, fields, trees, raft
HERO_PEAKS = [(5085, 760, 205), (4905, 980, 235), (5010, 1230, 190), (5560, 640, 150), (5760, 420, 118), (5700, 860, 190), (6060, 1010, 235), (6420, 760, 180), (6360, 1500, 290), (6900, 1700, 330), (7300, 1050, 260), (6050, 1960, 300), (6700, -330, 150),
              (6230, -520, 210), (5900, -820, 230), (6900, -780, 280), (7600, -420, 240), (7900, 420, 230), (5480, -760, 170), (5300, -1080, 230), (7550, 700, 190), (8300, 960, 300), (8700, 100, 260)]


def peak_sites(rng):
    """[(x, y, height, heading)] of the peaks round the river (placed by hand for S9 and SX)."""
    out = [(*(float(q) for q in xy(u, v)), float(h), float(rng.uniform(0, 6.28))) for u, v, h in HERO_PEAKS]
    while len(out) < len(HERO_PEAKS) + 95:                              # layered ranges closing the horizon behind the line
        u, h = rng.uniform(8600, 12300), rng.uniform(210, 430); v = rng.uniform(-.62, .75) * (u - 4300); x, y = (float(q) for q in xy(u, v))
        if x < 12300 and -4400 < y < 4900 and all(math.hypot(x - o[0], y - o[1]) > .40 * (h + o[2]) for o in out): out.append((x, y, float(h), float(rng.uniform(0, 6.28))))
    return out


def field_mask(x, y):
    e, sd = bank(x, y, False); u, v = uv(x, y); s, l = A.nearest_s(x, y); return (sd > 0) & (e > 62) & (u < 6900) & (np.abs(l) > 6) & (np.abs(v) < 1500)


def _view_free(P, S9, SX):
    """Keeps the foreground of the last shot and the flight path of S9 open."""
    ok = np.ones(len(P), bool)
    for c, a, near, wide in ((SX.cam_fn(0.)[:2], SX.aim_fn(0.)[:2], 62., .62), (SX.cam_fn(SX.sim_dur)[:2], SX.aim_fn(SX.sim_dur)[:2], 62., .62)):
        c = np.asarray(c, float); f = np.asarray(a, float) - c; f /= np.linalg.norm(f); D = P - c; q = D @ f; w = np.abs(D @ np.array([-f[1], f[0]])); ok &= ~((q > -12) & (q < near) & (w < 7 + wide * np.maximum(q, 0)))
    return ok


def trees(pl, lines, peaks):
    """{species: (n, 2)}: bamboo groves along the water, wood on the west bank, rows and lone trees in the fields."""
    from . import shots as SH
    from . import world as W
    rng = np.random.default_rng(31); sh = {q.name[:2]: q for q in SH.build_shots()}; T = {k: [] for k in ("bamboo", "camphor", "grove", "euc", "redwood", "shrub", "reed")}
    v = np.arange(-1500., 2300., 1.0); uc = np.interp(v, _v, _uc); sl = np.interp(v, _v, _sl); nr = np.sqrt(1 + sl ** 2); hw = half_width(v)
    for sg in (-1, 1):
        den = np.clip(.55 + 1.7 * fbm(v / 95, 0 * v + sg * 7, 0, 3, 35), .04, 1.)
        for k, p, lo, hi in (("bamboo", .34, 5, 15), ("bamboo", .16, 12, 30), ("grove", .16, 9, 40), ("camphor", .05, 14, 44), ("shrub", 1.0, 2.5, 34), ("reed", 1.3 if sg < 0 else .35, .3, 3.0 if sg < 0 else 7.)):
            c = rng.poisson(p * den * 1.35 * np.where(np.abs(v) < 900, 1., .7)); i = np.repeat(np.arange(len(v)), c); off = (9 if sg > 0 and k != "reed" else 0) + rng.uniform(lo, hi, len(i)); D = sg * (hw[i] + off); X, Y = xy(uc[i] + D / nr[i] + rng.normal(0, .8, len(i)), v[i] - D * sl[i] / nr[i] + rng.uniform(-.7, .7, len(i))); T[k].append(np.stack([X, Y], 1))
    for C, gap in lines:
        if len(C) < 4: continue
        q = rng.random(); side = rng.choice([-1, 1]); n = np.gradient(C, axis=0); n = np.stack([-n[:, 1], n[:, 0]], 1) / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9); k = "euc" if q < .10 else ("redwood" if q < .17 else ("bamboo" if q < .33 else ("grove" if q < .55 else ("camphor" if q < .66 else None))))
        if k: a = rng.integers(0, max(1, len(C) // 3)); D = C[a:a + rng.integers(6, 40)]; T[k].append((D + side * n[a:a + len(D)] * (gap + .4) + rng.normal(0, .3, D.shape))[rng.random(len(D)) < (.8 if k in ("euc", "redwood") else .45)])
        T["shrub"].append((C + rng.choice([-1, 1], (len(C), 1)) * n * (gap + .1) + rng.normal(0, .3, C.shape))[rng.random(len(C)) < .3])
    for i in range(len(pl.outline)):
        q = pl.rnd[i]; Q = pl.outline[i]
        if q < .14: T["grove" if q < .08 else "camphor"].append(Q[rng.integers(len(Q), size=1 + int(q < .05) * 3)])
        elif .5 < q < .75: T["shrub"].append(Q[rng.integers(len(Q), size=int(rng.integers(1, 4)))])
    for x, y, h, a in peaks:
        if math.hypot(x - X0, y - Y0) < 2600: m = int(h * .9); an = rng.uniform(0, 6.28, m); r = h * rng.uniform(.5, .8, m); P = np.stack([x + r * np.cos(an), y + r * np.sin(an)], 1); j = rng.random(m); T["grove"].append(P[j < .55]); T["camphor"].append(P[(j > .55) & (j < .72)]); T["shrub"].append(P[j > .6])
    out = {}
    for k, L_ in T.items():
        P = np.concatenate(L_); s, l = A.nearest_s(P[:, 0], P[:, 1]); e, sd = bank(P[:, 0], P[:, 1]); woody = k not in ("shrub", "reed"); ok = (np.abs(l) > (19 if woody else 9)) & (e > (.2 if k == "reed" else 2.)) & (W.natural_ground(P[:, 0], P[:, 1]) < (40 if k in ("bamboo", "grove", "camphor", "shrub") else 12)) & (s > 4380)
        if k != "reed": ok &= _view_free(P, sh["S9"], sh["SX"])
        out[k] = P[ok]
    return out


def bank_plants(coll, lib, gra, obs):
    """Grass tufts and weeds on the bank meshes, pebbles and stones on the gravel near the cameras."""
    from . import flora as FL
    from . import shots as SH
    from . import world as W
    from .bl import new_mesh_object
    rng = np.random.default_rng(41); sx = [s for s in SH.build_shots() if s.name.startswith("SX")][0]; c = np.asarray(sx.cam_fn(sx.sim_dur), float)[:2]; n = {}
    def g(p, nn): e, _ = bank(p[:, 0], p[:, 1]); return (p[:, 2] > WATER_Z + .55) & (rng.random(len(p)) < np.clip(.35 + .5 * smoothstep(WATER_Z + .8, WATER_Z + 2., p[:, 2]) + 1.3 * fbm(p[:, 0] / 9, p[:, 1] / 9, 0, 3, 73), .02, 1)) & (np.abs(uv(p[:, 0], p[:, 1])[1]) < 700)
    P = W.sample_surface(obs[1:], 1.5, rng, g, max_n=130000, tri_filter=lambda q: np.abs(uv(q[:, 0], q[:, 1])[1]) < 700); FL.scatter("RiverBankTurf", lib["bank"] + lib["grass"], P, coll, 21, (.6, 1.5), tilt=.08); n["turf"] = len(P)
    P = W.sample_surface(obs[1:], 9., rng, lambda p, nn: g(p, nn), max_n=60000, tri_filter=lambda q: np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) < 130); FL.scatter("RiverBankGrass", gra + lib["grass"], P, coll, 22, (.8, 1.7), tilt=.12); n["grass"] = len(P)
    # water-worn stones: three low-poly pebbles with real relief
    st = []; mt = W_stone()
    for k in range(4):
        import bmesh, bpy
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=3, radius=.5); V = np.array([q.co for q in bm.verts]); V *= 1 + .30 * fbm(V[:, 0] * 1.6 + k * 9, V[:, 1] * 1.6, V[:, 2] * 1.6, 3, 95)[:, None]; V *= (1.25, .9, .52)
        for q, w in zip(bm.verts, V): q.co = w
        me = bpy.data.meshes.new(f"RiverStone{k}"); bm.to_mesh(me); bm.free(); me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); me.materials.append(mt); o = bpy.data.objects.new(f"RiverStone{k}", me); coll.objects.link(o); o.hide_render = o.hide_viewport = True; st.append(o)
    low = lambda p, nn: (p[:, 2] < WATER_Z + 1.35) & (p[:, 2] > WATER_Z - .35) & (rng.random(len(p)) < np.clip(.45 + 1.6 * fbm(p[:, 0] / 6, p[:, 1] / 6, 0, 3, 74), .03, 1)); P = W.sample_surface(obs[1:], 3.2, rng, low, max_n=50000, tri_filter=lambda q: np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) < 210); FL.scatter("RiverStones", st, P, coll, 23, sizes=np.clip(rng.lognormal(-1.75, .55, len(P)), .06, .9), tilt=.25); n["stones"] = len(P); return n


def W_stone():
    import bpy
    from .skin import G
    m = bpy.data.materials.new("RiverStoneMat"); m.use_nodes = True; g = G(m.node_tree); bs = m.node_tree.nodes["Principled BSDF"]; P = g.n("ShaderNodeNewGeometry").outputs["Position"]; r = g.n("ShaderNodeObjectInfo").outputs["Random"]; z = g.n("ShaderNodeSeparateXYZ"); g.L(P, z.inputs[0]); wet = g.rng(z.outputs[2], WATER_Z + .06, WATER_Z + .16, .35, 1.)
    c = g.mix(r, (.24, .225, .195), (.42, .40, .36)); c = g.mix(g.rng(g.noise(P, 9., 4, .7), .4, .7), c, (.16, .15, .12)); x = g.n("ShaderNodeHueSaturation"); g._in(x.inputs["Value"], wet); g.L(c, x.inputs["Color"]); g.L(x.outputs[0], bs.inputs["Base Color"]); g.L(g.rng(wet, .35, 1, .22, .8), bs.inputs["Roughness"]); g.L(g.bump(g.noise(P, 22., 4, .6), .01), bs.inputs["Normal"]); return m


def raft(coll, u, v, head, seed=3):
    """Bamboo raft of the Li River: seven culms bent up at the bow, lashed with rope, a stool, a pole and a basket."""
    import bpy
    from . import materials as M
    from .trainparts import join, setmat, tube_between, box
    rng = np.random.default_rng(seed); x, y = xy(u, v); f = np.array([math.cos(head), math.sin(head), 0]); l = np.array([-f[1], f[0], 0]); o = np.array([float(x), float(y), WATER_Z + .045]); L = 7.6
    bam = [M.principled(f"RaftBamboo{k}", c, 0., .42) for k, c in enumerate(((.36, .29, .13), (.30, .25, .12), (.24, .22, .12)))]; node = M.principled("RaftNode", (.12, .10, .06), 0., .7); rope = M.principled("RaftRope", (.23, .19, .12), 0., .9); P = []
    lift = lambda t: .62 * max(0., (t - .70) / .30) ** 2.1 + .20 * max(0., (.12 - t) / .12) ** 2
    pt = lambda t, k: o + f * (t - .5) * L + l * (k - 3) * .118 * (1 - .10 * t) + np.array([0, 0, lift(t)])
    for k in range(7):
        q = np.linspace(rng.uniform(0, .02), rng.uniform(.98, 1), 22); C = [pt(t, k) + l * rng.normal(0, .004) for t in q]; m = bam[int(rng.integers(3))]
        for i in range(21): P.append(setmat(tube_between("b", C[i], C[i + 1], .056 - .012 * q[i], coll, 10), m))
        for i in range(1, 21, 1): e = (C[i] - C[i - 1]) / np.linalg.norm(C[i] - C[i - 1]); P.append(setmat(tube_between("n", C[i] - e * .007, C[i] + e * .007, .060 - .012 * q[i], coll, 10), node))
    for t in (.13, .36, .60, .82):
        a, b = pt(t, -.6), pt(t, 6.6); up = np.array([0, 0, .072]); P.append(setmat(tube_between("c", a + up, b + up, .030, coll, 8), bam[1]))
        for k in range(7): P.append(setmat(tube_between("r", pt(t, k) + up - l * .02 + f * .035, pt(t, k) + up + l * .02 - f * .035, .036, coll, 7), rope))
    s = pt(.34, 3) + np.array([0, 0, .07]); wood = M.principled("RaftStool", (.20, .13, .07), 0., .7); P.append(setmat(box("s", (.30, .46, .035), (0, 0, 0), coll), wood)); P[-1].location = s + [0, 0, .30]; P[-1].rotation_euler = (0, 0, head)
    for a in (-1, 1):
        for b in (-1, 1): q = s + f * a * .11 + l * b * .18; P.append(setmat(tube_between("g", q, q + [0, 0, .30], .017, coll, 6), wood))
    P.append(setmat(tube_between("pole", pt(.16, 5.2) + [0, 0, .13], pt(.95, 4.4) + [0, 0, .16], .021, coll, 8), bam[0])); bpy.context.view_layer.update(); r = join(P, f"BambooRaft{seed}"); coll.objects.link(r) if r.name not in coll.objects else None; return r


def build(coll, assets, tex, land, obs, log=print):
    """Fields, trees, stones and rafts round the river.  land: result of valley.build (library, materials)."""
    from . import land as L
    from . import shots as SH
    from . import valley as VY
    from . import world as W
    lib, mats, ham = land["lib"], land["mats"], [h for h in land["hamlets"] if h[0] > 4600]; pl = L.Plots(9, ham, only=field_mask, box=BOX2); log("  river plots", len(pl.outline)); L.build_plots(pl, coll, mats); L.build_beds(pl, coll, mats, lib); lines = L.build_tracks(pl, coll, mats, only=field_mask); L.build_crops(pl, coll, lib)
    T = trees(pl, lines, [p[:4] for p in land["peaks"]]); log("  river trees", VY.plant(coll, lib, T, pl.F, lambda x, y: np.where(pl.at(x, y) >= 0, pl.z(x, y), W.ground(x, y)), "River", near=260.))
    sx = [s for s in SH.build_shots() if s.name.startswith("SX")][0]; c, a = np.asarray(sx.cam_fn(sx.sim_dur), float), np.asarray(sx.aim_fn(sx.sim_dur), float); f = (a - c)[:2]; f /= np.linalg.norm(f); l = np.array([-f[1], f[0]]); b = math.atan2(f[1], f[0])
    for k, (q, w, h) in enumerate(RAFTS): p = c[:2] + f * q + l * w; raft(coll, *uv(p[0], p[1]), b + math.radians(h), 3 + k)
    return pl


BOX2 = (4350.0, 7100.0, -900.0, 2000.0)
RAFTS = [(16.0, -4.4, -58.0), (29.0, -14.5, -30.0)]             # metres ahead of the SX camera, metres to its left, heading relative to the view
