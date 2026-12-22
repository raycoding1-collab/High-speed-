"""Puts the v4 valley together: karst peaks, plots, hamlets, tracks, trees.  Called from film/build.py."""
import math

import bpy
import numpy as np

from . import alignment as A
from . import flora as FL
from . import karst as K
from . import land as L
from . import world as W
from .bl import new_mesh_object
from .noise import fbm, perlin, smoothstep


def _lat(x, y): return A.nearest_s(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)))


# ------------------------------------------------------------------ peaks
def peak_sites(hamlets, seed=3):
    """[(x, y, height, heading, near)]: the named towers become clusters, plus ranges out to the horizon."""
    rng = np.random.default_rng(seed); out = []; F = L.focus_points()
    def free(x, y, r):
        s, l = _lat(x, y); return abs(l[0]) > r + 60 and W._river_dist4(x, y) > r * .8 + 18 and all(math.hypot(x - h[2], y - h[3]) > r + 62 for h in hamlets) and not (x > 3500 and abs(y - A.xy(4600)[1]) < 900 + r and x < 5600)
    for (x, y, H, R) in W.TOWERS:
        h = 95 + .52 * H; out.append((x, y, h, rng.uniform(0, 6.28)))
        for k in range(int(rng.integers(2, 5))):
            for _ in range(12):
                a = rng.uniform(0, 6.28); d = h * rng.uniform(.75, 1.7); q = h * rng.uniform(.42, .95); X, Y = x + d * math.cos(a), y + d * math.sin(a)
                if free(X, Y, q * .62) and all(math.hypot(X - o[0], Y - o[1]) > .45 * (q + o[2]) for o in out): out.append((X, Y, q, rng.uniform(0, 6.28))); break
    n = 0
    while n < 230:                                                   # the far "stone forest": density grows with distance
        r = rng.uniform(2300, 9500) ** 1.0; a = rng.uniform(0, 6.28); X, Y = 1500 + r * math.cos(a), r * math.sin(a); q = rng.uniform(110, 260) * (1 + .25 * (r > 5500))
        n += 1
        if free(X, Y, q * .62) and all(math.hypot(X - o[0], Y - o[1]) > .42 * (q + o[2]) for o in out): out.append((X, Y, q, rng.uniform(0, 6.28)))
    return [(x, y, h, a, float(L.cam_dist(x, y, F))) for x, y, h, a in out]


def build_peaks(coll, assets, lib, sites, tree_d=5200.0, detail=1.0):
    mat = K.rock_material(assets); P = K.build_prototypes(coll, mat, 6, detail); rng = np.random.default_rng(12); wood = []; nt = 0; leaf = lib["karst"][0].data.materials[1]
    for i, (me, p, s, H) in enumerate(P): wood.append(FL.baked_mesh(f"PeakWood{i}", FL.bake(lib["karst"], p - [0, 0, .5], s * .78, i), leaf))
    for k, (x, y, h, a, d) in enumerate(sites):
        i = int(rng.integers(len(P))); me, p, s, H = P[i]; q = h / H; ob = bpy.data.objects.new(f"Peak_{k:03d}", me); coll.objects.link(ob)
        g = float(W.natural_ground(np.array([x]), np.array([y]))[0]); ob.location = (x, y, g - 1.5); ob.rotation_euler = (0, 0, a); ob.scale = (q * rng.uniform(.9, 1.2), q * rng.uniform(.9, 1.2), q)
        if d < tree_d: o = bpy.data.objects.new(f"PeakWood_{k:03d}", wood[i]); coll.objects.link(o); o.matrix_world = ob.matrix_basis.copy(); o.location, o.rotation_euler, o.scale = ob.location, ob.rotation_euler, ob.scale; nt += len(p)
    log = sum(len(w.polygons) for w in wood); print(f"[build]   peak wood: {log} triangles in 6 shared meshes", flush=True)
    return len(sites), nt


# ------------------------------------------------------------------ hamlets
def hamlet_layout(cx, cy, n, yaw, seed):
    """Rows of houses all facing one way, close together, with lanes between the rows and a grove behind."""
    rng = np.random.default_rng(seed); f = np.array([math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2)]); u = np.array([math.cos(yaw), math.sin(yaw)])      # f = front, u = along the row
    rows = max(2, int(round(math.sqrt(n / 2.1)))); per = int(math.ceil(n / rows)); S, lanes = [], []
    for r in range(rows):
        o = np.array([cx, cy]) - f * (r - (rows - 1) / 2) * rng.uniform(23, 27); m = per + int(rng.integers(-1, 2)); w = -m * 7.4 + rng.uniform(-6, 6)
        for k in range(m):
            if rng.random() < .12: w += rng.uniform(8, 14); continue
            p = o + u * (w + 7) + f * rng.normal(0, 1.0); S.append((p[0], p[1], yaw + rng.normal(0, .035))); w += rng.uniform(13.2, 17.5)
        e = m * 7.6 + 6; t = np.linspace(-e, e, 26); lanes.append(o + f * 14.4 + u * t[:, None] + f * (1.2 * np.sin(t / 17 + r))[:, None])
    e = rows * 13 + 14; t = np.linspace(-e, e, 26); x = (per * 7.6 + 7) * rng.choice([-1, 1]); lanes.append(np.array([cx, cy]) + u * x - f * t[:, None])
    return S, lanes, f, u


def hamlet_ground(assets, coll):
    """Material for the trodden, partly concreted ground between the houses."""
    m = bpy.data.materials.new("HamletGround"); m.use_nodes = True; return m


def build_hamlets(coll, assets, lib, mats, hamlets, zf):
    """Houses, lanes, yards, gardens and groves of every hamlet.  Returns house sites and tree-free discs."""
    from . import village as V
    houses, trees = [], {k: [] for k in ("camphor", "grove", "bamboo", "banana", "citrus", "shrub", "grass")}; rng = np.random.default_rng(44); ng = W.natural_ground
    for i, (s, l, x, y, r) in enumerate(hamlets):
        n = int((r / 62) ** 2 * 21); yaw = [math.pi / 2, -math.pi / 2, math.pi, 0][i % 4] * .0 + A.heading(s) + rng.choice([0., math.pi, math.pi / 2]) + rng.normal(0, .22); S, lanes, f, u = hamlet_layout(x, y, n, yaw, 90 + i)
        sites = [(a, b, float(ng(np.array([a]), np.array([b]))[0]) + .10, w) for a, b, w in S if abs(_lat(a, b)[1][0]) > 34]; houses += sites; V.place(coll, assets, sites, rng, hamlet=True, name=f"Ham{i}")
        # ground patch: concrete yards and lanes, packed earth, weeds at the rim
        R = r + 16; nr, na = 34, 96; rr = np.linspace(0, 1, nr) ** .8 * R; a = np.linspace(0, 2 * np.pi, na, endpoint=False); RR, AA = np.meshgrid(rr, a, indexing="ij"); k = 1 + .16 * perlin(np.cos(AA) * 2.3 + i, np.sin(AA) * 2.3, 2., 3) * 1.6; X, Y = x + RR * k * np.cos(AA), y + RR * k * np.sin(AA)
        Z = ng(X, Y) + .16 - .55 * smoothstep(.90, 1.0, RR / R); vv = np.stack([X, Y, Z], -1).reshape(-1, 3); q = np.arange(nr * na).reshape(nr, na); j = np.roll(q, -1, 1); F = np.stack([q[:-1], q[1:], j[1:], j[:-1]], -1).reshape(-1, 4)
        ob = new_mesh_object(f"HamletGround{i}", vv, F, coll, smooth=True); ob.data.materials.append(mats["yard"]); ob.data.attributes.new("rim", "FLOAT", "POINT").data.foreach_set("value", (RR / R).ravel().astype(np.float32))
        for q_, C in enumerate(lanes): W._ribbon(f"Lane{i}_{q_}", coll, C[:, 0], C[:, 1], [(-1.9, .06), (-1.6, .24), (1.6, .24), (1.9, .06)], mats["road"], ng, .25)
        H = np.array([(a, b) for a, b, _, _ in sites]) if sites else np.zeros((1, 2)); LP = np.concatenate(lanes)
        def free(P, d, dl=2.6): return (np.hypot(P[:, None, 0] - H[None, :, 0], P[:, None, 1] - H[None, :, 1]).min(1) > d) & (np.hypot(P[:, None, 0] - LP[None, :, 0], P[:, None, 1] - LP[None, :, 1]).min(1) > dl) & (np.abs(_lat(P[:, 0], P[:, 1])[1]) > 20)
        c = np.array([x, y])
        def add(k, P, d, dl=2.6): P = P[free(P, d, dl)]; trees[k].append(P)
        back = c - f * (r * .86)
        m = 26; add("camphor", back + u * rng.uniform(-r, r, m)[:, None] - f * rng.uniform(-5, 16, m)[:, None], 11.5); m = 11; add("bamboo", back + u * rng.uniform(-r, r, m)[:, None] - f * rng.uniform(0, 20, m)[:, None], 11)
        ang = rng.uniform(0, 6.28, 34); rad = r * rng.uniform(.82, 1.22, 34); add("grove", c + np.stack([np.cos(ang), np.sin(ang)], 1) * rad[:, None], 10)
        m = 90; add("shrub", c + rng.normal(0, r * .55, (m, 2)), 8.6, 2.3); m = 16; add("banana", c + rng.normal(0, r * .5, (m, 2)), 9.5); m = 20; add("citrus", c + rng.normal(0, r * .5, (m, 2)), 9.2); m = 22; add("grove", c + rng.normal(0, r * .5, (m, 2)), 10.5); m = 900; add("grass", c + rng.normal(0, r * .6, (m, 2)), 8.3, 1.9)
    return houses, {k: np.concatenate(v) for k, v in trees.items() if v}


def yard_material(assets):
    """Concrete aprons round the houses fading to packed earth, weeds towards the rim."""
    import os
    from .skin import G
    m = bpy.data.materials.new("HamletGround"); m.use_nodes = True; g = G(m.node_tree); bs = m.node_tree.nodes["Principled BSDF"]; P = g.n("ShaderNodeNewGeometry").outputs["Position"]; rim = g.n("ShaderNodeAttribute", attribute_name="rim").outputs["Fac"]
    def tex(i, t, col):
        mp = g.n("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / t,) * 3; g.L(P, mp.inputs[0]); x = g.n("ShaderNodeTexImage"); x.image = bpy.data.images.load(os.path.join(assets, "tex", i, f"{i}_diff_2k.jpg"), check_existing=True); g.L(mp.outputs[0], x.inputs[0]); q = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY"); q.inputs[0].default_value = 1; g.L(x.outputs[0], q.inputs[6]); q.inputs[7].default_value = (*col, 1); return q.outputs[2]
    con = tex("concrete_wall_008", 3.4, (.78, .74, .66)); dirt = tex("grass_path_2", 2.9, (.66, .55, .42)); weed = tex("leafy_grass", 3.1, (.38, .42, .17)); n = g.noise(P, .085, 4, .62); n2 = g.noise(P, .33, 4, .68)
    c = g.mix(g.rng(g.m("ADD", n, g.m("MULTIPLY", g.m("SUBTRACT", n2, .5), .35)), .46, .54), dirt, con); w = g.m("ADD", g.rng(rim, .45, .95), g.m("MULTIPLY", g.m("SUBTRACT", n2, .5), 2.2)); c = g.mix(g.rng(w, .35, .72), c, weed); c = g.mix(g.rng(g.noise(P, .7, 5, .7), .52, .72, 0, .35), c, (.05, .04, .03)); g.L(c, bs.inputs["Base Color"]); bs.inputs["Roughness"].default_value = .9; g.L(g.bump(n2, .08), bs.inputs["Normal"]); return m


# ------------------------------------------------------------------ trees on the valley floor
def valley_trees(pl, hamlets, houses, lines, roads, peaks):
    """{species: (n,2)} tree positions: river bamboo, field lines, woodlots, lone trees, scrub at the foot of the peaks."""
    rng = np.random.default_rng(21); T = {k: [] for k in ("camphor", "grove", "euc", "bamboo", "redwood", "shrub", "reed")}
    t = np.arange(-1700, 2700, 1.0); xr = W.RIVER_X(t); yr = t - 500; wd = 17 + 3 * np.sin(t / 200)
    for sg in (-1, 1):
        den = np.clip(.5 + 1.3 * fbm(t / 130, 0 * t + sg * 5, 0, 3, 31), .05, 1)
        for k, p, lo, hi in (("bamboo", .16, 4.5, 11), ("grove", .06, 4, 16), ("camphor", .015, 6, 15), ("shrub", .55, 1.5, 15), ("reed", .9, -.6, 2.4)):
            m = rng.random(len(t)) < p * den; T[k].append(np.stack([xr[m] + sg * (wd[m] + rng.uniform(lo, hi, m.sum())), yr[m] + rng.uniform(-2, 2, m.sum())], 1))
    for C, gap in lines:                                               # rows along tracks and ditches
        if len(C) < 4: continue
        q = rng.random(); side = rng.choice([-1, 1]); n = np.gradient(C, axis=0); n = np.stack([-n[:, 1], n[:, 0]], 1) / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
        k = "euc" if q < .13 else ("redwood" if q < .19 else ("bamboo" if q < .29 else ("grove" if q < .52 else ("camphor" if q < .60 else None))))
        if k: a = rng.integers(0, max(1, len(C) // 3)); D = C[a:a + rng.integers(6, 40)]; keep = rng.random(len(D)) < (.8 if k in ("euc", "redwood") else .45); T[k].append((D + side * n[a:a + len(D)] * (gap + .4) + rng.normal(0, .3, D.shape))[keep])
        keep = rng.random(len(C)) < .26; T["shrub"].append((C + rng.choice([-1, 1], (len(C), 1)) * n * (gap + .1) + rng.normal(0, .3, C.shape))[keep])
    for i in np.where((pl.dist < 2200))[0]:                            # lone trees on banks; a few plots gone to wood
        q = pl.rnd[i]; Q = pl.outline[i]
        if q < .10: T["grove" if q < .06 else "camphor"].append(Q[rng.integers(len(Q), size=1 + int(q < .04) * 2)])
        elif q > .5 and q < .75: T["shrub"].append(Q[rng.integers(len(Q), size=int(rng.integers(1, 4)))])
        if pl.kind[i] == 1 and .90 < q < .955:
            v = pl.axis[i]; u = np.array([-v[1], v[0]]); c = pl.centre[i]; X, Y = np.meshgrid(np.arange(-70, 70, 2.6), np.arange(-40, 40, 3.0)); P = c + X.ravel()[:, None] * v + Y.ravel()[:, None] * u + rng.normal(0, .35, (X.size, 2)); P = P[pl.at(P[:, 0], P[:, 1]) == i]; T["euc" if q < .93 else "grove"].append(P[rng.random(len(P)) < (.85 if q < .93 else .4)])
    for x, y, h, a, d in peaks:                                        # talus wood
        if d < 1900: m = int(h * .9); an = rng.uniform(0, 6.28, m); r = h * rng.uniform(.50, .80, m); P = np.stack([x + r * np.cos(an), y + r * np.sin(an)], 1); j = rng.random(m); T["grove"].append(P[j < .55]); T["camphor"].append(P[(j > .55) & (j < .7)]); T["shrub"].append(P[j > .6] + rng.normal(0, 3, (int((j > .6).sum()), 2)))
    from . import shots as SH
    q2 = [s for s in SH.build_shots() if s.name.startswith("S2")][0]; c2, a2 = np.asarray(q2.cam_fn(0.), float)[:2], np.asarray(q2.aim_fn(0.), float)[:2]; f2 = (a2 - c2) / np.linalg.norm(a2 - c2); az = math.radians(231.9); S2 = (c2, f2, np.array([-f2[1], f2[0]]), np.array([math.sin(az), math.cos(az)]))
    out = {}; H = np.array([(h[0], h[1]) for h in houses]) if houses else np.zeros((1, 2)) + 1e9; from scipy.spatial import cKDTree; kd = cKDTree(H); rd = cKDTree(np.concatenate([np.stack(r, 1) for r in roads])) if roads else None
    for k, v in T.items():
        if not v: continue
        P = np.concatenate(v); s, l = _lat(P[:, 0], P[:, 1]); rv = W._river_dist4(P[:, 0], P[:, 1]); w = 17 + 3 * np.sin((P[:, 1] + 500) / 200)
        ok = (np.abs(l) > (14 if k in ("shrub", "reed") else 24)) & (rv > w + (-1. if k == "reed" else .8)) & (W.natural_ground(P[:, 0], P[:, 1]) < 9) & (kd.query(P)[0] > 12) & (P[:, 0] < 3650)
        if rd is not None: ok &= rd.query(P)[0] > 3.4
        if S2 is not None:                                  # S2: nothing in front of the tripod, nothing that shades the stubble in front of it
            D = P - S2[0]; ok &= ~((D @ S2[1] > -6) & (D @ S2[1] < 24) & (np.abs(D @ S2[2]) < 4 + .85 * np.maximum(D @ S2[1], 0))); D = P - S2[0] - S2[1] * 13; u = D @ S2[3]; ok &= ~((u > -8) & (u < 125) & (np.abs(D @ np.array([-S2[3][1], S2[3][0]])) < 20))
        for h in hamlets: ok &= np.hypot(P[:, 0] - h[2], P[:, 1] - h[3]) > h[4] * .8
        out[k] = P[ok]
    return out


def plant(coll, lib, sites, F, zf, name="Valley", near=230.0, seed=2):
    """Instance the trees, detailed ones near the cameras."""
    n = {}
    for k, P in sites.items():
        if not len(P): continue
        d = L.cam_dist(P[:, 0], P[:, 1], F); P3 = np.column_stack([P, zf(P[:, 0], P[:, 1]) - .06]); lod = k + "_m" in lib; m = d < near if lod else np.ones(len(P), bool); m |= (not lod); sc = dict(shrub=(.5, 1.3), grass=(.7, 1.5), reed=(.7, 1.3)).get(k, (.62, 1.18)); max_d = dict(shrub=1300, grass=260, reed=900).get(k, 1e9)
        FL.scatter(f"{name}_{k}", lib[k], P3[m & (d < max_d)], coll, seed, sc)
        if lod: FL.scatter(f"{name}_{k}_far", lib[k + "_m"], P3[~m], coll, seed + 1, sc)
        n[k] = (int(m.sum()), len(P))
    return n


# ------------------------------------------------------------------ all of it
def hamlet_discs():
    """Existing hamlet positions with their radius."""
    out = []
    for h in W.hamlet_sites(): out.append((*h, 66.0 if (h[0], h[1]) in W.FEATURED_HAMLETS else 54.0))
    x, y = A.xy(2700.0); th = A.heading(2700.0); out.append((2700.0, -300.0, float(x + math.sin(th) * 300), float(y - math.cos(th) * 300), 98.0)); return out


def build(coll, assets, tex, log=print, detail=1.0, peaks_trees=5200.0):
    import time
    t = time.time(); tick = lambda *a: log(" ", *a, f"[{time.time() - t:.0f} s]")
    from . import bl
    src = bl.collection("PlantSources"); lib = FL.library(src); tick("plants", len(lib)); ham = hamlet_discs(); mats = L.field_materials(assets); mats["yard"] = yard_material(assets)
    far = bpy.data.objects.get("TerrainFar")
    if far: far.data.materials[0] = mats["scrub"]
    from . import infra
    mats["road"] = infra.concrete("LaneConcrete", tex.get("concrete"), (.86, .83, .77), .25, streaks=False)
    sites = peak_sites(ham); n, nt = build_peaks(coll, assets, lib, sites, peaks_trees, detail); tick("peaks", n, "trees", nt)
    pl = L.Plots(5, ham); tick("plots", len(pl.outline)); L.build_plots(pl, coll, mats); L.build_beds(pl, coll, mats, lib); lines = L.build_tracks(pl, coll, mats); tick("beds, tracks"); tick("crops", L.build_crops(pl, coll, lib))
    houses, gard = build_hamlets(coll, assets, lib, mats, ham, pl.z); tick("houses", len(houses))
    T = valley_trees(pl, ham, houses, lines, W.ROADS, sites); tick("trees", plant(coll, lib, T, pl.F, pl.z)); plant(coll, lib, gard, pl.F, lambda x, y: W.natural_ground(x, y) + .16, "Garden", seed=7)
    return dict(plots=pl, mats=mats, lib=lib, hamlets=ham, houses=houses, peaks=sites)


# ------------------------------------------------------------------ hills round the tunnel, cutting slopes
def build_hills(coll, assets, lib, sight, log=print, scale=1.0):
    """Mixed wood on the massif (pine, fir-green broadleaf, bamboo), scrub and grass on the cutting slopes."""
    from . import infra
    from . import shots as SH
    from . import land as LD
    rng = np.random.default_rng(11); strip, far = bpy.data.objects["TerrainCorridor"], bpy.data.objects["TerrainFar"]; S = SH.build_shots(); cams = {sh.name[:2]: np.asarray(sh.cam_fn(0.0), float) for sh in S if sh.cam_fn is not None}
    mt = bpy.data.materials.get("CutGround") or LD.field_materials(assets)["cut"]; strip.data.materials[0] = mt
    fills = [o for o in bpy.data.objects if o.name.startswith("PortalFill")]
    for o in fills: o.data.materials.append(mt); o.data.attributes.new("cutzone", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(o.data.vertices), np.float32))
    models, src = W.load_models(assets, {"shrub1": ("shrub_01", "shrub_01_h_LOD0", .62), "shrub2": ("shrub_02", "shrub_02_c_LOD0", 1.15), "shrub4": ("shrub_04", "shrub_04_d_LOD0", .50), "fern": ("fern_02", "fern_02_b", .7),
        "grass1": ("grass_medium_01", "grass_medium_01_large_a_LOD0", .30), "grass2": ("grass_medium_02", "grass_medium_02_d", .5), "grass3": ("grass_medium_01", "grass_medium_01_tall_a_LOD0", .55), "weed": ("weed_plant_02", "weed_plant_02_a_LOD0", .11)})
    shr = [models[k] for k in ("shrub1", "shrub2", "shrub4", "fern") if k in models]; gra = [models[k] for k in ("grass1", "grass2", "grass3", "weed") if k in models]
    ax, ay = A.xy(np.arange(2600., A.S_MAX, 60.)); from scipy.spatial import cKDTree; line = cKDTree(np.stack([ax, ay], 1)); cxy = cKDTree(np.stack(A.xy(np.arange(3600., A.TUNNEL_S + 60, 20.)), 1))
    def wood(p, n):
        s, l = A.nearest_s(p[:, 0], p[:, 1]); k = (n[:, 2] > .40) & (W.natural_ground(p[:, 0], p[:, 1]) > 6.5) & ((np.abs(l) > 30) | ((s > A.TUNNEL_S - 6) & (p[:, 2] > A.RAIL_Z + 9))); return k & sight(p, 6.0)
    p = W.sample_surface([far], .030 * scale, rng, wood, max_n=150000, tri_filter=lambda c: (W.natural_ground(c[:, 0], c[:, 1]) > 6.5) & (line.query(c[:, :2])[0] < 1500))
    q = W.sample_surface([strip], .045 * scale, rng, lambda p, n: wood(p, n) & (A.nearest_s(p[:, 0], p[:, 1])[0] > 3600), max_n=60000)
    s_, l_ = A.nearest_s(q[:, 0], q[:, 1]); q = q[(s_ < A.TUNNEL_S - 20) | (s_ > A.TUNNEL_S + 100) | (np.abs(l_) > 78)]      # the portal hill gets its own, denser wood
    def pw(p, n): s, l = A.nearest_s(p[:, 0], p[:, 1]); al = np.abs(l); return (s > A.TUNNEL_S - 20) & (s <= A.TUNNEL_S + 100) & (al <= 78) & (n[:, 2] > .4) & ((al > 24) | (s > A.TUNNEL_S + 16)) & ((al > 13) | (s > A.TUNNEL_S + 24))
    p = np.concatenate([p, q, W.sample_surface([strip], .075 * scale, rng, pw, max_n=3000, tri_filter=lambda c: np.abs(A.nearest_s(c[:, 0], c[:, 1])[0] - A.TUNNEL_S - 40) < 62)]); d = cxy.query(p[:, :2])[0]; f = fbm(p[:, 0] / 130, p[:, 1] / 130, 0, 3, 61); u = rng.random(len(p)); kind = np.where(f + .5 * (u - .5) > .12, 0, np.where(f + .5 * (u - .5) > -.22, 1, 2)); kind = np.where(u > .97, 3, kind); near = d < 330
    for k, key in enumerate(("pine", "camphor", "grove", "bamboo")):
        m = kind == k; sc = (.55, .95) if key != "camphor" else (.5, .85); P = p - [0, 0, .25]; FL.scatter(f"Hill_{key}", lib[key], P[m & near], coll, 3 + k, sc); FL.scatter(f"Hill_{key}_far", lib[key + "_m"], P[m & ~near], coll, 13 + k, sc)
    log("  hill trees", len(p), "detailed", int(near.sum()))
    def slope(lo, hi, lm, up=.42):
        def g(p, n): s, l = A.nearest_s(p[:, 0], p[:, 1]); face = (s > A.TUNNEL_S - 6) & (p[:, 2] > A.RAIL_Z + 9); return (s > lo) & (s < hi) & ((np.abs(l) > lm) | face) & (n[:, 2] > up)
        return g
    incut = lambda c: (cxy.query(c[:, :2])[0] < 48) & (np.hypot(c[:, 0], c[:, 1]) > 0)
    P = W.sample_surface([strip], .15 * scale, rng, lambda p, n: slope(3750, 4660, 8.5)(p, n) & sight(p, 3.), max_n=90000, tri_filter=lambda c: cxy.query(c[:, :2])[0] < 90); FL.scatter("CutShrubs", shr, P, coll, 3, (.7, 1.5), tilt=.12); P2 = W.sample_surface([strip], .045 * scale, rng, lambda p, n: slope(3800, 4660, 17)(p, n) & sight(p, 6.), max_n=30000, tri_filter=lambda c: cxy.query(c[:, :2])[0] < 90); FL.scatter("CutBushes", lib["shrub"], P2, coll, 4, (.5, 1.2), tilt=.1)
    def cut(p, n):
        s, l = A.nearest_s(p[:, 0], p[:, 1]); return slope(3900, 4520, 6.6)(p, n) & ~infra.on_lattice(s, np.abs(l)) & ~((np.abs(l) > 5.6) & (np.abs(l) < 6.9))
    c7, c9 = cams["S7"], cams["S9"]; near7 = lambda c, r: np.hypot(c[:, 0] - c7[0], c[:, 1] - c7[1]) < r
    # planted turf in the lattice cells: 2.4 m tuft rows along the contour (the lattice beams stand proud of them)
    def turf(p, n): s, l = A.nearest_s(p[:, 0], p[:, 1]); al = np.abs(l); return (s > 3770) & (s < A.TUNNEL_S + 8) & (al > np.where(s > A.TUNNEL_S - 20, 8.7, 7.3)) & (al < 40) & (n[:, 2] > .4) & (W.natural_ground(p[:, 0], p[:, 1]) > p[:, 2] + .2) & (rng.random(len(p)) < np.where((s > 4060) | (al < 0), 1., .4) * np.clip(.55 + 1.2 * fbm(p[:, 0] / 9, p[:, 1] / 9, 0, 3, 71), .15, 1))
    P = W.sample_surface([strip], 2.6 * scale, rng, turf, max_n=260000, tri_filter=incut); th = A.heading(A.nearest_s(P[:, 0], P[:, 1])[0]); FL.scatter("CutTurf", lib["bank"], P, coll, 9, (.55, 1.05), rot=th + rng.normal(0, .12, len(P)), tilt=.05); log("  cutting turf", len(P))
    P = W.sample_surface([strip], 2.6 * scale, rng, cut, max_n=300000, tri_filter=incut); P7 = W.sample_surface([strip], 34. * scale, rng, lambda p, n: cut(p, n) & near7(p, 45.), max_n=120000, tri_filter=lambda c: near7(c, 48.)); P = np.concatenate([P, P7]) if len(P7) else P; FL.scatter("CutGrass", gra, P, coll, 5, (.8, 1.6), tilt=.12); log("  cutting grass", len(P))
    def face(p, n, sh=0):                                   # sh = 1: woody plants, kept out of the S9 view down onto the track
        s, l = A.nearest_s(p[:, 0], p[:, 1]); al = np.abs(l); ok = (s > A.TUNNEL_S - 17) & (s < A.TUNNEL_S + 95) & (al < 75) & (al > np.where(s < A.TUNNEL_S - 3, 8.8, 0)) & (n[:, 2] > .42)
        if sh: ok &= ~((np.abs(l - 3.) < 8.5) & (s < A.TUNNEL_S + 13)) & ~((al < 13) & (s < A.TUNNEL_S - 6))
        return ok & (np.hypot(p[:, 0] - c9[0], p[:, 1] - c9[1]) > 1.6)
    tri = lambda c: np.abs(A.nearest_s(c[:, 0], c[:, 1])[0] - A.TUNNEL_S - 40) < 58
    P = W.sample_surface([strip], 1.1 * scale, rng, lambda p, n: face(p, n, 1), max_n=16000, tri_filter=tri); FL.scatter("PortalShrubs", shr + lib["shrub"], P, coll, 7, (.6, 1.4), tilt=.12); P = W.sample_surface([strip], 8. * scale, rng, face, max_n=90000, tri_filter=tri); FL.scatter("PortalGrass", gra + lib["grass"], P, coll, 8, (.9, 1.7), tilt=.12)
    P = W.sample_surface([strip], 3.2 * scale, rng, lambda p, n: face(p, n) & (rng.random(len(p)) < np.clip(.65 + 1.1 * fbm(p[:, 0] / 8, p[:, 1] / 8, 0, 3, 72), .25, 1)), max_n=70000, tri_filter=tri); th = A.heading(A.nearest_s(P[:, 0], P[:, 1])[0]) + np.pi / 2; FL.scatter("PortalTurf", lib["bank"], P, coll, 12, (.6, 1.25), rot=th + rng.normal(0, .3, len(P)), tilt=.06)
    P = W.sample_surface([strip], .16 * scale, rng, lambda p, n: face(p, n, 1), max_n=9000, tri_filter=tri); FL.scatter("PortalBushes", lib["shrub"], P, coll, 13, (.6, 1.5), tilt=.1); log("  portal turf + bushes")
    if fills: P = W.sample_surface(fills, 16. * scale, rng, lambda p, n: n[:, 2] > .3, max_n=4000); FL.scatter("PortalFillGrass", gra + lib["grass"], P, coll, 9, (.7, 1.3), tilt=.12); P = W.sample_surface(fills, 1.6 * scale, rng, lambda p, n: n[:, 2] > .3, max_n=400); FL.scatter("PortalFillShrub", shr, P, coll, 10, (.4, .8), tilt=.12)
    return models


# ------------------------------------------------------------------ S2: the field edge with the earth-god shrine
def build_s2(coll, assets, lib, pl, zf, log=print):
    """Harvested plot round the S2 tripod: stubble rows, loose straw, a grassy bank, the shrine under a camphor tree."""
    from . import props as PR
    from . import shots as SH
    from . import shrine as SHR
    rng = np.random.default_rng(14); sh = [s for s in SH.build_shots() if s.name.startswith("S2")][0]; c = np.asarray(sh.cam_fn(0.), float); a = np.asarray(sh.aim_fn(0.), float); b = math.atan2(a[1] - c[1], a[0] - c[0]); f = np.array([math.cos(b), math.sin(b)]); l = np.array([-f[1], f[0]]); at = lambda F, L_: c[:2] + f * F + l * L_
    x, y = at(12.5, 4.6); z = float(zf(np.array([x]), np.array([y]))[0]) + .22; head = math.atan2(c[1] - y, c[0] - x) + math.radians(32); SHR.earth_god_shrine(coll, x, y, z, head, np.random.default_rng(8), assets=assets); PR.KEEPOUT.append((x - math.cos(head) * 1.4, y - math.sin(head) * 1.4, 3.0)); log("  shrine at", round(x, 1), round(y, 1), round(z, 2)); return (x, y)
