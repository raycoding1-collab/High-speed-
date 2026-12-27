"""Guilin tower karst (v4): steep peaks with real cliffs, ledges and tree cover.

Each peak is one to four lobes.  A lobe is a (azimuth, height) grid whose slope angle is chosen from a cliff field and
integrated from the summit down: sheer walls where the field is high, wooded 55-70 degree slopes elsewhere, a talus
foot.  Vertical flutes and joints displace the walls.  A 'cliff' attribute drives the rock / soil shader and keeps the
trees off the walls.  Rock is box-projected in metres, so nothing stretches.
"""
import math
import os

import bpy
import numpy as np
from scipy.spatial import cKDTree

from .bl import new_mesh_object
from .noise import fbm, perlin, ridged, smoothstep


def _lobe(H, seed, na, nz, wall=.5, slim=1.0):
    """One lobe -> (nz, na, 3) grid from summit to foot and the cliff mask."""
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, na, endpoint=False); t = np.linspace(0, 1, nz) ** 1.15      # 0 summit .. 1 foot
    TH, T = np.meshgrid(th, t); cx, cy = np.cos(TH), np.sin(TH); Z = H * (1 - T)
    # cliff field: large faces, elongated horizontally by bedding, one preferred sheer side
    side = rng.uniform(0, 2 * np.pi); q = 1.7
    c = fbm(cx * q + seed, cy * q, Z / 62.0, 4, seed) + .34 * np.cos(TH - side) + .10 * np.sin(Z / 13.0 + 2 * fbm(cx, cy, Z / 90, 2, seed + 5))
    c = smoothstep(.08, .30, c + (wall - .5) * .8) * smoothstep(.05, .16, T) * (1 - smoothstep(.86, .97, T))
    a = 24 + 40 * smoothstep(0, .16, T) + 8 * fbm(cx * 2.2, cy * 2.2 + seed, Z / 40.0, 3, seed + 9)       # wooded slope angle
    a = a * (1 - smoothstep(.84, 1.0, T)) + 43 * smoothstep(.84, 1.0, T)
    a = np.clip(a * (1 - c) + 85.5 * c, 16, 87)
    dz = -np.diff(Z, axis=0, prepend=H + 1e-3)
    dr = np.where(np.arange(nz)[:, None] == 0, 0, dz / np.tan(np.radians(a)))
    # the summit starts as a small irregular crown
    r = np.cumsum(dr, 0) * slim + .0
    k = np.ones(9) / 9
    r = np.apply_along_axis(lambda v: np.convolve(np.concatenate([v[-4:], v, v[:4]]), k, "valid"), 1, r)
    lean = np.array([math.cos(side), math.sin(side)]) * rng.uniform(.02, .16) * H
    X, Y = r * cx, r * cy
    # relief: flutes and joints on the walls, hummocks on the slopes
    arc = np.maximum(r, 8)
    u = TH * 34.0
    # beds of uneven thickness: every bed shifts its joints a little sideways and stands out or back, so no groove runs
    # down the wall as one smooth ribbon (it read as a curtain behind the train in S8)
    zb = Z + 5.0 * fbm(cx * 2.5, cy * 2.5 + seed, Z / 80.0, 2, seed + 71); e = np.cumsum(rng.uniform(2.2, 9.5, 90)); li = np.searchsorted(e, np.maximum(zb, 0))
    f = smoothstep(0, 1.1, np.maximum(zb, 0) - np.where(li > 0, e[li - 1], -2.0))                      # 1.1 m transition: two grid rows
    bed = lambda v: v[li - 1] * (1 - f) + v[li] * f
    sh = bed(rng.normal(0, .030, 92)) + .05 * fbm(cx * 6, cy * 6 + seed, Z / 11.0, 3, seed + 81); c2, s2 = np.cos(TH + sh), np.sin(TH + sh)
    fl = ridged(c2 * 9 + seed, s2 * 9, Z / 48.0, 3, seed + 21) - .45
    jo = perlin(c2 * 24, s2 * 24 + seed, Z / 15.0, seed + 31); jo = np.sign(jo) * np.abs(jo) ** .8
    be = perlin(cx * 3, cy * 3, Z / 5.5, seed + 41)
    hum = fbm(X / 26 + seed, Y / 26, Z / 26, 4, seed + 51)
    blk = fbm(X / 6.5 + seed, Y / 6.5, Z / 4.2, 4, seed + 91)
    # broken faces: flat blocks of 3 to 7 m, each tilted a little its own way and standing out or back (joint-bounded limestone)
    np_ = int(H * 14); pa = rng.uniform(0, 2 * np.pi, np_); pz = rng.uniform(0, H, np_); ro = .28 * H; q = np.stack([cx * ro, cy * ro, Z * 1.25 + 2.0 * blk], -1).reshape(-1, 3)
    i = cKDTree(np.stack([np.cos(pa) * ro, np.sin(pa) * ro, pz * 1.25], -1)).query(q)[1].reshape(Z.shape)
    du = (np.angle(np.exp(1j * (TH - pa[i])))) * ro; fc = rng.normal(0, .38, np_)[i] + np.clip(rng.normal(0, .16, np_)[i] * du + rng.normal(0, .13, np_)[i] * (Z - pz[i]), -1.2, 1.2)
    d = c * (2.4 * fl + .8 * jo * (.5 + bed(rng.uniform(0, 1, 92))) + .8 * be + bed(rng.normal(0, .35, 92)) + 1.5 * blk + 1.25 * fc) + (1 - c) * 4.6 * hum + 5.5 * fbm(X / 70, Y / 70 + seed, Z / 70, 3, seed + 61)
    d = d * smoothstep(0, .05, T)
    X = X + cx * d + lean[0] * (1 - T) ** 1.4; Y = Y + cy * d + lean[1] * (1 - T) ** 1.4
    Z = Z + (1 - c) * 2.5 * hum * smoothstep(0, .04, T)
    return np.stack([X, Y, Z], -1), c


def peak(seed, H=180.0, lobes=2, detail=1.0):
    """Vertices, faces and cliff mask of one peak (metres, foot at z = 0, axis at the origin)."""
    rng = np.random.default_rng(1000 + seed); V, F, C = [], [], []; n = 0
    a0 = rng.uniform(0, 2 * np.pi)
    for k in range(lobes):
        h = H if k == 0 else H * rng.uniform(.42, .86)
        a = a0 + k * 2.4 + rng.uniform(-.5, .5); off = 0 if k == 0 else H * rng.uniform(.34, .62)
        na, nz = int((420 if k == 0 else 300) * detail), int((260 if k == 0 else 180) * detail)
        P, c = _lobe(h, seed * 13 + k * 7 + 1, na, nz, wall=rng.uniform(.38, .66), slim=rng.uniform(.80, 1.05))
        P[..., 0] += off * math.cos(a); P[..., 1] += off * math.sin(a); P[..., 2] -= 2.0
        i = np.arange(nz * na).reshape(nz, na); j = np.roll(i, -1, 1)
        V.append(P.reshape(-1, 3)); C.append(c.ravel()); F.append(np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4) + n); n += nz * na
    return np.concatenate(V), np.concatenate(F), np.concatenate(C)


def rock_material(assets, name="Karst"):
    """Pale grey limestone with black water stains, ochre patches and greenery on every ledge."""
    from .skin import G
    tex = lambda i, k, e="jpg": os.path.join(assets, "tex", i, f"{i}_{k}_2k.{e}")
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; g = G(nt); L = nt.links.new
    bs = nt.nodes["Principled BSDF"]
    P = g.n("ShaderNodeTexCoord").outputs["Object"]

    def box(path, tile, noncolor=False, sz=1.0):
        mp = g.n("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / tile, 1 / tile, sz / tile); L(P, mp.inputs[0])
        x = g.n("ShaderNodeTexImage", projection="BOX", projection_blend=.3); x.image = bpy.data.images.load(path, check_existing=True)
        if noncolor: x.image.colorspace_settings.name = "Non-Color"
        L(mp.outputs[0], x.inputs[0]); return x.outputs[0]
    def grey(c, s, v):
        h = g.n("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = s; h.inputs["Value"].default_value = v; L(c, h.inputs["Color"]); return h.outputs[0]
    n1 = g.noise(P, .012, 3); n2 = g.noise(P, .055, 4, .6)
    a = grey(box(tex("marble_cliff_01", "diff"), 23.0), .24, .40); b = grey(box(tex("marble_cliff_04", "diff"), 31.0), .24, .37); c = grey(box(tex("marble_cliff_05", "diff"), 17.0), .42, .48)
    rock = g.mix(g.rng(n1, .42, .58), a, b); rock = g.mix(g.rng(n2, .50, .68), rock, c)
    # water stains: narrow dark streaks running down the wall, heavier under ledges; ochre and white seepage
    st = g.noise(P, .16, 4, .62, (1, 1, .045)); st2 = g.noise(P, .42, 3, .6, (1, 1, .03)); big = g.noise(P, .03, 3, .5, (1, 1, .35))
    dark = g.m("MULTIPLY", g.rng(st, .43, .66), g.rng(big, .36, .56)); dark = g.m("MAXIMUM", dark, g.m("MULTIPLY", g.rng(st2, .50, .70), .6))
    rock = g.mix(g.m("MULTIPLY", dark, .58), rock, (.045, .043, .040))
    rock = g.mix(g.m("MULTIPLY", g.rng(g.noise(P, .09, 3, .6, (1, 1, .12)), .56, .70), .5), rock, (.27, .18, .10))
    rock = g.mix(g.m("MULTIPLY", g.rng(g.noise(P, .11, 3, .6, (1, 1, .07)), .62, .72), .5), rock, (.46, .44, .40))
    # greenery: everywhere off the walls, and on small ledges of the walls themselves
    nrm = g.n("ShaderNodeSeparateXYZ"); L(g.n("ShaderNodeNewGeometry").outputs["Normal"], nrm.inputs[0])
    at = g.n("ShaderNodeAttribute", attribute_name="cliff").outputs["Fac"]
    w = g.m("SUBTRACT", at, g.m("MULTIPLY", g.m("SUBTRACT", nrm.outputs[2], .20), 1.4)); w = g.m("ADD", w, g.m("MULTIPLY", g.m("SUBTRACT", n2, .5), 1.5))
    w = g.m("ADD", w, g.m("MULTIPLY", g.m("SUBTRACT", g.noise(P, .5, 3, .7), .5), .8))
    w = g.rng(w, .42, .60, smooth=True)
    scr = g.noise(P, .55, 5, .72); gr = g.mix(g.rng(scr, .38, .62), (.005, .008, .003), (.034, .044, .013)); gr = g.mix(g.m("MULTIPLY", g.rng(n1, .50, .66), .6), gr, (.026, .023, .010))
    col = g.mix(w, gr, rock); L(col, bs.inputs["Base Color"]); bs.inputs["Roughness"].default_value = .92
    bs.inputs["Specular IOR Level"].default_value = .25
    # relief: photo normal height from the texture luminance, plus fractured joints
    lum = g.n("ShaderNodeRGBToBW"); L(rock, lum.inputs[0])
    h = g.m("ADD", g.m("MULTIPLY", lum.outputs[0], .9), g.m("MULTIPLY", g.noise(P, .35, 5, .65, (1, 1, .4)), 1.2)); h = g.m("ADD", g.m("MULTIPLY", h, g.m("ADD", w, .1)), g.m("MULTIPLY", g.m("MULTIPLY", scr, 2.4), g.m("SUBTRACT", 1., w)))      # rock relief on the walls, scrub relief elsewhere
    L(g.bump(h, 1.1), bs.inputs["Normal"])
    return m


def tree_points(V, F, C, seed, spacing=3.7, wall_density=.035):
    """Points for crowns: dense on the slopes, a few shrubs on the walls -> (n,3) positions, size factor."""
    rng = np.random.default_rng(seed); tri = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); p0, p1, p2 = (V[tri[:, k]] for k in range(3))
    nr = np.cross(p1 - p0, p2 - p0); ar = np.linalg.norm(nr, axis=1) / 2; nz = np.abs(nr[:, 2]) / (2 * ar + 1e-9); c = C[tri].mean(1)
    w = np.clip(1 - 1.35 * c, 0, 1) * np.clip(nz * 4, .25, 1) + wall_density * (c > .3)
    pat = fbm(p0[:, 0] / 28, p0[:, 1] / 28, p0[:, 2] / 28, 3, seed); w = w * np.clip(.75 + 1.1 * pat, .12, 1.25)
    n = int((ar * w).sum() / spacing ** 2); k = rng.choice(len(tri), n, p=ar * w / (ar * w).sum()); a, b = rng.random((2, n)); f = a + b > 1; a[f], b[f] = 1 - a[f], 1 - b[f]
    p = p0[k] + a[:, None] * (p1[k] - p0[k]) + b[:, None] * (p2[k] - p0[k]); size = np.where(c[k] > .3, .45, 1.0) * rng.lognormal(0, .28, n)
    return p[p[:, 2] > 1], size[p[:, 2] > 1]


def build_prototypes(coll, mat, n=8, detail=1.0):
    """n peak meshes (hidden objects); returns [(mesh, tree points, tree sizes, H)]."""
    out = []
    for i in range(n):
        H = [178, 150, 205, 128, 190, 165, 140, 215][i % 8]; V, F, C = peak(i, H, [2, 3, 1, 3, 2, 4, 2, 3][i % 8], detail)
        ob = new_mesh_object(f"Peak{i}", V, F, None, smooth=True); me = ob.data; bpy.data.objects.remove(ob)
        at = me.attributes.new("cliff", "FLOAT", "POINT"); at.data.foreach_set("value", C.astype(np.float32)); me.materials.append(mat)
        p, s = tree_points(V, F, C, i); out.append((me, p, s, H))
    return out
