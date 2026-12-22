"""The cutting the line runs through (S5 end, S7, S9): an old limestone cutting that nature has taken back.

v3 had a planar slope with benches and a precast concrete lattice on sandy soil.  Here the sides are fine meshes
(0.4 x 0.35 m) laid over the coarse corridor strip: hummocky ground with weathered limestone breaking through it in beds
and joints, covered in turf, ferns, shrubs and small trees (film/valley.py plants them)."""
import math

import bpy
import numpy as np

from . import alignment as A
from .noise import fbm

S0, S1, AL0, AL1 = 3880.0, 4462.0, 7.0, 47.0        # chainage and distance from the centre line covered by the fine meshes
DS, DA = 0.40, 0.35


def _sm(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def covers(sa, sb, la, lb):
    """True for a cell of the coarse strip that the fine mesh replaces (one cell of overlap stays)."""
    lo, hi = min(abs(la), abs(lb)), max(abs(la), abs(lb)); return sa > S0 + 8 and sb < S1 - 8 and lo > AL0 + 1.0 and hi < AL1 - 1.5


def surface(side):
    """-> s, al, x, y, z, rock (0..1), hollow (0..1); grids (along, up the slope)."""
    from . import world as W
    from . import river as RV
    s, al = np.meshgrid(np.arange(S0, S1 + .01, DS), np.arange(AL0, AL1 + .01, DA), indexing="ij"); lat = side * al; th = A.heading(s); x0, y0 = A.xy(s); x = x0 - np.sin(th) * lat; y = y0 + np.cos(th) * lat
    nat = W.natural_ground(x, y); z0 = W.formation(s, lat, nat) - RV.under_bank(x, y); sd = 40 + int(side)
    # spurs and gullies: the slope leans steeper and flatter along the line and is cut by shallow runnels
    win = _sm(s - S0, 0, 25) * _sm(S1 - s, 0, 25) * _sm(AL1 - al, 0, 9); ex = al - AL0; form = A.RAIL_Z - .85; run = -np.abs(fbm(s / 21 + .3 * fbm(s / 30, al / 14, 0, 2, sd + 9), al / 60, 0, 3, sd + 8)) + .22
    cut = form + .8 * ex + win * (.26 * ex * fbm(s / 42, .4, 0, 2, sd + 10) + 7.0 * run * _sm(ex, 2, 16)); z0 = np.where((nat > form) & (s < A.BRIDGE[0]), np.minimum(nat, np.maximum(cut, form + .35 * ex)), z0 + RV.under_bank(x, y)) - RV.under_bank(x, y)
    edge = _sm(al, 7.5, 9.6) * _sm(AL1 - al, 0, 5) * _sm(s - S0, 0, 12) * _sm(S1 - s, 0, 14) * _sm(z0 - A.RAIL_Z, -.4, 1.4)
    # where the rock comes through: about a quarter of the slope, in lenses that follow the beds
    r = fbm(s / 25, z0 / 13, 3.1 * side, 4, sd) + .42 * fbm(s / 6.5, z0 / 4.2, 1.7 * side, 3, sd + 1); q0, q1 = np.quantile(r[(edge > .5)], [.68, .77]); R = _sm(r, q0, q1)
    # beds about 2 m thick, broken by joints every 1.5-4 m: every block sits a little higher or lower than the next one
    rng = np.random.default_rng(sd); jx = np.cumsum(rng.uniform(1.4, 4.2, 500)) + S0 - 20; wob = 1.1 * fbm(s / 7, al / 5, 0, 3, sd + 2); bed0 = np.floor(z0 / 4.0).astype(int); k = np.searchsorted(jx, (s + wob + 1.9 * np.sin(bed0 * 2.7)).ravel()).reshape(s.shape); lift = np.random.default_rng(sd + 5).uniform(-1.0, 1.0, (600, 64))[k, np.clip(bed0, 0, 63)]
    h = 2.6; b = (z0 + lift + .9 * fbm(s / 11, al / 9, 0, 3, sd + 3)) / h; b = b + .16 * np.sin(b * 2 * np.pi / 3.7); f = b - np.floor(b); dev = h * (_sm(f, .78, 1.0) - f) + 1.35; rough = .26 * fbm(s / 1.9, z0 / 1.3, al / 1.9, 4, sd + 4)
    soil = 1.05 * fbm(s / 10, al / 7.5, 0, 4, sd + 6) + .34 * fbm(s / 2.3, al / 2.0, 0, 3, sd + 7) - .25
    z = z0 + edge * (R * (dev + rough) + (1 - R) * soil) + .03; z[:, -1] -= 1.0; z[:, 0] -= .25; z[0] -= .3; z[-1] -= .3
    from scipy.ndimage import gaussian_filter
    hol = np.clip((gaussian_filter(z, 2.2) - z) / .35, 0, 1); return s, al, x, y, z, R * edge, hol


def build(coll, mat):
    from .bl import new_mesh_object
    out = []
    for side in (1.0, -1.0):
        s, al, x, y, z, R, hol = surface(side); n, m = s.shape; i = np.arange(n * m).reshape(n, m); a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); F = np.stack([a, b, c, d] if side > 0 else [a, d, c, b], -1)
        uv = np.stack([s.ravel(), al.ravel()], -1)[F.ravel()]; ob = new_mesh_object("CutSlopeL" if side > 0 else "CutSlopeR", np.stack([x, y, z], -1).reshape(-1, 3), F, coll, smooth=True, uvs=uv); ob.data.materials.append(mat)
        for nm, v in (("rock", R), ("hollow", hol), ("cutzone", np.ones_like(R))): ob.data.attributes.new(nm, "FLOAT", "POINT").data.foreach_set("value", v.astype(np.float32).ravel())
        out.append(ob); print(f"[build]   cutting side {int(side):+d}: {len(F)} faces, rock {100 * float((R > .5).mean()):.0f} %", flush=True)
    return out


def ground_material(assets, m, g, tex, tint, two, finish):
    """Leaf litter, moss and winter turf (no bare sand); grey weathered limestone with stains and moss on the steep faces."""
    P = g.P; n = g.noise(P, .24, 6, .68); n2 = g.noise(P, 1.1, 5, .7); n3 = g.noise(P, .5, 4, .7)
    grass = tint(g, two(g, "leafy_grass", 2.1, 5.7), g.mix(g.noise(P, .05, 2), (.20, .29, .085), (.29, .31, .12))); dry = tint(g, two(g, "withered_grass", 2.7, 7.1), (.27, .25, .125))
    litter = tint(g, tex(g, "forest_leaves_03", 2.3, vec=P), (.50, .44, .28)); dark = (.026, .034, .011)
    c = g.mix(g.rng(n, .42, .62), grass, dry); c = g.mix(g.rng(n2, .46, .64, 0, .85), c, litter); c = g.mix(g.rng(n3, .50, .66, 0, .75), c, dark)
    wood = g.mix(g.rng(n3, .35, .65), tint(g, tex(g, "forest_leaves_03", 2.7, vec=P), (.70, .66, .43)), (.030, .038, .012)); cz = g.n("ShaderNodeAttribute", attribute_name="cutzone").outputs["Fac"]; c = g.mix(g.rng(g.m("ADD", cz, g.m("MULTIPLY", g.m("SUBTRACT", n, .5), .8)), .35, .65), wood, c)
    # limestone
    import os
    def box(i, tile, val, sat):
        mp = g.n("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / tile,) * 3; g.L(P, mp.inputs[0]); x = g.n("ShaderNodeTexImage", projection="BOX", projection_blend=.3); x.image = bpy.data.images.load(os.path.join(assets, "tex", i, f"{i}_diff_2k.jpg"), check_existing=True); g.L(mp.outputs[0], x.inputs[0])
        q = g.n("ShaderNodeHueSaturation"); q.inputs["Saturation"].default_value = sat; q.inputs["Value"].default_value = val; g.L(x.outputs[0], q.inputs["Color"]); return q.outputs[0]
    rock = g.mix(g.rng(g.noise(P, .09, 3), .42, .58), box("marble_cliff_01", 6.5, .40, .26), box("marble_cliff_05", 5.0, .44, .40)); lum = g.n("ShaderNodeRGBToBW"); g.L(rock, lum.inputs[0])
    st = g.noise(P, .75, 4, .62, (1, 1, .07)); rock = g.mix(g.rng(st, .46, .66, 0, .62), rock, (.040, .039, .035)); rock = g.mix(g.rng(g.noise(P, .5, 3, .6, (1, 1, .3)), .58, .70, 0, .45), rock, (.21, .15, .085))
    hol = g.n("ShaderNodeAttribute", attribute_name="hollow").outputs["Fac"]; rock = g.mix(g.m("MULTIPLY", hol, .72), rock, (.020, .022, .013))
    nz = g.n("ShaderNodeSeparateXYZ"); g.L(g.n("ShaderNodeNewGeometry").outputs["Normal"], nz.inputs[0]); R = g.n("ShaderNodeAttribute", attribute_name="rock").outputs["Fac"]
    moss = g.m("ADD", nz.outputs[2], g.m("MULTIPLY", g.m("SUBTRACT", n2, .5), .9)); rock = g.mix(g.rng(moss, .60, .86, 0, .9), rock, g.mix(n3, (.030, .042, .012), (.060, .070, .022)))
    w = g.m("MULTIPLY", R, g.rng(g.m("ADD", nz.outputs[2], g.m("MULTIPLY", g.m("SUBTRACT", n3, .5), .5)), .96, .80, smooth=True)); w = g.rng(g.m("ADD", w, g.m("MULTIPLY", g.m("SUBTRACT", n2, .5), .5)), .36, .56, smooth=True); c = g.mix(w, c, rock)
    hgt = g.m("ADD", g.m("MULTIPLY", g.m("SUBTRACT", 1., w), g.m("ADD", n2, n)), g.m("MULTIPLY", w, g.m("ADD", g.m("MULTIPLY", lum.outputs[0], 1.6), g.m("MULTIPLY", g.noise(P, 1.6, 6, .68, (1, 1, .6)), 1.1)))); finish(g, c, hgt, .20); return m
