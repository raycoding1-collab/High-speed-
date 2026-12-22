"""Valley floor (v4): hand-made paddies instead of a painted grid.

The valley is cut recursively into convex plots (long axis kept, cuts slightly askew), every point is then moved by one
smooth warp, so plot edges curve and wander but neighbours still share them.  Each plot is its own piece of ground: a
level surface at its own height and a raised bank round it (crest over the higher neighbour), with real steps between
terraces.  Bigger cuts leave a dirt track or an irrigation ditch.  Crops are geometry near the cameras (stubble rows,
raised vegetable beds, orchard rows, cane) and texture farther away.

Plot kinds follow late November round Guilin: rice stubble, weedy fallow, ploughed soil, vegetables on raised beds,
young green cover, a few flooded plots, citrus orchards and sugar cane.
"""
import math
import os

import bpy
import numpy as np

from . import alignment as A
from . import world as W
from .noise import fbm, perlin, smoothstep

KINDS = ("stubble", "fallow", "plough", "veg", "cover", "flood", "orchard", "cane")
SHARE = np.array([.33, .16, .09, .15, .16, .025, .055, .03])
BOX = (-1700.0, 4000.0, -2300.0, 2700.0)


def warp(P):
    """One smooth displacement of the plane: plot edges curve like fields laid out by hand."""
    x, y = P[..., 0], P[..., 1]
    dx = 95 * fbm(x / 1100, y / 1100, 3.1, 2, 11) + 26 * fbm(x / 260, y / 260, 1.7, 2, 12) + 3.2 * perlin(x / 47, y / 47, .3, 13) + .38 * perlin(x / 7.5, y / 7.5, .7, 14)
    dy = 95 * fbm(x / 1100, y / 1100, 8.4, 2, 21) + 26 * fbm(x / 260, y / 260, 5.2, 2, 22) + 3.2 * perlin(x / 47, y / 47, 4.3, 23) + .38 * perlin(x / 7.5, y / 7.5, 2.7, 24)
    return np.stack([x + dx, y + dy], -1)


def _cut(P, g, c, n, gap):
    """Split convex polygon P (k,2) with per-edge gaps g by the line through c with normal n."""
    d = (P - c) @ n; k = len(P); out = []
    for sg in (1, -1):
        Q, G = [], []
        for i in range(k):
            j = (i + 1) % k; a, b = d[i] * sg, d[j] * sg
            if a >= 0:
                Q.append(P[i]); G.append(g[i])
                if b < 0: Q.append(P[i] + (P[j] - P[i]) * a / (a - b)); G.append(gap)
            elif b > 0: Q.append(P[i] + (P[j] - P[i]) * a / (a - b)); G.append(g[i])
        out.append((np.array(Q), G))
    return out


def _area(P):
    x, y = P[:, 0], P[:, 1]; return .5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _inset(P, g):
    """Move every edge of a convex polygon (counter-clockwise) inwards by its gap."""
    k = len(P); e = np.roll(P, -1, 0) - P; L = np.linalg.norm(e, axis=1); n = np.stack([-e[:, 1], e[:, 0]], 1) / (L[:, None] + 1e-9); g = np.asarray(g); o = P + n * g[:, None]; Q = []
    for i in range(k):
        h = i - 1; A_ = np.stack([n[h], n[i]]); b = np.array([n[h] @ o[h], n[i] @ o[i]])
        Q.append(np.linalg.solve(A_, b) if abs(np.linalg.det(A_)) > .05 else P[i] + n[i] * g[i])
    return np.array(Q)


def _river_dist(x, y): return W._river_dist4(x, y)


def focus_points():
    """Where the cameras of the wide shots look from (x, y): detail follows these."""
    from . import shots as SH
    P = []
    for sh in SH.build_shots():
        if sh.name[:2] in ("S1", "S2", "S3", "S4", "S8", "S9", "SX"):
            for t in np.linspace(0, sh.sim_dur, 9): P.append(np.asarray(sh.cam_fn(t))[:2])
        if sh.name[:2] in ("S5", "S6"):
            for t in np.linspace(0, sh.sim_dur, 25): P.append(np.array(A.xy(sh.s_head(t) - 40)))
    return np.array(P)


def cam_dist(x, y, F):
    if np.ndim(x) == 0: return float(np.sqrt(((F - (x, y)) ** 2).sum(1).min()))
    d = np.full(np.shape(x), 1e9)
    for f in F: d = np.minimum(d, np.hypot(x - f[0], y - f[1]))
    return d


class Plots:
    """All plots: lists of warped outlines, kinds, levels, local axes; plus tracks and ditches."""

    def __init__(self, seed=5, hamlets=(), only=None, box=None):
        self.rng = rng = np.random.default_rng(seed); self.F = focus_points(); self.outline, self.kind, self.h, self.axis, self.dist, self.rnd, self.gaps, self.centre, self.tracks = [], [], [], [], [], [], [], [], []
        self.box = x0, x1, y0, y1 = box or BOX; stack = [(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), [0.] * 4)]; leaves = []
        while stack:
            P, g = stack.pop(); a = _area(P); c = P.mean(0); d = float(cam_dist(c[0], c[1], self.F)); goal = 880 if d < 900 else (1500 if d < 1700 else 4200)
            q = P - c; w, v = np.linalg.eigh(q.T @ q); long_, wide = v[:, 1], v[:, 0]; ext = np.ptp(q @ long_), np.ptp(q @ wide)
            if a < goal * rng.lognormal(.1, .38) or min(ext) < 9: leaves.append((P, g)); continue
            big = a > 90000; across = ext[0] > ext[1] * (rng.uniform(1.0, 1.6) if a > 9000 else rng.uniform(1.6, 3.6))
            n = long_ if across else wide; j = math.radians(rng.normal(0, 14 if big else (7 if a > 6000 else 3.5))); n = np.array([n[0] * math.cos(j) - n[1] * math.sin(j), n[0] * math.sin(j) + n[1] * math.cos(j)])
            gap = 2.1 if a > 60000 else (1.15 if a > 13000 and rng.random() < .75 else (.55 if a > 5000 and rng.random() < .3 else 0.))
            o = c + n * rng.uniform(-.16, .16) * (ext[0] if across else ext[1]); parts = _cut(P, g, o, n, gap)
            if gap > 1: s = (P - o) @ np.array([-n[1], n[0]]); e = (P - o) @ n; self.tracks.append((o, np.array([-n[1], n[0]]), self._chord(P, o, n), gap))
            for Q, G in parts:
                if len(Q) > 2: stack.append((Q, G))
        N = np.array([len(l[0]) for l in leaves]); C = np.array([l[0].mean(0) for l in leaves]); Cw = warp(C); X, Y = Cw[:, 0], Cw[:, 1]
        ok = (_river_dist(X, Y) > 40) & (W.natural_ground(X, Y) < 7.5) & (X < (3560 if box is None else 1e9))
        for (tx, ty, H, R) in W.TOWERS: ok &= np.hypot(X - tx, Y - ty) > R * .55
        for h in hamlets: ok &= np.hypot((X - h[2]), (Y - h[3])) > h[4]
        if only is not None: ok &= only(X, Y)
        D = cam_dist(X, Y, self.F); patch = fbm(X / 170, Y / 170, 0, 3, 77); K = np.zeros(len(leaves), int)
        orch, cane = fbm(X / 260, Y / 260, 9, 2, 5) > .28, fbm(X / 220, Y / 220, 4, 2, 6) > .3; Hc = W.natural_ground(X, Y); idx = np.where(ok)[0]; raw, cnt, gp, keep = [], [], [], []
        for i in idx:
            p = SHARE.copy(); f = patch[i]; p[0] *= 1 + 1.3 * f; p[3] *= max(.15, 1 - 2.5 * f); p[4] *= max(.2, 1 - 1.5 * f); p[6] *= 3.0 if orch[i] else .15; p[7] *= 3 if cane[i] else .2; p = np.clip(p, 0, None); K[i] = rng.choice(8, p=p / p.sum())
            P, g = leaves[i]; step = 2.2 if D[i] < 420 else (5.5 if D[i] < 1100 else 14.0); g = np.array(g)
            try: P = _inset(P, g) if g.max() > 0 else P
            except np.linalg.LinAlgError: continue
            if _area(P) < 60: continue
            e = np.roll(P, -1, 0) - P; m = np.maximum((np.hypot(e[:, 0], e[:, 1]) / step).astype(int), 1); r = np.repeat(np.arange(len(P)), m); t = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m); raw.append(P[r] + e[r] * (t / m[r])[:, None]); cnt.append(len(r)); gp.append(g[r]); keep.append(i)
        WQ = np.split(warp(np.concatenate(raw)), np.cumsum(cnt)[:-1])
        for i, Q, g in zip(keep, WQ, gp):
            q = Q - Q.mean(0); v = np.linalg.eigh(q.T @ q)[1][:, 1]
            self.outline.append(Q); self.kind.append(K[i]); self.h.append(Hc[i] + rng.normal(0, .07)); self.axis.append(v); self.dist.append(D[i]); self.rnd.append(rng.random()); self.gaps.append(g); self.centre.append(Q.mean(0))
        self.h = np.array(self.h); self.kind = np.array(self.kind); self.dist = np.array(self.dist); self.centre = np.array(self.centre); self.rnd = np.array(self.rnd)
        from . import shots as SH                                  # S2 stands in a harvested paddy
        q = [s for s in SH.build_shots() if s.name.startswith('S2')][0]; c, a = np.asarray(q.cam_fn(0.), float)[:2], np.asarray(q.aim_fn(0.), float)[:2]; f = (a - c) / np.linalg.norm(a - c)
        if len(self.centre) and box is None: self.kind[np.hypot(*(self.centre - c - f * 14).T) < 30] = 0
        self._raster()

    @staticmethod
    def _chord(P, o, n):
        """Extent of the cut line inside P."""
        t = np.array([-n[1], n[0]]); d = (P - o) @ n; s = []
        for i in range(len(P)):
            j = (i + 1) % len(P)
            if d[i] * d[j] < 0: q = P[i] + (P[j] - P[i]) * d[i] / (d[i] - d[j]); s.append((q - o) @ t)
        return (min(s), max(s)) if len(s) > 1 else (0, 0)

    def _raster(self, res=1.0):
        """Plot index map (1 m) for neighbour levels and point queries."""
        from PIL import Image, ImageDraw
        self.res = res; B = self.box; self.w, self.hh = int((B[1] - B[0] + 400) / res), int((B[3] - B[2] + 400) / res); self.org = np.array([B[0] - 200, B[2] - 200]); im = Image.new("I", (self.w, self.hh), 0); d = ImageDraw.Draw(im)
        for i, Q in enumerate(self.outline): d.polygon([tuple(p) for p in (Q - self.org) / res], fill=i + 1)
        self.map = np.asarray(im, np.int32)

    def at(self, x, y):
        """Plot index at world points, -1 outside any plot."""
        i = np.clip(((np.asarray(x) - self.org[0]) / self.res).astype(int), 0, self.w - 1); j = np.clip(((np.asarray(y) - self.org[1]) / self.res).astype(int), 0, self.hh - 1); return self.map[j, i] - 1

    def z(self, x, y):
        """Walkable ground height: plot level inside plots, natural ground elsewhere."""
        k = self.at(x, y); g = W.ground(np.asarray(x, float), np.asarray(y, float)) - .12; return np.where(k >= 0, self.h[np.maximum(k, 0)], g)


def _normals(Q):
    """Inward unit normals of a counter-clockwise closed outline."""
    t = np.roll(Q, -1, 0) - np.roll(Q, 1, 0); L = np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; return np.stack([-t[:, 1], t[:, 0]], 1) / L


class _Buf:
    def __init__(self): self.V, self.L, self.S, self.M, self.U, self.E, self.R, self.n = [], [], [], [], [], [], [], 0

    def add(self, V, faces, mat, uv, edge, rnd):
        """faces: list of index arrays (uniform width) or one ngon index list."""
        self.V.append(V); self.U.append(uv); self.E.append(np.broadcast_to(edge, len(V))); self.R.append(np.full(len(V), rnd))
        for F, m in zip(faces, mat): F = np.atleast_2d(F); self.L.append((F + self.n).ravel()); self.S.append(np.full(len(F), F.shape[1])); self.M.append(np.full(len(F), m))
        self.n += len(V)

    def object(self, name, coll, mats, smooth=True):
        V = np.concatenate(self.V).astype(np.float32); L = np.concatenate(self.L).astype(np.int32); S = np.concatenate(self.S); me = bpy.data.meshes.new(name)
        me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L); me.polygons.add(len(S)); me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(S)[:-1]]).astype(np.int32)); me.polygons.foreach_set("material_index", np.concatenate(self.M).astype(np.int32)); me.polygons.foreach_set("use_smooth", np.full(len(S), smooth))
        U = np.concatenate(self.U).astype(np.float32); me.uv_layers.new(name="UVMap").data.foreach_set("uv", U[L].ravel())
        for k, a in (("edge", self.E), ("rnd", self.R)): me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", np.concatenate(a).astype(np.float32))
        for m in mats: me.materials.append(m)
        me.update(); me.validate(verbose=False); ob = bpy.data.objects.new(name, me); coll.objects.link(ob); return ob


def build_plots(pl, coll, mats):
    """Mesh every plot: bank ring (crest, inner slope) and level field.  Returns the object."""
    b = _Buf(); slot = {k: i for i, k in enumerate(KINDS)}; bank = len(KINDS); M = [mats[k] for k in KINDS] + [mats["bank"]]
    A_ = np.concatenate(pl.outline); cuts = np.cumsum([len(q) for q in pl.outline])[:-1]; X, Y = A_[:, 0], A_[:, 1]
    WOB = np.split(.10 * perlin(X / 3.1, Y / 3.1, .5, 3) + .05 * perlin(X / .9, Y / .9, .5, 4), cuts); WID = np.split(.30 + .10 * perlin(X / 4.3, Y / 4.3, 2.5, 5), cuts)
    for i, Q in enumerate(pl.outline):
        n = len(Q); N = _normals(Q); ar = 0.5 * np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - Q[:, 1] * np.roll(Q[:, 0], -1))
        if ar < 0: N = -N
        h = pl.h[i]; k = pl.kind[i]; near = pl.dist[i] < 1300; v = pl.axis[i]; o = pl.centre[i]; uv = lambda P: np.stack([(P - o) @ v, (P - o) @ np.array([-v[1], v[0]])], 1) + pl.rnd[i] * 97.0
        out = Q - N * 1.3; j = pl.at(out[:, 0], out[:, 1]); hn = np.where(j >= 0, pl.h[np.maximum(j, 0)], h - .1); crest = np.maximum(hn, h) + .20 + WOB[i]; crest = np.where(crest - h > 1.4, h + 1.4, crest)
        if k == 5: crest = np.maximum(crest, h + .22)
        w = WID[i][:, None]; F1 = np.stack([np.arange(n), np.roll(np.arange(n), -1), np.roll(np.arange(n), -1) + n, np.arange(n) + n], 1)
        if ar < 0: F1 = F1[:, ::-1]
        if near:
            R = [Q - N * .04, Q + N * w * .55, Q + N * (w + .20 + .45 * np.clip(crest - h, 0, 1)[:, None])]; Z = [crest - .015, crest + .02, np.full(n, h)]; V = np.concatenate([np.column_stack([r, z]) for r, z in zip(R, Z)]); ring = np.concatenate([F1, F1 + n]); inner = np.arange(n) + 2 * n; U = np.concatenate([uv(r) for r in R]); e = np.repeat([0., .4, 1.], n)
        else:
            R = [Q, Q + N * .8]; Z = [crest, np.full(n, h)]; V = np.concatenate([np.column_stack([r, z]) for r, z in zip(R, Z)]); ring = F1; inner = np.arange(n) + n; U = np.concatenate([uv(r) for r in R]); e = np.repeat([0., 1.], n)
        b.add(V, [ring, (inner if ar > 0 else inner[::-1])[None]], [bank, slot[KINDS[k]]], U, e, pl.rnd[i])
    return b.object("Plots", coll, M)


def _clip_lines(Q, v, spacing, rng, margin=.9, jitter=.0):
    """Parallel lines along v clipped to outline Q -> [(start, end)] shortened by margin."""
    u = np.array([-v[1], v[0]]); c = Q.mean(0); a = (Q - c) @ v; b = (Q - c) @ u; out = []; a2, b2 = np.roll(a, -1), np.roll(b, -1)
    for o in np.arange(b.min() + margin + spacing * .4, b.max() - margin, spacing):
        o = o + rng.normal(0, jitter) if jitter else o; m = (b - o) * (b2 - o) < 0; x = np.sort(a[m] + (a2[m] - a[m]) * (o - b[m]) / (b2[m] - b[m]))
        for s, e in zip(x[::2], x[1::2]):
            if e - s > 2 * margin + 2.5: out.append((c + v * (s + margin) + u * o, c + v * (e - margin) + u * o))
    return out


def build_beds(pl, coll, mats, lib, max_d=360.0, plant_d=230.0):
    """Raised vegetable beds (1.05 m wide, 0.22 m high) with plants near the cameras."""
    from . import flora as FL
    rng = np.random.default_rng(8); b = _Buf(); crops = {k: ([], []) for k in ("cabbage", "greens", "garlic")}
    for i in np.where((pl.kind == 3) & (pl.dist < max_d))[0]:
        v = pl.axis[i]; h = pl.h[i]; ck = ("cabbage", "greens", "garlic")[int(pl.rnd[i] * 97) % 3]; bare = .12
        for s, e in _clip_lines(pl.outline[i], v, 1.5, rng, 1.0):
            L = np.linalg.norm(e - s); m = max(int(L / 1.1), 2); t = np.linspace(0, 1, m); c = s + (e - s) * t[:, None]; u = np.array([-v[1], v[0]]); c = c + u * rng.normal(0, .03, m)[:, None]; hh = .20 + rng.normal(0, .02, m)
            hh[0] = hh[-1] = -.02; P = [np.column_stack([c + u * o, h + hh * f - (.03 if f == 0 else 0)]) for o, f in ((-.66, 0), (-.50, .95), (0, 1.05), (.50, .95), (.66, 0))]; V = np.stack(P, 1).reshape(-1, 3); k = np.arange(m - 1)[:, None] * 5; F = np.concatenate([k + [q, q + 5, q + 6, q + 1] for q in range(4)])
            U = np.stack([np.repeat(t * L, 5), np.tile([-.66, -.5, 0, .5, .66], m)], 1) + pl.rnd[i] * 53; b.add(V, [F[:, ::-1]], [0], U, np.tile([0, 1, 1, 1, 0], m), pl.rnd[i])
            if pl.dist[i] < plant_d:
                x = np.arange(1.0, L - .9, 2.0); x = x[rng.random(len(x)) > bare]; q = s + v * x[:, None]; crops[ck][0].append(np.column_stack([q, np.full(len(q), h + .20)])); crops[ck][1].append(np.full(len(q), math.atan2(v[1], v[0])))
    ob = b.object("VegBeds", coll, [mats["bed"]]) if b.n else None
    for k, (P, R) in crops.items():
        if P: P = np.concatenate(P); FL.scatter("Crop_" + k, lib[k], P, coll, 5, (.85, 1.2), np.concatenate(R) + rng.integers(0, 2, len(P)) * np.pi, tilt=.02)
    return ob


def build_crops(pl, coll, lib, stubble_d=150.0, grass_d=190.0, scale=1.0):
    """Stubble, orchard bushes, cane, bank grass."""
    from . import flora as FL
    rng = np.random.default_rng(9); st, s4, or_, ca, c4, gr, gs, ga, bk = ([], []), ([], []), [], [], [], [], [], [], []; n_at = lambda P, i: pl.at(P[:, 0], P[:, 1]) == i
    for i, Q in enumerate(pl.outline):
        k = pl.kind[i]; d = pl.dist[i]; v = pl.axis[i]; u = np.array([-v[1], v[0]]); h = pl.h[i]; c = pl.centre[i]; a = (Q - c) @ v; b = (Q - c) @ u
        def grid(sx, sy, jit, inset):
            X, Y = np.meshgrid(np.arange(a.min() + sx / 2, a.max(), sx), np.arange(b.min() + sy / 2, b.max(), sy)); P = c + X.ravel()[:, None] * v + Y.ravel()[:, None] * u; P = P + rng.normal(0, jit, P.shape); ok = n_at(P, i)
            for q in (v * inset, -v * inset, u * inset, -u * inset): ok &= n_at(P + q, i)
            return P[ok]
        def quad(sz, inset):
            """Small patches on a grid; full 2 x 2 groups become one large patch -> (small, large)."""
            X, Y = np.arange(a.min() + sz / 2, a.max() + sz, sz), np.arange(b.min() + sz / 2, b.max() + sz, sz); X, Y = X[:len(X) // 2 * 2], Y[:len(Y) // 2 * 2]
            if not len(X) or not len(Y): return np.zeros((0, 2)), np.zeros((0, 2))
            gx, gy = np.meshgrid(X, Y); P = c + gx[..., None] * v + gy[..., None] * u; ok = n_at(P.reshape(-1, 2), i)
            for q in (v * inset, -v * inset, u * inset, -u * inset): ok &= n_at(P.reshape(-1, 2) + q, i)
            ok = ok.reshape(gx.shape); f = ok[::2, ::2] & ok[1::2, ::2] & ok[::2, 1::2] & ok[1::2, 1::2]; L_ = P[::2, ::2][f] + (v + u) * sz / 2; return P[ok & ~np.repeat(np.repeat(f, 2, 0), 2, 1)], L_
        if k == 0 and d < stubble_d + 25:
            for P, dst in zip(quad(2.0, 1.25), (st, s4)): P = P[cam_dist(P[:, 0], P[:, 1], pl.F) < stubble_d]; dst[0].append(np.column_stack([P, np.full(len(P), h)])); dst[1].append(np.full(len(P), math.atan2(v[1], v[0])))
        elif k == 6 and d < 1700:
            P = grid(3.3, 3.9, .18, 1.4); P = P[rng.random(len(P)) > .05]; or_.append(np.column_stack([P, np.full(len(P), h)]))
        elif k == 7 and d < 1100:
            for P, dst in zip(quad(1.5, .8), (ca, c4)): dst.append(np.column_stack([P, np.full(len(P), h)]))
        if d < grass_d + 40:
            e = np.roll(Q, -1, 0) - Q; ln = np.hypot(e[:, 0], e[:, 1]); B = Q + e * .5 + rng.normal(.12, .10, (len(Q), 1)) * _normals(Q); dd = cam_dist(B[:, 0], B[:, 1], pl.F); keep = (dd < grass_d) & (rng.random(len(B)) < np.clip(1.5 - dd / grass_d, .45, .92)) & (ln > .8); bk.append(np.column_stack([B, np.full(len(B), h + .16), np.arctan2(e[:, 1], e[:, 0]), np.clip(ln / 2.4, .6, 1.5)])[keep])
            if k == 1:
                m = int(_area(Q) * .22 * scale); P = c + rng.uniform(a.min(), a.max(), m)[:, None] * v + rng.uniform(b.min(), b.max(), m)[:, None] * u; P = P[n_at(P, i) & (fbm(P[:, 0] / 5, P[:, 1] / 5, 0, 2, 4) > -.05) & (cam_dist(P[:, 0], P[:, 1], pl.F) < grass_d * .8)]; gr.append(np.column_stack([P, np.full(len(P), h)])); gs.append(rng.lognormal(-.25, .3, len(P)))
    n = {}
    def put(name, key, P, S=None, **kw):
        if P: P = np.concatenate(P); n[name] = len(P); FL.scatter(name, lib[key], P, coll, 6, **kw)
    for nm, key, (P, R) in (("Stubble", "stubble", st), ("StubbleBig", "stubble4", s4)):
        if P: rot = np.concatenate(R); put(nm, key, P, rot=rot + rng.integers(0, 2, len(rot)) * np.pi, scale=(.97, 1.03), tilt=0.)
    put("Orchard", "citrus", or_, scale=(.8, 1.2)); put("CanePlants", "cane", ca, scale=(.85, 1.15)); put("CaneBig", "cane4", c4, scale=(.9, 1.1))
    if bk: B = np.concatenate(bk); put("BankGrass", "bank", [B[:, :3]], rot=B[:, 3], sizes=B[:, 4], tilt=.03)
    if gr: put("FallowGrass", "grass", gr, sizes=np.concatenate(gs))
    return n


# ------------------------------------------------------------------ materials
def field_materials(assets):
    from .skin import G
    out = {}
    def start(name):
        m = bpy.data.materials.new(name); m.use_nodes = True; g = G(m.node_tree); g.bs = m.node_tree.nodes["Principled BSDF"]; g.uv = g.n("ShaderNodeUVMap", uv_map="UVMap").outputs[0]; g.P = g.n("ShaderNodeNewGeometry").outputs["Position"]; g.e = g.n("ShaderNodeAttribute", attribute_name="edge").outputs["Fac"]; g.r = g.n("ShaderNodeAttribute", attribute_name="rnd").outputs["Fac"]; g.bs.inputs["Roughness"].default_value = .95; g.bs.inputs["Specular IOR Level"].default_value = .2; return m, g
    def tex(g, i, tile, k="diff", vec=None, rot=0.):
        mp = g.n("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / tile,) * 3; mp.inputs["Rotation"].default_value[2] = rot; g.L(vec or g.uv, mp.inputs[0]); x = g.n("ShaderNodeTexImage"); x.image = bpy.data.images.load(os.path.join(assets, "tex", i, f"{i}_{k}_2k.jpg"), check_existing=True); g.L(mp.outputs[0], x.inputs[0]); return x.outputs[0]
    def tint(g, c, col, f=1.0):
        x = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY"); x.inputs[0].default_value = f; g.L(c, x.inputs[6]); g._in(x.inputs[7], (*col, 1) if isinstance(col, tuple) else col); return x.outputs[2]
    def two(g, i, a, b, k="diff"): return g.mix(g.rng(g.noise(g.P, .16, 3, .6), .42, .58), tex(g, i, a, k), tex(g, i, b, k, rot=1.1))
    def hsv(g, c, v, h=.5, s=1.0):
        x = g.n("ShaderNodeHueSaturation"); g._in(x.inputs["Value"], v); g._in(x.inputs["Hue"], h); g._in(x.inputs["Saturation"], s); g.L(c, x.inputs["Color"]); return x.outputs[0]
    def frac(g, k): return g.m("FRACT", g.m("MULTIPLY", g.r, k))
    def sep(g): s = g.n("ShaderNodeSeparateXYZ"); g.L(g.uv, s.inputs[0]); return s.outputs[0], s.outputs[1]
    def finish(g, col, h=None, dist=.05, rough=None):
        big = g.noise(g.P, .035, 3, .55); fine = g.noise(g.P, .9, 4, .6); v = g.m("MULTIPLY", g.m("MULTIPLY", g.rng(big, .3, .7, .74, 1.24), g.rng(g.noise(g.P, .21, 5, .66), .32, .68, .72, 1.24)), g.rng(fine, .3, .7, .74, 1.22)); c = hsv(g, col, v, s=.84); g.L(c, g.bs.inputs["Base Color"])
        if h is not None: g.L(g.bump(h, dist), g.bs.inputs["Normal"])
        if rough is not None: g._in(g.bs.inputs["Roughness"], rough)
    def soil(g, a=3.1, b=9.7): return tint(g, two(g, "brown_mud_dry", a, b), (.50, .465, .43))

    # rice stubble: straw over dark soil, combine passes with wheel tracks, bleached or freshly cut, some regrowth
    m, g = start("FieldStubble"); u, v = sep(g); wob = g.m("MULTIPLY", g.m("SUBTRACT", g.noise(g.P, .11, 2), .5), 1.8); vv = g.m("ADD", v, wob); per = g.rng(frac(g, 5.3), 0, 1, 2.1, 3.0)
    ph = g.m("PINGPONG", g.m("DIVIDE", vv, per), .5); swath = g.rng(ph, .10, .34, smooth=True); wheel = g.m("SUBTRACT", 1., g.rng(g.m("ABSOLUTE", g.m("SUBTRACT", ph, .24)), .02, .055, smooth=True))
    straw = tint(g, two(g, "withered_grass", 2.3, 6.1), g.mix(frac(g, 3.7), (.90, .74, .44), (.60, .57, .49))); sl = soil(g); n = g.noise(g.P, .55, 5, .68); cov = g.m("ADD", g.m("MULTIPLY", n, 1.5), g.m("MULTIPLY", swath, g.rng(frac(g, 11.1), 0, 1, .15, .60))); cov = g.m("SUBTRACT", cov, g.m("MULTIPLY", wheel, .42)); cov = g.m("ADD", cov, g.rng(frac(g, 7.9), 0, 1, -.22, .20))
    rows = g.m("PINGPONG", g.m("DIVIDE", v, .25), .5); cov = g.m("ADD", cov, g.m("MULTIPLY", g.m("SUBTRACT", rows, .25), .5)); f = g.rng(cov, .66, .98, .05, 1., True); c = g.mix(f, sl, straw)
    green = g.m("MULTIPLY", g.rng(g.noise(g.P, .22, 4, .65), .42, .60), g.rng(frac(g, 13.7), .30, .9, 0, .9)); c = g.mix(green, c, tint(g, two(g, "leafy_grass", 2.7, 7.3), (.42, .52, .20))); finish(g, c, g.m("ADD", g.m("MULTIPLY", f, .6), g.m("MULTIPLY", n, .8)), .09); out["stubble"] = m
    # fallow: weeds, dry grass and bare spots
    m, g = start("FieldFallow"); a = tint(g, two(g, "leafy_grass", 2.9, 7.7), g.mix(frac(g, 3.1), (.44, .50, .20), (.52, .47, .25))); b = tint(g, two(g, "withered_grass", 3.3, 8.1), (.62, .50, .31)); n = g.noise(g.P, .30, 5, .68); c = g.mix(g.rng(g.m("ADD", n, g.rng(frac(g, 9.3), 0, 1, -.14, .14)), .40, .60), a, b); c = g.mix(g.rng(g.noise(g.P, .7, 4, .7), .58, .70, 0, .8), c, soil(g)); finish(g, c, n, .22); out["fallow"] = m
    # ploughed: furrows, clods, darker where wet
    m, g = start("FieldPlough"); u, v = sep(g); fur = g.m("PINGPONG", g.m("DIVIDE", g.m("ADD", v, g.m("MULTIPLY", g.noise(g.P, .5, 3), .5)), g.rng(frac(g, 5.1), 0, 1, .55, 1.0)), .5); c = tint(g, two(g, "brown_mud_dry", 2.6, 7.9), g.mix(frac(g, 3.3), (.46, .40, .34), (.70, .60, .48))); wet = g.rng(g.noise(g.P, .12, 4, .6), .45, .62); c = g.mix(g.m("MULTIPLY", wet, .5), c, (.045, .033, .022)); c = g.mix(g.rng(fur, .0, .16, .55, 0.), c, (.030, .022, .015)); finish(g, c, g.m("ADD", g.m("MULTIPLY", fur, 1.6), g.m("MULTIPLY", g.noise(g.P, 3.2, 5, .7), .7)), .20, g.rng(wet, 0, 1, .95, .6)); out["plough"] = m
    # vegetable plots: trodden soil between the beds; the beds themselves are geometry with a leafy top
    m, g = start("FieldVeg"); finish(g, tint(g, two(g, "brown_mud_dry", 2.4, 6.7), (.60, .50, .40)), g.noise(g.P, 2.5, 4, .7), .06); out["veg"] = m
    m, g = start("FieldBed"); u, v = sep(g); lf = g.mix(frac(g, 7.1), (.040, .085, .022), (.10, .135, .036)); lf = g.mix(g.rng(g.noise(g.P, 3.1, 3, .7), .35, .65), lf, (.022, .042, .012)); cells = g.n("ShaderNodeTexVoronoi"); g.L(g.uv, cells.inputs["Vector"]); cells.inputs["Scale"].default_value = 3.0; d = cells.outputs["Distance"]; cover = g.m("MULTIPLY", g.rng(d, .52, .40), g.rng(g.e, .5, .9)); c = g.mix(g.m("MULTIPLY", cover, g.rng(g.noise(g.P, .4, 3), .30, .42)), tint(g, two(g, "brown_mud_dry", 2.2, 5.3), (.66, .54, .42)), lf); finish(g, c, g.m("SUBTRACT", 1., d), .14); out["bed"] = m
    # green cover: young rape / vetch, drilled, uneven
    m, g = start("FieldCover"); u, v = sep(g); n = g.noise(g.P, .7, 5, .7); rw = g.m("PINGPONG", g.m("DIVIDE", v, .34), .5); c = tint(g, two(g, "leafy_grass", 1.9, 5.9), g.mix(frac(g, 4.3), (.26, .46, .12), (.42, .54, .16))); c = g.mix(g.rng(n, .3, .7), hsv(g, c, .55), c); cv = g.m("ADD", g.noise(g.P, .16, 4, .6), g.m("MULTIPLY", g.m("SUBTRACT", rw, .25), .35)); c = g.mix(g.rng(cv, .38, .50), soil(g), c); finish(g, c, g.m("ADD", n, rw), .15); out["cover"] = m
    # flooded plot: thin brown water with stubble stumps and mud islands
    m, g = start("FieldFlood"); n = g.noise(g.P, .20, 5, .62); mud = g.rng(g.m("ADD", n, g.m("MULTIPLY", g.rng(g.e, .9, 1., .4, 0.), 1.)), .54, .60); mud = g.m("MAXIMUM", mud, g.m("MULTIPLY", g.rng(g.noise(g.P, 3.6, 3, .6), .60, .66), .9)); c = g.mix(mud, (.028, .024, .016), tint(g, two(g, "brown_mud_dry", 2.6, 7.7), (.42, .34, .26))); finish(g, c, g.m("ADD", g.m("MULTIPLY", mud, .6), g.m("MULTIPLY", g.noise(g.P, 1.4, 2), .02)), .06, g.rng(mud, 0, 1, .06, .8)); g.bs.inputs["Specular IOR Level"].default_value = .5; out["flood"] = m
    m, g = start("FieldOrchard"); a = tint(g, two(g, "forrest_ground_01", 2.8, 7.1), (.40, .42, .22)); c = g.mix(g.rng(g.noise(g.P, .35, 4, .65), .40, .60), a, soil(g)); finish(g, c, g.noise(g.P, 1.2, 4, .7), .1); out["orchard"] = m
    m, g = start("FieldCane"); c = g.mix(g.rng(g.noise(g.P, .8, 4), .35, .65), tint(g, two(g, "forest_leaves_03", 1.9, 5.1), (1.4, 1.1, .7)), soil(g)); finish(g, c, g.noise(g.P, 1.8, 4, .7), .1); out["cane"] = m
    # banks: grass on trodden earth
    m, g = start("FieldBank"); a = tint(g, tex(g, "leafy_grass", 2.3, vec=g.P), g.mix(g.noise(g.P, .07, 2), (.34, .42, .14), (.54, .48, .24))); b = tint(g, tex(g, "brown_mud_dry", 1.9, vec=g.P), (.74, .62, .48)); n = g.noise(g.P, .8, 4, .7); c = g.mix(g.rng(g.m("ADD", n, g.rng(g.r, 0, 1, -.08, .1)), .44, .58), b, a); finish(g, c, n, .12); out["bank"] = m
    # valley scrub: ground between the plots, track shoulders, river banks
    m, g = start("ValleyScrub"); a = tint(g, tex(g, "leafy_grass", 3.7, vec=g.P), (.36, .42, .17)); b = tint(g, tex(g, "withered_grass", 5.3, vec=g.P), (.58, .47, .28)); n = g.noise(g.P, .10, 5, .66); c = g.mix(g.rng(n, .40, .60), a, b); c = g.mix(g.rng(g.noise(g.P, .3, 4, .7), .56, .68, 0, .7), c, tint(g, tex(g, "brown_mud_dry", 3.1, vec=g.P), (.6, .5, .4))); z = g.n("ShaderNodeSeparateXYZ"); g.L(g.P, z.inputs[0]); far = g.mix(g.rng(g.noise(g.P, .012, 5, .7), .35, .65), (.085, .080, .035), (.17, .135, .070)); cd = g.n("ShaderNodeCameraData").outputs["View Distance"]; c = g.mix(g.rng(cd, 900, 2600), c, far)
    lit = g.mix(g.rng(g.noise(g.P, .5, 4, .7), .35, .65), tint(g, tex(g, "forest_leaves_03", 2.7, vec=g.P), (.75, .75, .50)), (.030, .040, .012)); c = g.mix(g.rng(g.m("ADD", z.outputs[2], g.m("MULTIPLY", g.m("SUBTRACT", n, .5), 5.)), 6.2, 8.6), c, lit); finish(g, c, n, .3); out["scrub"] = m
    # cutting slopes: late-autumn turf, bleached grass, bare soil and rock ribs; litter outside the cut
    m, g = start("CutGround"); a = tint(g, two(g, "leafy_grass", 2.1, 5.7), g.mix(g.noise(g.P, .05, 2), (.25, .33, .10), (.36, .36, .15))); b = tint(g, two(g, "withered_grass", 2.7, 7.1), (.40, .36, .20)); n = g.noise(g.P, .24, 6, .68); n2 = g.noise(g.P, 1.1, 5, .7); c = g.mix(g.rng(n, .40, .58), a, b); c = g.mix(g.rng(n2, .54, .70, 0, .6), c, tint(g, two(g, "brown_mud_dry", 1.9, 4.7), (.40, .34, .27)))
    nz = g.n("ShaderNodeSeparateXYZ"); g.L(g.n("ShaderNodeNewGeometry").outputs["Normal"], nz.inputs[0]); c = g.mix(g.m("MULTIPLY", g.rng(nz.outputs[2], .62, .50), g.rng(n2, .42, .56)), c, tint(g, tex(g, "aerial_rocks_02", 5.3, vec=g.P), (.75, .70, .62)))
    lit = g.mix(g.rng(g.noise(g.P, .5, 4, .7), .35, .65), tint(g, tex(g, "forest_leaves_03", 2.7, vec=g.P), (.75, .72, .48)), (.034, .042, .014)); cz = g.n("ShaderNodeAttribute", attribute_name="cutzone").outputs["Fac"]; c = g.mix(g.rng(g.m("ADD", cz, g.m("MULTIPLY", g.m("SUBTRACT", n, .5), .8)), .35, .65), lit, c); finish(g, c, g.m("ADD", n2, n), .22); out["cut"] = m
    m, g = start("DirtTrack"); u, v = sep(g); rut = g.rng(g.m("ABSOLUTE", g.m("SUBTRACT", g.m("ABSOLUTE", v), .72)), .16, .36, 1., 0., True); a = tint(g, tex(g, "grass_path_2", 2.6, vec=g.P), (.62, .54, .42)); b = tint(g, tex(g, "leafy_grass", 2.1, vec=g.P), (.40, .44, .18)); c = g.mix(g.rng(g.m("ADD", rut, g.m("MULTIPLY", g.m("SUBTRACT", g.noise(g.P, .9, 4, .7), .5), 1.7)), .30, .62), b, a); finish(g, c, g.m("SUBTRACT", g.noise(g.P, 2., 4, .7), rut), .08); out["track"] = m
    m, g = start("DitchWater"); g.bs.inputs["Base Color"].default_value = (.022, .026, .014, 1); g.bs.inputs["Roughness"].default_value = .07; g.bs.inputs["Specular IOR Level"].default_value = .5; out["ditch"] = m
    return out


def build_tracks(pl, coll, mats, max_d=1500.0, only=None):
    """Dirt tracks (wide gaps) and irrigation ditches (narrow gaps) along the block boundaries."""
    b = _Buf(); w = _Buf(); lines = []
    TR = [q for q in pl.tracks if q[2][1] - q[2][0] >= 12]; M_ = [max(int((q[2][1] - q[2][0]) / 3.0), 2) for q in TR]; cuts = np.cumsum(M_)[:-1]
    CC = warp(np.concatenate([o + t * np.linspace(s0, s1, m)[:, None] for (o, t, (s0, s1), g), m in zip(TR, M_)])); ZZ = W.natural_ground(CC[:, 0], CC[:, 1]); OK = (cam_dist(CC[:, 0], CC[:, 1], pl.F) < max_d) & (_river_dist(CC[:, 0], CC[:, 1]) > 24) & (ZZ < 7.5) & ((CC[:, 0] < 3560) if only is None else only(CC[:, 0], CC[:, 1]))
    for (o, t, _s, gap), m, C, z, ok in zip(TR, M_, np.split(CC, cuts), np.split(ZZ, cuts), np.split(OK, cuts)):
        T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.stack([-T[:, 1], T[:, 0]], 1); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); lines.append((C[ok], gap))
        if gap > 2: prof = ((-1.9, -.05), (-1.25, .14), (-.72, .09), (0, .17), (.72, .09), (1.25, .14), (1.9, -.05)); B = b
        else: prof = ((-.55, -.22), (.55, -.22)); B = w
        k = len(prof); V = np.stack([np.column_stack([C + N * a, z + dz]) for a, dz in prof], 1).reshape(-1, 3); q = np.arange(m - 1)[ok[:-1] & ok[1:]][:, None] * k
        if not len(q): continue
        F = np.concatenate([q + [j, j + k, j + k + 1, j + 1] for j in range(k - 1)]); U = np.stack([np.repeat(L, k), np.tile([p[0] for p in prof], m)], 1); B.add(V, [F[:, ::-1]], [0], U, 1., .5)
    if b.n: b.object("FieldTracks", coll, [mats["track"]])
    if w.n: w.object("FieldDitches", coll, [mats["ditch"]])
    return lines
