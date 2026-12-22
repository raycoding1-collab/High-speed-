"""Plants of a Guangxi valley in late November, grown in code (v4; replaces the blob crowns).

Every tree is a real branch skeleton (trunk -> limbs -> branches -> twigs) carrying individual folded leaves; no alpha
cards, so crowns have true gaps, edges and shadows and cost little to trace.  Each species comes in several seeds and
two or three levels of detail (fewer, larger leaves for the far ones; the same crown outline and leaf area).

Leaf vertices carry 'tint' (0..1, per leaf cluster) and 'depth' (0 inside .. 1 at the crown surface).
"""
import math

import bpy
import numpy as np

from .bl import new_mesh_object

UP = np.array([0.0, 0.0, 1.0])


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _frame(t):
    """Two unit vectors normal to each tangent t (n,3)."""
    a = np.where(np.abs(t[..., 2:3]) < .9, UP, np.array([1.0, 0, 0])); u = _unit(np.cross(t, a)); return u, np.cross(t, u)


def _grow(p0, d0, L, n, up, wob, rng):
    """Batch of curved shoots: start p0 (m,3), direction d0, length L (m,), n segments, upward pull, wobble -> (m,n+1,3)."""
    m = len(p0); P = np.zeros((m, n + 1, 3)); P[:, 0] = p0; d = _unit(d0)
    for k in range(n):
        d = _unit(d + np.asarray(up).reshape(-1, 1) * UP / n + rng.normal(0, wob, (m, 3))); P[:, k + 1] = P[:, k] + d * (L / n)[:, None]
    return P


def _spawn(P, count, t0, t1, ang, rng, golden=True, flat=0.0):
    """Child origins and directions along each parent shoot; ang = opening angle (deg) at t0 and t1."""
    m, n1 = P.shape[:2]; t = (np.arange(count) + rng.uniform(.1, .9, (m, count))) / count; t = t0 + (t1 - t0) * t; x = t * (n1 - 1); i = np.minimum(x.astype(int), n1 - 2); f = (x - i)[..., None]
    q = np.take_along_axis(P, i[..., None], 1); r = np.take_along_axis(P, i[..., None] + 1, 1); o = q + (r - q) * f; T = _unit(r - q); u, v = _frame(T)
    az = (np.arange(count) * 2.39996 + rng.uniform(0, 6.28, (m, 1)) + rng.normal(0, .35, (m, count)))[..., None]; a = np.radians(ang[0] + (ang[1] - ang[0]) * (t - t0) / max(t1 - t0, 1e-6))[..., None]
    s = np.cos(az) * u + np.sin(az) * v; s[..., 2] *= 1 - flat; d = np.cos(a) * T + np.sin(a) * _unit(s)
    return o.reshape(-1, 3), d.reshape(-1, 3), t.ravel(), np.repeat(np.arange(m), count)


class Plant:
    def __init__(self): self.V, self.F, self.M, self.A, self.n = [], [], [], [], 0

    def add(self, V, F, mat, tint=.5, depth=.5):
        F = np.asarray(F); V = np.asarray(V, np.float32).reshape(-1, 3); A = np.zeros((len(V), 2), np.float32); A[:, 0] = tint; A[:, 1] = depth
        self.V.append(V); self.F.append((F + self.n, mat)); self.A.append(A); self.n += len(V)

    def tubes(self, P, r0, r1, sides, mat):
        """Tapered tubes along shoots P (m,n,3)."""
        m, n = P.shape[:2]; T = _unit(np.gradient(P, axis=1)); u, v = _frame(T); a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        r = (np.asarray(r0).reshape(-1, 1) + (np.asarray(r1) - np.asarray(r0)).reshape(-1, 1) * np.linspace(0, 1, n) ** .8)[..., None, None]
        V = P[:, :, None] + r * (np.cos(a)[None, None, :, None] * u[:, :, None] + np.sin(a)[None, None, :, None] * v[:, :, None])
        i = np.arange(m * n * sides).reshape(m, n, sides); j = np.roll(i, -1, 2); F = np.stack([i[:, :-1], j[:, :-1], j[:, 1:], i[:, 1:]], -1).reshape(-1, 4); self.add(V, F, mat)

    def leaves(self, o, axis, nor, L, W, mat, tint, depth, fold=.25, droop=.0):
        """Folded rhombic leaves: base o, direction axis, face normal nor, length L, width W."""
        n = len(o); ax = _unit(axis); s = _unit(np.cross(nor, ax)); nn = np.cross(ax, s); L = np.broadcast_to(L, n)[:, None]; W = np.broadcast_to(W, n)[:, None]
        mid = o + ax * L * .45; V = np.stack([o, mid + s * W / 2 + nn * W * fold / 2, o + ax * L - UP * L * droop, mid - s * W / 2 + nn * W * fold / 2], 1)
        i = np.arange(n)[:, None] * 4; F = np.concatenate([i + [0, 1, 2], i + [0, 2, 3]])
        if L.max() > 1.0 and mat == 1 and fold == .26: V = V[:, [0, 1, 2]]; F = np.arange(n)[:, None] * 3 + [0, 1, 2]; self.add(V, F, mat, np.repeat(tint, 3), np.repeat(depth, 3)); return
        self.add(V, F, mat, np.repeat(tint, 4), np.repeat(depth, 4))

    def mesh(self, name, mats):
        V = np.concatenate(self.V); A = np.concatenate(self.A); me = bpy.data.meshes.new(name); nl = sum(f.size for f, _ in self.F); npoly = sum(len(f) for f, _ in self.F)
        me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(nl); me.polygons.add(npoly)
        me.loops.foreach_set("vertex_index", np.concatenate([f.ravel() for f, _ in self.F]).astype(np.int32)); st = np.concatenate([np.full(len(f), f.shape[1]) for f, _ in self.F]); me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(st)[:-1]]).astype(np.int32))
        me.polygons.foreach_set("material_index", np.concatenate([np.full(len(f), m) for f, m in self.F]).astype(np.int32)); me.polygons.foreach_set("use_smooth", np.ones(npoly, bool))
        for k, q in enumerate(("tint", "depth")): me.attributes.new(q, "FLOAT", "POINT").data.foreach_set("value", A[:, k])
        for m in mats: me.materials.append(m)
        me.update(); return me


def _foliage(pl, tips, dirs, centre, rad, per, L, W, spread, rng, out=.8, up=.6, droop=0., fold=.25, mat=1, hang=0.):
    """Leaves in tufts round the twig tips; normals lean outwards and up (that is what gives crowns their shading)."""
    m = len(tips); o = np.repeat(tips, per, 0) + rng.normal(0, spread, (m * per, 3)); ct = np.clip(rng.normal(.5, .22, m), 0, 1); q = (o - centre) / rad; dep = np.clip(np.linalg.norm(q, axis=1), 0, 1.2) / 1.2
    nor = _unit(_unit(q) * out + UP * up + rng.normal(0, .55, o.shape)); ax = _unit(np.repeat(dirs, per, 0) * .5 + rng.normal(0, .8, o.shape) - UP * hang)
    pl.leaves(o, ax, nor, L * rng.uniform(.7, 1.25, len(o)), W * rng.uniform(.75, 1.2, len(o)), mat, np.clip(np.repeat(ct, per) + rng.normal(0, .12, len(o)), 0, 1), dep, fold, droop)


def broadleaf(seed, H=10.0, W=9.0, leaf=.17, per=9, twigs=1.0, base=.22, name="Broad", mats=(), limbs=11, open_=0.0):
    """Camphor / banyan / tallow: short trunk, billowing crown made of several rounded masses."""
    rng = np.random.default_rng(seed); pl = Plant(); tr = _grow(np.zeros((1, 3)), np.array([[rng.normal(0, .06), rng.normal(0, .06), 1.]]), np.array([H * .80]), 9, .15, .07, rng)
    pl.tubes(tr[:, ::1 if leaf < .9 else 3], [H * .022 + .05], [.03], 9 if leaf < .9 else 3, 0)
    o, d, t, _ = _spawn(tr, limbs, base, .97, (68, 28), rng); L = W * .5 * (.55 + .75 * np.sin(np.pi * np.clip((t - base) / (1.05 - base), .02, 1) ** .75)) * rng.uniform(.75, 1.15, len(o)); lb = _grow(o, d, L, 6, .45, .10, rng); wood = leaf < .9
    if wood: pl.tubes(lb, .035 + L * .013, .018, 6, 0)
    k2 = max(4, int(7 * twigs)); o, d, t, pi = _spawn(lb, k2, .28, 1., (58, 40), rng); L2 = L[pi] * (.62 - .25 * t) * rng.uniform(.7, 1.2, len(o)); br = _grow(o, d, L2, 4, .35, .12, rng)
    if wood: pl.tubes(br, .022, .008, 4, 0)
    k3 = max(2, int(6 * twigs)); o, d, t, pi = _spawn(br, k3, .25, 1., (55, 35), rng); L3 = np.maximum(L2[pi] * .5, .25) * rng.uniform(.6, 1.2, len(o)); tw = _grow(o, d, L3, 2, .3, .1, rng)
    if leaf < .25: pl.tubes(tw, .009, .004, 3, 0)
    tips = np.concatenate([tw[:, 2], tw[:, 1], br[:, -1], lb[:, -1]]); dirs = _unit(np.concatenate([tw[:, 2] - tw[:, 1], tw[:, 1] - tw[:, 0], br[:, -1] - br[:, -2], lb[:, -1] - lb[:, -2]]))
    if open_: k = rng.random(len(tips)) > open_; tips, dirs = tips[k], dirs[k]
    c = np.array([tr[0, 5, 0], tr[0, 5, 1], H * .58]); _foliage(pl, tips, dirs, c, np.array([W / 2, W / 2, H * .46]), per, leaf, leaf * (.52 if leaf < .9 else .95), leaf * (1.25 if leaf < .9 else .8), rng, fold=.25 if leaf < .9 else .26)
    return pl.mesh(f"{name}{seed}", mats)


def eucalyptus(seed, H=17.0, leaf=.27, per=24, name="Euc", mats=()):
    """Plantation eucalyptus: pale pole, high narrow airy crown, hanging leaves."""
    rng = np.random.default_rng(seed); pl = Plant(); tr = _grow(np.zeros((1, 3)), np.array([[rng.normal(0, .03), rng.normal(0, .03), 1.]]), np.array([H * .95]), 14, .1, .022, rng); pl.tubes(tr, [H * .0085 + .02], [.015], 8, 0)
    o, d, t, _ = _spawn(tr, 26, .42, .99, (52, 25), rng); L = H * .17 * (1.05 - .75 * (t - .42) / .57) * rng.uniform(.6, 1.2, len(o)); lb = _grow(o, d, L, 5, .35, .10, rng); pl.tubes(lb, .012 + L * .008, .006, 5, 0)
    o, d, t, pi = _spawn(lb, 7, .3, 1., (45, 30), rng); L2 = L[pi] * .38 * rng.uniform(.6, 1.2, len(o)); br = _grow(o, d, L2, 3, -.25, .15, rng); 
    if leaf < .3: pl.tubes(br, .008, .003, 3, 0)
    tips = np.concatenate([br[:, 3], br[:, 2]]); dirs = _unit(np.concatenate([br[:, 3] - br[:, 2], br[:, 2] - br[:, 1]]))
    _foliage(pl, tips, dirs, np.array([0, 0, H * .72]), np.array([H * .15, H * .15, H * .3]), per, leaf, leaf * .20, leaf * .85, rng, out=.6, up=.2, hang=.9, droop=.12); return pl.mesh(f"{name}{seed}", mats)


def bamboo(seed, H=11.0, culms=46, leaf=.28, per=9, name="Bamboo", mats=()):
    """Phoenix-tail bamboo of the Li River: a dense clump of arching culms, plumes nodding outwards."""
    rng = np.random.default_rng(seed); pl = Plant(); r = 1.15 * np.sqrt(rng.random(culms)); a = rng.uniform(0, 6.28, culms); p = np.stack([r * np.cos(a), r * np.sin(a), 0 * r], 1); out = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    L = H * rng.uniform(.72, 1.12, culms); n = 14; P = np.zeros((culms, n + 1, 3)); P[:, 0] = p; d = _unit(UP + out * (.07 + .16 * (r / 1.15)[:, None]) + rng.normal(0, .05, (culms, 3))); bend = rng.uniform(.6, 1.5, culms)[:, None]
    for k in range(n):
        f = (k / n) ** 2.4; d = _unit(d + (out * .16 - UP * .30) * f * bend + rng.normal(0, .012, (culms, 3))); P[:, k + 1] = P[:, k] + d * (L / n)[:, None]
    pl.tubes(P, .042, .006, 5, 0)
    k = 17; o, d, t, pi = _spawn(P, k, .24, 1., (62, 38), rng); L2 = 1.25 * (1.1 - .55 * t) * rng.uniform(.6, 1.25, len(o)); br = _grow(o, d, L2, 3, -.55, .1, rng)
    if leaf < .3: pl.tubes(br, .006, .002, 3, 0)
    tips = np.concatenate([br[:, 3], br[:, 2], br[:, 1]]); dirs = _unit(np.concatenate([br[:, 3] - br[:, 2], br[:, 2] - br[:, 1], br[:, 1] - br[:, 0]]))
    _foliage(pl, tips, dirs, np.array([0, 0, H * .5]), np.array([3.2, 3.2, H * .55]), per, leaf, leaf * .14, leaf * .7, rng, out=.4, up=.5, hang=.7, droop=.15); return pl.mesh(f"{name}{seed}", mats)


def conifer(seed, H=13.0, W=4.6, leaf=.22, per=8, name="Pine", mats=(), base=.28, flat=.6, layers=30, up=.25, needle=.10, pts=6):
    """Masson pine / Chinese fir / dawn redwood by parameters: whorled flat limbs with tufts of needles."""
    rng = np.random.default_rng(seed); pl = Plant(); tr = _grow(np.zeros((1, 3)), np.array([[rng.normal(0, .04), rng.normal(0, .04), 1.]]), np.array([H * .97]), 12, .1, .03, rng); pl.tubes(tr, [H * .011 + .03], [.012], 8, 0)
    o, d, t, _ = _spawn(tr, layers, base, .985, (84, 48), rng); L = W * .5 * np.clip(1.12 - (t - base) / (1 - base), .10, 1) ** .8 * rng.uniform(.6, 1.15, len(o)); lb = _grow(o, d, L, 5, up, .07, rng); pl.tubes(lb, .010 + L * .012, .006, 5, 0)
    o, d, t, pi = _spawn(lb, pts, .25, 1., (60, 35), rng, flat=flat); L2 = L[pi] * .45 * rng.uniform(.5, 1.1, len(o)); br = _grow(o, d, L2, 2, .3, .08, rng)
    if leaf < .3: pl.tubes(br, .007, .003, 3, 0)
    tips = np.concatenate([br[:, 2], br[:, 1], lb[:, -1]]); dirs = _unit(np.concatenate([br[:, 2] - br[:, 1], br[:, 1] - br[:, 0], lb[:, -1] - lb[:, -2]]))
    _foliage(pl, tips, dirs, np.array([0, 0, H * .5]), np.array([W / 2, W / 2, H * .5]), per, leaf, leaf * needle, leaf * .45, rng, out=.4, up=.8, fold=.1); return pl.mesh(f"{name}{seed}", mats)


def shrub(seed, H=1.6, W=1.8, leaf=.10, per=9, stems=9, name="Shrub", mats=(), fruit=0):
    rng = np.random.default_rng(seed); pl = Plant(); a = rng.uniform(0, 6.28, stems); d = np.stack([np.cos(a) * .75, np.sin(a) * .75, np.full(stems, 1.)], 1) + rng.normal(0, .2, (stems, 3)); p = np.zeros((stems, 3)); p[:, 2] = .06 * H
    L = np.hypot(H, W / 2) * .72 * rng.uniform(.7, 1.1, stems); lb = _grow(p, d, L, 4, .5, .12, rng); pl.tubes(lb, .012 + .012 * H, .006, 5, 0); o, d, t, pi = _spawn(lb, 8, .22, 1., (60, 35), rng); L2 = L[pi] * .42 * rng.uniform(.6, 1.2, len(o)); br = _grow(o, d, L2, 3, .4, .14, rng)
    tips = np.concatenate([br[:, 3], br[:, 2], br[:, 1], lb[:, -1]]); dirs = _unit(np.concatenate([br[:, 3] - br[:, 2], br[:, 2] - br[:, 1], br[:, 1] - br[:, 0], lb[:, -1] - lb[:, -2]]))
    _foliage(pl, tips, dirs, np.array([0, 0, H * .5]), np.array([W / 2, W / 2, H * .5]), per, leaf, leaf * .5, leaf * 1.3, rng)
    if fruit:
        q = tips[rng.choice(len(tips), fruit)] + rng.normal(0, .05, (fruit, 3)); u = _unit(q - [0, 0, H * .45]); q = q + u * .06; e = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) * .038; V = (q[:, None] + e).reshape(-1, 3)
        f = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]); pl.add(V, (np.arange(fruit)[:, None, None] * 6 + f).reshape(-1, 3), 2)
    return pl.mesh(f"{name}{seed}", mats)


def _blades(pl, o, ax, L, W, bend, rng, mat, tint, n=3):
    """Arching grass blades (n segments, tapering)."""
    m = len(o); ax = _unit(ax); h = _unit(ax * [1, 1, 0] + 1e-4); s = _unit(np.cross(ax, UP) + 1e-6); P = [o]; d = ax
    for k in range(n): d = _unit(d + (h * .45 - UP * .75) * np.asarray(bend).reshape(-1, 1) / n); P.append(P[-1] + d * (L / n)[:, None])
    P = np.stack(P, 1); w = np.array([1., .85, .5, .02])[None, :n + 1, None] if n == 3 else np.linspace(1, .02, n + 1)[None, :, None]; W = np.broadcast_to(W, m)[:, None, None]
    V = np.stack([P + s[:, None] * W * w / 2, P - s[:, None] * W * w / 2], 2).reshape(-1, 3); i = np.arange(m)[:, None] * 2 * (n + 1); F = np.concatenate([i + [2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(n)]); dep = np.tile(np.repeat(np.linspace(0, 1, n + 1), 2), m); pl.add(V, F, mat, np.repeat(tint, 2 * (n + 1)), dep)


def grass_patch(seed, R=.5, blades=130, H=.38, name="Grass", mats=(), wide=.012, lean=.5):
    rng = np.random.default_rng(seed); pl = Plant(); r = R * np.sqrt(rng.random(blades)); a = rng.uniform(0, 6.28, blades); o = np.stack([r * np.cos(a), r * np.sin(a), 0 * r - .02], 1); ax = np.stack([rng.normal(0, lean, blades), rng.normal(0, lean, blades), np.ones(blades)], 1)
    _blades(pl, o, ax, H * rng.lognormal(0, .35, blades) * (1.1 - .5 * r / R), wide * rng.uniform(.7, 1.4, blades), rng.uniform(.3, 1.4, blades), rng, 0, rng.random(blades)); return pl.mesh(f"{name}{seed}", mats)


def grass_strip(seed, L=2.4, tufts=7, name="BankGrass", mats=()):
    """A 2.4 m run of bank grass: uneven tufts along the crest and down both sides."""
    rng = np.random.default_rng(seed); pl = Plant()
    for k in range(tufts):
        c = np.array([rng.uniform(-L / 2, L / 2), rng.normal(0, .26), 0]); b = int(rng.integers(26, 60)); r = .26 * np.sqrt(rng.random(b)); a = rng.uniform(0, 6.28, b); o = c + np.stack([r * np.cos(a), r * np.sin(a), 0 * r - .05], 1); ax = np.stack([rng.normal(0, .5, b), rng.normal(0, .5, b), np.ones(b)], 1); h = rng.uniform(.18, .48)
        _blades(pl, o, ax, h * rng.lognormal(0, .3, b), .016 * rng.uniform(.7, 1.4, b), rng.uniform(.3, 1.4, b), rng, 0, np.clip(rng.uniform(.1, .7) + rng.normal(0, .2, b), 0, 1), n=2)
    return pl.mesh(f"{name}{seed}", mats)


def stubble_patch(seed, S=2.0, row=.25, step=.20, H=.17, name="Stubble", mats=(), straws=5, green=.25, litter=60):
    """Rice stubble cut by a combine: clumps in rows, a few green regrowth shoots, loose straw."""
    rng = np.random.default_rng(seed); pl = Plant(); x = np.arange(-S / 2, S / 2, step); y = np.arange(-S / 2, S / 2, row); X, Y = np.meshgrid(x, y); c = np.stack([X.ravel(), Y.ravel()], 1) + rng.normal(0, .022, (X.size, 2)); n = len(c) * straws
    o = np.repeat(np.concatenate([c, np.full((len(c), 1), -.01)], 1), straws, 0) + rng.normal(0, .022, (n, 3)) * [1, 1, 0]; ax = np.stack([rng.normal(0, .22, n), rng.normal(0, .22, n), np.ones(n)], 1); g = rng.random(n) < green
    _blades(pl, o, ax, H * rng.uniform(.6, 1.2, n) * np.where(g, 1.35, 1), .014, np.where(g, .8, .1), rng, 0, np.where(g, .95, rng.uniform(0, .5, n)), n=2)
    m = litter; o = np.stack([rng.uniform(-S / 2, S / 2, m), rng.uniform(-S / 2, S / 2, m), rng.uniform(.02, .10, m)], 1); a = rng.uniform(0, 6.28, m); ax = np.stack([np.cos(a), np.sin(a), rng.normal(0, .15, m)], 1); _blades(pl, o, ax, rng.uniform(.25, .6, m), .016, rng.uniform(0, .2, m), rng, 0, rng.uniform(.1, .5, m), n=2); return pl.mesh(f"{name}{seed}", mats)


def crop_row(seed, L=2.0, kind="cabbage", name="Crop", mats=()):
    """Two metres of a vegetable bed: plants in 3 lines across a 1 m bed."""
    rng = np.random.default_rng(seed); pl = Plant(); sp = dict(cabbage=.42, greens=.22, garlic=.13)[kind]; x = np.arange(-L / 2, L / 2, sp); y = np.array([-.33, 0, .33]); X, Y = np.meshgrid(x, y); c = np.stack([X.ravel() + rng.normal(0, .03, X.size), Y.ravel() + rng.normal(0, .03, X.size)], 1); c = c[rng.random(len(c)) > .06]
    k = dict(cabbage=13, greens=9, garlic=6)[kind]; n = len(c) * k; o = np.repeat(np.concatenate([c, np.zeros((len(c), 1))], 1), k, 0); a = np.tile(np.arange(k) * 2.4, len(c)) + rng.uniform(0, 6.28, n) * .15; el = np.tile(np.linspace(.25, 1.1, k), len(c)); size = np.repeat(rng.uniform(.75, 1.2, len(c)), k)
    ax = np.stack([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)], 1); q = dict(cabbage=(.24, .17), greens=(.20, .09), garlic=(.32, .014))[kind]
    if kind == "garlic": _blades(pl, o, ax + UP * .8, q[0] * size, q[1], rng.uniform(.3, 1, n), rng, 0, rng.random(n))
    else: pl.leaves(o, ax, np.cross(np.cross(ax, UP), ax) , q[0] * size, q[1] * size, 0, np.clip(np.repeat(rng.random(len(c)), k) + rng.normal(0, .1, n), 0, 1), np.tile(np.linspace(1, .4, k), len(c)), .3, .1)
    return pl.mesh(f"{name}{seed}", mats)


def cane_patch(seed, S=1.6, H=2.7, n=26, name="Cane", mats=()):
    """Sugar cane, almost ripe: dense stalks, arching leaves, dry skirts."""
    rng = np.random.default_rng(seed); pl = Plant(); o = np.stack([rng.uniform(-S / 2, S / 2, n), rng.uniform(-S / 2, S / 2, n), np.zeros(n)], 1); d = UP + rng.normal(0, .10, (n, 3)); L = H * .72 * rng.uniform(.75, 1.1, n); P = _grow(o, d, L, 4, 0, .03, rng); pl.tubes(P, .018, .012, 4, 0); k = 13; m = n * k; f = np.tile(np.linspace(.15, 1, k), n)
    x = f * 4; i = np.minimum(x.astype(int), 3); b = np.repeat(np.arange(n), k); q = P[b, i] + (P[b, i + 1] - P[b, i]) * (x - i)[:, None]; a = np.tile(np.arange(k) * 2.6, n) + rng.uniform(0, .8, m); ax = np.stack([np.cos(a) * .55, np.sin(a) * .55, np.full(m, 1.)], 1); dry = f < .42
    _blades(pl, q, ax, np.where(dry, .8, 1.25) * rng.uniform(.7, 1.15, m), .045, np.where(dry, 3.2, 1.7) * rng.uniform(.7, 1.2, m), rng, 1, np.where(dry, rng.uniform(0, .25, m), rng.uniform(.5, 1, m))); return pl.mesh(f"{name}{seed}", mats)


def banana(seed, H=4.0, stems=6, name="Banana", mats=()):
    rng = np.random.default_rng(seed); pl = Plant(); o = np.stack([rng.normal(0, .8, stems), rng.normal(0, .8, stems), np.zeros(stems)], 1); L = H * .55 * rng.uniform(.6, 1.1, stems); P = _grow(o, UP + rng.normal(0, .07, (stems, 3)), L, 4, 0, .02, rng); pl.tubes(P, .13, .07, 8, 0); k = 8; m = stems * k; q = np.repeat(P[:, -1], k, 0); a = np.tile(np.arange(k) * 2.4, stems) + rng.uniform(0, 6.28, stems).repeat(k); el = np.tile(np.linspace(.35, 1.4, k), stems)
    ax = np.stack([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)], 1); _blades(pl, q, ax, 2.1 * rng.uniform(.7, 1.1, m), .50, rng.uniform(.9, 1.8, m), rng, 1, rng.uniform(.3, 1, m), n=5); return pl.mesh(f"{name}{seed}", mats)


# ------------------------------------------------------------------ materials
def leaf_material(name, dark, light, tip=None, trans=.35, rough=.55, autumn=None, autumn_share=0.0, var=.24, spec=.18, per=None):
    """Two-sided leaf: reflection + transmission; colour by cluster tint, crown depth and plant.  autumn = list of colours
    given to a share of the plants."""
    from .skin import G
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; g = G(nt); L = nt.links.new; bs = nt.nodes["Principled BSDF"]; out = nt.nodes["Material Output"]
    a = lambda k: g.n("ShaderNodeAttribute", attribute_name=k).outputs["Fac"]; tint, dep = a("tint"), a("depth"); oi = a(per) if per else g.n("ShaderNodeObjectInfo").outputs["Random"]
    col = g.mix(tint, dark, light)
    if tip: col = g.mix(g.m("MULTIPLY", g.rng(tint, .62, .95), .8), col, tip)
    if autumn:
        n = g.n("ShaderNodeValToRGB"); n.color_ramp.interpolation = "LINEAR"; e = n.color_ramp.elements
        while len(e) < len(autumn): e.new(.5)
        for i, c in enumerate(autumn): e[i].position = i / max(len(autumn) - 1, 1); e[i].color = (*c, 1)
        L(g.m("FRACT", g.m("ADD", g.m("MULTIPLY", oi, 17.3), g.m("MULTIPLY", tint, .35))), n.inputs[0]); col = g.mix(g.m("LESS_THAN", oi, autumn_share), col, n.outputs[0])
    h = g.n("ShaderNodeHueSaturation"); L(g.rng(g.m("FRACT", g.m("MULTIPLY", oi, 7.7)), 0, 1, .485, .515), h.inputs["Hue"]); L(g.m("MULTIPLY", g.rng(g.m("FRACT", g.m("MULTIPLY", oi, 3.1)), 0, 1, 1 - var, 1 + var), g.rng(dep, .25, .95, .55, 1.08)), h.inputs["Value"]); L(col, h.inputs["Color"]); c = h.outputs[0]
    L(c, bs.inputs["Base Color"]); bs.inputs["Roughness"].default_value = max(rough, .58); bs.inputs["Specular IOR Level"].default_value = spec * .6
    tr = g.n("ShaderNodeBsdfTranslucent"); q = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY"); q.inputs[0].default_value = 1; L(c, q.inputs[6]); q.inputs[7].default_value = (1.7, 1.75, .70, 1); L(q.outputs[2], tr.inputs[0]); mx = g.n("ShaderNodeMixShader"); mx.inputs[0].default_value = trans; L(bs.outputs[0], mx.inputs[1]); L(tr.outputs[0], mx.inputs[2]); L(mx.outputs[0], out.inputs["Surface"]); return m


def bark_material(name, c0, c1, rough=.9, scale=6.0):
    from .skin import G
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; g = G(nt); bs = nt.nodes["Principled BSDF"]; P = g.n("ShaderNodeTexCoord").outputs["Object"]; n = g.noise(P, scale, 4, .65, (1, 1, .18)); nt.links.new(g.mix(g.rng(n, .35, .65), c0, c1), bs.inputs["Base Color"]); bs.inputs["Roughness"].default_value = rough; nt.links.new(g.bump(n, .02), bs.inputs["Normal"]); return m


def materials():
    g = bpy.data.materials.get
    if g("LeafCamphor"): return {k: g(v) for k, v in _NAMES.items()}
    leaf_material("LeafCamphor", (.022, .040, .010), (.062, .088, .020), (.13, .14, .035), trans=.30, rough=.38)
    leaf_material("LeafGrove", (.030, .046, .012), (.080, .098, .024), (.16, .15, .04), trans=.35, autumn=[(.30, .055, .012), (.38, .13, .015), (.36, .22, .035), (.20, .07, .02)], autumn_share=.13)
    leaf_material("LeafEuc", (.045, .060, .030), (.105, .120, .058), (.17, .13, .06), trans=.35, rough=.5)
    leaf_material("LeafBamboo", (.055, .070, .014), (.135, .145, .034), (.24, .20, .06), trans=.45, rough=.5)
    leaf_material("LeafCitrus", (.016, .036, .010), (.044, .074, .016), (.09, .12, .025), trans=.22, rough=.30, var=.15)
    leaf_material("LeafPine", (.024, .036, .012), (.060, .074, .024), (.12, .11, .04), trans=.18, rough=.55)
    leaf_material("LeafRedwood", (.10, .035, .012), (.24, .085, .022), (.30, .14, .035), trans=.35, rough=.6)
    leaf_material("LeafKarst", (.017, .030, .009), (.048, .066, .018), (.10, .10, .03), trans=.25, rough=.45, autumn=[(.22, .07, .018), (.20, .13, .03)], autumn_share=.05, var=.30, per="plant")
    leaf_material("LeafGrass", (.055, .070, .018), (.150, .150, .045), (.30, .24, .11), trans=.45, rough=.6, var=.3)
    leaf_material("LeafStraw", (.36, .27, .13), (.25, .19, .085), (.085, .120, .022), trans=.30, rough=.7, var=.15)
    leaf_material("LeafVeg", (.030, .070, .016), (.085, .145, .035), (.14, .20, .06), trans=.30, rough=.45, var=.18)
    leaf_material("LeafCane", (.30, .22, .10), (.105, .135, .030), (.17, .19, .05), trans=.40, rough=.5, var=.15)
    leaf_material("LeafBanana", (.060, .095, .016), (.120, .160, .030), (.26, .19, .05), trans=.45, rough=.4)
    bark_material("BarkGrey", (.045, .038, .028), (.115, .10, .075)); bark_material("BarkPale", (.115, .098, .072), (.25, .225, .175), scale=3.); bark_material("BarkCulm", (.075, .095, .028), (.17, .18, .06), .5, 9.); bark_material("BarkPine", (.045, .028, .018), (.12, .070, .042))
    from . import materials as M
    M.principled("OrangeFruit", (.62, .19, .012), 0., .42)
    return {k: g(v) for k, v in _NAMES.items()}


_NAMES = dict(camphor="LeafCamphor", grove="LeafGrove", euc="LeafEuc", bamboo="LeafBamboo", citrus="LeafCitrus", pine="LeafPine", redwood="LeafRedwood", karst="LeafKarst", grass="LeafGrass", straw="LeafStraw", veg="LeafVeg", cane="LeafCane", banana="LeafBanana",
              bark="BarkGrey", pale="BarkPale", culm="BarkCulm", pinebark="BarkPine", fruit="OrangeFruit")


def library(coll, which=None):
    """{species: [objects]} hidden source objects.  Species with _m / _f are the middle and far levels of detail."""
    M = materials(); m = lambda *k: [M[q] for q in k]; out = {}
    S = dict(
        camphor=lambda: [broadleaf(s, H, W, .21, 24, 1.25, .2, "Camphor", m("bark", "camphor"), 13) for s, H, W in ((1, 11, 11), (2, 9, 8.5), (3, 13, 12))],
        grove=lambda: [broadleaf(s, H, W, .18, 20, 1.15, .3, "Grove", m("bark", "grove"), 10, o) for s, H, W, o in ((11, 9, 6.5, .1), (12, 7.5, 6, .2), (13, 11, 7, .1), (14, 8, 5, .35))],
        euc=lambda: [eucalyptus(s, H, mats=m("pale", "euc")) for s, H in ((21, 17), (22, 14.5), (23, 19))],
        bamboo=lambda: [bamboo(s, H, c, mats=m("culm", "bamboo")) for s, H, c in ((31, 11, 46), (32, 9, 34), (33, 12.5, 58))],
        citrus=lambda: [shrub(s, 2.1, 2.5, .14, 30, 12, "Citrus", m("bark", "citrus", "fruit"), 60) for s in (41, 42, 43)],
        pine=lambda: [conifer(s, H, 5.6, .32, 26, "Pine", m("pinebark", "pine"), base=.38, flat=.5) for s, H in ((51, 13), (52, 10), (53, 15))],
        redwood=lambda: [conifer(s, H, 4.4, .27, 20, "Redwood", m("pinebark", "redwood"), base=.14, flat=.7, layers=44, up=.35, needle=.22) for s, H in ((61, 15), (62, 13))],
        shrub=lambda: [shrub(s, H, W, .13, 22, 9, "Shrub", m("bark", "grove")) for s, H, W in ((71, 1.5, 1.9), (72, 2.2, 2.2), (73, .9, 1.5))],
        grass=lambda: [grass_patch(s, R, 150, H, "Grass", m("grass")) for s, R, H in ((81, .5, .34), (82, .45, .5), (83, .6, .26))],
        bank=lambda: [grass_strip(s, mats=m("grass")) for s in (84, 85, 86, 87)],
        stubble4=lambda: [stubble_patch(s, 4.0, mats=m("straw"), green=g, straws=4, litter=200) for s, g in ((103, .1), (104, .3))], cane4=lambda: [cane_patch(s, 3.6, n=120, mats=m("culm", "cane")) for s in (114, 115)],
        reed=lambda: [grass_patch(s, .5, 90, H, "Reed", m("grass"), .022, .3) for s, H in ((91, 1.5), (92, 1.1))],
        stubble=lambda: [stubble_patch(s, mats=m("straw"), green=g) for s, g in ((101, .1), (102, .3))], cane=lambda: [cane_patch(s, mats=m("culm", "cane")) for s in (111, 112, 113)],
        cabbage=lambda: [crop_row(s, 2., "cabbage", "Cabbage", m("veg")) for s in (121, 122)], greens=lambda: [crop_row(s, 2., "greens", "Greens", m("veg")) for s in (123, 124)], garlic=lambda: [crop_row(s, 2., "garlic", "Garlic", m("veg")) for s in (125, 126)], banana=lambda: [banana(s, mats=m("culm", "banana")) for s in (131, 132)],
        camphor_m=lambda: [broadleaf(s, H, W, .40, 12, .8, .2, "CamphorM", m("bark", "camphor"), 11) for s, H, W in ((1, 11, 11), (2, 9, 8.5), (3, 13, 12))], grove_m=lambda: [broadleaf(s, H, W, .36, 11, .75, .3, "GroveM", m("bark", "grove"), 9, o) for s, H, W, o in ((11, 9, 6.5, .1), (12, 7.5, 6, .2), (13, 11, 7, .1))],
        euc_m=lambda: [eucalyptus(s, H, .55, 9, "EucM", m("pale", "euc")) for s, H in ((21, 17), (22, 14.5))], bamboo_m=lambda: [bamboo(s, H, 26, .60, 5, "BambooM", m("culm", "bamboo")) for s, H in ((31, 11), (32, 9))], pine_m=lambda: [conifer(s, H, 5.6, .62, 13, "PineM", m("pinebark", "pine"), base=.35, flat=.5, layers=20, needle=.16, pts=4) for s, H in ((51, 13), (52, 10), (53, 15))],
        karst=lambda: [broadleaf(s, H, W, 1.25, 2, .1, .06, "KarstTree", m("karst", "karst"), 5) for s, H, W in ((141, 6, 6), (142, 5, 5.6), (143, 7, 5.4), (144, 4.2, 5.4))])
    for k, fn in S.items():
        if which and k not in which: continue
        obs = []
        for me in fn():
            ob = bpy.data.objects.new(me.name, me); coll.objects.link(ob); ob.hide_render = ob.hide_viewport = True; obs.append(ob)
        out[k] = obs
    return out


def scatter(name, objs, pts, coll, seed=0, scale=(.8, 1.2), rot=None, sizes=None, tilt=.04, parent=None, variant=None):
    """Instance the variants in objs over pts (n,3): random variant, heading, lean and size."""
    from . import bl
    pts = np.asarray(pts, float).reshape(-1, 3); rng = np.random.default_rng(seed); n = len(pts); out = []
    if not n: return out
    v = rng.integers(0, len(objs), n) if variant is None else np.asarray(variant); s = rng.uniform(*scale, n) if sizes is None else np.asarray(sizes, float); R = np.stack([rng.normal(0, tilt, n), rng.normal(0, tilt, n), rng.uniform(0, 2 * np.pi, n) if rot is None else np.broadcast_to(rot, n)], 1)
    S = np.stack([s * rng.uniform(.9, 1.1, n), s * rng.uniform(.9, 1.1, n), s * rng.uniform(.9, 1.12, n)], 1)
    for k, o in enumerate(objs):
        m = v == k
        if m.any():
            ob = bl.instancer(f"{name}_{k}", o, pts[m], R[m], S[m] * np.array(o.scale), coll)      # the instancer ignores the object scale
            if parent is not None: ob.parent = parent
            out.append(ob)
    return out


def bake(objs, pts, sizes, seed=0, tilt=.12):
    """Copy plants into one mesh -> V, triangles, tint, depth, plant random (for forests far too large to instance)."""
    rng = np.random.default_rng(seed); src = []
    for o in objs:
        me = o.data; me.calc_loop_triangles(); V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V); T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T); a = []
        for k in ("tint", "depth"): b = np.empty(len(me.vertices), np.float32); me.attributes[k].data.foreach_get("value", b); a.append(b)
        src.append((V.reshape(-1, 3), T.reshape(-1, 3), *a))
    v = rng.integers(0, len(objs), len(pts)); O = [[], [], [], [], []]; n = 0
    for k, (V, T, ti, de) in enumerate(src):
        q = np.where(v == k)[0]; m = len(q)
        if not m: continue
        a = rng.uniform(0, 6.28, m); c, s = np.cos(a), np.sin(a); S = sizes[q][:, None]; X = (c[:, None] * V[:, 0] - s[:, None] * V[:, 1]) * S; Y = (s[:, None] * V[:, 0] + c[:, None] * V[:, 1]) * S; Z = V[:, 2] * S * rng.uniform(.8, 1.15, m)[:, None]; X = X + Z * rng.normal(0, tilt, m)[:, None]; Y = Y + Z * rng.normal(0, tilt, m)[:, None]
        O[0].append(np.stack([X + pts[q, 0:1], Y + pts[q, 1:2], Z + pts[q, 2:3]], -1).reshape(-1, 3)); O[1].append((T[None] + (np.arange(m) * len(V))[:, None, None]).reshape(-1, 3) + n); O[2].append(np.tile(ti, m)); O[3].append(np.tile(de, m)); O[4].append(np.repeat(rng.random(m), len(V))); n += m * len(V)
    return [np.concatenate(o) for o in O]


def baked_mesh(name, B, mat):
    V, T, ti, de, pl = B; me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.loops.add(T.size); me.loops.foreach_set("vertex_index", T.ravel().astype(np.int32)); me.polygons.add(len(T)); me.polygons.foreach_set("loop_start", np.arange(0, T.size, 3, dtype=np.int32))
    for k, a in (("tint", ti), ("depth", de), ("plant", pl)): me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", a.astype(np.float32))
    me.materials.append(mat); me.update(); return me
