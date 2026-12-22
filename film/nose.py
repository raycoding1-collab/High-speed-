"""CR450AF end-car surface, v4 (pure numpy, no Blender).

The v3 shell (trainshape.py) was one smooth loft; the real nose is faceted: a bullet-shaped coupler cover, a
"spear" blade on each flank with razor creases, a concave channel above it, a narrow dark canopy on top.
The feature lines below were triangulated from four photographs (solved cameras, 1-4 px residual, left/right
symmetry, published 3.36 x 3.85 m section; see docs/V4_NOTES.md).  The mesh rows run ALONG those lines, so the
creases are real edges, not texture.

Half section, bottom -> top (y >= 0), rows a..h:
  a bottom centre | b chine | c blade lower edge, then the fin edge down to the skirt | d rear crease of the blade
  facet | e blade upper edge | f lower edge of the dark canopy | g red line | h roof centre
X = distance from the coupling reference (nose tip at X = TIP_X), y = half width, z = above rail.
"""
import numpy as np

from .trainshape import pchip

TIP_X, TIP_Z = 0.30, 1.01
HALF_W, ROOF_Z = 1.68, 3.85
BODY_FROM = 12.0                 # constant section behind this station
SPEAR_X, KNEE_X, FIN_X, APEX_X = 2.69, 3.99, 5.77, 6.10

# feature lines: X -> (y, z)
_T = dict(
    b=[(.30, 0, 1.01), (.36, .12, .89), (.50, .25, .78), (.75, .37, .69), (1.0, .45, .625), (1.36, .53, .56), (1.8, .60, .47), (2.2, .69, .39),
       (2.69, .80, .32), (3.2, .91, .27), (3.99, 1.08, .21), (4.5, 1.18, .18), (5.06, 1.29, .15), (5.77, 1.39, .13), (6.5, 1.40, .16), (8.0, 1.39, .18), (12, 1.39, .18)],
    c=[(.30, 0, 1.01), (.36, .28, 1.01), (.50, .47, 1.02), (.75, .64, 1.02), (1.0, .745, 1.03), (1.36, .84, 1.04), (1.8, .905, 1.05), (2.2, .97, 1.06),
       (2.69, 1.04, 1.08), (3.2, 1.213, 1.111), (3.99, 1.48, 1.16), (4.5, 1.462, .86), (5.06, 1.440, .53), (5.77, 1.41, .19), (6.5, 1.43, .25), (8.0, 1.44, .28), (12, 1.45, .28)],
    d=[(.30, 0, 1.01), (.36, .28, 1.015), (.50, .47, 1.03), (.75, .64, 1.035), (1.0, .745, 1.045), (1.36, .84, 1.055), (1.8, .905, 1.065), (2.2, .97, 1.075),
       (2.69, 1.04, 1.085), (3.2, 1.213, 1.116), (3.99, 1.48, 1.165), (4.5, 1.505, 1.39), (5.06, 1.527, 1.65), (5.77, 1.552, 1.97), (6.10, 1.565, 2.12), (7.2, 1.60, 2.18), (8.7, 1.645, 2.2), (12, 1.677, 2.2)],
    e=[(.30, 0, 1.01), (.36, .278, 1.02), (.50, .465, 1.045), (.75, .635, 1.055), (1.0, .74, 1.065), (1.36, .835, 1.075), (1.8, .90, 1.085), (2.2, .965, 1.09),
       (2.69, 1.035, 1.095), (3.2, 1.10, 1.236), (3.99, 1.226, 1.476), (4.5, 1.307, 1.632), (5.06, 1.395, 1.803), (5.77, 1.508, 2.019), (6.10, 1.56, 2.14), (7.2, 1.595, 2.30), (8.7, 1.64, 2.35), (12, 1.673, 2.4)],
    f=[(.30, 0, 1.01), (.36, .22, 1.07), (.50, .37, 1.15), (.75, .50, 1.25), (1.0, .575, 1.325), (1.36, .625, 1.435), (1.8, .645, 1.58), (2.2, .70, 1.70),
       (2.69, .80, 1.80), (3.2, .90, 1.93), (3.99, 1.045, 2.125), (4.5, 1.12, 2.25), (5.06, 1.20, 2.39), (5.77, 1.265, 2.56), (6.99, 1.315, 2.86), (8.06, 1.35, 3.13), (8.7, 1.38, 3.25), (10.0, 1.43, 3.45), (12, 1.47, 3.58)],
    g=[(.30, 0, 1.01), (.36, .14, 1.10), (.50, .24, 1.20), (.75, .335, 1.32), (1.0, .405, 1.41), (1.36, .485, 1.51), (1.8, .56, 1.63), (2.2, .625, 1.79),
       (2.69, .685, 1.98), (3.2, .745, 2.16), (3.99, .835, 2.42), (4.5, .885, 2.575), (5.06, .935, 2.735), (5.77, .985, 2.93), (7.18, 1.045, 3.30), (8.06, 1.075, 3.475), (9.5, 1.10, 3.66), (10.5, 1.10, 3.72), (12, 1.10, 3.735)],
)
_ZB = [(.30, 1.01), (.36, .89), (.50, .77), (.75, .66), (1.0, .585), (1.36, .505), (1.8, .42), (2.2, .36), (2.69, .31), (3.2, .28), (3.99, .26), (6, .26), (12, .26)]
_ZT = [(.30, 1.01), (.36, 1.125), (.50, 1.24), (.75, 1.385), (1.0, 1.49), (1.36, 1.625), (1.8, 1.83), (2.2, 2.035), (2.69, 2.285), (3.2, 2.535), (3.99, 2.885), (4.5, 3.08), (5.06, 3.26),
       (5.77, 3.45), (6.5, 3.60), (7.2, 3.71), (8.06, 3.80), (8.7, 3.835), (10, 3.855), (12, 3.85)]
# channel depth between e and f (m, pulled inwards), flank concavity between b and c
_CH = [(.3, 0), (1.36, 0), (2.2, .004), (2.69, .008), (3.99, .018), (5.06, .012), (5.77, .005), (6.4, 0), (12, 0)]
_FL = [(.3, 0), (1.36, .0), (2.2, .02), (2.69, .05), (3.2, .10), (3.99, .17), (4.5, .13), (5.06, .06), (5.77, .0), (12, 0)]

# the ledge under the dark canopy: position of its soft crease between e and f (0..1) and its height over the chord
_TM = [(.3, .5), (1.4, .50), (1.8, .51), (2.2, .58), (2.69, .67), (3.2, .70), (4.0, .75), (5.06, .85), (5.77, .90), (6.5, .92), (12, .92)]
_BM = [(.3, 0), (1.2, 0), (1.8, .025), (2.2, .040), (2.69, .052), (4.0, .055), (5.06, .030), (5.77, .014), (6.5, 0), (12, 0)]

ROWS = dict(ab=10, bc=22, cd=18, de=12, ef=22, fg=12, gh=34)
NSEC = sum(ROWS.values()) + 1
_o = np.cumsum([0] + list(ROWS.values()))
IDX = dict(zip("abcdefgh", _o.tolist()))


def _curve(k, X):
    t = np.array(_T[k]); return pchip(t[:, 0], t[:, 1], X), pchip(t[:, 0], t[:, 2], X)


def _tab(t, X):
    t = np.array(t); return pchip(t[:, 0], t[:, 1], X)


def body_y(z):
    """Half width of the constant body section at height z (fitted to the gangway ring in three photos)."""
    z = np.asarray(z, float); zw = 1.55
    u = np.clip((z - zw) / (ROOF_Z - zw), 0, 1); l = np.clip((zw - z) / (zw - 0.18), 0, 1)
    return np.where(z > zw, HALF_W * np.maximum(1 - u ** 4.1, 0) ** (1 / 4.1), HALF_W - 0.29 * l ** 2.6)


def _smooth_edges(n):
    """0..1 with points gathered at both ends (small edge radii at the creases)."""
    t = np.linspace(0, 1, n + 1)
    return t


def _bez(p0, p1, p2, p3, t):
    t = t[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def nose_section(X):
    X = float(np.clip(X, TIP_X, 12.0))
    P = {k: np.concatenate(_curve(k, np.array([X]))) for k in "bcdefg"}
    a = np.array([0.0, float(_tab(_ZB, np.array([X]))[0])]); h = np.array([0.0, float(_tab(_ZT, np.array([X]))[0])])
    ch = float(_tab(_CH, np.array([X]))[0]); fl = float(_tab(_FL, np.array([X]))[0])
    round_ = float(np.clip((2.4 - X) / 1.2, 0, 1)); round_ = round_ * round_ * (3 - 2 * round_)   # 1 on the bullet bill, 0 behind it
    b, c, d, e, f, g = (P[k] for k in "bcdefg")
    out = []
    # a-b: flat bottom, rounded bill underside
    t = np.linspace(0, 1, ROWS["ab"] + 1)
    out.append(_bez(a, a + [b[0] * .5, 0], b - [b[0] * .28, (b[1] - a[1]) * (.45 + .35 * round_)], b, t))
    # b-c: flank under the blade (concave by fl), convex on the bill
    t = np.linspace(0, 1, ROWS["bc"] + 1)
    dz = c[1] - b[1]; dy = c[0] - b[0]
    conv = _bez(b, b + [dy * .55, dz * .18], c - [0, dz * .45], c, t)
    conc = _bez(b, b + [dy * .10 + .01, dz * .35], c - [dy * .55 + fl, dz * .30 - .01], c, t)
    out.append((conv * round_ + conc * (1 - round_))[1:])
    # c-d: body side between fin edge and the blade's rear crease (slight barrel)
    t = np.linspace(0, 1, ROWS["cd"] + 1); s = c + (d - c) * t[:, None]
    bulge = 0.030 * np.clip((d[1] - c[1]) / 1.6, 0, 1) ** 2
    s[:, 0] += 4 * bulge * t * (1 - t); out.append(s[1:])
    # d-e: the planar blade facet
    t = np.linspace(0, 1, ROWS["de"] + 1); out.append((d + (e - d) * t[:, None])[1:])
    # e-f: concave channel above the blade, then the ledge: a soft crease m where the surface turns towards the sky
    tm = float(_tab(_TM, np.array([X]))[0]); bm = float(_tab(_BM, np.array([X]))[0]); k = np.linspace(-1, 1, 13); k = k * np.abs(k) ** .35
    t = np.concatenate([tm * (1 + k[:7]), tm + (1 - tm) * k[7:]]); t = np.concatenate([np.linspace(0, t[1], 7)[:-1], t[1:-1], np.linspace(t[-2], 1, 7)[1:]])
    s = e + (f - e) * t[:, None]
    n = np.array([(f - e)[1], -(f - e)[0]]); ln = np.linalg.norm(n); n = n / ln if ln > 1e-9 else n
    u, v = t / tm, (1 - t) / (1 - tm); r = .10; soft = .5 * (u + v - np.sqrt((u - v) ** 2 + r * r)); soft = np.maximum(soft, 0) * (1 - round_)
    q = np.clip(u, 0, 1); off = bm * soft - ch * 4 * q * (1 - q) + 4 * t * (1 - t) * .10 * ln * round_
    off[0] = off[-1] = 0; s = s + n * off[:, None]; out.append(s[1:])
    # f-g: canopy flank (head lamp, side panel, vent sit here): nearly flat
    t = np.linspace(0, 1, ROWS["fg"] + 1); s = f + (g - f) * t[:, None]
    n = np.array([(g - f)[1], -(g - f)[0]]); ln = np.linalg.norm(n); n = n / ln if ln > 1e-9 else n
    out.append((s + n * (4 * t * (1 - t))[:, None] * 0.05 * ln)[1:])
    # g-h: canopy / hood / windscreen crown
    t = np.linspace(0, 1, ROWS["gh"] + 1)
    gd = (g - f); gd = gd / (np.linalg.norm(gd) + 1e-9)
    if gd[0] > -0.15: gd = np.array([-0.15, 0.99])
    H = h[1] - g[1]
    p1 = g + gd * min(H * 0.62 / max(gd[1], 0.35), g[0] * 0.55 / max(-gd[0], 0.2)); p1[1] = min(p1[1], h[1] - 0.10 * H)
    out.append(_bez(g, p1, np.array([g[0] * 0.52, h[1]]), h, t)[1:])
    return np.concatenate(out)


def body_section():
    """Constant section with the same row layout (rows at the end positions of the feature lines)."""
    zs = [0.18, 0.28, 2.2, 2.4, 3.58, 3.735]
    out = [np.stack([np.linspace(0, 1.33, ROWS["ab"] + 1), np.full(ROWS["ab"] + 1, 0.26)], 1)]
    t = np.linspace(0, 1, ROWS["ab"] + 1)
    out[0] = _bez(np.array([0, .26]), np.array([.9, .26]), np.array([1.30, .17]), np.array([float(body_y(.18)), .18]), t)
    for k, (z0, z1) in zip(("bc", "cd", "de", "ef", "fg"), zip(zs[:-1], zs[1:])):
        z = np.linspace(z0, z1, ROWS[k] + 1)[1:]; out.append(np.stack([body_y(z), z], 1))
    # roof: even spacing in y
    y1 = float(body_y(3.735)); y = np.linspace(y1, 0, ROWS["gh"] + 1)[1:]
    out.append(np.stack([y, 1.55 + (ROOF_Z - 1.55) * np.maximum(1 - (y / HALF_W) ** 4.1, 0) ** (1 / 4.1)], 1))
    return np.concatenate(out)


_BODY = body_section()


def half_section(X):
    """(NSEC, 2) half section at station X: nose lines blended into the constant body over X = 6.5 .. 12."""
    w = float(np.clip((X - 6.5) / (BODY_FROM - 6.5), 0, 1)); w = w * w * (3 - 2 * w)
    if w >= 1:
        return _BODY.copy()
    return nose_section(X) * (1 - w) + _BODY * w


def stations(L_end):
    """Longitudinal stations: dense on the bill, a station exactly on every crease end."""
    a = np.concatenate([TIP_X + np.array([0.0, .002, .005, .010, .018, .028, .042, .06, .08, .105, .135, .17]), np.arange(.50, 2.6, .035), np.arange(2.6, 6.4, .03),
                        np.arange(6.4, 12.0, .10), np.arange(12.0, L_end, .5), [SPEAR_X, KNEE_X, FIN_X, APEX_X, L_end]])
    st = np.unique(np.round(a, 4)); keep = np.concatenate([[True], np.diff(st) > 0.0015])
    return st[keep]


# crease rows and the X range where they are sharp (outside: smooth shading)
CREASES = (("c", SPEAR_X, FIN_X), ("d", KNEE_X, APEX_X - 0.35), ("e", SPEAR_X, APEX_X - 0.35))


def smooth_side(X, z):
    """Half width y at side-elevation point (X, z): inverse lookup used by parts that sit on the skin."""
    hs = half_section(X); up = hs[IDX["b"]:]
    return float(np.interp(z, up[:, 1], up[:, 0]))
