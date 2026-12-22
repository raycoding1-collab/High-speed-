"""Vectorised gradient noise for terrain, rock and plants (numpy, deterministic)."""
import numpy as np

_G = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
               [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]], np.float32)


def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * np.uint32(374761393) + iy.astype(np.uint32) * np.uint32(668265263)
         + iz.astype(np.uint32) * np.uint32(2147483647) + np.uint32(seed * 1274126177 & 0xffffffff))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    return h ^ (h >> np.uint32(16))


def perlin(x, y, z=0.0, seed=0):
    """Gradient noise, about -0.7..0.7."""
    x, y, z = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32), np.asarray(z, np.float32))
    ix, iy, iz = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32), np.floor(z).astype(np.int32)
    fx, fy, fz = x - ix, y - iy, z - iz
    u, v, w = (f * f * f * (f * (f * 6 - 15) + 10) for f in (fx, fy, fz))
    out = np.zeros(x.shape, np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                g = _G[_hash(ix + dx, iy + dy, iz + dz, seed) & np.uint32(15)]
                d = g[..., 0] * (fx - dx) + g[..., 1] * (fy - dy) + g[..., 2] * (fz - dz)
                out += d * (u if dx else 1 - u) * (v if dy else 1 - v) * (w if dz else 1 - w)
    return out


def fbm(x, y, z=0.0, octaves=5, seed=0, gain=0.5, lac=2.03):
    out = 0.0; a = 1.0; f = 1.0; t = 0.0
    for o in range(octaves):
        out = out + a * perlin(np.asarray(x) * f + 17.3 * o, np.asarray(y) * f - 9.1 * o, np.asarray(z) * f + 4.7 * o, seed + o * 101)
        t += a; a *= gain; f *= lac
    return out / t * 1.6


def ridged(x, y, z=0.0, octaves=4, seed=0, gain=0.5, lac=2.1):
    """0..1, sharp crests."""
    out = 0.0; a = 1.0; f = 1.0; t = 0.0
    for o in range(octaves):
        n = 1 - np.abs(perlin(np.asarray(x) * f + 5.1 * o, np.asarray(y) * f + 3.3 * o, np.asarray(z) * f - 7.7 * o, seed + o * 77)) * 2.2
        out = out + a * np.clip(n, 0, 1) ** 2; t += a; a *= gain; f *= lac
    return out / t


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
