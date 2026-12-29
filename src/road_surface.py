"""Polar low-surface estimator. Angles are monotone pseudo-azimuths."""

import math

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def azimuth(x, y):
    u = abs(y) / (abs(x) + abs(y) + 1e-12)
    u = u * (1.27324 + u * (-0.819 + u * (1.092 - 0.546 * u)))
    if x < 0:
        u = 2 - u
    if y < 0:
        u = 4 - u
    return min(2047, int(512 * u))


@njit(cache=True)
def extract_road(p, beams=64):
    """Return point mask, per-sector unit normals, and reusable ray coordinates."""
    n = len(p)
    h = 1.74 if beams >= 64 else 1.84
    cells = np.full((64, 40), 10.0)
    rays = np.empty((n, 3), np.float32)
    mask = np.zeros(n, np.bool_)
    for i in range(n):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        r = math.sqrt(x * x + y * y)
        a = azimuth(x, y)
        rays[i, 0] = r
        rays[i, 1] = a
        rays[i, 2] = z / max(0.1, r)
        if 2 < r < 80 and abs(z + h) < 0.4 + 0.13 * r:
            j, k = a // 32, int(0.5 * r)
            cells[j, k] = min(cells[j, k], z)
    # Seed each sector with its near-field median, then fit z = a*r+b in three passes.
    ab = np.empty((64, 2))
    normals = np.empty((64, 3))
    for j in range(64):
        near = cells[j, :7]
        valid = near[near < 9]
        b = np.median(valid) if len(valid) else -h
        if abs(b + h) > 0.42:
            b = -h
        a = 0.0
        for step in range(3):
            w0, w1, w2, z0, z1 = 3.0, 0.0, 0.0, -3 * h, 0.0
            for k in range(40):
                z = cells[j, k]
                if z > 9:
                    continue
                r = 2 * k + 1
                w = 1.0 / (1.0 + ((z - b - a * r) / (0.19 + 0.015 * r)) ** 2)
                w0 += w
                w1 += w * r
                w2 += w * r * r
                z0 += w * z
                z1 += w * z * r
            a = (w0 * z1 - w1 * z0) / (w0 * w2 - w1 * w1 + 1e-6)
            b = (z0 - a * w1) / w0
        ab[j, 0] = a
        ab[j, 1] = b
        theta = (j + 0.5) * math.pi / 32
        d = math.sqrt(1 + a * a)
        normals[j, 0] = -a * math.cos(theta) / d
        normals[j, 1] = -a * math.sin(theta) / d
        normals[j, 2] = 1.0 / d
    for i in range(n):
        r = rays[i, 0]
        j = int(rays[i, 1]) // 32
        k = min(39, int(0.5 * r))
        base = ab[j, 0] * r + ab[j, 1]
        local = cells[j, k]
        if abs(local - base) < 0.21 + 0.009 * r:
            base = 0.75 * local + 0.25 * base
        mask[i] = p[i, 2] < base + 0.19 + 0.0018 * r or r < 2.0
    return mask, normals, rays
