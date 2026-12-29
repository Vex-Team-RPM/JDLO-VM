"""Robust local rigid motion. Distances are in metres, angles in radians."""

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from .static_map_lo import precision


@njit(cache=True)
def stratify(p, limit=96):
    if len(p) <= limit:
        return p
    # Spatial strata by 20 cm XY cells, interleaved by height.
    keys = np.empty(len(p))
    for i in range(len(p)):
        keys[i] = math.floor(p[i, 0] * 5) * 4096 + math.floor(p[i, 1] * 5) * 8 + p[i, 2]
    order = np.argsort(keys)
    return p[order[(np.arange(limit) * len(p) + len(p) // 2) // limit]]


@njit(cache=True)
def histogram(a, b, pred, radius=3.2, step=0.2):
    # Vote before nearest-neighbour fitting so a missed scan need not lose the track.
    a, b = stratify(a), stratify(b)
    h = int(round(radius / step))
    grid = np.zeros((2 * h + 5, 2 * h + 5))
    for p in a:
        for q in b:
            x = round((q[0] - p[0] - pred[0]) / step) + h + 2
            y = round((q[1] - p[1] - pred[1]) / step) + h + 2
            if 2 <= x <= 2 * h + 2 and 2 <= y <= 2 * h + 2:
                grid[x, y] += 1
    smooth = np.zeros_like(grid)
    peak = 0.0
    ix = iy = h + 2
    for i in range(1, len(grid) - 1):
        for j in range(1, len(grid) - 1):
            val = 0.0
            for u in range(i - 1, i + 2):
                val += (1 + (i == u)) * (
                    grid[u, j - 1] + 2 * grid[u, j] + grid[u, j + 1]
                )
            smooth[i, j] = val
            if val > peak:
                peak, ix, iy = val, i, j
    offset = pred.copy()
    for k in range(2):
        l, r = (
            (smooth[ix - 1, iy], smooth[ix + 1, iy])
            if k == 0
            else (smooth[ix, iy - 1], smooth[ix, iy + 1])
        )
        offset[k] += step * (
            (ix if k == 0 else iy) - h - 2 + 0.5 * (r - l) / max(1e-8, 2 * peak - l - r)
        )
    return offset


@njit(cache=True)
def normals(b):
    out = np.zeros((len(b), 3))
    for i in range(len(b)):
        x = y = xx = yy = xy = 0.0
        n = 0
        for j in range(len(b)):
            u, v = b[j, 0] - b[i, 0], b[j, 1] - b[i, 1]
            if u * u + v * v > 0.16:
                continue
            x += u
            y += v
            xx += u * u
            xy += u * v
            yy += v * v
            n += 1
        if n < 4:
            continue
        xx -= x * x / n
        xy -= x * y / n
        yy -= y * y / n
        theta = 0.5 * math.atan2(2 * xy, xx - yy)
        out[i, 0], out[i, 1] = -math.sin(theta), math.cos(theta)
        out[i, 2] = math.hypot(xx - yy, 2 * xy) / (xx + yy + 0.002)
    return out


@njit(cache=True)
def solve_planar(a, b, init, rank):
    """Left translation and rotation about the sampled source centroid."""
    N = normals(b) if rank else np.zeros((len(b), 3))
    cx, cy = a[:, 0].mean(), a[:, 1].mean()
    state = np.array([init[0], init[1], 0.0])
    rows = np.empty((len(a), 5))
    for it in range(10):
        c, s = math.cos(state[2]), math.sin(state[2])
        n = 0
        for i in range(len(a)):
            x, y = a[i, 0] - cx, a[i, 1] - cy
            u, v = c * x - s * y, s * x + c * y
            X, Y = u + cx + state[0], v + cy + state[1]
            best, jj = 0.85**2, -1
            for j in range(len(b)):
                d = (
                    (X - b[j, 0]) ** 2
                    + (Y - b[j, 1]) ** 2
                    + 0.04 * (a[i, 2] - b[j, 2]) ** 2
                )
                if d < best:
                    best, jj = d, j
            if jj < 0:
                continue
            rows[n, 0], rows[n, 1] = X - b[jj, 0], Y - b[jj, 1]
            rows[n, 2], rows[n, 3], rows[n, 4] = -v, u, jj
            n += 1
        H = np.zeros((3, 3))
        g = np.zeros(3)
        rss = mass = 0.0
        for i in range(n):
            dx, dy, jx, jy = rows[i, 0], rows[i, 1], rows[i, 2], rows[i, 3]
            j = int(rows[i, 4])
            nx, ny = N[j, 0], N[j, 1]
            alpha = N[j, 2] * max(0.0, min(1.0, (n - 8) / 24))
            A, B, D = (
                1 - alpha + alpha * nx * nx,
                alpha * nx * ny,
                1 - alpha + alpha * ny * ny,
            )
            ex, ey = A * dx + B * dy, B * dx + D * dy
            d = dx * ex + dy * ey
            w = precision(d / 0.009, 2)
            rss += w * d
            mass += w * (2 - alpha)
            H[0, 0] += w * A
            H[0, 1] += w * B
            H[1, 1] += w * D
            H[0, 2] += w * (A * jx + B * jy)
            H[1, 2] += w * (B * jx + D * jy)
            H[2, 2] += w * (A * jx * jx + 2 * B * jx * jy + D * jy * jy)
            g[0] += w * ex
            g[1] += w * ey
            g[2] += w * (ex * jx + ey * jy)
        H[1, 0], H[2, 0], H[2, 1] = H[0, 1], H[0, 2], H[1, 2]
        # Weak finite-turn prior regularizes unobservable yaw on tiny contours.
        reg = H.copy()
        reg[2, 2] += 4.0
        reg[0, 0] += 0.001
        reg[1, 1] += 0.001
        g[2] += 4.0 * state[2]
        step = np.linalg.solve(reg, -g)
        if it == 9 or step @ step < 1e-7:
            break
        state += step
    return state, H, rss / max(1.0, mass - 3), n


class Alignment(NamedTuple):
    displacement: np.ndarray
    yaw: float
    velocity: np.ndarray
    H_reg: np.ndarray
    sigma2: float
    R_v: np.ndarray
    matches: int


def align(
    previous,
    current,
    dt,
    pred,
    ego_cov,
    use_hist_init=True,
    use_rank_p2pl=True,
    contour=None,
):
    if dt <= 0 or min(len(previous), len(current)) == 0:
        raise ValueError("invalid cluster pair")
    a, b = stratify(previous), stratify(current)
    initial = histogram(a, b, pred) if use_hist_init else pred
    if contour is not None:
        a = np.vstack((a, stratify(contour, 40)))
    state, H, s2, n = solve_planar(a, b, initial, use_rank_p2pl)
    x, y, z = b.mean(axis=0)
    J = np.array([[1.0, 0.0, 0.0, 0.0, z, -y], [0.0, 1.0, 0.0, -z, 0.0, x]])
    cov = (
        J @ ego_cov @ J.T
        + max(s2, 0.0004) * np.linalg.inv(H + 0.01 * np.eye(3))[:2, :2]
    )
    return Alignment(state[:2], state[2], state[:2] / dt, H, s2, cov / dt**2, n)


@njit(cache=True)
def vote3(a, b):
    # 3D histogram plus top non-neighbor modes ranked by truncated NN cost.
    h = np.zeros((41, 41, 13), np.int32)
    for p in a:
        for q in b:
            i, j, k = (
                round((q[0] - p[0]) * 5) + 20,
                round((q[1] - p[1]) * 5) + 20,
                round((q[2] - p[2]) * 5) + 6,
            )
            if 0 <= i < 41 and 0 <= j < 41 and 0 <= k < 13:
                h[i, j, k] += 1
    shift = np.zeros(3)
    best = 1e10
    for trial in range(6):
        key = np.argmax(h)
        i, j, k = key // 533, key // 13 % 41, key % 13
        t = np.array([i - 20.0, j - 20.0, k - 6.0]) * 0.2 if trial else np.zeros(3)
        score = 0.0
        for p in a:
            d = 0.5
            for q in b:
                d = min(
                    d,
                    (q[0] - p[0] - t[0]) ** 2
                    + (q[1] - p[1] - t[1]) ** 2
                    + (q[2] - p[2] - t[2]) ** 2,
                )
            score += d
        if score < best:
            best, shift = score, t
        if trial:
            h[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2, max(0, k - 1) : k + 2] = 0
    return shift


@njit(cache=True)
def rigid_icp(a, b, robust=False, flow=False):
    a, b = stratify(a), stratify(b)
    t = vote3(a, b) if flow else np.zeros(3)
    R = np.eye(3)
    prev, count = 1e9, 0
    for it in range(25):
        x = a @ R.T + t
        P, Q = np.zeros(3), np.zeros(3)
        C = np.zeros((3, 3))
        total = err = 0.0
        n = 0
        for i in range(len(a)):
            best, jj = 1e10, 0
            for j in range(len(b)):
                d = (
                    (x[i, 0] - b[j, 0]) ** 2
                    + (x[i, 1] - b[j, 1]) ** 2
                    + (x[i, 2] - b[j, 2]) ** 2
                )
                if d < best:
                    best, jj = d, j
            if robust and best > 9.0:
                continue
            w = min(1.0, 0.25 / math.sqrt(best + 1e-10)) if robust else 1.0
            for k in range(3):
                P[k] += w * a[i, k]
                Q[k] += w * b[jj, k]
                for l in range(3):
                    C[k, l] += w * a[i, k] * b[jj, l]
            total += w
            err += math.sqrt(best)
            n += 1
        if n < 3 or (count == n and abs(prev - err / n) < 0.0001):
            break
        prev, count = err / n, n
        U, S, V = np.linalg.svd(C - np.outer(P, Q) / total)
        R = V.T @ U.T
        if np.linalg.det(R) < 0:
            V[2] *= -1
            R = V.T @ U.T
        t = (Q - R @ P) / total
    disp = (a @ R.T + t - a)[:, :2].copy()
    avg = np.array([disp[:, 0].mean(), disp[:, 1].mean()])
    if robust:
        centered = disp - avg
        inv = np.linalg.inv(centered.T @ centered / len(a) + np.eye(2) * 1e-6)
        w = np.ones(len(a))
        for k in range(3):
            for i in range(len(a)):
                w[i] *= math.exp(-0.5 * (centered[i] @ inv @ centered[i]))
            avg = w @ disp / max(1e-12, w.sum())
    return avg


class ICPFlowBaseline:
    @staticmethod
    def velocity(previous, current, dt):
        return rigid_icp(previous, current, False, True) / dt
