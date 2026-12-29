"""Sliding surfel map, local-frame SE(3) normal equations and motion prediction."""

import math

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation


@njit(inline="always", cache=True)
def precision(d2, dim, nu=5.0):
    return (nu + dim) / (nu + d2)


# Periodic direct addressing with full coordinate tags; collisions evict old slots.
# Centroid, centered second moments, normal, confidence, count and cell xyz.
def voxel_map():
    return (
        np.zeros((192, 192, 32), np.int32),
        np.zeros((135001, 18)),
        np.empty((135001, 20, 3), np.float32),
        np.array([1], np.int64),
    )


@njit(inline="always", cache=True)
def lookup(table, s, x, y, z):
    j = table[x % 192, y % 192, z % 32]
    if j and s[j, 15] == x and s[j, 16] == y and s[j, 17] == z:
        return j
    return 0


@njit(cache=True)
def sample(p, step):
    """First return per fine voxel. Collision replacement only adds extra samples."""
    keys = np.full(65536, -1, np.int64)
    idx = np.empty(len(p), np.int32)
    n = 0
    for i in range(len(p)):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        d = x * x + y * y + z * z
        if d > 6400 or d < 6.25 or z > 7:
            continue
        a, b, c = math.floor(x / step), math.floor(y / step), math.floor(z / step)
        k = ((a + 1024) * 2048 + b + 1024) * 2048 + c + 1024
        v = (a * 73856093 ^ b * 19349663 ^ c * 83492791) & 65535
        if keys[v] != k:
            keys[v] = k
            idx[n] = i
            n += 1
    return idx[:n]


@njit(cache=True)
def insert(m, p, idx, T, prob, ground, normals, rays, frame, kiss):
    table, s, pts, cursor = m
    if frame % 10 == 0:
        for j in range(1, min(cursor[0], len(s))):
            if (
                s[j, 14]
                and sum3(s[j, 0] - T[0, 3], s[j, 1] - T[1, 3], s[j, 2] - T[2, 3]) > 6400
            ):
                s[j, 14] = 0
                s[j, 15] = 1e10
    for i in idx:
        if prob[i] >= 0.5:
            continue
        x, y, z = transform(p[i, 0], p[i, 1], p[i, 2], T)
        a, b, c = math.floor(x), math.floor(y), math.floor(z)
        j = lookup(table, s, a, b, c)
        if not j:
            j = (cursor[0] - 1) % (len(s) - 1) + 1
            cursor[0] += 1
            table[a % 192, b % 192, c % 32] = j
            s[j, :] = 0.0
            s[j, 15], s[j, 16], s[j, 17] = a, b, c
        n = int(s[j, 14])
        if n == 20:
            continue
        close = False
        for q in range(n):
            if sum3(x - pts[j, q, 0], y - pts[j, q, 1], z - pts[j, q, 2]) < 0.025:
                close = True
                break
        if close:
            continue
        pts[j, n, 0], pts[j, n, 1], pts[j, n, 2] = x, y, z
        s[j, 14] = n + 1
        dx, dy, dz = x - s[j, 0], y - s[j, 1], z - s[j, 2]
        s[j, 0] += dx / (n + 1)
        s[j, 1] += dy / (n + 1)
        s[j, 2] += dz / (n + 1)
        s[j, 13] += (1 - prob[i] - s[j, 13]) / (n + 1)
        if kiss:
            continue
        f = n / (n + 1)
        s[j, 3] += f * dx * dx
        s[j, 4] += f * dy * dy
        s[j, 5] += f * dz * dz
        s[j, 6] += f * dx * dy
        s[j, 7] += f * dx * dz
        s[j, 8] += f * dy * dz
        if n < 4 and ground[i]:
            k = int(rays[i, 1]) // 32
            for l in range(3):
                s[j, l + 9] = (
                    T[l, 0] * normals[k, 0]
                    + T[l, 1] * normals[k, 1]
                    + T[l, 2] * normals[k, 2]
                )
            s[j, 12] = 0.9
        if n < 4:
            continue
        # Dominant column of adjugate of scatter approximates the least eigenvector.
        xx, yy, zz, xy, xz, yz = s[j, 3], s[j, 4], s[j, 5], s[j, 6], s[j, 7], s[j, 8]
        A, B, C = yy * zz - yz * yz, xx * zz - xz * xz, xx * yy - xy * xy
        if A >= max(B, C):
            u, v, w = A, xz * yz - xy * zz, xy * yz - xz * yy
        elif B >= C:
            u, v, w = xz * yz - xy * zz, B, xy * xz - xx * yz
        else:
            u, v, w = xy * yz - xz * yy, xy * xz - xx * yz, C
        den = math.sqrt(sum3(u, v, w) + 1e-20)
        u, v, w = u / den, v / den, w / den
        e = (
            xx * u * u
            + yy * v * v
            + zz * w * w
            + 2 * (xy * u * v + xz * u * w + yz * v * w)
        )
        s[j, 9], s[j, 10], s[j, 11] = u, v, w
        # Keep at least 3% point support along weakly constrained plane tangents.
        s[j, 12] = 0.97 / (1 + max(0.0, e) / (0.003 * (n + 1)))


@njit(cache=True, inline="always")
def sum3(x, y, z):
    return x * x + y * y + z * z


@njit(cache=True, inline="always")
def transform(x, y, z, T):
    return (
        T[0, 0] * x + T[0, 1] * y + T[0, 2] * z + T[0, 3],
        T[1, 0] * x + T[1, 1] * y + T[1, 2] * z + T[1, 3],
        T[2, 0] * x + T[2, 1] * y + T[2, 2] * z + T[2, 3],
    )


@njit(cache=True)
def nearest(m, x, y, z, limit, kiss):
    table, s, pts, _ = m
    best = limit * limit
    hit = 0
    dx = dy = dz = 0.0
    a, b, c = math.floor(x), math.floor(y), math.floor(z)
    for di in range(3):
        i = a + (di + 1) // 2 * (1 if di == 1 else -1)
        ex = max(0.0, abs(x - i - 0.5) - 0.5) ** 2
        if ex >= best:
            continue
        for dj in range(3):
            j = b + (dj + 1) // 2 * (1 if dj == 1 else -1)
            ey = ex + max(0.0, abs(y - j - 0.5) - 0.5) ** 2
            if ey >= best:
                continue
            for dk in range(3):
                k = c + (dk + 1) // 2 * (1 if dk == 1 else -1)
                if ey + max(0.0, abs(z - k - 0.5) - 0.5) ** 2 >= best:
                    continue
                l = lookup(table, s, i, j, k)
                if not l:
                    continue
                for q in range(int(s[l, 14])):
                    u, v, w = x - pts[l, q, 0], y - pts[l, q, 1], z - pts[l, q, 2]
                    d = sum3(u, v, w)
                    if d < best:
                        best, dx, dy, dz, hit = d, u, v, w, l
    return dx, dy, dz, hit, best


@njit(cache=True, inline="always")
def add(H, g, J, r, w):
    for k in range(6):
        b = w * J[k]
        g[k] += b * r
        for j in range(k, 6):
            H[k, j] += b * J[j]


@njit(cache=True)
def equations(m, p, idx, T, tau, kiss, prob, plane_weight):
    H = np.zeros((6, 6))
    g = np.zeros(6)
    total = 0.0
    count = 0
    s = m[1]
    for i in idx:
        if prob[i] >= 0.5:
            continue
        x, y, z = transform(p[i, 0], p[i, 1], p[i, 2], T)
        dx, dy, dz, l, d = nearest(m, x, y, z, tau, kiss)
        if l == 0:
            continue
        x -= T[0, 3]
        y -= T[1, 3]
        z -= T[2, 3]
        u, v, w = s[l, 9], s[l, 10], s[l, 11]
        a = s[l, 12] * plane_weight
        r = (
            (x + T[0, 3] - s[l, 0]) * u
            + (y + T[1, 3] - s[l, 1]) * v
            + (z + T[2, 3] - s[l, 2]) * w
        )
        err = (1 - a) * d + a * r * r
        weight = (
            (1 + d / (tau / 3) ** 2) ** -2
            if kiss
            else s[l, 13] * precision(err / (tau / 8) ** 2, 3)
        )
        count += 1
        total += weight * err
        if a > 0:
            add(
                H,
                g,
                (u, v, w, y * w - z * v, z * u - x * w, x * v - y * u),
                r,
                weight * a,
            )
        b = weight * (1.0 - a)
        add(H, g, (1.0, 0.0, 0.0, 0.0, z, -y), dx, b)
        add(H, g, (0.0, 1.0, 0.0, -z, 0.0, x), dy, b)
        add(H, g, (0.0, 0.0, 1.0, y, -x, 0.0), dz, b)
    for i in range(6):
        for j in range(i):
            H[i, j] = H[j, i]
    return H, g, total / max(count, 1)


@njit(cache=True)
def static_weights(m, p, T, mask):
    """Normalized Student precision on point-to-surfel discrepancies."""
    table, s, pts, _ = m
    weights = np.ones(len(p), np.float32)
    for i in range(len(p)):
        if mask[i]:
            continue
        x, y, z = transform(p[i, 0], p[i, 1], p[i, 2], T)
        j = lookup(table, s, math.floor(x), math.floor(y), math.floor(z))
        if j:
            dx, dy, dz = x - s[j, 0], y - s[j, 1], z - s[j, 2]
            d = (1 - s[j, 12]) * sum3(dx, dy, dz) + s[j, 12] * (
                dx * s[j, 9] + dy * s[j, 10] + dz * s[j, 11]
            ) ** 2
            weights[i] = min(1.0, precision(d / 0.0225, 3) * s[j, 13])
        else:
            weights[i] = 0.0
    return weights


@njit(cache=True)
def bootstrap(m, p, idx, ground):
    """Forward-axis lattice search at cold start, including reverse motion."""
    cost = 1e30
    shift = 0.0
    for k in range(-6, 19):
        score = 0.0
        for i in idx:
            if ground[i]:
                continue
            x, y, z = p[i, 0] + 0.2 * k, p[i, 1], p[i, 2]
            score += nearest(m, x, y, z, 0.6, False)[4]
        if score < cost:
            cost, shift = score, 0.2 * k
    return shift if cost > 0 else 0.0


@njit(cache=True)
def correct_elevation(p):
    # KITTI HDL-64E elevation offset. Feed raw scans to avoid correcting twice.
    q = p.copy()
    angle = math.radians(0.205)
    for i in range(len(p)):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        r = math.sqrt(x * x + y * y)
        if r < 0.1:
            continue
        scale = math.cos(angle) - math.sin(angle) * z / r
        q[i, 0], q[i, 1] = x * scale, y * scale
        q[i, 2] = math.sin(angle) * r + math.cos(angle) * z
    return q


class StaticMapLO:
    def __init__(self, mode="lidar_only", dynamic_mask=True, kiss=False):
        if mode not in ("lidar_only", "pose_aided"):
            raise ValueError(mode)
        self.mode, self.dynamic_mask, self.kiss = mode, dynamic_mask, kiss
        self.map = voxel_map()
        self.pose = np.eye(4)
        self.delta = np.eye(4)
        self.index = 0
        self.errors = []
        self.prev_prior = None
        self.dt = 0.1
        self.plane_weight = 1.0
        self.threshold = 0.48
        self.fine = 5000

    def refine(self, prob, iters):
        for k in range(iters):
            H, g, var = equations(
                self.map,
                self.p,
                self.sel,
                self.T,
                self.tau,
                self.kiss,
                prob,
                self.plane_weight,
            )
            H += np.eye(6) * 1e-5
            dx = np.linalg.solve(H, -g)
            self.T[:3, 3] += dx[:3]
            self.T[:3, :3] = Rotation.from_rotvec(dx[3:]).as_matrix() @ self.T[:3, :3]
            if dx @ dx < 2.5e-6:
                break
        R = self.T[:3, :3]
        A = np.zeros((6, 6))
        A[:3, :3] = A[3:, 3:] = R.T
        self.cov = A @ np.linalg.inv(H) @ A.T * max(0.0004, var)

    def begin(self, p, timestamp, beams, road, prior=None):
        if (prior is None) != (self.mode == "lidar_only"):
            raise ValueError("mode/prior mismatch")
        if beams == 64:
            p = correct_elevation(p)
        self.p, self.road = p, road
        self.idx = sample(p, 0.5 if self.kiss else 0.34)
        self.zeros = np.zeros(len(p), np.float32)
        self.sel = (
            sample(p, 1.5)
            if self.kiss
            else self.idx[:: max(1, len(self.idx) // (2800 if beams == 64 else 1400))]
        )
        self.T = self.pose.copy()
        self.cov = np.eye(6) * 1e-8
        self.pred = self.T.copy()
        if self.index:
            dt = timestamp - self.time
            if dt <= 0:
                raise ValueError("non-monotone time")
            rel = self.delta.copy()
            rel[:3, 3] *= dt / self.dt
            rel[:3, :3] = Rotation.from_rotvec(
                Rotation.from_matrix(rel[:3, :3]).as_rotvec() * dt / self.dt
            ).as_matrix()
            self.dt = dt
            if prior is not None:
                rel = np.linalg.inv(self.prev_prior) @ prior
            elif self.index == 1:
                rel[0, 3] = (
                    bootstrap(self.map, p, self.sel, road[0]) if beams == 64 else 0.0
                )
            self.pred = self.pose @ rel
            self.T = self.pred.copy()
            sigma = (
                math.sqrt(sum(self.errors) / len(self.errors))
                if self.errors
                else (0.7 if self.kiss else 0.22)
            )
            self.tau = max(self.threshold, min(3.0, 3 * sigma))
            self.refine(self.zeros, 30 if self.kiss or self.index == 1 else 4)
        self.time = timestamp
        self.prev_prior = prior
        return self.T

    def finish(self, prob=None):
        if prob is None or not self.dynamic_mask:
            prob = self.zeros
        elif self.index and prob.sum() > 0.004 * len(prob):
            # Cross-check with a denser static support, including points skipped
            # for the fast first pass. Reuse the residual scale of this scan.
            self.sel = self.idx[
                :: max(
                    1,
                    len(self.idx)
                    // (self.fine if len(self.p) > 60000 else self.fine // 2),
                )
            ]
            self.refine(prob, 3)
        if self.index:
            d = np.linalg.inv(self.pred) @ self.T
            err = np.linalg.norm(d[:3, 3]) + 160 * math.sin(
                0.5 * Rotation.from_matrix(d[:3, :3]).magnitude()
            )
            if err > 0.05:
                self.errors = (self.errors + [err**2])[-30:]
        insert(
            self.map, self.p, self.idx, self.T, prob, *self.road, self.index, self.kiss
        )
        self.delta = np.linalg.inv(self.pose) @ self.T
        self.pose = self.T
        self.index += 1
        return self.pose, np.linalg.inv(self.delta), self.cov


class KISSICPBaseline(StaticMapLO):
    """Static world, two voxel resolutions and Geman-McClure point ICP."""

    def __init__(self):
        super().__init__(dynamic_mask=False, kiss=True)

    def process_frame(self, points, timestamp, num_beams):
        n = len(points)
        dummy = (np.zeros(n, np.bool_), np.zeros((64, 3)), np.zeros((n, 3), np.float32))
        self.begin(points, timestamp, num_beams, dummy)
        return self.finish()
