"""Range-image visibility conditioned on robust map inlier precision."""

import math
from collections import deque

import numpy as np
from numba import njit

from .road_surface import azimuth
from .static_map_lo import static_weights, transform


@njit(cache=True)
def range_view(rays, beams):
    # Coarser vertical bins for the more widely spaced 32-beam returns.
    scale = 130 if beams == 64 else 58
    view = np.zeros((96, 1024), np.float32)
    for i in range(len(rays)):
        r = rays[i, 0]
        u = int(rays[i, 1]) // 2
        v = int(67 + scale * rays[i, 2])
        if 0 <= v < 96 and r > 1.5 and (view[v, u] == 0 or r < view[v, u]):
            view[v, u] = r
    return view


@njit(cache=True)
def components(p, ground, rays, weights, images, trans, beams, priors):
    # Compact cells store occupancy, height spread, novel support and ray votes.
    grid = np.full((304, 304), -1, np.int32)
    cells = np.zeros((min(len(p), 304 * 304), 11))
    ids = np.full(len(p), -1, np.int32)
    nc = 0
    scale = 130 if beams == 64 else 58
    for i in range(len(p)):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        if ground[i] or z > 2.6 or z < -2.8 or rays[i, 0] > 60 or rays[i, 0] < 2.2:
            continue
        a, b = int(152 + x * 2.5), int(152 + y * 2.5)
        k = grid[a, b]
        if k < 0:
            k = nc
            nc += 1
            grid[a, b] = k
            cells[k, 0], cells[k, 1], cells[k, 3], cells[k, 4] = a, b, z, z
        ids[i] = k
        cells[k, 2] += 1
        cells[k, 3] = min(cells[k, 3], z)
        cells[k, 4] = max(cells[k, 4], z)
        cells[k, 5] += 1.0 - weights[i]
        if weights[i] > 0.65 or cells[k, 6] >= 4:
            continue
        cells[k, 6] += 1
        for j in range(len(images)):
            X, Y, Z = transform(x, y, z, trans[j])
            r = math.sqrt(X * X + Y * Y)
            if r < 2.0:
                continue
            u = azimuth(X, Y) // 2
            v = int(67 + scale * Z / r)
            if not 0 <= v < 96:
                continue
            img = images[j]
            # Neighboring rays must agree at silhouettes; range and incidence
            # increase the safety margin for oblique road returns.
            depth = img[v, u]
            if depth == 0:
                continue
            left, right = img[v, (u - 1) % 1024], img[v, (u + 1) % 1024]
            if left > 0:
                depth = min(depth, left)
            if right > 0:
                depth = min(depth, right)
            if depth > r + 0.35 + 0.012 * r + 1.5 * abs(Z / r):
                cells[k, 7] += 1
    for px, py, radius in priors:
        for k in range(nc):
            if ((cells[k, 0] - 151.5) * 0.4 - px) ** 2 + (
                (cells[k, 1] - 151.5) * 0.4 - py
            ) ** 2 < radius**2:
                cells[k, 8] = 1
    assigned = np.zeros(nc, np.int32)
    stack = np.empty(nc, np.int32)
    counts = np.zeros(nc + 1, np.int32)
    n = 0
    for start in range(nc):
        if assigned[start]:
            continue
        stack[0] = start
        assigned[start] = -1
        tail = 1
        head = 0
        low, high = 10.0, -10.0
        votes = novel = tests = prior = pts = 0.0
        ax, ay, bx, by = 304, 304, 0, 0
        while head < tail:
            k = stack[head]
            head += 1
            a, b = int(cells[k, 0]), int(cells[k, 1])
            ax, ay, bx, by = min(ax, a), min(ay, b), max(bx, a), max(by, b)
            low, high = min(low, cells[k, 3]), max(high, cells[k, 4])
            pts += cells[k, 2]
            novel += cells[k, 5]
            votes += cells[k, 7]
            tests += cells[k, 6]
            prior += cells[k, 8]
            for x in range(a - 1, a + 2):
                for y in range(b - 1, b + 2):
                    l = grid[x, y]
                    if l >= 0 and not assigned[l]:
                        stack[tail] = l
                        assigned[l] = -1
                        tail += 1
        # Exclude map-consistent surfaces from the point labels. Keep permissive
        # compact proposals for tracking and map exclusion: a missed detection
        # there would contaminate persistent surfels. Extended surfaces may
        # move along their tangent with few exposed rays at the leading end.
        span = max(bx - ax, by - ay)
        support = votes / max(1, tests * len(images))
        novelty = novel / pts
        ordinary = novelty > 0.40 and (
            votes >= 3 and support >= 0.20 or prior >= 0.45 * tail
        )
        extended = (
            span > 35
            and high - low > 1.5
            and pts > 15 * tail
            and novelty > 0.25
            and support > 0.12
        )
        if (
            pts >= 6
            and high - low >= 0.25
            and low <= 0.1
            and span <= 50
            and tail <= 260
            and (ordinary or extended)
        ):
            for i in range(tail):
                cells[stack[i], 9] = 1
        if pts < 6 or high - low < 0.25 or low > 0.1 or span > 35 or tail > 200:
            continue
        moving = votes >= max(3.0, 0.22 * tests * len(images)) and novel > 0.23 * pts
        supported = prior >= 0.45 * tail and (novel > 0.09 * pts or votes >= 2)
        if moving or supported:
            n += 1
            counts[n] = int(pts)
            for i in range(tail):
                assigned[stack[i]] = n
    offsets = np.cumsum(counts[: n + 1])
    data = np.empty((offsets[-1], 3))
    prob = np.zeros(len(p), np.float32)
    labels = np.zeros(len(p), np.float32)
    for i in range(len(p)):
        k = ids[i]
        if k >= 0 and cells[k, 9]:
            labels[i] = 0.95 - 0.3 * weights[i]
        if k < 0 or assigned[k] < 1:
            continue
        a = assigned[k]
        q = offsets[a] - counts[a]
        counts[a] -= 1
        data[q, 0], data[q, 1], data[q, 2] = p[i, 0], p[i, 1], p[i, 2]
        prob[i] = 0.95 - 0.3 * weights[i]
    return labels, prob, data, offsets


class DynamicSeg:
    def __init__(self):
        self.history = deque(maxlen=16)

    def segment(self, p, road, T, m, beams, track_priors=(), future=()):
        """Optional future contains (inverse pose, range image) for centered MOS."""
        mask, _, rays = road
        weights = static_weights(m, p, T, mask)
        refs = []
        # Roughly 0.2 to 1 s of history at 10 Hz, 0.15 to 0.8 s at 20 Hz.
        for pool in (list(reversed(self.history)), future):
            for lag in (2, 5, 10) if beams == 64 else (3, 8, 16):
                if lag <= len(pool):
                    refs.append(pool[lag - 1])
        self.image = range_view(rays, beams)
        if not refs:
            self.proposal = np.zeros(len(p), np.float32)
            return self.proposal, []
        transforms = np.array([inv @ T for inv, _ in refs])
        prob, self.proposal, data, offsets = components(
            p,
            mask,
            rays,
            weights,
            np.stack([im for _, im in refs]),
            transforms,
            beams,
            np.asarray(track_priors, float).reshape(-1, 3),
        )
        return prob, [data[i:j] for i, j in zip(offsets, offsets[1:])]

    def commit(self, T):
        self.history.append((np.linalg.inv(T), self.image))
