"""Local-frame tracking and robust posterior precision inference."""

from dataclasses import dataclass
from math import exp

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .hi_rba import align, rigid_icp, stratify
from .static_map_lo import precision


def transport(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


@dataclass
class Observation:
    id: int
    cloud: np.ndarray
    center: np.ndarray
    velocity: np.ndarray
    time: float
    hits: int
    extent: float


class Association:
    """Velocity-independent of the tested estimators. All decisions use centroids."""

    def __init__(self):
        self.active = {}
        self.next_id = 0

    def priors(self, T, t):
        out = []
        for obj in self.active.values():
            speed = np.linalg.norm(obj.velocity)
            if obj.hits >= 3 and 0.8 < speed < 40 and t - obj.time < 0.23:
                xy = transport(obj.center, T)[:2] + T[:2, :2] @ obj.velocity * (
                    t - obj.time
                )
                out.append((*xy, min(3.0, 0.65 + 0.55 * obj.extent)))
        return out

    def update(self, clusters, T, t):
        old = [o for o in self.active.values() if t - o.time < 0.36]
        pred = []
        for obj in old:
            obj.cloud = transport(obj.cloud, T)
            obj.center = transport(obj.center, T)
            obj.velocity = T[:2, :2] @ obj.velocity
            pred.append(obj.center[:2] + obj.velocity * (t - obj.time))
        centers = [p.mean(axis=0) for p in clusters]
        extent = [float(np.linalg.norm(np.ptp(p[:, :2], axis=0))) for p in clusters]
        pairs = {}
        if centers and old:
            cost = cdist(pred, np.array(centers)[:, :2])
            for i, o in enumerate(old):
                limit = min(5.0, 1.0 + (30 if o.hits < 3 else 10) * (t - o.time))
                cost[i, cost[i] > limit] = 1e5
                cost[i] += 0.24 * np.abs(np.array(extent) - o.extent)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e5:
                    pairs[j] = old[i]
        self.active = {o.id: o for o in old}
        result = []
        for j, p in enumerate(clusters):
            prev = pairs.get(j)
            if prev is None:
                self.next_id += 1
                uid, v, hits = self.next_id, np.zeros(2), 1
            else:
                uid, hits = prev.id, prev.hits + 1
                rate = (centers[j][:2] - prev.center[:2]) / (t - prev.time)
                v = rate if hits == 2 else 0.65 * prev.velocity + 0.35 * rate
            obj = Observation(uid, stratify(p), centers[j], v, t, hits, extent[j])
            self.active[uid] = obj
            if prev is not None:
                result.append((prev, obj))
        return result


def predict(x, P, dt, cv=True):
    # CV models unobserved acceleration as velocity diffusion. Only the
    # diagnostic CA / mixed filters carry two acceleration coordinates.
    F = np.eye(len(x))
    F[0, 2] = F[1, 3] = dt
    if len(x) == 6:
        F[4, 4] = F[5, 5] = 0.0 if cv else exp(-dt / 0.45)
    if not cv:
        F[0, 4] = F[1, 5] = 0.5 * dt**2
        F[2, 4] = F[3, 5] = dt
    # Of 0.28, 0.45, 0.60 and 0.80, 0.45 was the smallest CV diffusion
    # to pass the development coverage and KITTI rank checks.
    q = 0.45 if cv else 0.28
    Q = np.diag([0.014, 0.014, q, q, 4.0, 4.0][: len(x)]) * dt
    return F @ x, F @ P @ F.T + Q


def update(x, P, z, R, kind="student", nu=5.0):
    """Fixed prior throughout VB. H selects first len(z) state dimensions."""
    d = len(z)
    diff = z - x[:d]
    A = P[:d, :d]
    inv = np.linalg.inv(R)
    lam = 1.0
    if kind == "huber":
        lam = min(1.0, 2.5 / np.sqrt(max(1e-10, diff @ np.linalg.solve(A + R, diff))))
    for _ in range(4 if kind == "student" else 1):
        K = P[:, :d] @ np.linalg.inv(A + R / lam)
        y = x + K @ diff
        C = P - K @ P[:d]
        if kind == "student":
            e = z - y[:d]
            lam = precision(e @ inv @ e + np.sum(C[:d, :d] * inv.T), d, nu)
    return y, (C + C.T) * 0.5, lam


class VBSTKF:
    def __init__(
        self,
        use_hist_init=True,
        use_rank_p2pl=True,
        use_student_t=True,
        use_contour_memory=True,
        kind=None,
        model="cv",
    ):
        self.kind = kind or ("student" if use_student_t else "gaussian")
        self.hist, self.rank, self.memory = (
            use_hist_init,
            use_rank_p2pl,
            use_contour_memory,
        )
        if model not in ("cv", "ca"):
            raise ValueError(model)
        self.model = model
        self.states = {}
        self.period = None

    def measure(self, prev, cur, relative, cov):
        dt = cur.time - prev.time
        old = self.states.get(cur.id)
        prior = old is not None
        contour = None
        scale = 1.0
        if prior:
            x, P, scale, mem, origin, confidence = old
            T = relative @ origin
            F = np.kron(np.eye(len(x) // 2), T[:2, :2])
            x, P = F @ x, F @ P @ F.T
            x[:2] += T[:2, 3]
            if (
                self.memory
                and mem is not None
                and confidence > 0.65
                and abs(cur.extent - prev.extent) < 1.0
            ):
                contour = transport(mem, T)
            pred = x[2:4] * dt
            if dt > 0.14:
                pred = 0.5 * (pred + cur.center[:2] - prev.center[:2])
            x, P = predict(x, P, dt, self.model == "cv")
        else:
            pred = cur.center[:2] - prev.center[:2] if dt > 0.14 else np.zeros(2)
        dxy = cur.center[:2] - prev.center[:2]
        if self.kind == "centroid":
            v = dxy / dt
            Rv = np.eye(2) * 4.0
        else:
            fit = align(
                prev.cloud, cur.cloud, dt, pred, cov, self.hist, self.rank, contour
            )
            v = fit.velocity
            # Effective surface patches, finite sampling and centroid motion
            # relative to registered contours are distinct sources of error.
            decorrelation = max(1.0, fit.matches / 10)
            shift = np.linalg.norm(dxy - fit.displacement)
            Rv = (
                fit.R_v * decorrelation
                + np.eye(2) * (0.022**2 + 0.06 * shift**2 + 0.06 * fit.sigma2) / dt**2
            )
            if self.kind == "fixed":
                Rv = np.eye(2) * 0.65**2
        R = np.zeros((4, 4))
        R[2:, 2:] = Rv
        R[:2, :2] = np.eye(2) * (0.12 + 0.06 * cur.extent) ** 2
        z = np.r_[cur.center[:2], v]
        self.measurement = z, R
        if not prior:
            y = z.copy() if self.model == "cv" else np.r_[z, 0.0, 0.0]
            C = np.diag([1.0, 1.0, 1.0, 1.0, 3.0, 3.0][: len(y)])
            C[:4, :4] = R
            if self.kind != "fixed":
                C[2:4, 2:4] += np.eye(2) * 6.0
            lam = 1.0
        else:
            innovation = v - x[2:4]
            nis = innovation @ np.linalg.solve(P[2:4, 2:4] + Rv, innovation)
            if self.kind == "centroid":
                y, C, lam = update(x, P, z[:2], R[:2, :2], "gaussian")
            else:
                if self.kind == "student":
                    # An uncertain association is a mixture of motion hypotheses.
                    # Admit process shifts when the whole observed contour and
                    # its independently tracked centroid contradict prediction.
                    disagree = np.linalg.norm(cur.velocity - x[2:4])
                    if (
                        nis > 6.0
                        and disagree > 1.0
                        and (v - x[2:4]) @ (cur.velocity - x[2:4]) > 0
                    ):
                        P[2:4, 2:4] += np.eye(2) * min(20.0, 0.045 * disagree**2)
                y, C, lam = update(x, P, z, R * scale, self.kind)
            if self.kind == "student":
                scale = 0.9 * scale + 0.1 * np.clip(nis / 2.0, 0.55, 4.0)
        mem = None
        if self.memory and self.kind != "centroid":
            mem = prev.cloud.copy()
            mem[:, :2] += v * dt
        self.states[cur.id] = (y, C, scale, mem, np.eye(4), lam)
        # Eq. (20) only changes the reported ellipse. The next scan uses C above.
        posterior = C[2:4, 2:4].copy()
        if self.kind == "student":
            # Auxiliary motion-mode variance, with exponential decay as tracks mature.
            disagreement = np.linalg.norm(y[2:4] - cur.velocity)
            tail = max(1.0, 1.0 / lam)
            posterior *= tail * (0.72 + 0.28 * min(1.0, max(0.0, (dt - 0.05) / 0.05)))
            posterior += np.eye(2) * (
                (0.005 + 0.018 * min(1.0, disagreement**2 / 9)) * disagreement**2
                + 0.032 * min(1.0, dt / 0.1) ** 4
                + 5.0 * exp(-0.48 * (cur.hits - 2))
            )
            # Predictive scale calibration. Range amplifies angular error.
            # At short sweep intervals the same contour ambiguity contributes
            # more velocity variance. Use the nominal observed period, not
            # the duration of the current gap. This is causal and sensor-agnostic.
            self.period = dt if self.period is None else min(self.period, dt)
            rate = np.clip(0.1 / max(self.period, 0.04) - 1.0, 0.0, 1.0)
            speed = min(np.linalg.norm(y[2:4]), 12.0)
            distance = max(0.0, np.linalg.norm(cur.center[:2]) - 12.0)
            uncertainty = min(1.0, (np.trace(posterior) / 0.5) ** 2)
            posterior *= 0.60 - 0.075 * rate + (0.8 + 1.2 * rate) * uncertainty
            posterior += np.eye(2) * (
                (0.011 * distance) ** 2 + ((0.015 + 0.027 * rate) * speed) ** 2
            )
        return y[2:4], posterior

    def step(self, pairs, relative, cov, live):
        ids = {cur.id for _, cur in pairs}
        for uid in list(self.states):
            if uid not in live:
                del self.states[uid]
            elif uid not in ids:
                x, P, s, m, T, l = self.states[uid]
                self.states[uid] = x, P, s, m, relative @ T, l
        return {cur.id: self.measure(prev, cur, relative, cov) for prev, cur in pairs}


class IMM(VBSTKF):
    """Two interacting models. Both see the same current rigid measurement."""

    def __init__(self):
        super().__init__(model="ca")
        self.modes = {}

    def measure(self, prev, cur, relative, cov):
        uid = cur.id
        old = self.states.get(uid)
        v, C = super().measure(prev, cur, relative, cov)
        if old is None:
            self.modes[uid] = ([self.states[uid][:2]] * 2, np.array([0.5, 0.5]))
            return v, C
        states, w = self.modes[uid]
        A = np.array([[0.96, 0.04], [0.08, 0.92]])
        probs = w @ A
        T = relative @ old[4]
        F = np.kron(np.eye(3), T[:2, :2])
        models = []
        for j in range(2):
            alpha = w * A[:, j] / probs[j]
            x = sum(a * u for a, (u, _) in zip(alpha, states))
            P = sum(
                a * (U + np.outer(u - x, u - x)) for a, (u, U) in zip(alpha, states)
            )
            x, P = F @ x, F @ P @ F.T
            x[:2] += T[:2, 3]
            x, P = predict(x, P, cur.time - prev.time, j == 0)
            z, R = self.measurement
            e = z - x[:4]
            S = R + P[:4, :4]
            probs[j] *= np.exp(-0.5 * min(80.0, e @ np.linalg.solve(S, e))) / np.sqrt(
                np.linalg.det(S)
            )
            models.append(update(x, P, z, R, "student")[:2])
        probs /= probs.sum()
        y = sum(a * u for a, (u, _) in zip(probs, models))
        P = sum(a * (U + np.outer(u - y, u - y)) for a, (u, U) in zip(probs, models))
        self.modes[uid] = models, probs
        self.states[uid] = (y, P, *self.states[uid][2:])
        return y[2:4], P[2:4, 2:4]

    def step(self, pairs, relative, cov, live):
        self.modes = {i: m for i, m in self.modes.items() if i in live}
        return super().step(pairs, relative, cov, live)


class RigidEMA:
    def __init__(self, robust=False, flow=False, alpha=0.35):
        self.robust, self.flow, self.alpha = robust, flow, alpha
        self.states = {}

    def step(self, pairs, relative, cov, live):
        self.states = {
            i: relative[:2, :2] @ v for i, v in self.states.items() if i in live
        }
        res = {}
        for a, b in pairs:
            v = rigid_icp(a.cloud, b.cloud, self.robust, self.flow) / (b.time - a.time)
            if b.id in self.states:
                v = self.alpha * v + (1 - self.alpha) * self.states[b.id]
            self.states[b.id] = v
            res[b.id] = (v, None)
        return res


class ICP6DoF_EMA(RigidEMA):
    pass


class RICP_EMA_MVDVE(RigidEMA):
    def __init__(self):
        super().__init__(robust=True, alpha=0.06)


class ICPFlow_Baseline(RigidEMA):
    def __init__(self):
        super().__init__(flow=True, alpha=1.0)


class Centroid_KF(VBSTKF):
    def __init__(self):
        super().__init__(kind="centroid", model="cv")


class Gaussian_DA_KF(VBSTKF):
    def __init__(self):
        super().__init__(kind="gaussian")


class Huber_KF(VBSTKF):
    def __init__(self):
        super().__init__(kind="huber")


class Fixed_KF(VBSTKF):
    def __init__(self):
        super().__init__(kind="fixed")
