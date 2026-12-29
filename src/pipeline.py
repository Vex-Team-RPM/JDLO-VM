"""Serial pipeline. Aided and blind public interfaces are deliberately separate."""

from time import perf_counter

import numpy as np

from .dynamic_seg import DynamicSeg
from .road_surface import extract_road
from .static_map_lo import StaticMapLO
from .vb_stkf import VBSTKF, Association


class JDLOVMPipeline:
    def __init__(
        self,
        mode="lidar_only",
        use_dynamic_mask=True,
        use_track_feedback=True,
        tracker=None,
        **ablation,
    ):
        self.lo = StaticMapLO(mode, dynamic_mask=use_dynamic_mask)
        self.mos = DynamicSeg()
        self.assoc = Association()
        self.tracker = tracker if tracker is not None else VBSTKF(**ablation)
        self.feedback = use_track_feedback

    def process_frame(self, points, timestamp, num_beams):
        return self._run(points, timestamp, num_beams, None)

    def process_aided(self, points, timestamp, num_beams, pose_prior):
        return self._run(points, timestamp, num_beams, pose_prior)

    def _run(self, p, t, beams, prior):
        start = perf_counter()
        road = extract_road(p, beams)
        t1 = perf_counter()
        T = self.lo.begin(p, t, beams, road, prior)
        t2 = perf_counter()
        hints = (
            self.assoc.priors(np.linalg.inv(T) @ self.lo.pose, t)
            if self.feedback
            else ()
        )
        prob, clusters = self.mos.segment(self.lo.p, road, T, self.lo.map, beams, hints)
        t3 = perf_counter()
        pose, relative, cov = self.lo.finish(self.mos.proposal)
        t4 = perf_counter()
        self.mos.commit(pose)
        t5 = perf_counter()
        self.pairs = self.assoc.update(clusters, relative, t)
        estimates = self.tracker.step(self.pairs, relative, cov, self.assoc.active)
        # Wait for five hits before publishing. Short-lived clutter can still mask the map.
        objects = [
            dict(
                track_id=b.id,
                center=b.center,
                velocity=estimates[b.id][0],
                covariance=estimates[b.id][1],
            )
            for _, b in self.pairs
            if b.hits >= 5
        ]
        end = perf_counter()
        ms = dict(
            road_seg=(t1 - start) * 1e3,
            static_map_lo=((t2 - t1) + (t4 - t3)) * 1e3,
            dynamic_seg=((t3 - t2) + (t5 - t4)) * 1e3,
            hi_rba_vbstkf=(end - t5) * 1e3,
            total=(end - start) * 1e3,
        )
        return dict(
            pose=pose,
            relative=relative,
            ego_cov=cov,
            p_dyn=prob,
            objects=objects,
            estimates=estimates,
            ms=ms,
        )
