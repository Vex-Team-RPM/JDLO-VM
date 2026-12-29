"""Ray-cast a street with a moving car and check both public interfaces."""

from _runtime import JDLOVMPipeline
import numpy as np

from src.road_surface import extract_road

CAR = np.array([22., -7., -0.9])
VELOCITY = np.array([-4., 4., 0.])
EGO_SPEED = 1.5


def synthetic(frames=30, beams=64):
    # Parameterize by horizontal range. The first surface hit occludes the rest.
    az = (np.arange(1536) + 0.5) * (2 * np.pi / 1536)
    el = np.linspace(-24.8, 2 if beams == 64 else 10, beams)
    x, z = np.meshgrid(np.cos(az), np.tan(np.deg2rad(el)))
    rays = np.stack((x, np.broadcast_to(np.sin(az), x.shape), z), axis=-1).reshape(-1, 3)
    inverse = 1 / rays
    height = 1.74 if beams == 64 else 1.84
    floor = np.where(rays[:, 2] < 0, -height * inverse[:, 2], np.inf)
    walls = np.minimum(16 * abs(inverse[:, 1]), floor)
    hz = 10 if beams == 64 else 20
    # Keep the far wall ahead of the scanner on longer benchmark runs.
    far = max(32, EGO_SPEED * (frames - 1) / hz + 8)
    for k in range(frames):
        t = k / hz
        pose = np.eye(4)
        pose[0, 3] = EGO_SPEED * t
        origin = pose[:3, 3]
        depth = np.minimum(walls, (far - origin[0] * np.sign(rays[:, 0])) * abs(inverse[:, 0]))
        for center, size in (
            ((6, 12, 1), (4, 3, 6)),
            ((-9, -6, 0), (3, 4, 4)),
            ((18, -13, 1), (6, 4, 6)),
            (CAR + VELOCITY * t, (4.2, 1.9, 1.6)),
        ):
            half = np.array(size) / 2
            a = (center - origin - half) * inverse
            b = (center - origin + half) * inverse
            enter = np.minimum(a, b).max(axis=1)
            leave = np.maximum(a, b).min(axis=1)
            hit = (enter > 0) & (enter < leave)
            depth[hit] = np.minimum(depth[hit], enter[hit])
        xyz = rays * depth[:, None]
        yield np.column_stack((xyz, np.ones(len(xyz)))).astype(np.float32), t, pose


def check(scans, aided):
    mode = "pose_aided" if aided else "lidar_only"
    pipe = JDLOVMPipeline(mode)
    errors, latency = [], []
    detections = 0
    for points, t, prior in scans:
        result = (pipe.process_aided(points, t, 64, prior) if aided
                  else pipe.process_frame(points, t, 64))
        latency.append(result["ms"]["total"])
        detections += int(np.any(result["p_dyn"] > 0.5))
        assert np.isfinite(result["ego_cov"]).all()
        expected = (CAR + VELOCITY * t - prior[:3, 3])[:2]
        objects = result["objects"]
        for obj in objects:
            covariance = obj["covariance"]
            np.testing.assert_allclose(covariance, covariance.T, atol=1e-10)
            axes_squared = 5.9915 * np.linalg.eigvalsh(covariance)
            assert np.all(np.isfinite(axes_squared) & (axes_squared > 0))
        if objects:
            car = min(objects, key=lambda obj: np.linalg.norm(obj["center"][:2] - expected))
            if np.linalg.norm(car["center"][:2] - expected) < 3:
                errors.append((t, np.linalg.norm(car["velocity"] - VELOCITY[:2])))
    assert len(errors) >= 5 and errors[-5][0] == scans[-5][1], "Lost the moving car"
    tail_error = np.mean([error for _, error in errors[-5:]])
    drift = np.linalg.norm(result["pose"][:3, 3] - prior[:3, 3])
    print(f"{mode}: dynamic frames {detections}, car estimates {len(errors)}, "
          f"final ego error {drift:.3f} m, last five mean velocity error "
          f"{tail_error:.3f} m/s, {np.median(latency):.2f} ms/frame (median)")
    assert detections and drift < 0.3
    assert tail_error < 1.0


if __name__ == "__main__":
    scans = list(synthetic())
    road, _, _ = extract_road(scans[0][0], 64)
    assert 0 < road.sum() < len(road)
    print(f"{len(scans)} scans, {len(road)} returns each, {road.sum()} road points in scan 0")
    for aided in (False, True):
        check(scans, aided)
    print("PASS")
