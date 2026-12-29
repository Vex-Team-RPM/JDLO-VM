"""Run causal inference on one sequence. No labels are read."""

import argparse
from itertools import islice
import json
import math
from pathlib import Path

from _runtime import JDLOVMPipeline
import numpy as np
from scipy.spatial.transform import Rotation


def read_scan(path, columns=4):
    points = np.fromfile(path, dtype="<f4").reshape(-1, columns)
    if not len(points) or not np.isfinite(points[:, :3]).all():
        raise ValueError(f"Empty scan or nonfinite coordinates: {path}")
    return points if columns == 4 else points[:, :4].copy()


def transform(values):
    T = np.eye(4)
    T[:3] = np.asarray(values, dtype=float).reshape(3, 4)
    return T


def calibration(path, field):
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts and parts[0].rstrip(":") == field:
            return transform(parts[1:])
    raise ValueError(f"Missing {field} in {path}")


def tracking_poses(root, seq):
    imu_from_lidar = np.linalg.inv(calibration(root / "calib" / f"{seq}.txt", "Tr_imu_velo"))
    poses = []
    for row in np.loadtxt(root / "oxts" / f"{seq}.txt", ndmin=2):
        lat, lon, alt, roll, pitch, yaw = row[:6]
        if not poses:
            scale = math.cos(math.radians(lat))
        # KITTI Mercator projection, referenced to the first IMU sample.
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
        T[:3, 3] = [
            scale * math.radians(lon) * 6378137.,
            scale * 6378137. * math.log(math.tan(math.radians(90 + lat) / 2)),
            alt,
        ]
        if not poses:
            origin = np.linalg.inv(T)
        poses.append(origin @ T @ imu_from_lidar)
    return poses


def kitti(root, seq, tracking, aided):
    poses = times = None
    if tracking:
        base = root / "training"
        seq = seq.zfill(4)
        scans = base / "velodyne" / seq
        if aided:
            poses = tracking_poses(base, seq)
    else:
        base = root / "dataset" if (root / "dataset").is_dir() else root
        seq = seq.zfill(2)
        folder = base / "sequences" / seq
        scans = folder / "velodyne"
        if (folder / "times.txt").exists():
            times = np.loadtxt(folder / "times.txt", ndmin=1)
        if aided:
            Tr = calibration(folder / "calib.txt", "Tr")
            inv = np.linalg.inv(Tr)
            path = base / "poses" / f"{seq}.txt"
            if not path.exists():
                path = folder / "poses.txt"
            poses = [inv @ transform(row) @ Tr for row in np.loadtxt(path, ndmin=2)]
    for path in sorted(scans.glob("*.bin")):
        i = int(path.stem)
        t = 0.1 * i if times is None else float(times[i])
        yield path, t, None if poses is None else poses[i]


def nu_pose(record):
    T = np.eye(4)
    w, x, y, z = record["rotation"]
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = record["translation"]
    return T


def nuscenes(root, scene, aided):
    def table(name):
        path = root / "v1.0-mini" / (name + ".json")
        return {row["token"]: row for row in json.loads(path.read_text(encoding="utf8"))}

    scenes = {s["name"]: s for s in table("scene").values()}
    first = scenes[scene]["first_sample_token"]
    records = table("sample_data")
    token = next(k for k, r in records.items() if r["sample_token"] == first
                 and r["is_key_frame"] and r["filename"].startswith("samples/LIDAR_TOP/"))
    if aided:
        ego, sensor = table("ego_pose"), table("calibrated_sensor")
    # Follow the LiDAR chain, including the sweeps between annotated keyframes.
    while token:
        r = records[token]
        pose = None
        if aided:
            pose = nu_pose(ego[r["ego_pose_token"]]) @ nu_pose(sensor[r["calibrated_sensor_token"]])
        yield root / r["filename"], r["timestamp"] * 1e-6, pose
        token = r["next"]


def sequence(dataset, root, seq, aided, start=0, frames=None):
    nu = dataset == "nuscenes"
    records = nuscenes(root, seq, aided) if nu else kitti(root, seq, dataset == "kitti_tracking", aided)
    stop = None if frames is None else start + frames
    for path, t, pose in islice(records, start, stop):
        yield read_scan(path, 5 if nu else 4), t, pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["semantickitti", "kitti_tracking", "nuscenes"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--mode", choices=["pure", "aided"], default="pure")
    parser.add_argument("--beams", type=int, choices=[64, 32])
    parser.add_argument("--start", type=int, default=0, help="number of available scans to skip")
    parser.add_argument("--frames", type=int, help="maximum number of scans")
    args = parser.parse_args()
    if args.start < 0 or (args.frames is not None and args.frames < 1):
        parser.error("Use a nonnegative start and a positive frame count.")
    beams = args.beams or (32 if args.dataset == "nuscenes" else 64)
    aided = args.mode == "aided"
    pipe = JDLOVMPipeline("pose_aided" if aided else "lidar_only")
    latency, trajectory, speeds = [], [], []
    tracks = set()
    for points, t, pose in sequence(args.dataset, args.data_root, args.seq, aided, args.start, args.frames):
        out = (pipe.process_aided(points, t, beams, pose) if aided
               else pipe.process_frame(points, t, beams))
        trajectory.append(out["pose"][:3, 3])
        latency.append(out["ms"]["total"])
        for obj in out["objects"]:
            tracks.add(obj["track_id"])
            speeds.append(np.linalg.norm(obj["velocity"]))
    if not trajectory:
        parser.error("No scans found. Check the dataset root, sequence and start offset.")
    distance = np.linalg.norm(np.diff(trajectory, axis=0), axis=1).sum()
    print(f"{args.seq} {args.mode}, {len(latency)} scans: median {np.median(latency):.2f} ms/frame")
    print(f"Path length {distance:.2f} m, final xyz (m) {trajectory[-1].round(3)}")
    print(f"{len(tracks)} confirmed tracks, {len(speeds)} velocity estimates")
    if speeds:
        print(f"Median object speed {np.median(speeds):.2f} m/s")
    for obj in out["objects"]:
        print(f"Final frame: track {obj['track_id']}, vx vy (m/s) {obj['velocity'].round(3)}")


if __name__ == "__main__":
    main()
