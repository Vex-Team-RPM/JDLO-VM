# JDLO-VM: Joint Dynamic-Aware LiDAR Odometry and Robust Velocity Measurement

Companion code for our IEEE Transactions on Automation Science and Engineering submission.

![JDLO-VM Pipeline](assets/fig1_architecture.png)

JDLO-VM estimates ego-motion and the planar velocities of moving objects directly from successive LiDAR scans. It needs no training data or pretrained detector. In **Pure** mode, only the scans, timestamps and beam count enter the pipeline. **Pose-Aided** mode uses increments from an external trajectory to initialize local registration.

A static voxel map serves two purposes. It constrains odometry and helps identify newly occupied space. We separate point labels from the compact proposals used to mask the map. For each associated proposal, HI-RBA aligns the visible contours and a four-state Student's *t* filter estimates velocity. The calibration in Eq. (20) acts on a copy of the posterior covariance, so it cannot change the track or its velocity.

## Quick start

From the project root, in a fresh Python environment (tested on 64-bit Python 3.14.6):

```sh
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

The first run compiles the Numba kernels. The test casts rays onto a road, walls, stationary structures and a car moving at (−4, 4) m/s. It checks road extraction, dynamic labels, ego-motion, velocity convergence and positive-definite velocity ellipses in both modes.

## Python API

Create one pipeline per sequence. Here `frames` yields an N × 4 float32 array (x, y, z in metres and intensity), a strictly increasing timestamp in seconds and a 4 × 4 float64 LiDAR-to-world transform. The Pure call can run without the third input.

```python
from src import JDLOVMPipeline

pure = JDLOVMPipeline()
aided = JDLOVMPipeline(mode="pose_aided")
for points, t, lidar_to_world in frames:
    result = pure.process_frame(points, t, 64)
    assisted = aided.process_aided(points, t, 64, lidar_to_world)
    for obj in result["objects"]:
        print(obj["track_id"], obj["velocity"], obj["covariance"])
```

Pass raw KITTI points. The 64-beam odometry path already applies the 0.205° HDL-64E elevation correction. Use 32 for nuScenes-mini.

- `pose` maps the current scan to the first scan's frame. `relative` maps the preceding scan into the current one. `ego_cov` is the 6 × 6 registration covariance.
- `p_dyn > 0.5` gives the causal moving-point mask in input order. The pipeline publishes objects after five hits. Each includes a track ID, a 3-D center, a 2-D velocity in the current LiDAR axes (m/s) and a 2 × 2 covariance.
- For the nominal 95% ellipse, multiply each covariance eigenvalue by 5.9915 and take its square root to get the corresponding semi-axis in m/s. Held-out Pure coverage was 91.41% on KITTI Tracking and 93.37% on nuScenes-mini.

## Run a sequence

Obtain the data separately under the dataset providers' terms. The examples assume the following layout. Frame names in KITTI directories are zero-padded.

```text
data/
  SemanticKITTI/dataset/
    sequences/07/velodyne/*.bin
    sequences/07/{times.txt,calib.txt}
    poses/07.txt
  KITTI_Tracking/training/
    velodyne/0001/*.bin
    calib/0001.txt
    oxts/0001.txt
  nuScenes_mini/
    v1.0-mini/{scene,sample_data,ego_pose,calibrated_sensor}.json
    samples/LIDAR_TOP/*.bin
    sweeps/LIDAR_TOP/*.bin
```

```sh
python scripts/eval_sequence.py --dataset semantickitti --data-root data/SemanticKITTI --seq 07 --mode pure --beams 64 --start 700 --frames 30
python scripts/eval_sequence.py --dataset kitti_tracking --data-root data/KITTI_Tracking --seq 0001 --mode aided --beams 64
python scripts/eval_sequence.py --dataset nuscenes --data-root data/nuScenes_mini --seq scene-0103 --mode pure --beams 32
```

The runner prints latency, path length, endpoint and confirmed-track velocities. It does not read labels or score against annotations. Use the splits, association protocol and scoring rules in the paper for comparisons. Starting partway through a sequence resets map and track history.

Pure mode skips pose and calibration files. SemanticKITTI uses `times.txt` when available, otherwise 10 Hz. Aided mode prefers `poses/07.txt` over `sequences/07/poses.txt` and converts camera poses using `Tr`. KITTI Tracking uses 10 Hz and obtains aided poses from OXTS and the IMU-to-LiDAR calibration. For nuScenes-mini we follow the timestamped LIDAR_TOP sweep chain at about 20 Hz, including scans between keyframes.

## CPU latency

```sh
python scripts/bench_latency.py --synthetic --frames 30
python scripts/bench_latency.py --data-root data/KITTI_Tracking/training/velodyne/0001 --frames 100 --cpu 2
```

The benchmark preloads scans, warms up on the first 20 frames (or fewer for short clips), then resets the pipeline and measures the full clip. It forces one thread and excludes disk reads and scoring. Use `--cpu` to pin a logical processor on Windows or Linux. For a flat scan directory, filenames must sort chronologically. The defaults are four floats per point at 10 Hz for 64 beams and five at 20 Hz for 32 beams. Override the point layout with `--columns`.

Table IX reports 12.95 ms/scan (77.2 Hz) on 500 KITTI Tracking scans and 4.96 ms/scan (201.5 Hz) on 500 nuScenes-mini sweeps in Pure mode on logical CPU 2 of an Intel Core i9-14900K. Synthetic timing is a local sanity check. Runtime varies with scene content and hardware.

## Layout

- `src/` contains road fitting, voxel odometry, segmentation, HI-RBA, filtering and the stateful pipeline.
- `scripts/` contains the dataset readers, smoke test and latency benchmark.
- `configs/default.yaml` records Table I and the development choices. Constants live in the source so the file is descriptive and requires no YAML parser at runtime.
- `assets/` contains the pipeline figure.

## Citation

Placeholder pending publication. Replace the author field with the final author list.

```bibtex
@unpublished{jdlovm2026,
  author = {{Author(s)}},
  title  = {{JDLO-VM}: Joint Dynamic-Aware {LiDAR} Odometry and Robust Velocity Measurement},
  note   = {Submitted to IEEE Transactions on Automation Science and Engineering},
  year   = {2026}
}
```

Released under the [MIT License](LICENSE).
