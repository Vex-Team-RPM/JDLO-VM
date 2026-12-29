"""Time a single CPU thread on preloaded scans, after a separate warmup."""

import argparse
import os
from pathlib import Path

from _runtime import JDLOVMPipeline
import numpy as np

from eval_sequence import read_scan
from smoke_test import synthetic


def pin(cpu):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        set_mask = kernel.SetProcessAffinityMask
        set_mask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        if cpu >= ctypes.sizeof(ctypes.c_size_t) * 8:
            raise ValueError("CPU outside this processor group")
        if not set_mask(kernel.GetCurrentProcess(), 1 << cpu):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    else:
        raise SystemExit("CPU pinning unavailable here. Omit --cpu.")


def measure(scans, beams):
    pipe = JDLOVMPipeline()
    return np.array([pipe.process_frame(p, t, beams)["ms"]["total"] for p, t in scans])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--data-root", type=Path, help="directory of ordered .bin scans")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--beams", type=int, choices=[64, 32], default=64)
    parser.add_argument("--columns", type=int, choices=[4, 5], help="floats per point")
    parser.add_argument("--cpu", type=int, help="logical CPU index for processor affinity")
    args = parser.parse_args()
    if args.frames <= 0 or (args.cpu is not None and args.cpu < 0):
        parser.error("Expected a positive frame count and a nonnegative CPU index.")
    if args.cpu is not None:
        pin(args.cpu)
    if args.synthetic:
        scans = [(p, t) for p, t, _ in synthetic(args.frames, args.beams)]
    else:
        paths = sorted(args.data_root.glob("*.bin"))[:args.frames]
        if len(paths) < args.frames:
            parser.error(f"Found {len(paths)} scans, requested {args.frames}.")
        dt = 0.1 if args.beams == 64 else 0.05
        columns = args.columns or (4 if args.beams == 64 else 5)
        scans = [(read_scan(path, columns), i * dt) for i, path in enumerate(paths)]
    warmup = scans[:20]
    measure(warmup, args.beams)
    ms = measure(scans, args.beams)
    print(f"Pure, {args.beams} beams, one thread, {len(warmup)} warmup + reset, "
          f"{len(ms)} measured frames")
    print(f"Mean {ms.mean():.2f} ms/frame, SD {ms.std():.2f} ms, "
          f"p95 {np.percentile(ms, 95):.2f} ms, {1000 / ms.mean():.1f} Hz")


if __name__ == "__main__":
    main()
