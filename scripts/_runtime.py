"""Set the thread budget before importing NumPy or Numba in a CLI process."""

import os
import sys
from pathlib import Path

for name in ("OMP", "OPENBLAS", "MKL", "NUMBA", "BLIS"):
    os.environ[name + "_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import JDLOVMPipeline
