"""CardioTwin test suite.

Run from the repo root (NOT from inside tests/):

    python -m unittest discover -s tests -t . -v

The `-t .` matters: it makes the repo root the top-level import directory,
so `tests.twin.test_*` modules import the real `twin/` package instead of
shadowing it with `tests/twin/`.

This file is imported before any test module (and before numpy loads a
BLAS), so it is also where the suite pins the BLAS thread count: the
Kalman update solves a 4x4 system per event, and on WSL a multi-threaded
BLAS spends ~6 ms per tiny solve in thread synchronisation versus ~8 us
single-threaded. Setting these here -- with setdefault, so an explicit
caller choice still wins -- keeps the Level-1 gate (thousands of updates)
inside a sane wall time without touching production code.
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
