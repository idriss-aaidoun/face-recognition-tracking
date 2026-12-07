"""Small reproducibility checks, with explicitly opt-in network access."""

import os

# Bound numerical worker pools before importing NumPy or PyTorch on large servers.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
