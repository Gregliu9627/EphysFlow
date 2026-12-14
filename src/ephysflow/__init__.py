"""EphysFlow: QC-first, animal-level in-vivo electrophysiology core package."""

import os as _os

# Bound BLAS threads before numerical imports to prevent oversubscription on high-core servers
_THREADS = _os.environ.get("EPHYSFLOW_NATIVE_THREADS", "8")
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_var, _THREADS)

__version__ = "2.0.3"

__all__ = ["__version__"]
