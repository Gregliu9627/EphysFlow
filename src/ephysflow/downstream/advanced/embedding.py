"""Run non-parametric UMAP in isolation from optional TensorFlow/PyTorch integrations."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np


def project(features, seed):
    with TemporaryDirectory(prefix="ephys-umap-") as td:
        folder = Path(td)
        np.save(folder / "features.npy", np.asarray(features, float), allow_pickle=False)
        try:
            worker = subprocess.run(
                [sys.executable, "-m", __name__, str(int(seed)), td],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=300,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("UMAP exceeded the 300 s time limit") from exc
        if worker.returncode or not (folder / "result.npy").is_file():
            detail = worker.stderr.decode("utf-8", "replace")[-900:]
            raise RuntimeError("UMAP failed. Install ephysflow[embedding] or omit --umap. " + detail)
        result = np.load(folder / "result.npy", allow_pickle=False)
    if result.shape != (len(features), 2) or not np.isfinite(result).all():
        raise ValueError("Invalid UMAP coordinates")
    return result


if __name__ == "__main__":
    # UMAP imports the unrelated optional neural-network backend eagerly. Disable
    # that import in this process only, keeping the caller's library state intact.
    sys.modules["umap.parametric_umap"] = None
    from umap import UMAP

    folder = Path(sys.argv[2])
    x = np.load(folder / "features.npy", allow_pickle=False)
    points = UMAP(random_state=int(sys.argv[1]), n_jobs=1, n_neighbors=min(15, len(x) - 1)).fit_transform(x)
    np.save(folder / "result.npy", points, allow_pickle=False)
