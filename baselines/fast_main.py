"""Run IBM's Multi-GNN `main.py` UNMODIFIED, but with parallel neighbour-sampling workers (and optional GPU memory cap).

The official loaders sample every batch in the main process (one CPU core) while the GPU idles. This wrapper gives
`LinkNeighborLoader` worker processes. Sampling is random anyway, so the algorithm, the settings and the statistics of the training are
unchanged; only the wall-clock time per epoch drops.

    python baselines/fast_main.py <the usual main.py arguments>
Environment:
    FEDSHIELD_SAMPLER_WORKERS   sampling workers for the TRAINING loader (default 0 = official behaviour)
    FEDSHIELD_EVAL_WORKERS      sampling workers for the validation/test loaders (default 0; each worker costs RAM)
    FEDSHIELD_GPU_FRACTION      cap on the GPU memory this process may use, e.g. 0.45 (default: no cap)
The peak GPU memory is printed at exit (it ends up in train.log).
"""
import atexit
import os
import runpy
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parent / "multi_gnn" / "main.py"
WORKERS = int(os.environ.get("FEDSHIELD_SAMPLER_WORKERS", "0"))          # training loader
EVAL_WORKERS = int(os.environ.get("FEDSHIELD_EVAL_WORKERS", "0"))        # validation / test loaders
FRACTION = os.environ.get("FEDSHIELD_GPU_FRACTION")


def patch_loaders():
    import torch_geometric.loader as loader_pkg
    original = loader_pkg.LinkNeighborLoader

    class WorkerLoader(original):
        def __init__(self, *args, **kwargs):
            n = WORKERS if kwargs.get("shuffle", False) else EVAL_WORKERS      # only the training loader shuffles
            kwargs.setdefault("num_workers", n)
            if n > 0:
                kwargs.setdefault("persistent_workers", True)
            super().__init__(*args, **kwargs)

    loader_pkg.LinkNeighborLoader = WorkerLoader          # train_util does `from torch_geometric.loader import LinkNeighborLoader`
    print(f"fast_main: LinkNeighborLoader patched: {WORKERS} train workers, {EVAL_WORKERS} eval workers", flush=True)


def gpu_setup():
    import torch
    if FRACTION and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(FRACTION))
        print(f"fast_main: GPU memory capped at {float(FRACTION):.0%}", flush=True)

    @atexit.register
    def _report():
        if torch.cuda.is_available():
            print(f"fast_main: GPU peak allocated {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
                  f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":          # the guard matters on Windows: worker processes re-import this file
    if WORKERS > 0 or EVAL_WORKERS > 0:
        patch_loaders()
    gpu_setup()
    sys.path.insert(0, str(MAIN.parent))
    sys.argv = [str(MAIN)] + sys.argv[1:]
    runpy.run_path(str(MAIN), run_name="__main__")
