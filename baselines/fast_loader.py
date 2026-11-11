"""Module-level loader class for baselines/fast_main.py.

It must live at module level (not inside a function): on Windows, worker processes are started by pickling the loader,
and Python can only pickle classes it can import by name.
"""
import os

from torch_geometric.loader import LinkNeighborLoader as _Original

WORKERS = int(os.environ.get("FEDSHIELD_SAMPLER_WORKERS", "0"))          # training loader
EVAL_WORKERS = int(os.environ.get("FEDSHIELD_EVAL_WORKERS", "0"))        # validation / test loaders


class WorkerLoader(_Original):
    def __init__(self, *args, **kwargs):
        n = WORKERS if kwargs.get("shuffle", False) else EVAL_WORKERS      # only the training loader shuffles
        kwargs.setdefault("num_workers", n)
        if n > 0:
            kwargs.setdefault("persistent_workers", True)
        super().__init__(*args, **kwargs)
