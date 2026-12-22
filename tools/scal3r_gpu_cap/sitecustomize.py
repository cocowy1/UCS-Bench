"""Hard cap on the GPU memory of one Scal3R backend process.

``tools/scal3r_run_video.py`` puts this directory on ``PYTHONPATH`` and sets
``DIRECTME_CUDA_ALLOC_CAP_GB`` for the job, so ``site`` imports this file in
every Python process of the job. Only the backend (the one process that uses
the GPU: its ``scal3r.pipelines.backend`` module is what runs as ``__main__``)
is capped, right before that module starts: its PyTorch allocator refuses to
allocate beyond the cap, so when the work needs more memory it is this process
that gets the CUDA out-of-memory error and never a neighbour on the same GPU.
The CUDA context and library workspaces outside the allocator take roughly
1.5 GB on top of the cap. Nothing is imported and no CUDA context is created
in the other processes of the job (the ``scal3r.run`` orchestrator and the
pre-processing workers).
"""

import importlib.abc
import importlib.util
import os
import sys

BACKEND_MODULE = "scal3r.pipelines.backend"


def apply_cap(cap_gb: float) -> float:
    import torch

    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(cap_gb / total_gb, 1.0), 0)
    return total_gb


class _CappingLoader(importlib.abc.Loader):
    def __init__(self, loader, cap_gb: float):
        self._loader = loader
        self._cap_gb = cap_gb
        self._capped = False

    def _cap_once(self) -> None:
        if self._capped:
            return
        self._capped = True
        total_gb = apply_cap(self._cap_gb)
        print(f"[gpu_cap] allocator of this Scal3R backend capped at {self._cap_gb} GB of {total_gb:.0f} GB", flush=True)

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def get_code(self, fullname):
        # ``python -m`` (runpy) compiles the module through get_code and never calls exec_module.
        code = self._loader.get_code(fullname)
        self._cap_once()
        return code

    def exec_module(self, module):
        self._cap_once()
        self._loader.exec_module(module)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class CappingFinder(importlib.abc.MetaPathFinder):
    """Wraps the loader of ``scal3r.pipelines.backend`` the first time it is imported."""

    def __init__(self, cap_gb: float):
        self._cap_gb = cap_gb

    def find_spec(self, fullname, path=None, target=None):
        if fullname != BACKEND_MODULE:
            return None
        sys.meta_path.remove(self)  # one shot: find_spec below must not come back to us
        spec = importlib.util.find_spec(fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _CappingLoader(spec.loader, self._cap_gb)
        return spec


def main() -> None:
    cap = os.environ.get("DIRECTME_CUDA_ALLOC_CAP_GB", "").strip()
    if cap:
        sys.meta_path.insert(0, CappingFinder(float(cap)))


main()
