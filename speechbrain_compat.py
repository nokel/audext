"""Compatibility patch for SpeechBrain's lazy-import guard on Windows.

SpeechBrain registers optional integrations (k2_fsa, huggingface.wordemb, ...)
as ``LazyModule`` objects in ``sys.modules``.  Whenever any code calls
``inspect.stack()`` / ``inspect.getmodule`` (which SpeechBrain itself does via
``lazy_loader``), CPython iterates ``sys.modules`` and evaluates
``hasattr(module, "__file__")`` on each entry.  For a ``LazyModule`` whose
optional dependency is not installed, that attribute access triggers the real
import, which raises ``ImportError`` -- and because ``hasattr`` only suppresses
``AttributeError``, the ``ImportError`` propagates and crashes unrelated code
(e.g. speaker-embedding extraction).

SpeechBrain already tries to prevent this: ``LazyModule.ensure_module`` raises
``AttributeError`` when the caller is ``inspect.py``.  But the check is
``filename.endswith("/inspect.py")`` -- a POSIX separator that never matches on
Windows (``...\\inspect.py``).  We replace the method with a separator-agnostic
version so the guard works on Windows too.

Call :func:`ensure_speechbrain_compat` before using any SpeechBrain model.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import sys
import warnings

logger = logging.getLogger("character_extractor.speechbrain_compat")

_PATCHED = False


def _ensure_torch_distributed_stubs() -> None:
    """Give torch.distributed the names SpeechBrain imports at module load.

    The Windows ROCm build of PyTorch ships torch.distributed with
    ``is_available() == False`` and none of the usual symbols (ReduceOp,
    is_initialized, ...).  SpeechBrain imports ``ReduceOp`` at import time and
    guards all *runtime* distributed calls behind ``is_initialized()`` -- so
    inference only needs the names to exist, never to work.
    """
    import torch.distributed as dist

    if getattr(dist, "is_available", lambda: False)() and hasattr(dist, "ReduceOp"):
        return

    class _ReduceOpStub:
        SUM = "sum"
        AVG = "avg"
        PRODUCT = "product"
        MIN = "min"
        MAX = "max"
        BAND = "band"
        BOR = "bor"
        BXOR = "bxor"
        PREMUL_SUM = "premul_sum"

    stubs = {
        "ReduceOp": _ReduceOpStub,
        "is_initialized": lambda: False,
        "get_rank": lambda *a, **k: 0,
        "get_world_size": lambda *a, **k: 1,
        "barrier": lambda *a, **k: None,
        "all_reduce": lambda tensor, *a, **k: tensor,
        "broadcast": lambda tensor, *a, **k: tensor,
        "all_gather": lambda *a, **k: None,
        "init_process_group": lambda *a, **k: None,
        "destroy_process_group": lambda *a, **k: None,
    }
    for name, value in stubs.items():
        if not hasattr(dist, name):
            setattr(dist, name, value)
    logger.info("Installed torch.distributed inference stubs (build lacks them)")


def ensure_speechbrain_compat() -> None:
    """Make SpeechBrain's LazyModule inspect.py guard work on Windows."""
    global _PATCHED
    if _PATCHED:
        return

    _ensure_torch_distributed_stubs()

    try:
        from speechbrain.utils.importutils import LazyModule
    except Exception as exc:  # noqa: BLE001 - speechbrain missing/changed
        logger.debug("SpeechBrain LazyModule not available: %s", exc)
        _PATCHED = True
        return

    if not hasattr(LazyModule, "ensure_module"):
        _PATCHED = True
        return

    def ensure_module(self, stacklevel: int):
        importer_frame = None
        try:
            importer_frame = inspect.getframeinfo(sys._getframe(stacklevel + 1))
        except (AttributeError, ValueError):
            warnings.warn(
                "Failed to inspect frame to check if we should ignore importing "
                "a module lazily."
            )

        # Separator-agnostic check (the original uses '/inspect.py', which never
        # matches Windows '\\inspect.py').  When inspect.py is walking modules,
        # behave as if the attribute is absent instead of forcing the import.
        if (
            importer_frame is not None
            and os.path.basename(importer_frame.filename) == "inspect.py"
        ):
            raise AttributeError()

        if self.lazy_module is None:
            try:
                if self.package is None:
                    self.lazy_module = importlib.import_module(self.target)
                else:
                    self.lazy_module = importlib.import_module(
                        f".{self.target}", self.package
                    )
            except Exception as e:  # noqa: BLE001 - mirror upstream behavior
                raise ImportError(f"Lazy import of {repr(self)} failed") from e

        return self.lazy_module

    LazyModule.ensure_module = ensure_module
    logger.info("Applied SpeechBrain LazyModule inspect-guard patch (Windows paths)")
    _PATCHED = True
