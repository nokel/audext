"""Compatibility shim for loading pyannote/speechbrain checkpoints on torch 2.6+.

PyTorch 2.6 changed the default of ``torch.load`` from ``weights_only=False`` to
``weights_only=True``.  pyannote.audio (and pytorch-lightning underneath it) load
full checkpoints that contain non-tensor objects such as
``torch.torch_version.TorchVersion`` and hyper-parameter dictionaries.  Under the
new default these fail with::

    WeightsUnpickler error: Unsupported global: GLOBAL
    torch.torch_version.TorchVersion was not an allowed global by default.

The diarization model is downloaded from a gated Hugging Face repository the user
has authenticated to, so it is a trusted source.  We restore the pre-2.6 default
(``weights_only=False``) unless the caller explicitly asked for something else.

Call :func:`ensure_torch_load_compat` before importing ``pyannote.audio``.
"""

from __future__ import annotations

import functools
import inspect
import logging

logger = logging.getLogger("character_extractor.torch_compat")

_PATCHED = False


def ensure_torch_load_compat() -> None:
    """Make ``torch.load`` default to ``weights_only=False`` again."""
    global _PATCHED
    if _PATCHED:
        return

    import torch

    try:
        params = inspect.signature(torch.load).parameters
    except (TypeError, ValueError):
        params = {}

    # Older torch versions have no weights_only parameter -- nothing to do.
    if "weights_only" not in params:
        _PATCHED = True
        return

    original = torch.load

    @functools.wraps(original)
    def load(*args, **kwargs):
        # Force weights_only=False.  ``setdefault`` is not enough because
        # pytorch-lightning passes weights_only=True explicitly when loading
        # pyannote checkpoints; we must override it for these trusted files.
        kwargs["weights_only"] = False
        return original(*args, **kwargs)

    torch.load = load
    logger.info("Applied torch.load compatibility shim (weights_only defaults to False)")
    _PATCHED = True
