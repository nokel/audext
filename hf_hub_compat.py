"""Compatibility shim for running pyannote.audio 3.x on huggingface_hub 1.x.

huggingface_hub >= 1.0 removed the long-deprecated ``use_auth_token`` keyword
from ``hf_hub_download`` (it was renamed to ``token``).  pyannote.audio 3.x
still calls ``hf_hub_download(..., use_auth_token=...)``, which now fails with::

    hf_hub_download() got an unexpected keyword argument 'use_auth_token'

We wrap ``hf_hub_download`` so that ``use_auth_token`` is transparently mapped
to ``token`` when the installed huggingface_hub no longer accepts it.  The wrap
must be applied *before* ``pyannote.audio`` is imported, because pyannote does
``from huggingface_hub import hf_hub_download`` at module load time.
"""

from __future__ import annotations

import functools
import inspect
import logging

logger = logging.getLogger("character_extractor.hf_hub_compat")

_PATCHED = False


def ensure_hf_hub_compat() -> None:
    """Map ``use_auth_token`` to ``token`` for hf_hub_download if needed."""
    global _PATCHED
    if _PATCHED:
        return

    import huggingface_hub

    original = huggingface_hub.hf_hub_download

    try:
        params = inspect.signature(original).parameters
    except (TypeError, ValueError):
        params = {}

    accepts_use_auth_token = "use_auth_token" in params
    accepts_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    # Nothing to do if the installed version still understands use_auth_token.
    if accepts_use_auth_token or accepts_var_keyword:
        _PATCHED = True
        return

    @functools.wraps(original)
    def hf_hub_download(*args, **kwargs):
        if "use_auth_token" in kwargs:
            token = kwargs.pop("use_auth_token")
            # Respect an explicit token= if one was also supplied.
            kwargs.setdefault("token", token)
        return original(*args, **kwargs)

    huggingface_hub.hf_hub_download = hf_hub_download
    logger.info("Applied huggingface_hub compatibility shim (use_auth_token -> token)")
    _PATCHED = True
