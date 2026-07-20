"""Compatibility shims for running pyannote.audio 3.x on torchaudio >= 2.9.

torchaudio 2.9+ removed several APIs that pyannote.audio 3.x still relies on:

* ``torchaudio.AudioMetaData``  - used as a type annotation / info return type
* ``torchaudio.info``           - reads sample rate and frame count
* ``torchaudio.list_audio_backends`` - used to pick an I/O backend

All three can be reconstructed from ``soundfile`` (a hard dependency of this
project), so we restore them rather than pinning torchaudio to an old release.
This keeps the environment on modern torch/torchaudio while avoiding the
TorchCodec/FFmpeg-DLL requirement that pyannote.audio 4.x introduces.

Call :func:`ensure_torchaudio_compat` before importing ``pyannote.audio``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("character_extractor.torchaudio_compat")

_PATCHED = False


def ensure_torchaudio_compat() -> None:
    """Restore torchaudio APIs removed in 2.9+ that pyannote.audio 3.x needs."""
    global _PATCHED
    if _PATCHED:
        return

    import torchaudio

    needs_metadata = not hasattr(torchaudio, "AudioMetaData")
    needs_info = not hasattr(torchaudio, "info")
    needs_backends = not hasattr(torchaudio, "list_audio_backends")

    if not (needs_metadata or needs_info or needs_backends):
        _PATCHED = True
        return

    import soundfile as sf

    if needs_metadata:
        class AudioMetaData:
            """Stand-in for the removed ``torchaudio.AudioMetaData``."""

            def __init__(
                self,
                sample_rate: int = 0,
                num_frames: int = 0,
                num_channels: int = 0,
                bits_per_sample: int = 0,
                encoding: str = "UNKNOWN",
            ):
                self.sample_rate = sample_rate
                self.num_frames = num_frames
                self.num_channels = num_channels
                self.bits_per_sample = bits_per_sample
                self.encoding = encoding

        torchaudio.AudioMetaData = AudioMetaData

    if needs_info:
        def info(uri, *args, **kwargs):
            """Reimplementation of ``torchaudio.info`` backed by soundfile.

            pyannote only reads ``sample_rate`` and ``num_frames``; the extra
            fields are populated on a best-effort basis.  Extra positional /
            keyword arguments (e.g. ``backend=``) are accepted and ignored.
            """
            meta = sf.info(uri)
            return torchaudio.AudioMetaData(
                sample_rate=int(meta.samplerate),
                num_frames=int(meta.frames),
                num_channels=int(meta.channels),
                encoding=str(getattr(meta, "subtype", "") or "UNKNOWN"),
            )

        torchaudio.info = info

    if needs_backends:
        def list_audio_backends():
            """Report soundfile as the available backend."""
            return ["soundfile"]

        torchaudio.list_audio_backends = list_audio_backends

    # torchaudio 2.9+ routes torchaudio.load through torchcodec, which requires
    # FFmpeg shared libraries.  When those DLLs are missing, loading raises at
    # runtime.  Detect that and fall back to a soundfile-based loader so audio
    # decoding keeps working without an FFmpeg install.
    if _torchaudio_load_broken(torchaudio):
        _install_soundfile_loader(torchaudio, sf)

    logger.info("Applied torchaudio compatibility shims for pyannote.audio")
    _PATCHED = True


def _torchaudio_load_broken(torchaudio) -> bool:
    """Return True if ``torchaudio.load`` cannot decode a trivial WAV."""
    import os
    import tempfile
    import wave

    probe = os.path.join(tempfile.gettempdir(), "_torchaudio_compat_probe.wav")
    try:
        if not os.path.exists(probe):
            with wave.open(probe, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x00\x00" * 16)
        torchaudio.load(probe)
        return False
    except Exception as exc:  # noqa: BLE001 - any failure means we should shim
        logger.info("Native torchaudio.load unavailable (%s); using soundfile loader", exc.__class__.__name__)
        return True


def _install_soundfile_loader(torchaudio, sf) -> None:
    """Replace ``torchaudio.load`` with a soundfile-backed implementation."""
    import torch

    def load(
        uri,
        frame_offset: int = 0,
        num_frames: int = -1,
        normalize: bool = True,  # soundfile float reads are already normalized
        channels_first: bool = True,
        format=None,
        buffer_size: int = 4096,
        backend=None,
    ):
        frames = -1 if num_frames is None or num_frames < 0 else num_frames
        data, sample_rate = sf.read(
            uri,
            start=frame_offset or 0,
            frames=frames,
            dtype="float32",
            always_2d=True,
        )  # shape: (frames, channels)
        tensor = torch.from_numpy(data.T.copy())  # (channels, frames)
        if not channels_first:
            tensor = tensor.transpose(0, 1)
        return tensor, int(sample_rate)

    torchaudio.load = load
