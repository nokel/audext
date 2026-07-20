"""Vocal isolation: strip music/effects so analysis hears only voices.

TV/film audio is a mix of dialogue, score, and effects.  Music under a line
pollutes everything downstream -- Whisper hallucinates on it, pyannote
clusters degrade, and ECAPA speaker embeddings drift (the embedding encodes
the accompaniment, not just the voice).  Separating the vocal stem first and
running the whole pipeline on it removes that entire failure class at the
source.

The separator is torchaudio's bundled Hybrid Demucs (HDEMUCS_HIGH_MUSDB_PLUS,
sources: drums/bass/other/vocals) -- no extra dependency; weights download
once via torch.hub.  Separation runs in fixed-size overlapping chunks with a
weighted overlap-add:

* Fixed chunk size is essential on this machine: the Windows ROCm torch
  build JIT-compiles GPU kernels per input *shape*.  The first chunk pays a
  one-time compile (tens of seconds); every further chunk of the same shape
  runs ~30x realtime.  Variable shapes would recompile per chunk and be
  slower than CPU.
* Overlap-add uses a trapezoid weight per chunk and divides by the summed
  weights, so the reconstruction is exact wherever chunks overlap and no
  boundary clicks appear.
"""

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from utils import ExtractionCancelled


class VocalIsolator:
    """Extract the vocal stem from a mixed audio file."""

    MODEL_SAMPLE_RATE = 44100
    CHUNK_SECONDS = 10.0   # fixed shape: one ROCm kernel compile, then fast
    OVERLAP_SECONDS = 1.0  # crossfaded between neighbouring chunks

    def __init__(
        self,
        device: str = "cpu",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Args:
            device: torch device for the separation model ("cpu" or "cuda";
                "cuda" also covers ROCm builds of PyTorch)
            logger: Logger instance
        """
        self.device = "cuda" if device in ("cuda", "rocm") else "cpu"
        self.logger = logger or logging.getLogger("character_extractor.vocals")
        self._model = None
        self._vocals_index = None

    def _load_model(self):
        if self._model is not None:
            return
        import torch
        from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS

        self.logger.info(
            "Loading vocal separation model (Hybrid Demucs) on %s", self.device
        )
        model = HDEMUCS_HIGH_MUSDB_PLUS.get_model()
        model = model.to(self.device).eval()
        self._vocals_index = model.sources.index("vocals")
        self._model = model
        if self.device == "cuda":
            self.logger.info(
                "First separation chunk compiles GPU kernels (one-time, may "
                "take a minute); later chunks run many times realtime"
            )

    def isolate(
        self,
        audio_path: Path,
        output_path: Path,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Path:
        """Write the vocals-only version of ``audio_path`` to ``output_path``.

        Args:
            audio_path: Input audio (any sample rate / channel count)
            output_path: Destination WAV (44.1 kHz, stereo, PCM 16)
            cancel_check: Polled between chunks; True raises
                ExtractionCancelled

        Returns:
            output_path
        """
        import torch
        import soundfile as sf

        self._load_model()

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mix = torch.from_numpy(data.T.copy())  # (channels, frames)
        if mix.shape[0] == 1:
            mix = mix.repeat(2, 1)  # model is trained on stereo
        elif mix.shape[0] > 2:
            mix = mix[:2]
        if sr != self.MODEL_SAMPLE_RATE:
            import torchaudio.functional as F
            mix = F.resample(mix, sr, self.MODEL_SAMPLE_RATE)

        sr = self.MODEL_SAMPLE_RATE
        n_frames = mix.shape[1]
        chunk_len = int(self.CHUNK_SECONDS * sr)
        overlap = int(self.OVERLAP_SECONDS * sr)
        hop = chunk_len - overlap

        # Demucs-style normalization: statistics of the mono mixdown.
        ref = mix.mean(dim=0)
        ref_mean, ref_std = float(ref.mean()), float(ref.std())
        mix = (mix - ref_mean) / (ref_std + 1e-8)

        # Trapezoid weight: exact reconstruction after dividing by the summed
        # weights (out = sum(v*w) / sum(w) == v wherever a single chunk or
        # perfectly crossfaded neighbours cover a sample).
        weight = torch.ones(chunk_len)
        ramp = torch.linspace(1e-4, 1.0, overlap)
        weight[:overlap] = ramp
        weight[-overlap:] = ramp.flip(0)

        out = torch.zeros(2, n_frames)
        weight_sum = torch.zeros(n_frames)

        starts = list(range(0, max(n_frames - overlap, 1), hop))
        total = len(starts)
        self.logger.info(
            "Separating vocals: %.1f min of audio in %d chunks",
            n_frames / sr / 60.0, total,
        )

        with torch.no_grad():
            for i, start in enumerate(starts):
                if cancel_check is not None and cancel_check():
                    raise ExtractionCancelled("Extraction cancelled by user")

                piece = mix[:, start:start + chunk_len]
                valid = piece.shape[1]
                if valid < chunk_len:
                    # Pad to the fixed shape so ROCm never recompiles.
                    piece = torch.nn.functional.pad(
                        piece, (0, chunk_len - valid)
                    )

                sources = self._model(piece.unsqueeze(0).to(self.device))
                vocals = sources[0, self._vocals_index].cpu()  # (2, chunk_len)

                w = weight[:valid]
                out[:, start:start + valid] += vocals[:, :valid] * w
                weight_sum[start:start + valid] += w

                if total >= 10 and (i + 1) % max(total // 10, 1) == 0:
                    self.logger.info(
                        "Vocal separation: %d/%d chunks", i + 1, total
                    )

        out = out / weight_sum.clamp(min=1e-8)
        out = out * (ref_std + 1e-8) + ref_mean

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(
            str(output_path),
            out.numpy().T,
            sr,
            subtype="PCM_16",
        )
        self.logger.info("Vocal stem written: %s", output_path)
        return output_path
