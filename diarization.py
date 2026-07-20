"""Speaker diarization using pyannote.audio."""

import json
import logging
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class SpeakerSegment:
    """Speaker segment from diarization."""
    
    speaker: str
    start: float
    end: float
    confidence: float = 1.0


@dataclass
class DiarizationResult:
    """Complete diarization result."""
    
    duration: float
    segments: list[SpeakerSegment]
    num_speakers: int
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "duration": self.duration,
            "num_speakers": self.num_speakers,
            "segments": [asdict(s) for s in self.segments]
        }


class SpeakerDiarizer:
    """Perform speaker diarization using pyannote.audio."""
    
    def __init__(
        self,
        model_name: str = "pyannote/speaker-diarization-3.0",
        device: str = "cpu",
        huggingface_token: Optional[str] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize diarizer.
        
        Args:
            model_name: Model name from Hugging Face
            device: Device to use (cpu, cuda, rocm). ONNX transcription does
                not make pyannote an ONNX model, so it uses CPU for ``onnx``.
            logger: Logger instance
        """
        self.model_name = model_name
        self.device = device
        self.huggingface_token = huggingface_token or os.environ.get("HF_TOKEN")
        self.logger = logger or logging.getLogger("character_extractor.diarizer")

        if self.model_name.startswith("pyannote/") and not self.huggingface_token:
            raise RuntimeError(
                "PyAnnote diarization requires a Hugging Face access token. "
                "Accept the terms for the configured model on Hugging Face, then set HF_TOKEN "
                "or enter the token in Settings."
            )
        
        self.logger.info(f"Loading diarization model: {model_name}")
        try:
            # pyannote.audio 3.x relies on torchaudio APIs (AudioMetaData, info,
            # list_audio_backends, and an FFmpeg-free load path) that torchaudio
            # 2.9+ removed or routed through torchcodec.  Restore them via
            # soundfile before importing pyannote so no FFmpeg DLLs are needed.
            from torchaudio_compat import ensure_torchaudio_compat
            ensure_torchaudio_compat()

            # pyannote.audio 3.x calls hf_hub_download(use_auth_token=...), but
            # huggingface_hub 1.x renamed that argument to ``token``.  Patch it
            # before pyannote imports hf_hub_download at module load time.
            from hf_hub_compat import ensure_hf_hub_compat
            ensure_hf_hub_compat()

            # torch 2.6 flipped torch.load's default to weights_only=True, which
            # breaks loading pyannote's (trusted, gated) checkpoints.  Restore
            # the old default before pyannote loads any checkpoint.
            from torch_compat import ensure_torch_load_compat
            ensure_torch_load_compat()

            # Avoid importing torchcodec/pyannote during GUI startup.  Those
            # dependencies are needed only when the user starts extraction.
            from pyannote.audio import Pipeline
            self.pipeline = Pipeline.from_pretrained(model_name, use_auth_token=self.huggingface_token)
        except ImportError as exc:
            raise RuntimeError(
                "Speaker diarization dependencies could not be loaded. "
                "Restart launch.py to repair the environment."
            ) from exc

        # pyannote returns None (instead of raising) when the model cannot be
        # downloaded -- almost always an invalid token or unaccepted terms.
        if self.pipeline is None:
            raise RuntimeError(
                f"Could not load diarization model '{model_name}'. The Hugging Face "
                "token is likely invalid, or the model's terms have not been accepted. "
                f"Accept the terms at https://hf.co/{model_name} and "
                "https://hf.co/pyannote/segmentation-3.0, then enter a valid token in Settings."
            )

        if device in {"cuda", "rocm"}:
            # ROCm PyTorch uses the CUDA-compatible device interface.  Only
            # move to the GPU when torch actually has one; a wrong label must
            # not crash diarization.
            import torch
            if torch.cuda.is_available():
                self.pipeline.to(torch.device("cuda"))
                self.logger.info(
                    "Diarization on GPU: %s", torch.cuda.get_device_name(0)
                )
            else:
                self.logger.warning(
                    "GPU requested for diarization but this PyTorch build has "
                    "no GPU support; running on CPU"
                )
    
    def diarize(
        self,
        audio_path: Path,
        num_speakers: Optional[int] = None,
        min_duration_overlap: float = 0.5
    ) -> DiarizationResult:
        """
        Perform speaker diarization.
        
        Args:
            audio_path: Path to audio file
            num_speakers: Number of speakers. If None, auto-detect
            min_duration_overlap: Minimum overlap duration for segment merging
            
        Returns:
            DiarizationResult with speaker segments
            
        Raises:
            RuntimeError: If diarization fails
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        self.logger.info(f"Diarizing: {audio_path}")
        
        try:
            # The 3.x pipeline accepts speaker bounds when invoked.  Avoid
            # ``clone``/``instantiate``: pretrained Pipeline objects do not
            # expose that API consistently across 3.x versions.
            options = {"num_speakers": num_speakers} if num_speakers else {}
            diarization = self.pipeline(str(audio_path), **options)
            
            # Extract segments
            segments = []
            for segment, track, speaker in diarization.itertracks(yield_label=True):
                speaker_segment = SpeakerSegment(
                    speaker=speaker,
                    start=segment.start,
                    end=segment.end,
                    confidence=1.0
                )
                segments.append(speaker_segment)
            
            # Sort by start time
            segments.sort(key=lambda x: x.start)
            
            # Count unique speakers
            unique_speakers = set(s.speaker for s in segments)
            num_speakers_found = len(unique_speakers)
            
            self.logger.info(
                f"Diarization complete: {num_speakers_found} speakers, "
                f"{len(segments)} segments"
            )
            
            # Calculate duration
            duration = max(s.end for s in segments) if segments else 0.0
            
            return DiarizationResult(
                duration=duration,
                segments=segments,
                num_speakers=num_speakers_found
            )
            
        except Exception as e:
            raise RuntimeError(f"Diarization failed: {e}")
    
    def save_diarization(self, result: DiarizationResult, output_path: Path) -> None:
        """
        Save diarization result to JSON.
        
        Args:
            result: DiarizationResult object
            output_path: Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)
        
        self.logger.info(f"Diarization saved to: {output_path}")
    
    def get_speaker_labels(self, result: DiarizationResult) -> list[str]:
        """
        Get sorted list of unique speaker labels.
        
        Args:
            result: DiarizationResult object
            
        Returns:
            List of speaker labels
        """
        speakers = sorted(set(s.speaker for s in result.segments))
        return speakers
    
    def merge_overlapping_segments(
        self,
        result: DiarizationResult,
        max_gap: float = 0.1
    ) -> DiarizationResult:
        """
        Merge overlapping or closely-spaced segments from same speaker.
        
        Args:
            result: Original DiarizationResult
            max_gap: Maximum gap between segments to merge (seconds)
            
        Returns:
            DiarizationResult with merged segments
        """
        # Group segments by speaker
        speaker_segments = {}
        for seg in result.segments:
            if seg.speaker not in speaker_segments:
                speaker_segments[seg.speaker] = []
            speaker_segments[seg.speaker].append(seg)
        
        # Merge segments for each speaker
        merged_segments = []
        for speaker in sorted(speaker_segments.keys()):
            segs = sorted(speaker_segments[speaker], key=lambda x: x.start)
            
            current_start = segs[0].start
            current_end = segs[0].end
            
            for seg in segs[1:]:
                if seg.start - current_end <= max_gap:
                    # Merge
                    current_end = seg.end
                else:
                    # Save previous segment
                    merged_segments.append(SpeakerSegment(
                        speaker=speaker,
                        start=current_start,
                        end=current_end
                    ))
                    current_start = seg.start
                    current_end = seg.end
            
            # Save last segment
            merged_segments.append(SpeakerSegment(
                speaker=speaker,
                start=current_start,
                end=current_end
            ))
        
        # Sort by start time
        merged_segments.sort(key=lambda x: x.start)
        
        self.logger.info(f"Merged segments: {len(result.segments)} -> {len(merged_segments)}")
        
        return DiarizationResult(
            duration=result.duration,
            segments=merged_segments,
            num_speakers=result.num_speakers
        )
