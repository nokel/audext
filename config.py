"""Configuration management for the character extractor application."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import json


@dataclass
class AudioConfig:
    """Audio processing configuration."""
    
    mp3_bitrate: int = 320  # 128, 192, 256, or 320 kbps
    export_format: str = "mp3"  # "mp3" or "wav"
    sample_rate: Optional[int] = None  # None = preserve original
    audio_padding: float = 0.25  # seconds before/after each line
    silence_between_lines: float = 0.5  # seconds
    min_duration: float = 0.3  # minimum clip duration in seconds


@dataclass
class TranscriptionConfig:
    """Transcription configuration."""
    
    model_size: str = "base"  # tiny, base, small, medium, large
    language: Optional[str] = None  # None = auto-detect
    device: str = "cpu"  # "cpu", "cuda", "rocm", "onnx"
    compute_type: str = "int8"  # int8, int16, float16, float32
    use_onnx: bool = False  # Use ONNX Runtime for inference
    onnx_execution_provider: str = "cpu"  # "cpu", "cuda", "dml", "rocm"
    # Device for the PyTorch models (pyannote diarization, speechbrain
    # embeddings).  "cuda" also covers ROCm builds of PyTorch (HIP exposes the
    # GPU through the CUDA API).  Set via DeviceManager.resolve_backend.
    torch_device: str = "cpu"  # "cpu" or "cuda"


@dataclass
class DiarizationConfig:
    """Speaker diarization configuration."""
    
    model: str = "pyannote/speaker-diarization-3.0"
    huggingface_token: Optional[str] = None  # Required after accepting model terms
    num_speakers: Optional[int] = None  # None = auto-detect
    min_duration_overlap: float = 0.5


@dataclass
class VoiceMatchConfig:
    """Voice matching configuration."""
    
    model: str = "speechbrain"  # "speechbrain" or "resemblyzer"
    # Raw cosine similarity required to accept a diarization cluster as the
    # reference voice.  ECAPA-TDNN calibration: SpeechBrain's own verify_batch
    # threshold is 0.25 (same speaker typically 0.4-0.7, different < 0.2).
    confidence_threshold: float = 0.25
    speaker_embedding_dim: int = 256


@dataclass
class VocalIsolationConfig:
    """Vocal isolation (music/effects removal) configuration."""

    # Separate the vocal stem (Hybrid Demucs) and run transcription,
    # diarization, voice matching, and clip export on it.  Music and effects
    # under dialogue otherwise leak into speaker embeddings and clips.
    enabled: bool = True


@dataclass
class SubtitleConfig:
    """Subtitle configuration."""
    
    enabled: bool = True
    formats: list[str] = field(default_factory=lambda: ["srt", "ass"])
    improve_timestamps: bool = True


@dataclass
class FaceRecognitionConfig:
    """Face recognition configuration (optional)."""
    
    enabled: bool = False
    model: str = "buffalo_l"  # InsightFace model
    confidence_threshold: float = 0.5


@dataclass
class ExportConfig:
    """Export configuration."""
    
    formats: list[str] = field(default_factory=lambda: ["txt", "json", "csv"])
    create_combined_audio: bool = True
    create_video_clips: bool = False  # Video clips instead of audio


@dataclass
class ApplicationConfig:
    """Main application configuration."""
    
    audio: AudioConfig = field(default_factory=AudioConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    voice_match: VoiceMatchConfig = field(default_factory=VoiceMatchConfig)
    vocal_isolation: VocalIsolationConfig = field(default_factory=VocalIsolationConfig)
    subtitle: SubtitleConfig = field(default_factory=SubtitleConfig)
    face_recognition: FaceRecognitionConfig = field(default_factory=FaceRecognitionConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    
    # Paths
    output_directory: Optional[Path] = None
    temp_directory: Optional[Path] = None
    model_directory: Optional[Path] = None  # Defaults to models/ or launcher override
    
    # Processing
    num_workers: int = 4
    skip_existing: bool = False
    
    @classmethod
    def from_json(cls, path: Path) -> "ApplicationConfig":
        """Load configuration from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)
    
    def to_json(self, path: Path) -> None:
        """Save configuration to JSON file."""
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2, default=str)


# Default configuration instance
default_config = ApplicationConfig()
