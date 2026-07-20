"""Audio transcription using Faster-Whisper."""

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Optional
import subprocess

import numpy as np

from utils import ExtractionCancelled


def _raise_if_cancelled(cancel_check: Optional[Callable[[], bool]]) -> None:
    """Raise ExtractionCancelled when the user has requested cancellation."""
    if cancel_check is not None and cancel_check():
        raise ExtractionCancelled("Extraction cancelled by user")


@dataclass
class TranscriptionSegment:
    """Single transcribed segment."""
    
    id: int
    start: float
    end: float
    text: str
    confidence: float
    language: Optional[str] = None
    words: Optional[list[dict]] = None


@dataclass
class Transcription:
    """Complete transcription result."""
    
    language: str
    duration: float
    segments: list[TranscriptionSegment]
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "language": self.language,
            "duration": self.duration,
            "segments": [asdict(s) for s in self.segments]
        }


class AudioExtractor:
    """Extract audio from video files."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize audio extractor.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger("character_extractor.audio")
    
    def extract(
        self,
        video_path: Path,
        output_path: Path,
        audio_format: str = "wav"
    ) -> Path:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to video file
            output_path: Path for output audio file
            audio_format: Audio format (wav, mp3, aac)
            
        Returns:
            Path to extracted audio file
            
        Raises:
            RuntimeError: If extraction fails
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Extracting audio from: {video_path}")
        
        try:
            cmd = [
                "ffmpeg",
                "-i", str(video_path),
                "-q:a", "0",
                "-map", "a",
                "-y",
                str(output_path)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            self.logger.info(f"Audio extracted to: {output_path}")
            return output_path
            
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to extract audio: {e.stderr}")


class AudioTranscriber:
    """Transcribe audio using Faster-Whisper."""
    
    def __init__(
        self,
        model_size: str = "base",
        language: Optional[str] = None,
        device: str = "cpu",
        compute_type: str = "int8",
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize transcriber.
        
        Args:
            model_size: Model size (tiny, base, small, medium, large)
            language: Language code (e.g., 'en'). None = auto-detect
            device: Device to use (cpu, cuda, rocm).  ROCm uses PyTorch's
                CUDA-compatible device name.
            compute_type: Compute type (int8, int16, float16, float32)
            logger: Logger instance
        """
        self.model_size = model_size
        self.language = language
        # PyTorch ROCm exposes AMD GPUs through the CUDA device API.  This is
        # also the device spelling expected by libraries built on PyTorch.
        self.device = "cuda" if device == "rocm" else device
        self.compute_type = compute_type
        self.logger = logger or logging.getLogger("character_extractor.transcriber")

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Faster-Whisper transcription requires the 'faster-whisper' package. "
                "Install the base project dependencies or select --device onnx."
            ) from exc

        self.logger.info(f"Loading Whisper model: {model_size}")
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type
        )
    
    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None
    ) -> Transcription:
        """
        Transcribe audio file.

        Args:
            audio_path: Path to audio file
            language: Language code. If None, uses model's default
            cancel_check: Callable polled between segments; when it returns
                True, ExtractionCancelled is raised

        Returns:
            Transcription object with segments and word-level timestamps

        Raises:
            RuntimeError: If transcription fails
            ExtractionCancelled: If cancel_check reports cancellation
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        lang = language or self.language

        self.logger.info(f"Transcribing audio: {audio_path}")

        try:
            segments, info = self.model.transcribe(
                str(audio_path),
                language=lang,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"threshold": 0.6}
            )

            transcription_segments = []

            # faster-whisper decodes lazily while this loop consumes the
            # generator, so polling here cancels mid-transcription.
            for segment in segments:
                _raise_if_cancelled(cancel_check)
                words = None
                if hasattr(segment, 'words') and segment.words:
                    words = [
                        {
                            "word": w.word,
                            "start": w.start,
                            "end": w.end,
                            # faster-whisper exposes per-word probability
                            "confidence": getattr(w, "probability", 1.0)
                        }
                        for w in segment.words
                    ]
                
                trans_seg = TranscriptionSegment(
                    id=segment.id,
                    start=segment.start,
                    end=segment.end,
                    text=segment.text.strip(),
                    confidence=segment.confidence if hasattr(segment, 'confidence') else 1.0,
                    language=info.language,
                    words=words
                )
                transcription_segments.append(trans_seg)
            
            self.logger.info(
                f"Transcription complete: {len(transcription_segments)} segments"
            )
            
            return Transcription(
                language=info.language,
                duration=info.duration,
                segments=transcription_segments
            )

        except ExtractionCancelled:
            raise
        except Exception as e:
            raise RuntimeError(f"Transcription failed: {e}")
    
    def save_transcription(self, transcription: Transcription, output_path: Path) -> None:
        """
        Save transcription to JSON file.
        
        Args:
            transcription: Transcription object
            output_path: Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(transcription.to_dict(), f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Transcription saved to: {output_path}")


class ONNXAudioTranscriber:
    """Whisper transcription backed by ONNX Runtime.

    The ONNX implementation is intentionally optional so CPU/Faster-Whisper
    installations remain lightweight.  ``optimum[onnxruntime]`` exports the
    selected Hugging Face Whisper model on first use and passes inference to
    the requested ONNX Runtime execution provider.
    """

    _MODEL_IDS = {
        "tiny": "openai/whisper-tiny",
        "base": "openai/whisper-base",
        "small": "openai/whisper-small",
        "medium": "openai/whisper-medium",
        "large": "openai/whisper-large-v3",
    }
    _PROVIDERS = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "dml": "DmlExecutionProvider",
        "directml": "DmlExecutionProvider",
        "rocm": "ROCMExecutionProvider",
        "tensorrt": "TensorrtExecutionProvider",
    }

    def __init__(
        self,
        model_size: str = "base",
        language: Optional[str] = None,
        execution_provider: str = "cpu",
        logger: Optional[logging.Logger] = None,
    ):
        self.model_size = model_size
        self.language = language
        self.execution_provider = execution_provider.lower()
        self.logger = logger or logging.getLogger("character_extractor.transcriber")
        self._pipeline: Any = None

        if self.execution_provider not in self._PROVIDERS:
            raise ValueError(f"Unsupported ONNX provider: {execution_provider}")

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            import onnxruntime
            from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
            from transformers import AutoProcessor, pipeline
        except ImportError as exc:
            raise RuntimeError(
                "ONNX transcription requires 'optimum[onnxruntime]' and "
                "'transformers'. Install the project's ONNX extra."
            ) from exc

        provider = self._PROVIDERS[self.execution_provider]
        available = onnxruntime.get_available_providers()
        if provider not in available:
            # Never fail on a provider mismatch: fall back to the fastest
            # provider this ONNX Runtime build actually ships (e.g. "rocm"
            # requested on Windows, where AMD GPUs use DirectML instead).
            for short_id in ("dml", "cuda", "rocm", "tensorrt", "cpu"):
                candidate = self._PROVIDERS[short_id]
                if candidate in available:
                    self.logger.warning(
                        "ONNX provider %s is unavailable (available: %s); "
                        "using %s instead",
                        provider, ", ".join(available), candidate,
                    )
                    provider = candidate
                    break
            else:
                raise RuntimeError(
                    "ONNX Runtime reports no usable execution providers"
                )

        model_id = self._MODEL_IDS.get(self.model_size, self.model_size)
        self.logger.info("Loading ONNX Whisper model: %s (%s)", model_id, provider)

        # Export the ONNX model once and cache it under models/; re-exporting
        # on every run costs a multi-GB download plus a several-minute
        # conversion.  A cached export is detected by its encoder graph file.
        import os
        cache_root = Path(os.environ.get("CHARACTER_EXTRACTOR_MODEL_DIR", "models"))
        cache_dir = cache_root / f"onnx-whisper-{self.model_size}"
        if (cache_dir / "encoder_model.onnx").exists():
            self.logger.info("Using cached ONNX export: %s", cache_dir)
            model = ORTModelForSpeechSeq2Seq.from_pretrained(
                cache_dir, provider=provider
            )
            processor = AutoProcessor.from_pretrained(cache_dir)
        else:
            self.logger.info(
                "Exporting %s to ONNX (one-time; cached to %s)", model_id, cache_dir
            )
            model = ORTModelForSpeechSeq2Seq.from_pretrained(
                model_id, export=True, provider=provider
            )
            processor = AutoProcessor.from_pretrained(model_id)
            cache_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(cache_dir)
            processor.save_pretrained(cache_dir)
        # device="cpu" refers to the *torch* device only.  With a GPU-capable
        # torch build (e.g. ROCm), transformers would otherwise auto-select
        # "cuda" and call model.to(cuda), which optimum maps to the CUDA/ROCm
        # ONNX providers -- unavailable here.  ONNX models on non-CUDA
        # providers (DirectML included) report torch device "cpu", so .to(cpu)
        # is a no-op and the DirectML session keeps doing the GPU work.
        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device="cpu",
        )

    def transcribe(
        self, audio_path: Path, language: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None
    ) -> Transcription:
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        self._load()
        lang = language or self.language
        generate_kwargs = {"task": "transcribe"}
        if lang:
            generate_kwargs["language"] = lang
        try:
            # Decode the audio ourselves.  Handing the pipeline a file path
            # makes transformers route decoding through torchcodec, which
            # needs shared FFmpeg DLLs that are not present on Windows here.
            import librosa
            wav, sr = librosa.load(str(audio_path), sr=16000, mono=True)
            segments = self._transcribe_speech_regions(
                wav, sr, generate_kwargs, lang, cancel_check
            )
        except ExtractionCancelled:
            raise
        except Exception as exc:
            raise RuntimeError(f"ONNX transcription failed: {exc}") from exc

        duration = max((segment.end for segment in segments), default=0.0)
        return Transcription(language=lang or "unknown", duration=duration, segments=segments)

    def _speech_regions(self, wav, sr: int) -> list[tuple[float, float]]:
        """Detect speech regions with Silero VAD (same engine faster-whisper
        uses internally).  Whisper hallucinates text on music and ambience, so
        only detected speech is transcribed.  Regions separated by short gaps
        are merged to keep pipeline calls large."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        chunks = get_speech_timestamps(wav, VadOptions(threshold=0.6))
        regions: list[list[float]] = []
        for chunk in chunks:
            start = chunk["start"] / sr
            end = chunk["end"] / sr
            if regions and start - regions[-1][1] < 1.0:
                regions[-1][1] = end
            else:
                regions.append([start, end])
        return [(s, e) for s, e in regions]

    def _transcribe_speech_regions(
        self, wav, sr: int, generate_kwargs: dict, lang: Optional[str],
        cancel_check: Optional[Callable[[], bool]] = None
    ) -> list[TranscriptionSegment]:
        """Run the ONNX pipeline over each detected speech region.

        Segment-level timestamps come from Whisper's predicted timestamp
        tokens and are fully supported by the ONNX export.  Word-level
        timestamps are not: they are derived from decoder cross-attention
        maps, which the exported ONNX graphs do not emit.  Nothing downstream
        needs word timing, only segment start/end/text.
        """
        import re

        segments: list[TranscriptionSegment] = []
        for region_start, region_end in self._speech_regions(wav, sr):
            # Polled per region so a long transcription cancels promptly.
            _raise_if_cancelled(cancel_check)
            piece = wav[int(region_start * sr):int(region_end * sr)]
            kwargs = {"return_timestamps": True, "generate_kwargs": generate_kwargs}
            if len(piece) > 30 * sr:
                kwargs["chunk_length_s"] = 30
            result = self._pipeline({"raw": piece, "sampling_rate": sr}, **kwargs)
            for chunk in result.get("chunks", []):
                start, end = chunk.get("timestamp", (None, None))
                text = chunk.get("text", "").strip()
                # Drop punctuation-only output (hallucinated on non-speech).
                if start is None or not re.search(r"[A-Za-z0-9]", text):
                    continue
                if end is None:
                    # Whisper leaves the final timestamp open when audio ends
                    # mid-segment; close it at the end of the region.
                    end = region_end - region_start
                segments.append(TranscriptionSegment(
                    id=len(segments),
                    start=region_start + float(start),
                    end=region_start + float(end),
                    text=text, confidence=1.0, language=lang, words=None,
                ))
        return segments

    def save_transcription(self, transcription: Transcription, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(transcription.to_dict(), file, indent=2, ensure_ascii=False)
        self.logger.info("Transcription saved to: %s", output_path)


def _onnx_transcription_available() -> tuple[bool, str]:
    """Return (available, reason) for the ONNX transcription backend.

    Checks that every import ONNXAudioTranscriber needs can be satisfied.  The
    reason string names the first failing import so the fallback can be logged.
    """
    try:
        import onnxruntime  # noqa: F401
        from optimum.onnxruntime import ORTModelForSpeechSeq2Seq  # noqa: F401
        from transformers import AutoProcessor, pipeline  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - any import failure disables ONNX
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


class TranscriptionPipeline:
    """Complete transcription pipeline."""
    
    def __init__(
        self,
        model_size: str = "base",
        language: Optional[str] = None,
        device: str = "cpu",
        compute_type: str = "int8",
        use_onnx: bool = False,
        onnx_execution_provider: str = "cpu",
        logger: Optional[logging.Logger] = None
    ):
        """Initialize pipeline."""
        self.logger = logger or logging.getLogger("character_extractor.pipeline")
        self.extractor = AudioExtractor(self.logger)
        if use_onnx or device == "onnx":
            available, reason = _onnx_transcription_available()
            if available:
                self.transcriber = ONNXAudioTranscriber(
                    model_size=model_size, language=language,
                    execution_provider=onnx_execution_provider, logger=self.logger
                )
            else:
                # ONNX transcription deps are missing/broken (e.g. optimum 2.x
                # moved optimum.onnxruntime into the separate optimum-onnx
                # package).  Rather than fail the whole extraction, fall back to
                # the self-contained faster-whisper backend on CPU.
                self.logger.warning(
                    "ONNX transcription unavailable (%s); falling back to "
                    "faster-whisper on CPU. Transcription will be slower.",
                    reason,
                )
                self.transcriber = AudioTranscriber(
                    model_size=model_size, language=language, device="cpu",
                    compute_type=compute_type, logger=self.logger
                )
        else:
            self.transcriber = AudioTranscriber(
                model_size=model_size, language=language, device=device,
                compute_type=compute_type, logger=self.logger
            )
    
    def process(
        self,
        video_path: Path,
        output_dir: Path,
        language: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        audio_preprocess: Optional[Callable[[Path], Path]] = None
    ) -> tuple[Path, Transcription]:
        """
        Extract and transcribe audio from video.

        Args:
            video_path: Path to video file
            output_dir: Output directory for results
            language: Language code
            cancel_check: Callable polled during transcription; when it
                returns True, ExtractionCancelled is raised
            audio_preprocess: Optional transform applied to the extracted
                audio before transcription (e.g. vocal isolation); receives
                the extracted WAV path and returns the path to transcribe.
                The returned path is what the whole pipeline uses downstream.

        Returns:
            Tuple of (audio_file_path, transcription)
        """
        # Extract audio
        audio_path = output_dir / "extracted_audio.wav"
        self.extractor.extract(video_path, audio_path)

        _raise_if_cancelled(cancel_check)

        if audio_preprocess is not None:
            audio_path = audio_preprocess(audio_path)
            _raise_if_cancelled(cancel_check)

        # Transcribe
        transcription = self.transcriber.transcribe(
            audio_path, language=language, cancel_check=cancel_check
        )
        
        # Save
        transcript_path = output_dir / "transcription.json"
        self.transcriber.save_transcription(transcription, transcript_path)
        
        return audio_path, transcription
