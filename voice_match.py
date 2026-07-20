"""Voice matching and speaker identification.

Fingerprinting follows standard speaker-verification practice for the
ECAPA-TDNN model (speechbrain/spkrec-ecapa-voxceleb):

- Embeddings are compared with *raw* cosine similarity.  SpeechBrain's own
  ``verify_batch`` for this model uses a 0.25 same-speaker threshold; typical
  same-speaker scores are 0.4-0.7, different speakers usually < 0.2.
- A speaker's fingerprint is built from *many seconds* of their speech, not a
  couple of arbitrary segments: each segment embedding is L2-normalized, then
  duration-weighted averaged, then re-normalized.  Longer segments carry more
  reliable speaker information, so the longest segments are used first.
- The reference clip is VAD-trimmed (music/silence in the reference would
  otherwise pollute the fingerprint) and chunked before embedding.
- Diarization frequently splits one voice across several cluster labels, so
  every cluster scoring close to the best match is accepted, not just the
  single best one.
- After cluster selection, each candidate dialogue line is verified
  individually against the reference fingerprint AND against the other
  speakers' fingerprints.  A line that resembles another diarized speaker
  more than the reference is rejected even when diarization attributed it to
  the target.  This within-recording comparison is self-calibrating: channel
  and background conditions affect all fingerprints equally.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import librosa

from diarization import DiarizationResult, SpeakerSegment


def _normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a vector (unchanged when the norm is zero)."""
    norm = float(np.linalg.norm(vec))
    return vec if norm == 0.0 else vec / norm


@dataclass
class SpeakerMatch:
    """Speaker identification result."""

    speaker_id: str
    confidence: float
    comparison_scores: dict[str, float]  # speaker_id -> raw cosine similarity
    is_match: bool
    # All diarization clusters accepted as the target voice.  Diarization can
    # split one character across labels; every cluster scoring close to the
    # best is included so none of the character's lines are lost.
    matched_speakers: list[str] = field(default_factory=list)


@dataclass
class SegmentDecision:
    """Per-diarization-segment classification result."""

    is_target: bool
    score: Optional[float]  # cosine vs refined fingerprint; None = too short


@dataclass
class LineVerification:
    """Verification of one dialogue-line window against voice profiles."""

    score: float  # cosine vs refined target fingerprint
    best_other_speaker: Optional[str]  # purified non-target profile that
    best_other_score: float  # scored highest (-1.0 when none exist)


class VoiceEmbedder:
    """Generate voice embeddings for speaker identification."""

    def __init__(
        self,
        model_type: str = "speechbrain",
        device: str = "cpu",
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize voice embedder.

        Args:
            model_type: Model type ("speechbrain" or "resemblyzer")
            device: Torch device for the embedding model ("cpu" or "cuda";
                "cuda" also covers ROCm builds of PyTorch)
            logger: Logger instance
        """
        self.model_type = model_type
        self.logger = logger or logging.getLogger("character_extractor.voice_match")

        # Only use the GPU when torch actually has one; a wrong label must
        # not crash embedding extraction.
        import torch
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"

        if model_type == "speechbrain":
            try:
                # Fix SpeechBrain's Windows-only lazy-import guard bug before it
                # can crash embedding extraction when optional deps (k2, ...)
                # are absent.  See speechbrain_compat for details.
                from speechbrain_compat import ensure_speechbrain_compat
                ensure_speechbrain_compat()

                # This is SpeechBrain's supported 1.x import path. The old
                # ``speechbrain.pretrained`` path can load optional k2 code
                # and prevent the GUI from starting when k2 is absent.
                from speechbrain.inference.speaker import SpeakerRecognition
                self.logger.info(
                    "Loading SpeechBrain speaker verification model (%s)",
                    self.device,
                )
                self.model = SpeakerRecognition.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb",
                    savedir="models/spkrec-ecapa-voxceleb",
                    run_opts={"device": self.device}
                )
            except ImportError as exc:
                raise RuntimeError(
                    "SpeechBrain speaker inference could not be loaded. "
                    "Restart launch.py to repair dependencies."
                ) from exc
        elif model_type == "resemblyzer":
            try:
                from resemblyzer import VoiceEncoder
                self.logger.info("Loading Resemblyzer voice encoder")
                self.model = VoiceEncoder()
            except ImportError:
                raise ImportError("Resemblyzer not installed. Install with: pip install resemblyzer")
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def _encode_speechbrain(self, wav: np.ndarray) -> np.ndarray:
        """Encode a mono 16kHz waveform into a 1-D embedding vector.

        SpeechBrain's SpeakerRecognition/EncoderClassifier exposes
        ``encode_batch`` (there is no ``encode_file`` in 1.x).  It returns a
        tensor shaped (batch, 1, dim); we squeeze it to a flat numpy vector so
        all embeddings share one shape for cosine similarity.
        """
        import torch
        wav_tensor = torch.from_numpy(wav).unsqueeze(0).float().to(self.device)
        embedding = self.model.encode_batch(wav_tensor)
        return embedding.squeeze().detach().cpu().numpy()

    def encode_wav(self, wav: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
        """Embed a mono waveform at ``sr``; None when shorter than 0.3 s."""
        if len(wav) < int(0.3 * sr):
            return None
        if self.model_type == "speechbrain":
            return self._encode_speechbrain(wav)
        return self.model.embed_utterance(wav)

    def extract_embedding(self, audio_path: Path) -> np.ndarray:
        """
        Extract voice embedding from audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Voice embedding as numpy array

        Raises:
            RuntimeError: If embedding extraction fails
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            wav, _ = librosa.load(str(audio_path), sr=16000)
            if self.model_type == "speechbrain":
                embedding = self._encode_speechbrain(wav)
            else:  # resemblyzer
                embedding = self.model.embed_utterance(wav)

            return embedding
        except Exception as e:
            raise RuntimeError(f"Failed to extract embedding: {e}")

    def extract_segment_embedding(
        self,
        audio_path: Path,
        start: float,
        end: float,
        sr: int = 16000
    ) -> Optional[np.ndarray]:
        """
        Extract embedding from audio segment.

        Args:
            audio_path: Path to audio file
            start: Segment start time (seconds)
            end: Segment end time (seconds)
            sr: Sample rate

        Returns:
            Voice embedding or None if segment is too short
        """
        try:
            wav, _ = librosa.load(
                str(audio_path),
                sr=sr,
                offset=start,
                duration=end - start
            )
            return self.encode_wav(wav, sr)
        except Exception as e:
            self.logger.warning(f"Failed to extract segment embedding: {e}")
            return None


class SpeakerIdentifier:
    """Identify target speaker from reference audio."""

    # Fingerprint construction
    MAX_FINGERPRINT_AUDIO = 60.0  # seconds of speech per cluster fingerprint
    MAX_CHUNK = 20.0  # cap per-embedding audio length (seconds)
    MIN_SEGMENT = 0.6  # segments shorter than this are unreliable to embed
    REFERENCE_CHUNK = 10.0  # reference is embedded in windows of this length
    # A second cluster is accepted as the same voice when its score is within
    # this margin of the best cluster (and above the absolute threshold).
    CLUSTER_MARGIN = 0.10
    # Segments scoring at least this vs the external reference are trusted
    # enough to enroll into the in-video fingerprint.
    ENROLL_THRESHOLD = 0.30
    # Segments scoring below this vs the refined fingerprint are confidently
    # NOT the target; they build the purified non-target voice profiles.
    NONTARGET_CEILING = 0.15

    def __init__(
        self,
        model_type: str = "speechbrain",
        confidence_threshold: float = 0.25,
        device: str = "cpu",
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize speaker identifier.

        Args:
            model_type: Model type ("speechbrain" or "resemblyzer")
            confidence_threshold: Raw cosine similarity required to accept a
                diarization cluster as the reference voice (ECAPA calibration:
                0.25 is SpeechBrain's own verification threshold)
            device: Torch device for the embedding model ("cpu" or "cuda")
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger("character_extractor.identifier")
        self.confidence_threshold = confidence_threshold
        self.embedder = VoiceEmbedder(model_type, device, self.logger)

        # Populated by identify_speaker() / classify_diarization(); used by
        # verify_line() to filter individual dialogue lines afterwards.
        self.reference_fingerprint: Optional[np.ndarray] = None
        self.refined_fingerprint: Optional[np.ndarray] = None
        self.cluster_fingerprints: dict[str, np.ndarray] = {}
        self.nontarget_fingerprints: dict[str, np.ndarray] = {}
        self.matched_speakers: list[str] = []

    def identify_speaker(
        self,
        audio_path: Path,
        diarization: DiarizationResult,
        reference_audio: Path,
        sr: int = 16000
    ) -> SpeakerMatch:
        """
        Identify which diarized speaker(s) match the reference audio.

        Args:
            audio_path: Path to full audio file
            diarization: Diarization result with speaker segments
            reference_audio: Path to reference audio of target speaker
            sr: Sample rate

        Returns:
            SpeakerMatch with identified speaker(s) and raw cosine confidence

        Raises:
            RuntimeError: If identification fails
        """
        self.logger.info("Identifying target speaker from reference audio")

        try:
            ref_fp = self._reference_fingerprint(reference_audio, sr)
        except Exception as e:
            raise RuntimeError(f"Failed to process reference audio: {e}")

        # Group segments by speaker
        speaker_segments: dict[str, list[SpeakerSegment]] = {}
        for seg in diarization.segments:
            speaker_segments.setdefault(seg.speaker, []).append(seg)

        scores: dict[str, float] = {}
        cluster_fps: dict[str, np.ndarray] = {}

        for speaker, segments in speaker_segments.items():
            fp = self._cluster_fingerprint(audio_path, segments, sr)
            if fp is None:
                self.logger.warning(f"No valid embeddings for speaker {speaker}")
                scores[speaker] = -1.0
                continue
            cluster_fps[speaker] = fp
            scores[speaker] = float(np.dot(ref_fp, fp))
            total_speech = sum(s.end - s.start for s in segments)
            self.logger.info(
                f"Speaker {speaker}: cosine {scores[speaker]:.4f} "
                f"({len(segments)} segments, {total_speech:.1f}s speech)"
            )

        if not cluster_fps:
            raise RuntimeError("No diarized speaker produced a usable fingerprint")

        best_speaker = max(scores, key=scores.get)
        best_confidence = scores[best_speaker]
        is_match = best_confidence >= self.confidence_threshold

        # Accept sibling clusters of the same voice: above the absolute
        # threshold AND close to the best score.
        matched = sorted(
            (
                s for s, sc in scores.items()
                if s in cluster_fps
                and sc >= self.confidence_threshold
                and sc >= best_confidence - self.CLUSTER_MARGIN
            ),
            key=lambda s: scores[s],
            reverse=True,
        )
        if not matched:
            matched = [best_speaker]

        if is_match:
            self.logger.info(
                f"Best match: {best_speaker} (cosine: {best_confidence:.4f}); "
                f"accepted clusters: {matched}"
            )
        else:
            self.logger.warning(
                f"Reference voice matched no cluster confidently "
                f"(best {best_speaker}: {best_confidence:.4f} < "
                f"{self.confidence_threshold}). Check that the reference clip "
                f"contains only the target character. Proceeding with best match."
            )

        self.reference_fingerprint = ref_fp
        self.cluster_fingerprints = cluster_fps
        self.matched_speakers = matched

        return SpeakerMatch(
            speaker_id=best_speaker,
            confidence=best_confidence,
            comparison_scores=scores,
            is_match=is_match,
            matched_speakers=matched,
        )

    def classify_diarization(
        self,
        audio_path: Path,
        diarization: DiarizationResult,
        sr: int = 16000
    ) -> list[SegmentDecision]:
        """Classify every diarization segment as target/non-target *by voice*.

        Diarization clusters are frequently impure on real material (one
        cluster holding two characters, one character split across clusters),
        so cluster labels cannot be trusted for identity.  Instead every
        segment long enough to embed is verified individually, in two passes:

        1. Score each segment against the external reference fingerprint and
           collect the confident matches (>= ENROLL_THRESHOLD).
        2. Self-enrollment: average those matches into an *in-video*
           fingerprint (same channel/background mix as the material, so it
           separates voices much better than the external reference), blend
           it with the reference, and rescore every segment against the
           blend.  A segment is the target when its blended score reaches
           ``confidence_threshold``.

        Segments too short to embed inherit the majority decision of their
        cluster (the only place labels are still used).
        """
        if self.reference_fingerprint is None:
            raise RuntimeError("identify_speaker must run before classify_diarization")

        segments = diarization.segments
        embeddings: dict[int, np.ndarray] = {}
        for i, seg in enumerate(segments):
            dur = seg.end - seg.start
            if dur < self.MIN_SEGMENT:
                continue
            emb = self.embedder.extract_segment_embedding(
                audio_path, seg.start, seg.start + min(dur, self.MAX_CHUNK), sr
            )
            if emb is not None:
                embeddings[i] = _normalize(emb)

        ref = self.reference_fingerprint
        pass1 = {i: float(np.dot(e, ref)) for i, e in embeddings.items()}

        confident = sorted(
            (i for i, sc in pass1.items() if sc >= self.ENROLL_THRESHOLD),
            key=lambda i: pass1[i],
            reverse=True,
        )
        fingerprint = ref
        if confident:
            chosen: list[np.ndarray] = []
            weights: list[float] = []
            total = 0.0
            for i in confident:
                dur = min(segments[i].end - segments[i].start, self.MAX_CHUNK)
                chosen.append(embeddings[i])
                weights.append(dur)
                total += dur
                if total >= self.MAX_FINGERPRINT_AUDIO:
                    break
            in_video = _normalize(np.average(np.stack(chosen), axis=0, weights=weights))
            fingerprint = _normalize(ref + in_video)
            self.logger.info(
                f"Self-enrollment: refined fingerprint from {total:.1f}s of "
                f"in-video speech ({len(chosen)} segments)"
            )
        else:
            self.logger.warning(
                "No diarized segment matched the reference confidently enough "
                "for self-enrollment; using the external reference fingerprint "
                "alone. Scores may be less separated."
            )
        self.refined_fingerprint = fingerprint

        scores = {i: float(np.dot(e, fingerprint)) for i, e in embeddings.items()}

        # Purified non-target voice profiles: built only from segments that
        # confidently are NOT the target.  Raw cluster centroids are useless
        # for this (clusters are impure); these profiles power the per-line
        # "sounds more like someone else" test.
        self.nontarget_fingerprints = {}
        nt_embs: dict[str, list[np.ndarray]] = {}
        nt_weights: dict[str, list[float]] = {}
        for i, sc in scores.items():
            if sc >= self.NONTARGET_CEILING:
                continue
            seg = segments[i]
            nt_embs.setdefault(seg.speaker, []).append(embeddings[i])
            nt_weights.setdefault(seg.speaker, []).append(
                min(seg.end - seg.start, self.MAX_CHUNK)
            )
        for speaker, embs in nt_embs.items():
            self.nontarget_fingerprints[speaker] = _normalize(
                np.average(np.stack(embs), axis=0, weights=nt_weights[speaker])
            )
        if self.nontarget_fingerprints:
            self.logger.info(
                f"Built purified non-target profiles: "
                f"{sorted(self.nontarget_fingerprints)}"
            )

        # Per-cluster majority (by duration) for short segments.
        scored_dur: dict[str, float] = {}
        target_dur: dict[str, float] = {}
        for i, sc in scores.items():
            seg = segments[i]
            dur = seg.end - seg.start
            scored_dur[seg.speaker] = scored_dur.get(seg.speaker, 0.0) + dur
            if sc >= self.confidence_threshold:
                target_dur[seg.speaker] = target_dur.get(seg.speaker, 0.0) + dur

        decisions: list[SegmentDecision] = []
        n_target = 0
        for i, seg in enumerate(segments):
            sc = scores.get(i)
            if sc is not None:
                is_target = sc >= self.confidence_threshold
            elif scored_dur.get(seg.speaker, 0.0) > 0:
                cluster_frac = (
                    target_dur.get(seg.speaker, 0.0) / scored_dur[seg.speaker]
                )
                is_target = cluster_frac >= 0.5
            else:
                is_target = seg.speaker in self.matched_speakers
            if is_target:
                n_target += 1
            decisions.append(SegmentDecision(is_target, sc))
            self.logger.info(
                f"  {'TARGET' if is_target else '      '} {seg.speaker} "
                f"{seg.start:8.1f}-{seg.end:8.1f} "
                + (f"cos={sc:+.3f}" if sc is not None else "(short; cluster vote)")
            )

        if n_target == 0:
            # Defined degradation, loudly reported: without any voice-verified
            # segment, fall back to the best-matching cluster's labels so the
            # run still produces reviewable output.
            self.logger.warning(
                "Voice verification matched no diarized segment to the "
                "reference. Falling back to cluster labels %s -- check the "
                "reference clip.",
                self.matched_speakers,
            )
            decisions = [
                SegmentDecision(seg.speaker in self.matched_speakers, scores.get(i))
                for i, seg in enumerate(segments)
            ]

        return decisions

    def verify_line(
        self,
        audio_path: Path,
        start: float,
        end: float,
        sr: int = 16000
    ) -> Optional[LineVerification]:
        """Verify one dialogue-line window against the voice profiles.

        Scores the window against the refined target fingerprint and against
        every purified non-target profile.  Returns None when identification
        has not run (manual --speaker mode) or the window is too short.
        """
        fingerprint = (
            self.refined_fingerprint
            if self.refined_fingerprint is not None
            else self.reference_fingerprint
        )
        if fingerprint is None:
            return None
        emb = self.embedder.extract_segment_embedding(audio_path, start, end, sr)
        if emb is None:
            return None
        emb = _normalize(emb)
        score = float(np.dot(emb, fingerprint))

        best_other: Optional[str] = None
        best_other_score = -1.0
        for speaker, fp in self.nontarget_fingerprints.items():
            other = float(np.dot(emb, fp))
            if other > best_other_score:
                best_other, best_other_score = speaker, other

        return LineVerification(score, best_other, best_other_score)

    def _reference_fingerprint(self, reference_audio: Path, sr: int) -> np.ndarray:
        """Build the reference voice fingerprint (VAD-trimmed, chunked)."""
        if not reference_audio.exists():
            raise FileNotFoundError(f"Reference audio not found: {reference_audio}")

        wav, _ = librosa.load(str(reference_audio), sr=sr)
        speech = self._speech_only(wav, sr)
        speech_dur = len(speech) / sr
        if speech_dur < 1.0:
            raise RuntimeError(
                f"Reference audio contains only {speech_dur:.1f}s of detectable "
                "speech; provide a clip with at least a few seconds of the "
                "character speaking"
            )

        chunk = int(self.REFERENCE_CHUNK * sr)
        embeddings = []
        weights = []
        for i in range(0, len(speech), chunk):
            piece = speech[i:i + chunk]
            emb = self.embedder.encode_wav(piece, sr)
            if emb is None:
                continue
            embeddings.append(_normalize(emb))
            weights.append(len(piece) / sr)
        if not embeddings:
            raise RuntimeError("Could not embed any part of the reference audio")

        self.logger.info(
            f"Reference fingerprint: {speech_dur:.1f}s of speech "
            f"({len(embeddings)} chunks) from {reference_audio.name}"
        )
        return _normalize(np.average(np.stack(embeddings), axis=0, weights=weights))

    def _speech_only(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """Keep only detected speech; falls back to the full waveform."""
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps
            regions = get_speech_timestamps(wav, VadOptions(threshold=0.5))
            if regions:
                return np.concatenate(
                    [wav[r["start"]:r["end"]] for r in regions]
                )
            self.logger.warning(
                "VAD found no speech in the reference clip; using full audio"
            )
        except Exception as exc:  # noqa: BLE001 - VAD is an enhancement only
            self.logger.warning(f"VAD on reference failed ({exc}); using full audio")
        return wav

    def _cluster_fingerprint(
        self,
        audio_path: Path,
        segments: list[SpeakerSegment],
        sr: int
    ) -> Optional[np.ndarray]:
        """Fingerprint one diarization cluster from its longest segments."""
        by_length = sorted(segments, key=lambda s: s.end - s.start, reverse=True)
        embeddings = []
        weights = []
        total = 0.0
        for seg in by_length:
            dur = seg.end - seg.start
            # Short segments carry unreliable speaker information; only use
            # them when the cluster has nothing longer.
            if dur < self.MIN_SEGMENT and embeddings:
                break
            use = min(dur, self.MAX_CHUNK)
            emb = self.embedder.extract_segment_embedding(
                audio_path, seg.start, seg.start + use, sr
            )
            if emb is None:
                continue
            embeddings.append(_normalize(emb))
            weights.append(use)
            total += use
            if total >= self.MAX_FINGERPRINT_AUDIO:
                break
        if not embeddings:
            return None
        return _normalize(np.average(np.stack(embeddings), axis=0, weights=weights))


def extract_reference_audio_segments(
    audio_path: Path,
    segments: list[SpeakerSegment],
    output_dir: Path,
    speaker_label: str,
    sr: int = 16000
) -> list[Path]:
    """
    Extract and save reference audio segments for a specific speaker.

    Args:
        audio_path: Path to audio file
        segments: List of speaker segments from diarization
        output_dir: Directory to save reference segments
        speaker_label: Speaker label to extract
        sr: Sample rate

    Returns:
        List of paths to extracted reference audio files
    """
    import soundfile as sf

    output_dir.mkdir(parents=True, exist_ok=True)

    output_paths = []

    speaker_segments = [s for s in segments if s.speaker == speaker_label]

    for i, seg in enumerate(speaker_segments[:5]):  # Extract first 5 segments
        wav, _ = librosa.load(
            str(audio_path),
            sr=sr,
            offset=seg.start,
            duration=seg.end - seg.start
        )

        output_path = output_dir / f"reference_{i:03d}.wav"
        sf.write(str(output_path), wav, sr)
        output_paths.append(output_path)

    return output_paths
