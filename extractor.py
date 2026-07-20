"""Main integration pipeline for character dialogue extraction."""

import json
import logging
import threading
from pathlib import Path
from typing import Optional

from config import ApplicationConfig
from transcriber import TranscriptionPipeline, Transcription
from diarization import SpeakerDiarizer, DiarizationResult
from voice_match import SpeakerIdentifier, SpeakerMatch
from vocal_isolation import VocalIsolator
from subtitle_alignment import (
    SubtitleParser,
    SubtitleAligner,
    SubtitleEntry,
    subtitle_text_similarity,
)
from audio_export import (
    AudioClipper,
    AudioConcatenator,
    ResultsExporter,
    DialogueLine
)
from utils import (
    ExtractionCancelled,
    setup_logging,
    create_directories,
    merge_overlapping_segments,
    apply_padding,
    format_timestamp,
    ProgressTracker
)


class CharacterDialogueExtractor:
    """Main extraction pipeline."""
    
    def __init__(
        self,
        config: Optional[ApplicationConfig] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize extractor.
        
        Args:
            config: Application configuration
            logger: Logger instance
        """
        self.config = config or ApplicationConfig()
        self.logger = logger or logging.getLogger("character_extractor.pipeline")
        
        # Initialize components
        self.transcriber = TranscriptionPipeline(
            model_size=self.config.transcription.model_size,
            language=self.config.transcription.language,
            device=self.config.transcription.device,
            compute_type=self.config.transcription.compute_type,
            use_onnx=self.config.transcription.use_onnx,
            onnx_execution_provider=self.config.transcription.onnx_execution_provider,
            logger=self.logger
        )
        
        # PyTorch models (diarization, speaker embeddings) run on the torch
        # device resolved by DeviceManager -- "cuda" covers both NVIDIA CUDA
        # and AMD ROCm builds of PyTorch.
        torch_device = getattr(self.config.transcription, "torch_device", "cpu")

        self.diarizer = SpeakerDiarizer(
            model_name=self.config.diarization.model,
            device=torch_device,
            huggingface_token=self.config.diarization.huggingface_token,
            logger=self.logger
        )

        self.identifier = SpeakerIdentifier(
            model_type=self.config.voice_match.model,
            confidence_threshold=self.config.voice_match.confidence_threshold,
            device=torch_device,
            logger=self.logger
        )
        
        self.vocal_isolator = (
            VocalIsolator(device=torch_device, logger=self.logger)
            if self.config.vocal_isolation.enabled else None
        )

        self.subtitle_parser = SubtitleParser(self.logger)
        self.subtitle_aligner = SubtitleAligner(self.logger)
        
        self.clipper = AudioClipper(
            mp3_bitrate=self.config.audio.mp3_bitrate,
            export_format=self.config.audio.export_format,
            sample_rate=self.config.audio.sample_rate,
            logger=self.logger
        )
        
        self.concatenator = AudioConcatenator(self.logger)
        self.exporter = ResultsExporter(self.logger)
    
    def process_video(
        self,
        video_path: Path,
        output_dir: Path,
        reference_audio: Optional[Path] = None,
        subtitle_path: Optional[Path] = None,
        target_speaker: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        selected_subtitle_indices: Optional[list[int]] = None
    ) -> dict:
        """
        Process video and extract target character dialogue.

        Args:
            video_path: Path to video file
            output_dir: Output directory
            reference_audio: Optional reference audio for speaker identification
            subtitle_path: Optional subtitle file
            target_speaker: Optional target speaker ID (if known)
            cancel_event: Optional event; when set, processing stops at the
                next checkpoint and the result status is "cancelled"
            selected_subtitle_indices: Optional indices into the parsed
                subtitle file.  When given, extraction is subtitle-guided:
                exactly those lines are located (Whisper near the subtitle
                timestamps first, then a whole-video search) and extracted,
                instead of automatically keeping every line the target
                speaks.

        Returns:
            Dictionary with processing results
        """
        def check_cancelled():
            if cancel_event is not None and cancel_event.is_set():
                raise ExtractionCancelled("Extraction cancelled by user")

        cancel_check = (
            cancel_event.is_set if cancel_event is not None else None
        )

        # Setup output directories
        dirs = create_directories(output_dir)
        
        # Setup logging
        if self.logger.parent is None:
            self.logger = setup_logging(dirs["output"])
        
        results = {
            "video": str(video_path),
            "output_dir": str(output_dir),
            "status": "processing",
            "steps": {}
        }
        
        try:
            # Step 1: Transcription
            check_cancelled()
            self.logger.info("=" * 60)
            self.logger.info("Step 1: Audio extraction and transcription")
            self.logger.info("=" * 60)

            audio_preprocess = None
            if self.vocal_isolator is not None:
                def audio_preprocess(extracted: Path) -> Path:
                    self.logger.info(
                        "Isolating vocals (removing music/effects) before "
                        "analysis"
                    )
                    vocals = self.vocal_isolator.isolate(
                        extracted,
                        dirs["transcripts"] / "vocals.wav",
                        cancel_check=cancel_check,
                    )
                    results["steps"]["vocal_isolation"] = {
                        "status": "complete",
                        "vocals_file": str(vocals),
                    }
                    return vocals

            audio_path, transcription = self.transcriber.process(
                video_path,
                dirs["transcripts"],
                cancel_check=cancel_check,
                audio_preprocess=audio_preprocess
            )
            results["steps"]["transcription"] = {
                "status": "complete",
                "segments": len(transcription.segments),
                "language": transcription.language,
                "duration": transcription.duration
            }
            self.logger.info(f"[OK] Transcribed {len(transcription.segments)} segments")
            
            # Step 2: Speaker diarization
            check_cancelled()
            self.logger.info("\n" + "=" * 60)
            self.logger.info("Step 2: Speaker diarization")
            self.logger.info("=" * 60)
            
            diarization = self.diarizer.diarize(
                audio_path,
                num_speakers=self.config.diarization.num_speakers
            )
            results["steps"]["diarization"] = {
                "status": "complete",
                "num_speakers": diarization.num_speakers,
                "segments": len(diarization.segments)
            }
            self.logger.info(f"[OK] Identified {diarization.num_speakers} speakers")
            
            # Step 3: Speaker identification
            check_cancelled()
            self.logger.info("\n" + "=" * 60)
            self.logger.info("Step 3: Target speaker identification")
            self.logger.info("=" * 60)
            
            if reference_audio and reference_audio.exists():
                # The reference clip usually comes from the same show, so it
                # carries the same music/effects problem; isolate its vocals
                # too so the fingerprint is built from clean speech.
                if self.vocal_isolator is not None:
                    self.logger.info("Isolating vocals in the reference clip")
                    reference_audio = self.vocal_isolator.isolate(
                        reference_audio,
                        dirs["temp"] / "reference_vocals.wav",
                        cancel_check=cancel_check,
                    )
                speaker_match = self.identifier.identify_speaker(
                    audio_path,
                    diarization,
                    reference_audio
                )
                target_speaker = speaker_match.speaker_id
                target_speakers = speaker_match.matched_speakers or [target_speaker]
                speaker_confidence = speaker_match.confidence
                results["steps"]["identification"] = {
                    "status": "complete",
                    "target_speaker": target_speaker,
                    "matched_speakers": target_speakers,
                    "confidence": speaker_confidence,
                    "all_scores": speaker_match.comparison_scores
                }
                self.logger.info(
                    f"[OK] Identified speaker: {target_speaker} "
                    f"(cosine: {speaker_confidence:.4f}, "
                    f"clusters: {target_speakers})"
                )
            elif target_speaker:
                target_speakers = [target_speaker]
                self.logger.info(f"Using provided target speaker: {target_speaker}")
                results["steps"]["identification"] = {
                    "status": "manual",
                    "target_speaker": target_speaker
                }
            else:
                self.logger.error("No reference audio or target speaker provided")
                results["status"] = "failed"
                return results
            
            # Step 4: Subtitle parsing (optional)
            subtitles: Optional[list[SubtitleEntry]] = None
            if subtitle_path and subtitle_path.exists():
                self.logger.info("\n" + "=" * 60)
                self.logger.info("Step 4: Subtitle parsing")
                self.logger.info("=" * 60)

                subtitles = self.subtitle_parser.parse(subtitle_path)
                self.logger.info(f"[OK] Parsed {len(subtitles)} subtitles")
                results["steps"]["subtitles"] = {
                    "status": "complete",
                    "subtitle_count": len(subtitles)
                }
            else:
                self.logger.info("Step 4: Skipping subtitles (not provided)")

            # Step 5: Extract dialogue
            check_cancelled()
            self.logger.info("\n" + "=" * 60)
            self.logger.info("Step 5: Extracting target speaker dialogue")
            self.logger.info("=" * 60)

            if selected_subtitle_indices and not subtitles:
                self.logger.warning(
                    "Subtitle lines were selected but no subtitle file was "
                    "parsed; falling back to automatic voice-based extraction"
                )
                selected_subtitle_indices = None

            if selected_subtitle_indices:
                self.logger.info(
                    f"Subtitle-guided mode: extracting "
                    f"{len(selected_subtitle_indices)} selected line(s)"
                )
                dialogue_lines, guide_stats = self._extract_selected_lines(
                    transcription,
                    diarization,
                    subtitles,
                    selected_subtitle_indices,
                    target_speakers,
                    audio_path,
                    check_cancelled
                )
                results["steps"]["dialogue_extraction"] = {
                    "status": "complete",
                    "mode": "subtitle-guided",
                    "dialogue_count": len(dialogue_lines),
                    **guide_stats,
                }
            else:
                dialogue_lines = self._extract_dialogue(
                    transcription,
                    diarization,
                    target_speakers,
                    audio_path,
                    check_cancelled
                )
                results["steps"]["dialogue_extraction"] = {
                    "status": "complete",
                    "mode": "voice-automatic",
                    "dialogue_count": len(dialogue_lines)
                }
            self.logger.info(f"[OK] Extracted {len(dialogue_lines)} dialogue lines")
            
            # Step 6: Export results
            self.logger.info("\n" + "=" * 60)
            self.logger.info("Step 6: Exporting results")
            self.logger.info("=" * 60)
            
            self._export_results(dialogue_lines, dirs, target_speaker)
            results["steps"]["export"] = {"status": "complete"}
            
            # Step 7: Create audio clips
            check_cancelled()
            self.logger.info("\n" + "=" * 60)
            self.logger.info("Step 7: Creating audio clips")
            self.logger.info("=" * 60)
            
            clip_paths = self._create_audio_clips(
                audio_path,
                dialogue_lines,
                dirs["audio"]
            )
            results["steps"]["audio_clips"] = {
                "status": "complete",
                "clip_count": len(clip_paths)
            }
            self.logger.info(f"[OK] Created {len(clip_paths)} audio clips")
            
            # Step 8: Concatenate clips (optional)
            if self.config.audio.export_format == "mp3" and self.config.export.create_combined_audio:
                self.logger.info("\n" + "=" * 60)
                self.logger.info("Step 8: Creating combined audio")
                self.logger.info("=" * 60)
                
                combined_path = dirs["output"] / "character_dialogue_combined.mp3"
                clip_paths_only = [p for p, _ in clip_paths]
                
                if self.concatenator.concatenate_clips(clip_paths_only, combined_path):
                    results["steps"]["concatenation"] = {
                        "status": "complete",
                        "output_file": str(combined_path)
                    }
                    self.logger.info(f"[OK] Created combined audio: {combined_path}")
            
            results["status"] = "complete"
            self.logger.info("\n" + "=" * 60)
            self.logger.info("[OK] Processing complete!")
            self.logger.info("=" * 60)
            
            return results

        except ExtractionCancelled:
            self.logger.info("Extraction cancelled by user")
            results["status"] = "cancelled"
            return results
        except Exception as e:
            self.logger.error(f"Processing failed: {e}", exc_info=True)
            results["status"] = "failed"
            results["error"] = str(e)
            return results
    
    # Per-line acceptance rules for _extract_dialogue.  Cosines are raw
    # (ECAPA calibration: same speaker usually >= 0.25, different < 0.2;
    # with the self-enrolled in-video fingerprint the separation widens).
    MAJORITY_FRACTION = 0.5  # target must own at least this share of the speech
    VERIFY_MIN_WINDOW = 0.6  # seconds; shorter audio embeds unreliably
    VERIFY_HARD_FLOOR = 0.15  # below this the line clearly isn't the target
    TRIM_PADDING = 0.2  # seconds kept around the target's diarized span

    def _extract_dialogue(
        self,
        transcription: Transcription,
        diarization: DiarizationResult,
        target_speakers: list[str],
        audio_path: Path,
        check_cancelled=None
    ) -> list[DialogueLine]:
        """Extract dialogue lines spoken by the target voice.

        With a reference fingerprint available, every diarization segment is
        first classified by *voice* (classify_diarization) -- cluster labels
        are not trusted for identity because real clusters are often impure.
        The per-transcription-line decision then combines two signals:

        - Diarization majority: how much of the diarized speech inside the
          line is target-classified (by overlap *duration*, not mere touch --
          Whisper segments regularly straddle speaker turns).
        - Direct voice verification of the line's own audio window against
          the refined target fingerprint AND the purified non-target
          profiles.

        Verification has the final word: a clear voice match rescues lines
        that diarization misattributed (pyannote segments can span speaker
        turns), a clear mismatch or a better match to another voice rejects
        lines diarization wrongly credited to the target, and the borderline
        band defers to the diarization majority.

        Accepted lines are trimmed to the target's diarized span (plus
        padding) so a clip does not carry the other side of a speaker turn.
        In manual --speaker mode there is no fingerprint; classification
        falls back to the given cluster label and majority alone decides.
        """
        primary_speaker = target_speakers[0]
        use_verification = self.identifier.reference_fingerprint is not None
        accept = self.identifier.confidence_threshold

        if use_verification:
            seg_decisions = self.identifier.classify_diarization(
                audio_path, diarization
            )
        else:
            target_set = set(target_speakers)
            from voice_match import SegmentDecision
            seg_decisions = [
                SegmentDecision(ds.speaker in target_set, None)
                for ds in diarization.segments
            ]

        dialogue_lines = []
        n_other = n_rejected = n_unattributable = 0

        line_id = 0
        for trans_seg in transcription.segments:
            # Per-line verification embeds audio, so a long video spends real
            # time here; keep the Cancel button responsive.
            if check_cancelled is not None:
                check_cancelled()

            # Signal 1: diarization majority inside this line.
            target_speech = other_speech = 0.0
            target_windows: list[tuple[float, float]] = []
            for ds, decision in zip(diarization.segments, seg_decisions):
                ov_start = max(trans_seg.start, ds.start)
                ov_end = min(trans_seg.end, ds.end)
                if ov_end <= ov_start:
                    continue
                if decision.is_target:
                    target_speech += ov_end - ov_start
                    target_windows.append((ov_start, ov_end))
                else:
                    other_speech += ov_end - ov_start

            total_speech = target_speech + other_speech
            majority_target = (
                total_speech > 0
                and target_speech / total_speech >= self.MAJORITY_FRACTION
            )

            # Line window: trim to the target's diarized span when known.
            if target_windows:
                start = max(trans_seg.start,
                            min(w[0] for w in target_windows) - self.TRIM_PADDING)
                end = min(trans_seg.end,
                          max(w[1] for w in target_windows) + self.TRIM_PADDING)
            else:
                start, end = trans_seg.start, trans_seg.end

            # Signal 2: the line's own voice.
            verification = None
            if use_verification and end - start >= self.VERIFY_MIN_WINDOW:
                verification = self.identifier.verify_line(audio_path, start, end)

            if verification is None:
                # Too short to verify (or manual mode): majority decides.
                keep, reason = majority_target, "diarization majority"
            elif verification.score < self.VERIFY_HARD_FLOOR:
                keep, reason = False, f"voice mismatch, cosine {verification.score:.3f}"
            elif verification.best_other_score >= verification.score:
                keep, reason = False, (
                    f"sounds like {verification.best_other_speaker}, "
                    f"{verification.best_other_score:.3f} >= {verification.score:.3f}"
                )
            elif verification.score >= accept:
                keep, reason = True, f"voice match, cosine {verification.score:.3f}"
            else:
                # Borderline band: defer to the diarization majority.
                keep = majority_target
                reason = (
                    f"borderline cosine {verification.score:.3f}, "
                    f"majority {'target' if majority_target else 'other'}"
                )

            if not keep:
                if total_speech > 0 and target_speech <= 0 and verification is None:
                    n_other += 1  # plainly another character's line; no log spam
                elif total_speech <= 0 and verification is None:
                    n_unattributable += 1
                else:
                    n_rejected += 1
                    self.logger.info(
                        f"Dropped ({reason}): "
                        f"[{format_timestamp(start)}] {trans_seg.text.strip()}"
                    )
                continue

            self.logger.info(
                f"Kept ({reason}): [{format_timestamp(start)}] {trans_seg.text.strip()}"
            )
            line_id += 1
            dialogue_lines.append(DialogueLine(
                line_id=line_id,
                start=start,
                end=end,
                text=trans_seg.text,
                confidence=trans_seg.confidence,
                speaker=primary_speaker
            ))

        self.logger.info(
            f"Dialogue filtering: kept {len(dialogue_lines)}, "
            f"other-speaker {n_other}, rejected {n_rejected}, "
            f"unattributable {n_unattributable}"
        )
        return dialogue_lines

    # Subtitle-guided extraction: how far Whisper timing may drift from the
    # subtitle timing, and how good a fuzzy text match must be.
    SUBTITLE_LOCAL_WINDOW = 4.0    # seconds around the subtitle's own timing
    SUBTITLE_LOCAL_MIN_SIM = 0.45  # near the right time, a loose match is enough
    SUBTITLE_GLOBAL_MIN_SIM = 0.60 # a whole-video match must be strong
    SUBTITLE_MAX_MERGE = 4         # subtitle lines may span several Whisper segments

    def _extract_selected_lines(
        self,
        transcription: Transcription,
        diarization: DiarizationResult,
        subtitles: list[SubtitleEntry],
        selected_indices: list[int],
        target_speakers: list[str],
        audio_path: Path,
        check_cancelled=None
    ) -> tuple[list[DialogueLine], dict]:
        """Extract exactly the subtitle lines the user selected.

        For each selected line, in order of trust:

        1. Whisper segments near the subtitle's own timestamps whose text
           fuzzily matches the subtitle text -- Whisper timing is more
           precise than subtitle timing, so the matched segment span wins.
        2. A whole-video search of the transcription for the line's text
           (subtitles can be badly offset from the actual audio).
        3. The subtitle's own timestamps as-is, when Whisper never heard the
           line anywhere.

        Selected lines are never dropped by voice verification -- the user
        chose them explicitly -- but when a reference fingerprint exists the
        window is trimmed to the target's diarized span and a voice-mismatch
        warning is logged so surprises are visible.
        """
        primary_speaker = target_speakers[0]
        seg_decisions = None
        if self.identifier.reference_fingerprint is not None:
            seg_decisions = self.identifier.classify_diarization(
                audio_path, diarization
            )

        indices = sorted({
            i for i in selected_indices if 0 <= i < len(subtitles)
        })
        dropped = len(set(selected_indices)) - len(indices)
        if dropped:
            self.logger.warning(
                f"{dropped} selected subtitle indices are out of range and "
                "were ignored"
            )

        dialogue_lines: list[DialogueLine] = []
        n_local = n_global = n_timing_only = 0

        for idx in indices:
            if check_cancelled is not None:
                check_cancelled()
            sub = subtitles[idx]

            local_ids = [
                i for i, s in enumerate(transcription.segments)
                if s.end > sub.start - self.SUBTITLE_LOCAL_WINDOW
                and s.start < sub.end + self.SUBTITLE_LOCAL_WINDOW
            ]
            span, sim = self._best_text_span(
                sub.text, transcription.segments, local_ids
            )
            if span is not None and sim >= self.SUBTITLE_LOCAL_MIN_SIM:
                start = transcription.segments[span[0]].start
                end = transcription.segments[span[1]].end
                source = f"whisper near subtitle timing (match {sim:.2f})"
                n_local += 1
            else:
                span, sim = self._best_text_span(
                    sub.text, transcription.segments,
                    list(range(len(transcription.segments)))
                )
                if span is not None and sim >= self.SUBTITLE_GLOBAL_MIN_SIM:
                    start = transcription.segments[span[0]].start
                    end = transcription.segments[span[1]].end
                    source = f"whole-video whisper search (match {sim:.2f})"
                    n_global += 1
                else:
                    start, end = sub.start, sub.end
                    source = "subtitle timing only (whisper did not find it)"
                    n_timing_only += 1

            # Trim to the target's diarized span and sanity-check the voice.
            if seg_decisions is not None:
                windows = [
                    (max(start, ds.start), min(end, ds.end))
                    for ds, decision in zip(diarization.segments, seg_decisions)
                    if decision.is_target
                    and min(end, ds.end) > max(start, ds.start)
                ]
                if windows:
                    start = max(start,
                                min(w[0] for w in windows) - self.TRIM_PADDING)
                    end = min(end,
                              max(w[1] for w in windows) + self.TRIM_PADDING)
                if end - start >= self.VERIFY_MIN_WINDOW:
                    verification = self.identifier.verify_line(
                        audio_path, start, end
                    )
                    if (verification is not None
                            and verification.score < self.VERIFY_HARD_FLOOR):
                        self.logger.warning(
                            f"Selected line does not sound like the target "
                            f"voice (cosine {verification.score:.3f}), "
                            f"keeping it anyway: {sub.text.strip()}"
                        )

            self.logger.info(
                f"Selected line via {source}: "
                f"[{format_timestamp(start)}] {sub.text.strip()}"
            )
            dialogue_lines.append(DialogueLine(
                line_id=len(dialogue_lines) + 1,
                start=start,
                end=end,
                text=sub.text,
                confidence=1.0,
                speaker=primary_speaker
            ))

        stats = {
            "requested": len(indices),
            "matched_near_subtitle": n_local,
            "matched_whole_video": n_global,
            "subtitle_timing_only": n_timing_only,
        }
        self.logger.info(
            f"Subtitle-guided extraction: {n_local} matched near subtitle "
            f"timing, {n_global} found by whole-video search, "
            f"{n_timing_only} fell back to subtitle timing"
        )
        return dialogue_lines, stats

    def _best_text_span(
        self,
        target_text: str,
        segments: list,
        candidate_ids: list[int],
    ) -> tuple[Optional[tuple[int, int]], float]:
        """Best run of consecutive transcription segments matching a text.

        Tries every candidate start and merges up to SUBTITLE_MAX_MERGE
        consecutive segments (a subtitle line often spans several Whisper
        segments, and vice versa).  Returns ((first_id, last_id), similarity)
        or (None, 0.0).
        """
        best_span, best_sim = None, 0.0
        candidates = set(candidate_ids)
        for i in candidate_ids:
            text = ""
            j = i
            while j < len(segments) and j - i < self.SUBTITLE_MAX_MERGE:
                if j != i and j not in candidates:
                    break
                text = f"{text} {segments[j].text}".strip()
                sim = subtitle_text_similarity(target_text, text)
                if sim > best_sim:
                    best_span, best_sim = (i, j), sim
                j += 1
        return best_span, best_sim
    
    def _export_results(
        self,
        dialogue_lines: list[DialogueLine],
        dirs: dict,
        target_speaker: str
    ) -> None:
        """Export results in all formats."""
        output_dir = dirs["output"]
        
        # TXT export
        txt_path = output_dir / "dialogue.txt"
        self.exporter.export_txt(dialogue_lines, txt_path)
        
        # JSON export
        json_path = output_dir / "dialogue.json"
        self.exporter.export_json(dialogue_lines, json_path)
        
        # CSV export
        csv_path = output_dir / "dialogue_index.csv"
        self.exporter.export_csv(dialogue_lines, None, csv_path)
    
    def _create_audio_clips(
        self,
        audio_path: Path,
        dialogue_lines: list[DialogueLine],
        output_dir: Path
    ) -> list[tuple[Path, DialogueLine]]:
        """Create audio clips for dialogue lines."""
        return self.clipper.create_clips_batch(
            audio_path,
            dialogue_lines,
            output_dir,
            padding=self.config.audio.audio_padding,
            min_duration=self.config.audio.min_duration
        )
