"""Subtitle parsing, embedded-track extraction, and transcript alignment."""

import json
import re
import logging
import subprocess
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

from utils import parse_timestamp, format_timestamp


def normalize_subtitle_text(text: str) -> str:
    """Normalize text for fuzzy matching between subtitles and Whisper.

    Strips speaker labels ("HOLSTON:"), bracketed sound cues ("[sighs]",
    "(door closes)"), music glyphs, punctuation, and case -- subtitles and
    ASR punctuate/format the same words differently.
    """
    text = re.sub(r"\{[^}]*\}", " ", text)          # ASS override tags
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)  # sound cues
    text = re.sub(r"^[A-Z][A-Z .'-]{1,24}:\s*", " ", text)  # SPEAKER: label
    text = re.sub(r"<[^>]+>", " ", text)            # HTML-ish tags (<i>)
    text = text.replace("♪", " ").replace("♫", " ")  # music notes
    text = re.sub(r"[^\w' ]+", " ", text.lower())
    return " ".join(text.split())


def subtitle_text_similarity(a: str, b: str) -> float:
    """Similarity in [0, 1] between two lines after normalization."""
    na, nb = normalize_subtitle_text(a), normalize_subtitle_text(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


# Subtitle codecs ffmpeg can convert to SRT text.  Image-based tracks
# (Blu-ray PGS, DVD bitmaps) contain no text and cannot be extracted here.
_TEXT_SUBTITLE_CODECS = {
    "subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text", "eia_608"
}


@dataclass
class SubtitleTrack:
    """A subtitle stream embedded in a video container."""

    stream_index: int   # ordinal among subtitle streams (ffmpeg 0:s:N)
    codec: str
    language: str
    title: str
    text_based: bool

    def describe(self) -> str:
        parts = [f"Track {self.stream_index + 1}"]
        if self.language:
            parts.append(self.language)
        if self.title:
            parts.append(f'"{self.title}"')
        parts.append(self.codec if self.text_based else f"{self.codec} (image-based, unsupported)")
        return " - ".join(parts)


class EmbeddedSubtitleExtractor:
    """Probe and extract subtitle tracks embedded in video files."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger("character_extractor.subtitles")

    def probe(self, video_path: Path) -> list[SubtitleTrack]:
        """List the subtitle streams inside a video container."""
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "s",
            "-show_entries", "stream=index,codec_name:stream_tags=language,title",
            "-of", "json",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")

        streams = json.loads(result.stdout or "{}").get("streams", [])
        tracks = []
        for ordinal, stream in enumerate(streams):
            codec = stream.get("codec_name", "unknown")
            tags = stream.get("tags", {}) or {}
            tracks.append(SubtitleTrack(
                stream_index=ordinal,
                codec=codec,
                language=tags.get("language", ""),
                title=tags.get("title", ""),
                text_based=codec in _TEXT_SUBTITLE_CODECS,
            ))
        self.logger.info(
            "Found %d subtitle track(s) in %s", len(tracks), video_path.name
        )
        return tracks

    def extract(
        self,
        video_path: Path,
        track: SubtitleTrack,
        output_path: Path,
    ) -> Path:
        """Extract one text subtitle track to an .srt file."""
        if not track.text_based:
            raise ValueError(
                f"Subtitle track is {track.codec} (image-based); it contains "
                "no text to extract. Use a text subtitle file instead."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video_path),
            "-map", f"0:s:{track.stream_index}",
            "-c:s", "srt",
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Subtitle extraction failed: {result.stderr.strip()}"
            )
        self.logger.info("Extracted subtitles to: %s", output_path)
        return output_path


@dataclass
class SubtitleEntry:
    """Single subtitle entry."""
    
    index: int
    start: float
    end: float
    text: str


class SubtitleParser:
    """Parse subtitle files (.srt, .ass)."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """Initialize parser."""
        self.logger = logger or logging.getLogger("character_extractor.subtitles")
    
    def parse_srt(self, srt_path: Path) -> list[SubtitleEntry]:
        """
        Parse SRT subtitle file.
        
        Args:
            srt_path: Path to .srt file
            
        Returns:
            List of SubtitleEntry objects
        """
        if not srt_path.exists():
            raise FileNotFoundError(f"Subtitle file not found: {srt_path}")
        
        entries = []
        
        with open(srt_path, "r", encoding="utf-8-sig") as f:
            content = f.read()
        
        # Split by double newline
        blocks = content.split("\n\n")
        
        for block in blocks:
            lines = block.strip().split("\n")
            
            if len(lines) < 3:
                continue
            
            try:
                index = int(lines[0])
                
                # Parse timestamp
                timestamp_line = lines[1]
                start_str, end_str = timestamp_line.split(" --> ")
                start = parse_timestamp(start_str.strip())
                end = parse_timestamp(end_str.strip())
                
                # Join text lines
                text = " ".join(lines[2:]).strip()
                
                entries.append(SubtitleEntry(
                    index=index,
                    start=start,
                    end=end,
                    text=text
                ))
            except (ValueError, IndexError) as e:
                self.logger.warning(f"Failed to parse subtitle block: {e}")
                continue
        
        self.logger.info(f"Parsed {len(entries)} subtitle entries")
        return entries
    
    def parse_ass(self, ass_path: Path) -> list[SubtitleEntry]:
        """
        Parse ASS/SSA subtitle file.
        
        Args:
            ass_path: Path to .ass file
            
        Returns:
            List of SubtitleEntry objects
        """
        if not ass_path.exists():
            raise FileNotFoundError(f"Subtitle file not found: {ass_path}")
        
        entries = []
        
        with open(ass_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Find Events section
        if "[Events]" not in content:
            self.logger.warning("No [Events] section found in ASS file")
            return entries
        
        lines = content.split("\n")
        in_events = False
        format_line = None
        
        for line in lines:
            if line.startswith("[Events]"):
                in_events = True
                continue
            
            if in_events and line.startswith("["):
                break
            
            if not in_events:
                continue
            
            if line.startswith("Format:"):
                format_line = line
                continue
            
            if line.startswith("Dialogue:"):
                try:
                    parts = line[9:].split(",", 9)  # "Dialogue:" is 9 chars
                    
                    start = self._ass_time_to_seconds(parts[1].strip())
                    end = self._ass_time_to_seconds(parts[2].strip())
                    text = parts[9].strip() if len(parts) > 9 else ""
                    
                    # Remove ASS formatting
                    text = re.sub(r"\{[^}]*\}", "", text)
                    text = text.strip()
                    
                    if text:
                        entries.append(SubtitleEntry(
                            index=len(entries),
                            start=start,
                            end=end,
                            text=text
                        ))
                except (ValueError, IndexError) as e:
                    self.logger.warning(f"Failed to parse ASS line: {e}")
                    continue
        
        self.logger.info(f"Parsed {len(entries)} ASS subtitle entries")
        return entries
    
    @staticmethod
    def _ass_time_to_seconds(time_str: str) -> float:
        """Convert ASS timestamp to seconds."""
        # ASS format: H:MM:SS.CS (centiseconds)
        parts = time_str.split(":")
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds, centiseconds = parts[2].split(".")
        seconds = int(seconds)
        centiseconds = int(centiseconds)
        
        return hours * 3600 + minutes * 60 + seconds + centiseconds / 100
    
    def parse(self, subtitle_path: Path) -> list[SubtitleEntry]:
        """
        Auto-detect and parse subtitle file.
        
        Args:
            subtitle_path: Path to subtitle file
            
        Returns:
            List of SubtitleEntry objects
        """
        suffix = subtitle_path.suffix.lower()
        
        if suffix == ".srt":
            return self.parse_srt(subtitle_path)
        elif suffix in [".ass", ".ssa"]:
            return self.parse_ass(subtitle_path)
        else:
            raise ValueError(f"Unsupported subtitle format: {suffix}")


class SubtitleAligner:
    """Align subtitles with transcription."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """Initialize aligner."""
        self.logger = logger or logging.getLogger("character_extractor.aligner")
    
    def align_subtitles_to_transcription(
        self,
        subtitles: list[SubtitleEntry],
        transcription_segments: list[dict],
        max_time_diff: float = 0.5
    ) -> dict:
        """
        Match subtitle entries to transcription segments.
        
        Args:
            subtitles: Parsed subtitle entries
            transcription_segments: Transcription segments with text/timing
            max_time_diff: Maximum time difference for alignment (seconds)
            
        Returns:
            Dictionary mapping transcription segment index to subtitle info
        """
        alignment = {}
        
        for i, trans_seg in enumerate(transcription_segments):
            trans_start = trans_seg.get("start", 0)
            trans_text = trans_seg.get("text", "")
            
            best_match = None
            best_score = 0
            
            for sub in subtitles:
                # Check time proximity
                time_diff = abs(sub.start - trans_start)
                if time_diff > max_time_diff:
                    continue
                
                # Check text similarity
                sub_words = set(sub.text.lower().split())
                trans_words = set(trans_text.lower().split())
                
                if sub_words and trans_words:
                    overlap = len(sub_words & trans_words) / len(sub_words | trans_words)
                else:
                    overlap = 0
                
                # Combined score
                time_score = 1 - (time_diff / max_time_diff)
                score = 0.7 * overlap + 0.3 * time_score
                
                if score > best_score:
                    best_score = score
                    best_match = sub
            
            if best_match and best_score > 0.5:
                alignment[i] = {
                    "subtitle": best_match,
                    "score": best_score,
                    "improved_text": best_match.text,
                    "improved_timing": {
                        "start": best_match.start,
                        "end": best_match.end
                    }
                }
        
        self.logger.info(f"Aligned {len(alignment)} / {len(transcription_segments)} segments")
        return alignment
    
    def improve_transcription_with_subtitles(
        self,
        transcription: list[dict],
        subtitles: list[SubtitleEntry],
        use_subtitle_timing: bool = False
    ) -> list[dict]:
        """
        Improve transcription using subtitle information.
        
        Args:
            transcription: Original transcription segments
            subtitles: Subtitle entries
            use_subtitle_timing: Whether to use subtitle timing instead of transcription timing
            
        Returns:
            Improved transcription segments
        """
        alignment = self.align_subtitles_to_transcription(transcription, subtitles)
        
        improved = []
        for i, seg in enumerate(transcription):
            seg_copy = seg.copy()
            
            if i in alignment:
                match = alignment[i]
                seg_copy["subtitle_match"] = match["subtitle"].text
                seg_copy["alignment_confidence"] = match["score"]
                
                if use_subtitle_timing:
                    seg_copy["original_start"] = seg["start"]
                    seg_copy["original_end"] = seg["end"]
                    seg_copy["start"] = match["improved_timing"]["start"]
                    seg_copy["end"] = match["improved_timing"]["end"]
            
            improved.append(seg_copy)
        
        return improved
