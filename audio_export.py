"""Audio export and clip creation."""

import csv
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import soundfile as sf
from tqdm import tqdm

from utils import sanitize_filename, format_timestamp, merge_overlapping_segments


@dataclass
class DialogueLine:
    """Single dialogue line."""
    
    line_id: int
    start: float
    end: float
    text: str
    confidence: float
    speaker: str


class AudioClipper:
    """Extract and export audio clips."""
    
    def __init__(
        self,
        mp3_bitrate: int = 320,
        export_format: str = "mp3",
        sample_rate: Optional[int] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize audio clipper.
        
        Args:
            mp3_bitrate: MP3 bitrate in kbps (128, 192, 256, 320)
            export_format: Export format ("mp3" or "wav")
            sample_rate: Output sample rate. None = preserve original
            logger: Logger instance
        """
        if mp3_bitrate not in [128, 192, 256, 320]:
            raise ValueError(f"Invalid bitrate: {mp3_bitrate}")
        
        self.mp3_bitrate = mp3_bitrate
        self.export_format = export_format
        self.sample_rate = sample_rate
        self.logger = logger or logging.getLogger("character_extractor.clipper")
    
    def create_clip(
        self,
        audio_path: Path,
        output_path: Path,
        start: float,
        end: float,
        padding: float = 0.25
    ) -> bool:
        """
        Extract audio clip using FFmpeg.
        
        Args:
            audio_path: Path to source audio
            output_path: Path for output clip
            start: Clip start time (seconds)
            end: Clip end time (seconds)
            padding: Padding before/after clip (seconds)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Apply padding
            clip_start = max(0, start - padding)
            clip_end = end + padding
            duration = clip_end - clip_start
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Build FFmpeg command
            cmd = [
                "ffmpeg",
                "-i", str(audio_path),
                "-ss", str(clip_start),
                "-t", str(duration),
            ]
            
            # Audio codec and quality settings
            if self.export_format == "mp3":
                cmd.extend([
                    "-codec:a", "libmp3lame",
                    "-b:a", f"{self.mp3_bitrate}k",
                    "-q:a", "0",  # Highest quality
                ])
            else:  # wav
                cmd.extend([
                    "-codec:a", "pcm_s16le",
                ])
            
            # Sample rate
            if self.sample_rate:
                cmd.extend(["-ar", str(self.sample_rate)])
            
            # Output
            cmd.extend(["-y", str(output_path)])
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            return True
            
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to create clip: {e.stderr}")
            return False
    
    def create_clips_batch(
        self,
        audio_path: Path,
        dialogue_lines: list[DialogueLine],
        output_dir: Path,
        padding: float = 0.25,
        min_duration: float = 0.3
    ) -> list[tuple[Path, DialogueLine]]:
        """
        Create multiple audio clips.
        
        Args:
            audio_path: Path to source audio
            dialogue_lines: List of dialogue lines to extract
            output_dir: Output directory for clips
            padding: Padding duration (seconds)
            min_duration: Minimum clip duration to create
            
        Returns:
            List of (output_path, dialogue_line) tuples for successfully created clips
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        successful_clips = []
        
        for line in tqdm(dialogue_lines, desc="Creating audio clips"):
            duration = (line.end - line.start) + (2 * padding)
            
            if duration < min_duration:
                self.logger.warning(
                    f"Skipping line {line.line_id}: duration {duration:.2f}s "
                    f"< minimum {min_duration}s"
                )
                continue
            
            # Create filename
            safe_text = sanitize_filename(line.text, max_length=50)
            filename = f"line_{line.line_id:04d}_{safe_text}.{self.export_format}"
            output_path = output_dir / filename
            
            if self.create_clip(audio_path, output_path, line.start, line.end, padding):
                successful_clips.append((output_path, line))
        
        self.logger.info(f"Created {len(successful_clips)} clips")
        return successful_clips


class AudioConcatenator:
    """Concatenate audio files."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """Initialize concatenator."""
        self.logger = logger or logging.getLogger("character_extractor.concatenator")
    
    def concatenate_clips(
        self,
        clip_paths: list[Path],
        output_path: Path,
        silence_duration: float = 0.5
    ) -> bool:
        """
        Concatenate audio clips with silence between them.
        
        Args:
            clip_paths: List of audio clip paths in order
            output_path: Output file path
            silence_duration: Silence between clips (seconds)
            
        Returns:
            True if successful
        """
        if not clip_paths:
            self.logger.error("No clips to concatenate")
            return False
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Create a concat demuxer file
            concat_file = output_path.parent / "concat_list.txt"
            
            with open(concat_file, "w", encoding="utf-8") as f:
                for clip_path in clip_paths:
                    # Escape single quotes for the ffmpeg concat demuxer: a
                    # literal ' inside a single-quoted entry is written as '\''
                    # (close quote, escaped quote, reopen quote).  Clip names are
                    # built from dialogue text and often contain apostrophes.
                    safe = str(clip_path.absolute()).replace("'", "'\\''")
                    f.write(f"file '{safe}'\n")
            
            # Use FFmpeg concat demuxer
            cmd = [
                "ffmpeg",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_file),
                "-c", "copy",
                "-y",
                str(output_path)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            concat_file.unlink()  # Clean up
            
            self.logger.info(f"Concatenated {len(clip_paths)} clips to: {output_path}")
            return True
            
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to concatenate clips: {e.stderr}")
            return False


class ResultsExporter:
    """Export dialogue results in multiple formats."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """Initialize exporter."""
        self.logger = logger or logging.getLogger("character_extractor.exporter")
    
    def export_txt(
        self,
        dialogue_lines: list[DialogueLine],
        output_path: Path
    ) -> None:
        """
        Export dialogue to plain text file.
        
        Args:
            dialogue_lines: List of dialogue lines
            output_path: Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            for line in dialogue_lines:
                timestamp = format_timestamp(line.start)
                f.write(f"{timestamp}\n{line.text}\n\n")
        
        self.logger.info(f"Exported TXT to: {output_path}")
    
    def export_json(
        self,
        dialogue_lines: list[DialogueLine],
        output_path: Path
    ) -> None:
        """
        Export dialogue to JSON file.
        
        Args:
            dialogue_lines: List of dialogue lines
            output_path: Output file path
        """
        import json
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "dialogue_count": len(dialogue_lines),
            "lines": [
                {
                    "id": line.line_id,
                    "start": line.start,
                    "end": line.end,
                    "duration": line.end - line.start,
                    "text": line.text,
                    "confidence": line.confidence,
                    "speaker": line.speaker,
                    "timestamp": format_timestamp(line.start)
                }
                for line in dialogue_lines
            ]
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Exported JSON to: {output_path}")
    
    def export_csv(
        self,
        dialogue_lines: list[DialogueLine],
        clip_paths: Optional[list[Path]] = None,
        output_path: Optional[Path] = None
    ) -> None:
        """
        Export dialogue to CSV file with clip information.
        
        Args:
            dialogue_lines: List of dialogue lines
            clip_paths: Optional list of clip file paths
            output_path: Output file path
        """
        if output_path is None:
            output_path = Path("dialogue_index.csv")
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Line ID",
                "Start Time",
                "End Time",
                "Duration",
                "Transcript",
                "Confidence",
                "Speaker",
                "Clip File"
            ])
            
            for i, line in enumerate(dialogue_lines):
                clip_file = clip_paths[i].name if clip_paths and i < len(clip_paths) else ""
                
                writer.writerow([
                    line.line_id,
                    format_timestamp(line.start),
                    format_timestamp(line.end),
                    f"{line.end - line.start:.3f}",
                    line.text,
                    f"{line.confidence:.4f}",
                    line.speaker,
                    clip_file
                ])
        
        self.logger.info(f"Exported CSV to: {output_path}")
