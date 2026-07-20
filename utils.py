"""Utility functions and helpers for the character extractor."""

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Optional
import json

# The ROCm build of PyTorch loads LLVM's OpenMP (libomp140) and CTranslate2
# (faster-whisper) loads Intel's (libiomp5md); Intel's runtime aborts the whole
# process when it detects a second OpenMP ("OMP: Error #15").  Both runtimes
# are statically chosen by their libraries, so coexistence cannot be avoided --
# this flag is Intel's supported switch for exactly that situation.  utils is
# the first project module every entry point imports, so it is set before
# either runtime initializes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


class ExtractionCancelled(Exception):
    """Raised inside the pipeline when the user cancels the extraction."""


# Configure logging
def setup_logging(
    output_dir: Optional[Path] = None,
    level: int = logging.INFO,
    name: str = "character_extractor"
) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        output_dir: Directory to save log files. If None, logs only to console.
        level: Logging level (default: INFO)
        name: Logger name
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Console handler.  On Windows the console defaults to cp1252, which cannot
    # encode some non-ASCII characters and would raise UnicodeEncodeError while
    # logging.  Ask the stream to escape un-encodable characters instead of
    # failing, as a safety net.
    import sys
    console_stream = sys.stderr
    try:
        console_stream.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass  # stream may be None (pythonw) or not reconfigurable
    console_handler = logging.StreamHandler(console_stream)
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler (if output directory specified)
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        log_file = output_dir / "extraction.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger


def sanitize_filename(filename: str, max_length: int = 255) -> str:
    """
    Sanitize filename by removing/replacing invalid characters.
    
    Args:
        filename: Original filename
        max_length: Maximum length (default: 255)
        
    Returns:
        Sanitized filename
    """
    # Replace invalid characters
    invalid_chars = r'[<>:"/\\|?*]'
    filename = re.sub(invalid_chars, "_", filename)
    
    # Remove leading/trailing spaces and dots
    filename = filename.strip(". ")
    
    # Truncate if too long
    if len(filename) > max_length:
        name, ext = filename.rsplit(".", 1) if "." in filename else (filename, "")
        max_name_len = max_length - len(ext) - 1
        filename = name[:max_name_len]
        if ext:
            filename = f"{filename}.{ext}"
    
    return filename


def format_timestamp(seconds: float) -> str:
    """
    Format seconds to HH:MM:SS format.
    
    Args:
        seconds: Duration in seconds
        
    Returns:
        Formatted timestamp string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def parse_timestamp(timestamp_str: str) -> float:
    """
    Parse timestamp string to seconds.
    
    Supports formats:
    - HH:MM:SS.sss
    - MM:SS.sss
    - SS.sss
    
    Args:
        timestamp_str: Timestamp string
        
    Returns:
        Duration in seconds
    """
    parts = timestamp_str.split(":")
    
    if len(parts) == 3:  # HH:MM:SS
        hours, minutes, seconds = map(float, parts)
        return hours * 3600 + minutes * 60 + seconds
    elif len(parts) == 2:  # MM:SS
        minutes, seconds = map(float, parts)
        return minutes * 60 + seconds
    else:  # SS
        return float(parts[0])


def get_ffmpeg_duration(video_path: Path) -> float:
    """
    Get video duration using ffprobe.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Duration in seconds
        
    Raises:
        RuntimeError: If ffprobe fails
    """
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1:noprint_names=1",
            str(video_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, ValueError) as e:
        raise RuntimeError(f"Failed to get video duration: {e}")


def check_ffmpeg_installed() -> bool:
    """
    Check if FFmpeg is installed.
    
    Returns:
        True if FFmpeg is available
    """
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            check=True
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def create_directories(
    output_dir: Path,
    create_subdirs: bool = True
) -> dict[str, Path]:
    """
    Create output directories.
    
    Args:
        output_dir: Main output directory
        create_subdirs: Whether to create standard subdirectories
        
    Returns:
        Dictionary with subdirectory paths
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    subdirs = {
        "output": output_dir,
        "audio": output_dir / "audio",
        "transcripts": output_dir / "transcripts",
        "temp": output_dir / "temp",
    }
    
    if create_subdirs:
        for subdir in subdirs.values():
            subdir.mkdir(exist_ok=True)
    
    return subdirs


def save_json(data: dict, path: Path) -> None:
    """
    Save dictionary to JSON file.
    
    Args:
        data: Dictionary to save
        path: Output file path
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict:
    """
    Load JSON file.
    
    Args:
        path: JSON file path
        
    Returns:
        Loaded dictionary
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def merge_overlapping_segments(
    segments: list[tuple[float, float, str]],
    max_gap: float = 0.2
) -> list[tuple[float, float, str]]:
    """
    Merge overlapping or closely-spaced segments.
    
    Args:
        segments: List of (start, end, text) tuples
        max_gap: Maximum gap between segments to merge (seconds)
        
    Returns:
        List of merged segments
    """
    if not segments:
        return []
    
    # Sort by start time
    segments = sorted(segments, key=lambda x: x[0])
    
    merged = [segments[0]]
    
    for start, end, text in segments[1:]:
        prev_start, prev_end, prev_text = merged[-1]
        
        # Check if segments overlap or are close
        if start - prev_end <= max_gap:
            # Merge segments
            new_text = prev_text + " " + text
            merged[-1] = (prev_start, end, new_text)
        else:
            merged.append((start, end, text))
    
    return merged


def apply_padding(
    start: float,
    end: float,
    padding: float = 0.25,
    min_start: float = 0.0
) -> tuple[float, float]:
    """
    Apply padding to segment boundaries.
    
    Args:
        start: Segment start time
        end: Segment end time
        padding: Padding duration (seconds)
        min_start: Minimum start time (usually 0)
        
    Returns:
        Tuple of (padded_start, padded_end)
    """
    padded_start = max(start - padding, min_start)
    padded_end = end + padding
    
    return padded_start, padded_end


class ProgressTracker:
    """Track and report progress for long operations."""
    
    def __init__(self, total: int, description: str = "", logger: Optional[logging.Logger] = None):
        """
        Initialize progress tracker.
        
        Args:
            total: Total number of items
            description: Operation description
            logger: Logger instance for reporting
        """
        self.total = total
        self.current = 0
        self.description = description
        self.logger = logger or logging.getLogger("character_extractor")
    
    def update(self, count: int = 1) -> None:
        """Update progress."""
        self.current = min(self.current + count, self.total)
        self.log_progress()
    
    def set_current(self, current: int) -> None:
        """Set current progress."""
        self.current = min(current, self.total)
        self.log_progress()
    
    def log_progress(self) -> None:
        """Log current progress."""
        percentage = (self.current / self.total * 100) if self.total > 0 else 0
        self.logger.info(
            f"{self.description}: {self.current}/{self.total} ({percentage:.1f}%)"
        )
