"""Example script: Using the API programmatically."""

from pathlib import Path
import json

from config import ApplicationConfig, AudioConfig, TranscriptionConfig
from extractor import CharacterDialogueExtractor
from utils import setup_logging, format_timestamp
import logging


def example_basic_usage():
    """Basic example of using the extractor API."""
    
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    logger.info("Example 1: Basic usage")
    
    extractor = CharacterDialogueExtractor(logger=logger)
    
    results = extractor.process_video(
        video_path=Path("input/video.mp4"),
        output_dir=Path("output/basic/"),
        reference_audio=Path("reference/character_voice.wav"),
    )
    
    if results["status"] == "complete":
        logger.info("[OK] Processing completed")
        dialogue_count = results["steps"]["dialogue_extraction"]["dialogue_count"]
        logger.info(f"Extracted {dialogue_count} dialogue lines")


def example_with_subtitles():
    """Example with subtitle alignment."""
    
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    logger.info("Example 2: With subtitle alignment")
    
    extractor = CharacterDialogueExtractor(logger=logger)
    
    results = extractor.process_video(
        video_path=Path("input/episode.mkv"),
        output_dir=Path("output/with_subtitles/"),
        reference_audio=Path("reference/voice.wav"),
        subtitle_path=Path("input/episode.srt"),  # Align with subtitles
    )
    
    if results["status"] == "complete":
        logger.info("[OK] Processing completed with subtitle alignment")


def example_custom_config():
    """Example with custom configuration."""
    
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    logger.info("Example 3: Custom configuration")
    
    # Create custom configuration
    config = ApplicationConfig()
    
    # Use larger model for better accuracy
    config.transcription.model_size = "large"
    config.transcription.device = "cuda"  # Use GPU
    config.transcription.compute_type = "float16"  # Higher precision
    
    # High-quality audio export
    config.audio.export_format = "mp3"
    config.audio.mp3_bitrate = 320  # Maximum quality
    config.audio.audio_padding = 0.5  # More padding
    
    # Create combined audio
    config.export.create_combined_audio = True
    
    extractor = CharacterDialogueExtractor(config, logger=logger)
    
    results = extractor.process_video(
        video_path=Path("input/movie.mp4"),
        output_dir=Path("output/high_quality/"),
        reference_audio=Path("reference/actor.wav"),
    )
    
    if results["status"] == "complete":
        logger.info("[OK] High-quality extraction completed")


def example_load_and_use_results():
    """Example: Load and analyze extraction results."""
    
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    logger.info("Example 4: Load and analyze results")
    
    # Load the JSON transcript
    transcript_path = Path("output/dialogue.json")
    
    if transcript_path.exists():
        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript_data = json.load(f)
        
        logger.info(f"Total dialogue lines: {transcript_data['dialogue_count']}")
        
        # Print statistics
        total_duration = 0
        avg_confidence = 0
        
        for line in transcript_data["lines"]:
            total_duration += (line["end"] - line["start"])
            avg_confidence += line["confidence"]
        
        avg_confidence /= len(transcript_data["lines"])
        
        logger.info(f"Total dialogue duration: {format_timestamp(total_duration)}")
        logger.info(f"Average confidence: {avg_confidence:.4f}")
        
        # Print first 5 lines
        logger.info("\nFirst 5 dialogue lines:")
        for line in transcript_data["lines"][:5]:
            logger.info(f"  {line['timestamp']}: {line['text']}")


def example_advanced_processing():
    """Example: Advanced processing with multiple options."""
    
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    logger.info("Example 5: Advanced processing")
    
    config = ApplicationConfig()
    
    # Transcription settings
    config.transcription.model_size = "medium"
    config.transcription.language = "en"  # Specific language
    config.transcription.device = "cuda"
    config.transcription.compute_type = "int16"
    
    # Diarization settings
    config.diarization.num_speakers = None  # Auto-detect
    config.diarization.min_duration_overlap = 0.5
    
    # Voice matching settings
    config.voice_match.confidence_threshold = 0.75  # Stricter threshold
    
    # Audio export settings
    config.audio.export_format = "mp3"
    config.audio.mp3_bitrate = 256
    config.audio.audio_padding = 0.25
    config.audio.min_duration = 0.5  # Skip very short clips
    
    # Export settings
    config.export.formats = ["txt", "json", "csv"]
    config.export.create_combined_audio = True
    
    extractor = CharacterDialogueExtractor(config, logger=logger)
    
    results = extractor.process_video(
        video_path=Path("input/anime.mkv"),
        output_dir=Path("output/advanced/"),
        reference_audio=Path("reference/character.wav"),
        subtitle_path=Path("input/anime.ass"),
    )
    
    if results["status"] == "complete":
        logger.info("[OK] Advanced processing completed")
        
        # Print detailed results
        logger.info("\nProcessing Summary:")
        for step, step_results in results["steps"].items():
            logger.info(f"{step}: {step_results['status']}")


def example_fast_processing():
    """Example: Fast processing for quick results."""
    
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    logger.info("Example 6: Fast processing (low quality)")
    
    config = ApplicationConfig()
    
    # Fast but lower quality settings
    config.transcription.model_size = "tiny"  # Smallest model
    config.transcription.device = "cpu"  # CPU is fine for tiny model
    config.transcription.compute_type = "int8"  # Lowest precision
    
    config.audio.export_format = "mp3"
    config.audio.mp3_bitrate = 128  # Low bitrate
    config.audio.audio_padding = 0.1
    config.audio.min_duration = 0.5
    
    config.export.create_combined_audio = False  # Skip concatenation
    
    extractor = CharacterDialogueExtractor(config, logger=logger)
    
    results = extractor.process_video(
        video_path=Path("input/video.mp4"),
        output_dir=Path("output/fast/"),
        reference_audio=Path("reference/voice.wav"),
    )
    
    if results["status"] == "complete":
        logger.info("[OK] Fast processing completed")


if __name__ == "__main__":
    # Run examples
    print("Running API usage examples...\n")
    
    # Uncomment to run specific examples:
    # example_basic_usage()
    # example_with_subtitles()
    # example_custom_config()
    # example_load_and_use_results()
    # example_advanced_processing()
    # example_fast_processing()
    
    print("\nExamples are ready to run.")
    print("Uncomment the ones you want to try in the __main__ block.")
