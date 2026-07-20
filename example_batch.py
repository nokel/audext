"""Example script: Batch processing multiple videos."""

from pathlib import Path
from config import ApplicationConfig
from extractor import CharacterDialogueExtractor
from utils import setup_logging
import logging


def batch_process_videos():
    """Process multiple videos sequentially."""
    
    # Define videos to process
    videos = [
        {
            "video": "videos/episode_01.mkv",
            "reference": "reference_audio.wav",
            "output": "results/episode_01/",
        },
        {
            "video": "videos/episode_02.mkv",
            "reference": "reference_audio.wav",
            "output": "results/episode_02/",
        },
        {
            "video": "videos/episode_03.mkv",
            "reference": "reference_audio.wav",
            "output": "results/episode_03/",
        },
    ]
    
    # Setup configuration
    config = ApplicationConfig()
    config.transcription.model_size = "small"
    config.transcription.device = "cuda"  # Use GPU for faster processing
    config.audio.mp3_bitrate = 192  # Reduce bitrate for faster export
    config.export.create_combined_audio = True
    
    # Setup logger
    logger = setup_logging(Path("batch_processing.log"), level=logging.INFO)
    logger.info("Starting batch processing")
    logger.info(f"Processing {len(videos)} videos")
    
    # Create extractor
    extractor = CharacterDialogueExtractor(config, logger)
    
    # Process each video
    results_summary = []
    
    for i, video_info in enumerate(videos, 1):
        logger.info("\n" + "=" * 70)
        logger.info(f"Video {i}/{len(videos)}: {video_info['video']}")
        logger.info("=" * 70)
        
        try:
            results = extractor.process_video(
                video_path=Path(video_info["video"]),
                output_dir=Path(video_info["output"]),
                reference_audio=Path(video_info["reference"]),
            )
            
            results_summary.append({
                "video": video_info["video"],
                "status": results["status"],
                "dialogue_count": results["steps"].get("dialogue_extraction", {}).get("dialogue_count", 0),
            })
            
            if results["status"] == "complete":
                logger.info(f"[OK] Successfully processed {video_info['video']}")
            else:
                logger.error(f"[FAIL] Failed to process {video_info['video']}: {results.get('error')}")
        
        except Exception as e:
            logger.error(f"[FAIL] Error processing {video_info['video']}: {e}", exc_info=True)
            results_summary.append({
                "video": video_info["video"],
                "status": "failed",
                "error": str(e),
            })
    
    # Print summary
    logger.info("\n" + "=" * 70)
    logger.info("Batch Processing Summary")
    logger.info("=" * 70)
    
    for result in results_summary:
        status_symbol = "[OK]" if result["status"] == "complete" else "[FAIL]"
        logger.info(f"{status_symbol} {result['video']}: {result['status']}")
        
        if result["status"] == "complete":
            logger.info(f"  Dialogue lines: {result.get('dialogue_count', 0)}")
        else:
            logger.info(f"  Error: {result.get('error', 'Unknown')}")
    
    logger.info("=" * 70)
    logger.info("Batch processing complete")


if __name__ == "__main__":
    batch_process_videos()
