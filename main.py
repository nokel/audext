"""Command-line interface for character dialogue extraction."""

import argparse
import json
import sys
from pathlib import Path

from config import ApplicationConfig
from extractor import CharacterDialogueExtractor
from utils import setup_logging, check_ffmpeg_installed


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        description="Extract character dialogue from video files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with all options
  python main.py --video episode01.mkv \\
                 --subtitles episode01.srt \\
                 --reference character.wav \\
                 --output results/
  
  # With manual speaker selection
  python main.py --video episode01.mkv \\
                 --speaker speaker_0 \\
                 --output results/
  
  # With custom settings
  python main.py --video episode01.mkv \\
                 --reference character.wav \\
                 --output results/ \\
                 --model-size large \\
                 --mp3-bitrate 256 \\
                 --device cuda
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to video file (MP4, MKV, AVI, etc.)"
    )
    
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for results"
    )
    
    # Speaker identification
    speaker_group = parser.add_mutually_exclusive_group(required=True)
    speaker_group.add_argument(
        "--reference",
        type=Path,
        help="Path to reference audio (30-120 seconds) of target character"
    )
    speaker_group.add_argument(
        "--speaker",
        type=str,
        help="Target speaker ID (e.g., 'speaker_0') if using diarization only"
    )
    
    # Optional arguments
    parser.add_argument(
        "--subtitles",
        type=Path,
        help="Path to subtitle file (.srt or .ass)"
    )
    
    # Transcription options
    parser.add_argument(
        "--model-size",
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Whisper model size (default: base)"
    )
    
    parser.add_argument(
        "--language",
        type=str,
        help="Language code (e.g., 'en', 'ja'). Auto-detect if not specified"
    )
    
    # Audio export options
    parser.add_argument(
        "--export-format",
        choices=["mp3", "wav"],
        default="mp3",
        help="Audio export format (default: mp3)"
    )
    
    parser.add_argument(
        "--mp3-bitrate",
        type=int,
        choices=[128, 192, 256, 320],
        default=320,
        help="MP3 bitrate in kbps (default: 320)"
    )
    
    parser.add_argument(
        "--audio-padding",
        type=float,
        default=0.25,
        help="Padding before/after each dialogue line in seconds (default: 0.25)"
    )
    
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.3,
        help="Minimum dialogue line duration to export in seconds (default: 0.3)"
    )
    
    # Processing options
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "rocm", "onnx"],
        default="auto",
        help="Processing device: auto (default; picks the fastest available), "
             "cpu, cuda (NVIDIA GPU), rocm (AMD GPU), onnx (ONNX Runtime)"
    )

    parser.add_argument(
        "--use-onnx",
        action="store_true",
        help="Use ONNX Runtime for transcription (faster inference)"
    )

    parser.add_argument(
        "--onnx-provider",
        choices=["auto", "cpu", "cuda", "dml", "rocm", "tensorrt"],
        default="auto",
        help="ONNX execution provider (default: auto; picks the fastest installed)"
    )
    
    parser.add_argument(
        "--device-info",
        action="store_true",
        help="Show available devices and exit"
    )
    
    parser.add_argument(
        "--compute-type",
        choices=["int8", "int16", "float16", "float32"],
        default="int8",
        help="Compute type for Whisper (default: int8)"
    )
    parser.add_argument(
        "--hf-token",
        help="Hugging Face token for the gated PyAnnote diarization model (or set HF_TOKEN)"
    )
    
    parser.add_argument(
        "--no-combined-audio",
        action="store_true",
        help="Don't create combined dialogue audio file"
    )
    
    # Logging options
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    
    parser.add_argument(
        "--config",
        type=Path,
        help="Load configuration from JSON file"
    )
    
    parser.add_argument(
        "--save-config",
        type=Path,
        help="Save configuration to JSON file"
    )
    
    return parser


def build_config(args: argparse.Namespace) -> ApplicationConfig:
    """Build configuration from arguments."""
    if args.config and args.config.exists():
        config = ApplicationConfig.from_json(args.config)
    else:
        config = ApplicationConfig()
    
    # Update config from arguments
    config.output_directory = args.output
    config.transcription.model_size = args.model_size
    config.transcription.language = args.language
    config.transcription.device = args.device
    config.transcription.compute_type = args.compute_type
    config.transcription.use_onnx = args.use_onnx or args.device == "onnx"
    config.transcription.onnx_execution_provider = args.onnx_provider
    config.transcription.torch_device = getattr(args, "torch_device", "cpu")
    config.diarization.huggingface_token = args.hf_token
    
    config.audio.export_format = args.export_format
    config.audio.mp3_bitrate = args.mp3_bitrate
    config.audio.audio_padding = args.audio_padding
    config.audio.min_duration = args.min_duration
    
    config.export.create_combined_audio = not args.no_combined_audio
    
    return config


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Import device manager for device info
    from device_manager import DeviceManager, print_device_info
    
    # Show device info if requested
    if args.device_info:
        logger = setup_logging(None, level=getattr(__import__("logging"), "INFO"))
        print_device_info(logger)
        sys.exit(0)
    
    # Validate inputs
    if not args.video.exists():
        print(f"Error: Video file not found: {args.video}", file=sys.stderr)
        sys.exit(1)
    
    if not (args.reference or args.speaker):
        print("Error: Either --reference or --speaker must be specified", file=sys.stderr)
        sys.exit(1)
    
    if args.reference and not args.reference.exists():
        print(f"Error: Reference audio not found: {args.reference}", file=sys.stderr)
        sys.exit(1)
    
    if args.subtitles and not args.subtitles.exists():
        print(f"Error: Subtitle file not found: {args.subtitles}", file=sys.stderr)
        sys.exit(1)
    
    # Check FFmpeg
    if not check_ffmpeg_installed():
        print("Error: FFmpeg not installed. Install from https://ffmpeg.org", file=sys.stderr)
        sys.exit(1)
    
    # Setup logging
    args.output.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(args.output, level=getattr(__import__("logging"), args.log_level))
    
    # Resolve the requested device/provider to a combination this machine can
    # actually run.  No selection may abort the extraction.
    from device_manager import DeviceManager
    device_manager = DeviceManager(logger)
    resolved_device, resolved_provider, torch_device = device_manager.resolve_backend(
        args.device, args.onnx_provider
    )
    args.device = resolved_device
    args.onnx_provider = resolved_provider
    args.torch_device = torch_device

    logger.info("=" * 70)
    logger.info("Character Dialogue Extractor")
    logger.info("=" * 70)
    logger.info(f"Video: {args.video}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Device: {args.device}")
    if args.use_onnx or args.device == "onnx":
        logger.info(f"ONNX Runtime: Enabled")
        logger.info(f"ONNX Provider: {args.onnx_provider}")
    if args.reference:
        logger.info(f"Reference audio: {args.reference}")
    if args.speaker:
        logger.info(f"Target speaker: {args.speaker}")
    if args.subtitles:
        logger.info(f"Subtitles: {args.subtitles}")
    logger.info("=" * 70)
    
    # Build configuration
    config = build_config(args)
    
    # Save config if requested
    if args.save_config:
        config.to_json(args.save_config)
        logger.info(f"Configuration saved to: {args.save_config}")
    
    # Run extraction
    extractor = CharacterDialogueExtractor(config, logger)
    
    results = extractor.process_video(
        video_path=args.video,
        output_dir=args.output,
        reference_audio=args.reference,
        subtitle_path=args.subtitles,
        target_speaker=args.speaker
    )
    
    # Print results
    logger.info("\n" + "=" * 70)
    logger.info("Processing Results")
    logger.info("=" * 70)
    
    for step, step_results in results.get("steps", {}).items():
        status = step_results.get("status", "unknown")
        logger.info(f"{step}: {status}")
        
        if status == "complete":
            for key, value in step_results.items():
                if key != "status":
                    logger.info(f"  {key}: {value}")
    
    if results.get("status") == "complete":
        logger.info("\n[OK] Extraction completed successfully!")
        sys.exit(0)
    else:
        logger.error(f"\n[FAIL] Extraction failed: {results.get('error', 'Unknown error')}")
        sys.exit(1)


if __name__ == "__main__":
    main()
