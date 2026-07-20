"""Example: Using Device Manager and GPU Support"""

from pathlib import Path
from device_manager import DeviceManager, TranscriberDevice, DiarizationDevice, print_device_info
from config import ApplicationConfig
from extractor import CharacterDialogueExtractor
from utils import setup_logging
import logging


def example_1_detect_devices():
    """Example 1: Detect available devices."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 1: Device Detection")
    logger.info("=" * 70)
    
    manager = DeviceManager(logger)
    
    # Get available devices
    available = manager.get_available_devices()
    logger.info(f"Available devices: {[d.value for d in available]}")
    
    # Get detailed summary
    logger.info("\n" + manager.get_device_summary())
    
    # Check specific device
    if manager.validate_device("cuda"):
        logger.info("[OK] CUDA is available and working")
    else:
        logger.info("[FAIL] CUDA is not available")


def example_2_automatic_device_selection():
    """Example 2: Automatic device selection based on model size."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 2: Automatic Device Selection")
    logger.info("=" * 70)
    
    manager = DeviceManager(logger)
    
    # Recommend device for different model sizes
    models = ["tiny", "base", "medium", "large"]
    
    for model_size in models:
        recommended = manager.recommend_device(model_size)
        logger.info(f"Recommended device for {model_size:8s} model: {recommended}")


def example_3_onnx_providers():
    """Example 3: Configure ONNX execution providers."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 3: ONNX Execution Providers")
    logger.info("=" * 70)
    
    manager = DeviceManager(logger)
    
    # Get ONNX providers for different preferences
    providers_cuda = manager.get_onnx_providers(preferred="cuda")
    logger.info(f"CUDA preferred providers: {providers_cuda}")
    
    providers_rocm = manager.get_onnx_providers(preferred="rocm")
    logger.info(f"ROCm preferred providers: {providers_rocm}")
    
    providers_cpu = manager.get_onnx_providers(preferred="cpu")
    logger.info(f"CPU preferred providers: {providers_cpu}")


def example_4_gpu_memory_info():
    """Example 4: Get GPU memory information."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 4: GPU Memory Information")
    logger.info("=" * 70)
    
    manager = DeviceManager(logger)
    
    # CUDA memory info
    cuda_memory = manager.get_device_memory("cuda")
    if cuda_memory:
        logger.info("\nCUDA Memory Info:")
        for device, info in cuda_memory.items():
            logger.info(f"  {device}:")
            logger.info(f"    Total: {info['total_gb']:.1f} GB")
            logger.info(f"    Allocated: {info['allocated_gb']:.1f} GB")
            logger.info(f"    Free: {info['free_gb']:.1f} GB")
    else:
        logger.info("CUDA memory info not available")
    
    # ROCm info
    rocm_info = manager.get_rocm_device_info()
    if rocm_info:
        logger.info("\nROCm Device Info:")
        logger.info(str(rocm_info))
    else:
        logger.info("ROCm device info not available")


def example_5_extract_with_cuda():
    """Example 5: Extract dialogue using CUDA."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 5: Extraction with CUDA")
    logger.info("=" * 70)
    
    config = ApplicationConfig()
    config.transcription.device = "cuda"
    config.transcription.model_size = "base"
    config.transcription.compute_type = "float16"  # Use float16 on GPU for speed
    
    extractor = CharacterDialogueExtractor(config, logger)
    
    results = extractor.process_video(
        video_path=Path("input/video.mp4"),
        output_dir=Path("output/cuda/"),
        reference_audio=Path("reference/voice.wav"),
    )
    
    if results["status"] == "complete":
        logger.info("[OK] Extraction completed with CUDA")


def example_6_extract_with_rocm():
    """Example 6: Extract dialogue using AMD ROCm."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 6: Extraction with AMD ROCm")
    logger.info("=" * 70)
    
    config = ApplicationConfig()
    config.transcription.device = "rocm"
    config.transcription.model_size = "large"
    config.transcription.compute_type = "float16"
    
    extractor = CharacterDialogueExtractor(config, logger)
    
    results = extractor.process_video(
        video_path=Path("input/video.mp4"),
        output_dir=Path("output/rocm/"),
        reference_audio=Path("reference/voice.wav"),
    )
    
    if results["status"] == "complete":
        logger.info("[OK] Extraction completed with ROCm")


def example_7_extract_with_onnx():
    """Example 7: Extract dialogue using ONNX Runtime."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 7: Extraction with ONNX Runtime")
    logger.info("=" * 70)
    
    config = ApplicationConfig()
    config.transcription.device = "onnx"
    config.transcription.use_onnx = True
    config.transcription.onnx_execution_provider = "cuda"  # Use CUDA backend for ONNX
    config.transcription.model_size = "base"
    
    extractor = CharacterDialogueExtractor(config, logger)
    
    results = extractor.process_video(
        video_path=Path("input/video.mp4"),
        output_dir=Path("output/onnx/"),
        reference_audio=Path("reference/voice.wav"),
    )
    
    if results["status"] == "complete":
        logger.info("[OK] Extraction completed with ONNX Runtime")


def example_8_device_aware_config():
    """Example 8: Device-aware configuration."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 8: Device-Aware Configuration")
    logger.info("=" * 70)
    
    manager = DeviceManager(logger)
    
    # Automatically select best device
    recommended = manager.recommend_device(model_size="medium")
    logger.info(f"Recommended device: {recommended}")
    
    # Check if it's available
    if manager.validate_device(recommended):
        config = ApplicationConfig()
        config.transcription.device = recommended
        config.transcription.model_size = "medium"
        
        logger.info(f"Using device: {config.transcription.device}")
        logger.info(f"Model size: {config.transcription.model_size}")
    else:
        logger.info("Selected device not available, using CPU fallback")


def example_9_multi_device_benchmark():
    """Example 9: Benchmark on multiple devices."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 9: Multi-Device Benchmark")
    logger.info("=" * 70)
    
    manager = DeviceManager(logger)
    available_devices = [d.value for d in manager.get_available_devices()]
    
    import time
    
    for device in available_devices:
        logger.info(f"\nBenchmarking {device}...")
        
        config = ApplicationConfig()
        config.transcription.device = device
        config.transcription.model_size = "tiny"  # Use tiny for fast benchmark
        
        start_time = time.time()
        
        # In a real scenario, you would process a video here
        # For demonstration, we just measure setup time
        extractor = CharacterDialogueExtractor(config, logger)
        
        elapsed = time.time() - start_time
        logger.info(f"Setup time for {device}: {elapsed:.2f}s")


def example_10_fallback_device_handling():
    """Example 10: Graceful fallback when device unavailable."""
    logger = setup_logging(Path("logs/"), level=logging.INFO)
    
    logger.info("Example 10: Device Fallback Handling")
    logger.info("=" * 70)
    
    manager = DeviceManager(logger)
    
    # Try to use CUDA, but fallback to CPU if not available
    preferred_device = "cuda"
    
    if manager.validate_device(preferred_device):
        selected_device = preferred_device
        logger.info(f"[OK] Using preferred device: {preferred_device}")
    else:
        selected_device = "cpu"
        logger.info(f"[FAIL] {preferred_device} not available, falling back to {selected_device}")
    
    config = ApplicationConfig()
    config.transcription.device = selected_device
    
    logger.info(f"Final device selection: {config.transcription.device}")


if __name__ == "__main__":
    print("GPU & Device Manager Examples")
    print("=" * 70)
    print()
    
    examples = [
        ("Device Detection", example_1_detect_devices),
        ("Automatic Device Selection", example_2_automatic_device_selection),
        ("ONNX Providers", example_3_onnx_providers),
        ("GPU Memory Info", example_4_gpu_memory_info),
        ("CUDA Extraction", example_5_extract_with_cuda),
        ("ROCm Extraction", example_6_extract_with_rocm),
        ("ONNX Extraction", example_7_extract_with_onnx),
        ("Device-Aware Config", example_8_device_aware_config),
        ("Multi-Device Benchmark", example_9_multi_device_benchmark),
        ("Device Fallback", example_10_fallback_device_handling),
    ]
    
    print("Available examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    
    print()
    print("Uncomment the example you want to run in the __main__ block")
