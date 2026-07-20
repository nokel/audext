"""GPU and device management for multiple backends (CUDA, ROCm, ONNX)."""

import json
import logging
import subprocess
from enum import Enum
from typing import Optional, List


class DeviceType(Enum):
    """Supported device types."""
    
    CPU = "cpu"
    CUDA = "cuda"  # NVIDIA GPUs
    ROCM = "rocm"  # AMD GPUs (MAX+ chips via ROCm)
    ONNX = "onnx"  # ONNX Runtime with CPU/GPU backends


class ONNXProvider(Enum):
    """ONNX execution providers."""
    
    CPU = "CPUExecutionProvider"
    CUDA = "CUDAExecutionProvider"
    DIRECTML = "DmlExecutionProvider"
    ROCM = "ROCMExecutionProvider"
    TENSORRT = "TensorrtExecutionProvider"


class DeviceManager:
    """Manage device detection and configuration."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize device manager.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger("character_extractor.device")
        self._cuda_available = False
        self._rocm_available = False
        self._onnx_available = False
        
        self._detect_devices()
    
    def _detect_devices(self) -> None:
        """Detect available device types."""
        # Check CUDA
        try:
            import torch
            # A ROCm build of PyTorch deliberately exposes its GPU through the
            # ``torch.cuda`` API.  Do not report that as NVIDIA CUDA as well.
            self._cuda_available = bool(
                torch.cuda.is_available()
                and getattr(torch.version, "cuda", None)
                and not getattr(torch.version, "hip", None)
            )
            if self._cuda_available:
                self.logger.info(f"[OK] CUDA available: {torch.cuda.get_device_name(0)}")
                self.logger.info(f"  Device count: {torch.cuda.device_count()}")
                self.logger.info(f"  CUDA version: {torch.version.cuda}")
        except (ImportError, RuntimeError):
            self._cuda_available = False
        
        # Check ROCm
        try:
            # Try to import torch and check for ROCm
            import torch
            if torch.cuda.is_available() and getattr(torch.version, "hip", None):
                self._rocm_available = True
                self.logger.info(f"[OK] AMD ROCm available (HIP enabled)")
                self.logger.info(f"  HIP version: {torch.version.hip}")
            else:
                # Check if rocm-smi is available
                result = subprocess.run(
                    ["rocm-smi"],
                    capture_output=True,
                    text=True,
                    check=False
                )
                self._rocm_available = result.returncode == 0
                if self._rocm_available:
                    self.logger.info("[OK] AMD ROCm available (rocm-smi found)")
        except (ImportError, FileNotFoundError, OSError):
            self._rocm_available = False
        
        # Check ONNX Runtime
        try:
            import onnxruntime
            self._onnx_available = True
            providers = onnxruntime.get_available_providers()
            self.logger.info(f"[OK] ONNX Runtime available")
            self.logger.info(f"  Providers: {', '.join(providers)}")
        except ImportError:
            self._onnx_available = False

    def validate_onnx_provider(self, preferred: str) -> bool:
        """Return whether the requested ONNX Runtime execution provider exists."""
        provider_names = {
            "cpu": ONNXProvider.CPU.value,
            "cuda": ONNXProvider.CUDA.value,
            "dml": ONNXProvider.DIRECTML.value,
            "directml": ONNXProvider.DIRECTML.value,
            "rocm": ONNXProvider.ROCM.value,
            "tensorrt": ONNXProvider.TENSORRT.value,
        }
        provider = provider_names.get(preferred.lower())
        if provider is None:
            self.logger.warning("Unknown ONNX execution provider: %s", preferred)
            return False
        try:
            import onnxruntime
            return provider in onnxruntime.get_available_providers()
        except ImportError:
            return False

    def select_best_backend(self) -> tuple[str, str]:
        """Choose the fastest verified backend, in cross-platform priority order.

        The returned pair is ``(device, onnx_provider)`` and can be stored in
        :class:`TranscriptionConfig`.  Users may still override either value.
        """
        if self._cuda_available:
            return "cuda", "cuda"
        if self.validate_onnx_provider("dml"):
            return "onnx", "dml"
        if self._rocm_available:
            return "rocm", "rocm"
        if self.validate_onnx_provider("cuda"):
            return "onnx", "cuda"
        if self.validate_onnx_provider("rocm"):
            return "onnx", "rocm"
        if self.validate_onnx_provider("cpu"):
            return "onnx", "cpu"
        return "cpu", "cpu"

    # Fastest-first preference used when a requested provider is unavailable.
    _PROVIDER_PREFERENCE = ["dml", "cuda", "rocm", "tensorrt", "cpu"]

    _PROVIDER_IDS = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "dml": "DmlExecutionProvider",
        "directml": "DmlExecutionProvider",
        "rocm": "ROCMExecutionProvider",
        "tensorrt": "TensorrtExecutionProvider",
    }

    def available_onnx_providers(self) -> list[str]:
        """Short ids ("dml", "cuda", ...) of installed ONNX Runtime providers."""
        try:
            import onnxruntime
            available = set(onnxruntime.get_available_providers())
        except ImportError:
            return []
        return [
            short for short in self._PROVIDER_PREFERENCE
            if self._PROVIDER_IDS[short] in available
        ]

    def best_onnx_provider(self, preferred: Optional[str] = None) -> Optional[str]:
        """The requested provider if installed, else the fastest installed one."""
        available = self.available_onnx_providers()
        if not available:
            return None
        if preferred:
            preferred = preferred.lower()
            if preferred in {"directml"}:
                preferred = "dml"
            if preferred in available:
                return preferred
        return available[0]

    def torch_gpu_available(self) -> bool:
        """Whether PyTorch can run models on a GPU (CUDA or ROCm/HIP build)."""
        try:
            import torch
            return bool(torch.cuda.is_available())
        except (ImportError, RuntimeError):
            return False

    def resolve_backend(
        self, device: str = "auto", provider: str = "auto"
    ) -> tuple[str, str, str]:
        """Resolve any requested (device, provider) to what this machine runs.

        Every combination the GUI or CLI can express is mapped to a working
        configuration -- nothing the user selects may abort the extraction.

        Returns ``(transcription_device, onnx_provider, torch_device)``:

        - ``transcription_device``: backend for Whisper -- "onnx", "cuda" or
          "cpu".  faster-whisper (CTranslate2) has no ROCm/DirectML backend,
          so on AMD hardware GPU transcription always goes through ONNX
          Runtime.
        - ``onnx_provider``: validated ONNX Runtime provider short id.  Note
          that ONNX Runtime removed the ROCm provider (and never shipped it on
          Windows); AMD GPUs use DirectML there.
        - ``torch_device``: "cuda" or "cpu" -- for the PyTorch models
          (pyannote diarization, speechbrain embeddings).  A ROCm build of
          PyTorch exposes the GPU through the CUDA API.
        """
        device = (device or "auto").lower()
        provider = (provider or "auto").lower()

        # PyTorch models run on the GPU whenever torch has one, unless the
        # user explicitly forces CPU.
        torch_gpu = self.torch_gpu_available()
        torch_device = "cpu" if device == "cpu" else ("cuda" if torch_gpu else "cpu")

        if device == "auto":
            device, best = self.select_best_backend()
            if provider == "auto":
                provider = best

        if device == "cuda" and not self._cuda_available:
            # No NVIDIA CUDA.  A ROCm torch build also answers to "cuda", so
            # route AMD hardware through the rocm resolution below.
            if torch_gpu:
                self.logger.info(
                    "Device 'cuda' requested on AMD hardware; using the ROCm path"
                )
                device = "rocm"
            else:
                fallback = self.best_onnx_provider(provider)
                self.logger.warning(
                    "Device 'cuda' requested but CUDA is unavailable; using %s",
                    f"ONNX Runtime ({fallback})" if fallback else "CPU",
                )
                device = "onnx" if fallback else "cpu"
                provider = fallback or "cpu"

        if device == "rocm":
            # ROCm accelerates the PyTorch models via torch's HIP/CUDA API.
            # Whisper transcription cannot use ROCm directly: CTranslate2 has
            # no HIP backend and ONNX Runtime dropped its ROCm provider, so
            # the GPU path for transcription is ONNX Runtime (DirectML on
            # Windows).
            if not torch_gpu:
                self.logger.warning(
                    "Device 'rocm' requested but this PyTorch build has no GPU "
                    "support; PyTorch models will run on CPU"
                )
            fallback = self.best_onnx_provider(
                None if provider in {"auto", "rocm"} else provider
            )
            if fallback:
                self.logger.info(
                    "ROCm: PyTorch models on %s; Whisper via ONNX Runtime (%s)",
                    torch_device, fallback,
                )
                device, provider = "onnx", fallback
            else:
                device, provider = "cpu", "cpu"

        if device == "onnx":
            best = self.best_onnx_provider(None if provider == "auto" else provider)
            if best is None:
                self.logger.warning(
                    "ONNX Runtime is not installed; transcription falls back to CPU"
                )
                device, provider = "cpu", "cpu"
            else:
                if provider not in {"auto", best}:
                    self.logger.warning(
                        "ONNX provider '%s' is unavailable on this machine "
                        "(available: %s); using '%s'",
                        provider, ", ".join(self.available_onnx_providers()), best,
                    )
                provider = best

        if device == "cpu":
            provider = "cpu"

        self.logger.info(
            "Backend resolved: transcription=%s (provider=%s), torch=%s",
            device, provider, torch_device,
        )
        return device, provider, torch_device
    
    def get_available_devices(self) -> List[DeviceType]:
        """
        Get list of available device types.
        
        Returns:
            List of available DeviceType options
        """
        devices = [DeviceType.CPU]
        
        if self._cuda_available:
            devices.append(DeviceType.CUDA)
        
        if self._rocm_available:
            devices.append(DeviceType.ROCM)
        
        if self._onnx_available:
            devices.append(DeviceType.ONNX)
        
        return devices
    
    def validate_device(self, device: str) -> bool:
        """
        Validate if requested device is available.
        
        Args:
            device: Device type string
            
        Returns:
            True if device is available
        """
        try:
            device_type = DeviceType(device)
        except ValueError:
            self.logger.warning(f"Unknown device type: {device}")
            return False
        
        if device_type == DeviceType.CPU:
            return True
        elif device_type == DeviceType.CUDA:
            return self._cuda_available
        elif device_type == DeviceType.ROCM:
            return self._rocm_available
        elif device_type == DeviceType.ONNX:
            return self._onnx_available
        
        return False
    
    def get_onnx_providers(self, preferred: Optional[str] = None) -> List[str]:
        """
        Get ONNX execution providers in order of preference.
        
        Args:
            preferred: Preferred provider (cuda, rocm, cpu)
            
        Returns:
            List of provider names in preference order
        """
        try:
            import onnxruntime
            available = onnxruntime.get_available_providers()
        except ImportError:
            self.logger.error("ONNX Runtime not installed")
            return ["CPUExecutionProvider"]
        
        if not available:
            return ["CPUExecutionProvider"]
        
        # Prioritize based on preference
        priority_order = []
        
        if preferred == "cuda":
            priority_order = [
                "CUDAExecutionProvider",
                "CPUExecutionProvider"
            ]
        elif preferred == "rocm":
            priority_order = [
                "ROCMExecutionProvider",
                "CPUExecutionProvider"
            ]
        elif preferred == "tensorrt":
            priority_order = [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider"
            ]
        elif preferred in {"dml", "directml"}:
            priority_order = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            # Default: use what's available
            priority_order = available
        
        # Return available providers in priority order
        result = []
        for provider in priority_order:
            if provider in available:
                result.append(provider)
        
        return result if result else ["CPUExecutionProvider"]
    
    def get_rocm_device_info(self) -> Optional[dict]:
        """
        Get AMD ROCm device information.
        
        Returns:
            Dictionary with device info or None if ROCm not available
        """
        if not self._rocm_available:
            return None
        
        try:
            result = subprocess.run(
                ["rocm-smi", "--json"],
                capture_output=True,
                text=True,
                check=True
            )
            return json.loads(result.stdout)
        except (subprocess.CalledProcessError, FileNotFoundError, json.JSONDecodeError):
            return None
    
    def get_device_memory(self, device_type: str) -> Optional[dict]:
        """
        Get GPU device memory information.
        
        Args:
            device_type: Device type (cuda, rocm)
            
        Returns:
            Dictionary with memory info or None
        """
        if device_type == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    return None
                
                device_count = torch.cuda.device_count()
                memory_info = {}
                
                for i in range(device_count):
                    total = torch.cuda.get_device_properties(i).total_memory / 1e9
                    allocated = torch.cuda.memory_allocated(i) / 1e9
                    reserved = torch.cuda.memory_reserved(i) / 1e9
                    
                    memory_info[f"device_{i}"] = {
                        "total_gb": total,
                        "allocated_gb": allocated,
                        "reserved_gb": reserved,
                        "free_gb": total - allocated
                    }
                
                return memory_info
            except (ImportError, RuntimeError):
                return None
        
        elif device_type == "rocm":
            try:
                result = subprocess.run(
                    ["rocm-smi"],
                    capture_output=True,
                    text=True,
                    check=True
                )
                
                # Parse rocm-smi output (simple parsing)
                memory_info = {}
                return memory_info
            except (subprocess.CalledProcessError, FileNotFoundError):
                return None
        
        return None
    
    def recommend_device(self, model_size: str = "base") -> str:
        """
        Recommend best device based on available hardware and model size.
        
        Args:
            model_size: Model size (tiny, base, small, medium, large)
            
        Returns:
            Recommended device type
        """
        # Memory requirements (approximate GB)
        memory_requirements = {
            "tiny": 0.5,
            "base": 1.0,
            "small": 2.0,
            "medium": 3.0,
            "large": 5.0
        }
        
        required_memory = memory_requirements.get(model_size, 2.0)
        
        # Check CUDA
        if self._cuda_available:
            try:
                import torch
                available_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                if available_memory >= required_memory:
                    return "cuda"
            except (ImportError, RuntimeError):
                pass
        
        # Check ROCm
        if self._rocm_available:
            return "rocm"
        
        # Check ONNX (usually faster on CPU than PyTorch)
        if self._onnx_available and model_size in ["tiny", "base"]:
            return "onnx"
        
        # Fallback to CPU
        return "cpu"
    
    def get_device_summary(self) -> str:
        """
        Get summary of available devices.
        
        Returns:
            Formatted summary string
        """
        available = self.get_available_devices()
        summary = "Available devices:\n"
        
        for device in available:
            symbol = "[OK]"
            summary += f"  {symbol} {device.value}\n"
        
        # Add device memory info
        for device_type in ["cuda", "rocm"]:
            memory_info = self.get_device_memory(device_type)
            if memory_info:
                summary += f"\n{device_type.upper()} Memory:\n"
                for device, info in memory_info.items():
                    summary += f"  {device}: {info['total_gb']:.1f}GB total, {info['free_gb']:.1f}GB free\n"
        
        return summary


class TranscriberDevice:
    """Device-aware transcriber wrapper."""
    
    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        use_onnx: bool = False,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize transcriber device handler.
        
        Args:
            model_size: Model size
            device: Device type (cpu, cuda, rocm, onnx)
            use_onnx: Force ONNX usage
            logger: Logger instance
        """
        self.model_size = model_size
        self.device = device
        self.use_onnx = use_onnx
        self.logger = logger or logging.getLogger("character_extractor.device.transcriber")
        
        self.manager = DeviceManager(logger)
        
        # Validate and adjust device if needed
        if not self.manager.validate_device(device):
            self.logger.warning(f"Device {device} not available, falling back to CPU")
            self.device = "cpu"
    
    def get_model_args(self) -> dict:
        """
        Get model initialization arguments based on device type.
        
        Returns:
            Dictionary of arguments for model initialization
        """
        if self.device == "cuda":
            return {
                "device": "cuda",
                "compute_type": "float16"  # Use float16 for CUDA for speed
            }
        
        elif self.device == "rocm":
            return {
                "device": "cuda",  # ROCm uses CUDA API compatibility
                "compute_type": "float16"
            }
        
        elif self.device == "onnx":
            return {
                "device": "cpu",
                "compute_type": "int8"
            }
        
        else:  # CPU
            return {
                "device": "cpu",
                "compute_type": "int8"
            }


class DiarizationDevice:
    """Device-aware diarization wrapper."""
    
    def __init__(
        self,
        device: str = "cpu",
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize diarization device handler.
        
        Args:
            device: Device type (cpu, cuda, rocm, onnx)
            logger: Logger instance
        """
        self.device = device
        self.logger = logger or logging.getLogger("character_extractor.device.diarization")
        
        self.manager = DeviceManager(logger)
        
        if not self.manager.validate_device(device):
            self.logger.warning(f"Device {device} not available, falling back to CPU")
            self.device = "cpu"
    
    def get_device_for_pyannote(self) -> str:
        """
        Get device string for pyannote.audio.
        
        Returns:
            Device string compatible with pyannote
        """
        if self.device == "cuda":
            return "cuda:0"
        elif self.device == "rocm":
            return "cuda:0"  # ROCm uses CUDA API
        else:
            return "cpu"


def print_device_info(logger: Optional[logging.Logger] = None) -> None:
    """
    Print detailed device information.
    
    Args:
        logger: Logger instance
    """
    manager = DeviceManager(logger)
    logger = logger or logging.getLogger("character_extractor.device")
    
    logger.info("=" * 70)
    logger.info("Device Information")
    logger.info("=" * 70)
    logger.info(manager.get_device_summary())
    logger.info("=" * 70)
