"""Standard-library bootstrap helpers used by :mod:`launch`.

This module deliberately has no third-party imports: it must run before the
application virtual environment has been populated.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty, Queue
from typing import Callable, Mapping, Optional


PROJECT_ROOT = Path(__file__).resolve().parent
VENV_DIR = PROJECT_ROOT / ".venv"
STATE_DIR = PROJECT_ROOT / ".bootstrap"
STATE_FILE = STATE_DIR / "state.json"


@dataclass
class HardwareInfo:
    cpu_model: str
    cpu_cores: int
    ram_gb: Optional[float]
    gpu_vendor: str = "Unknown"
    gpu_model: str = "Not detected"
    vram_gb: Optional[float] = None


def venv_python() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(STATE_FILE)


def run(
    command: list[str], report: Callable[[str], None], check: bool = True,
    env: Optional[Mapping[str, str]] = None,
) -> subprocess.CompletedProcess:
    """Run a command while streaming output and keeping a progress UI alive."""
    report("$ " + " ".join(command))
    process = subprocess.Popen(command, cwd=PROJECT_ROOT, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, bufsize=1, errors="replace", env=env)
    output: Queue[Optional[str]] = Queue()

    def read_output() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            output.put(line.rstrip())
        output.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    lines: list[str] = []
    started = time.monotonic()
    while True:
        try:
            line = output.get(timeout=0.15)
        except Empty:
            pulse = getattr(report, "pulse", None)
            if pulse:
                pulse(time.monotonic() - started)
            continue
        if line is None:
            break
        lines.append(line)
        if line:
            report(line)
    result = subprocess.CompletedProcess(command, process.wait(), "\n".join(lines))
    if check and result.returncode:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(command)}")
    return result


def create_project_directories(model_dir: Path) -> None:
    for directory in (model_dir, PROJECT_ROOT / "output", PROJECT_ROOT / "temp", PROJECT_ROOT / "logs", STATE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def install_requirements(python: Path, report: Callable[[str], None], update: bool = False) -> None:
    """Install dependencies with uv when available, otherwise pip.

    Pip is idempotent and only downloads packages that are absent or do not
    satisfy ``requirements.txt``.  This makes restarting after an interruption
    naturally resume from the first unfinished package.
    """
    requirements = PROJECT_ROOT / "requirements.txt"
    run([str(python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], report)
    uv = shutil.which("uv")
    if uv:
        command = [uv, "pip", "install", "--python", str(python), "-r", str(requirements)]
        if update:
            command.append("--upgrade")
        result = run(command, report, check=False)
        if result.returncode:
            # uv is preferred for speed, but pip has broader support for
            # platform-specific and VCS packages. A failed uv resolution must
            # not make setup unusable when pip can complete it.
            report("uv could not resolve the dependencies; retrying with pip...")
            command = [str(python), "-m", "pip", "install", "-r", str(requirements)]
            if update:
                command.append("--upgrade")
            run(command, report)
    else:
        command = [str(python), "-m", "pip", "install", "-r", str(requirements)]
        if update:
            command.append("--upgrade")
        run(command, report)
    run([str(python), "-m", "pip", "check"], report)


def install_onnx_runtime(python: Path, hardware: HardwareInfo, report: Callable[[str], None]) -> None:
    """Install exactly one ONNX Runtime flavour appropriate for this machine."""
    package = "onnxruntime"
    if hardware.gpu_vendor == "NVIDIA":
        package = "onnxruntime-gpu"
    elif hardware.gpu_vendor == "AMD" and sys.platform == "win32":
        package = "onnxruntime-directml"
    elif hardware.gpu_vendor == "AMD" and sys.platform.startswith("linux") and shutil.which("rocm-smi"):
        package = "onnxruntime-rocm"
    report(f"Installing ONNX Runtime backend: {package}")
    result = run([str(python), "-m", "pip", "install", "--upgrade", package], report, check=False)
    if result.returncode and package != "onnxruntime":
        report(f"{package} is unavailable for this platform; falling back to CPU ONNX Runtime")
        run([str(python), "-m", "pip", "install", "--upgrade", "onnxruntime"], report)


def verify_gui_launch(python: Path, report: Callable[[str], None]) -> None:
    """Construct the main window without showing it to catch Qt API errors."""
    report("Verifying that the application window can start...")
    environment = os.environ.copy()
    # The offscreen backend allows this check in Linux CI/headless sessions;
    # Qt ignores it when the platform does not provide that plugin.
    if sys.platform.startswith("linux") and not environment.get("DISPLAY"):
        environment["QT_QPA_PLATFORM"] = "offscreen"
    script = (
        "from PySide6.QtWidgets import QApplication; "
        "from gui import CharacterExtractorGUI; "
        "app = QApplication([]); window = CharacterExtractorGUI(); window.close()"
    )
    run([str(python), "-c", script], report, env=environment)


def _command_output(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""


def detect_hardware() -> HardwareInfo:
    cpu = platform.processor() or platform.machine() or "Unknown CPU"
    cores = os.cpu_count() or 1
    ram_gb: Optional[float] = None
    if sys.platform.startswith("linux"):
        try:
            memory_kb = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                 if line.startswith("MemTotal:")))
            ram_gb = round(memory_kb / 1024 / 1024, 1)
            cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("model name")), cpu)
        except (OSError, StopIteration, ValueError):
            pass
    elif sys.platform == "win32":
        output = _command_output(["wmic", "cpu", "get", "Name", "/value"])
        cpu = output.partition("=")[2].strip() or cpu
        memory = _command_output(["wmic", "computersystem", "get", "TotalPhysicalMemory", "/value"])
        try:
            ram_gb = round(int(memory.partition("=")[2].strip()) / 1024**3, 1)
        except ValueError:
            pass

        video = _command_output(["wmic", "path", "win32_VideoController", "get", "Name", "/value"])
        gpu_name = next((line.partition("=")[2].strip() for line in video.splitlines()
                         if line.startswith("Name=") and line.partition("=")[2].strip()), "")
        if gpu_name:
            vendor = "AMD" if "amd" in gpu_name.lower() or "radeon" in gpu_name.lower() else "NVIDIA" if "nvidia" in gpu_name.lower() else "Unknown"
            return HardwareInfo(cpu, cores, ram_gb, vendor, gpu_name)

    nvidia = _command_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if nvidia:
        name, _, memory = nvidia.splitlines()[0].partition(",")
        try:
            return HardwareInfo(cpu, cores, ram_gb, "NVIDIA", name.strip(), round(float(memory) / 1024, 1))
        except ValueError:
            return HardwareInfo(cpu, cores, ram_gb, "NVIDIA", name.strip())
    rocm = _command_output(["rocm-smi", "--showproductname"])
    if rocm:
        return HardwareInfo(cpu, cores, ram_gb, "AMD", rocm.strip().splitlines()[-1])
    return HardwareInfo(cpu, cores, ram_gb)


def log_hardware(report: Callable[[str], None]) -> HardwareInfo:
    info = detect_hardware()
    report("Hardware: " + json.dumps(asdict(info), sort_keys=True))
    return info


def ensure_ffmpeg(report: Callable[[str], None]) -> None:
    """Find FFmpeg or install it through the platform package manager."""
    bundled = PROJECT_ROOT / "tools" / "ffmpeg" / "bin"
    if (bundled / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")).exists():
        os.environ["PATH"] = str(bundled) + os.pathsep + os.environ.get("PATH", "")
        return
    if shutil.which("ffmpeg"):
        report("FFmpeg found on PATH")
        return
    if sys.platform == "win32" and shutil.which("winget"):
        run(["winget", "install", "--id", "Gyan.FFmpeg", "--exact", "--silent",
             "--accept-package-agreements", "--accept-source-agreements"], report)
    elif sys.platform.startswith("linux"):
        manager = next((name for name in ("apt-get", "dnf", "pacman") if shutil.which(name)), None)
        if manager:
            command = {"apt-get": ["sudo", "apt-get", "install", "-y", "ffmpeg"],
                       "dnf": ["sudo", "dnf", "install", "-y", "ffmpeg"],
                       "pacman": ["sudo", "pacman", "-S", "--noconfirm", "ffmpeg"]}[manager]
            run(command, report)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg could not be installed automatically. Install it or add it to PATH, then restart.")
