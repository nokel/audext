"""First-run launcher for Character Dialogue Extractor.

Run ``python launch.py``. The launcher creates and owns ``.venv``; no manual
pip invocation is required.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import venv
from pathlib import Path

from bootstrap import (PROJECT_ROOT, create_project_directories, ensure_ffmpeg,
                       install_onnx_runtime, install_requirements, log_hardware,
                       verify_gui_launch, venv_python)


class SetupProgress:
    """Live setup window with activity, elapsed time, and scrollable output."""

    def __init__(self):
        self.window = self.label = self.bar = self.log = self.elapsed = None
        self.started = time.monotonic()
        self.current_activity = "Preparing setup..."
        try:
            import tkinter as tk
            from tkinter import ttk
            self.window = tk.Tk()
            self.window.title("Character Extractor Setup")
            self.window.geometry("760x520")
            self.window.minsize(620, 320)
            self.label = tk.Label(self.window, text=self.current_activity, anchor="w", justify="left", wraplength=720)
            self.label.pack(fill="x", padx=16, pady=(18, 8))
            self.bar = ttk.Progressbar(self.window, mode="indeterminate")
            self.bar.pack(fill="x", padx=16)
            self.elapsed = tk.Label(self.window, text="Elapsed: 0:00", anchor="w")
            self.elapsed.pack(fill="x", padx=16, pady=(6, 4))
            self.log = tk.Text(self.window, height=20, state="disabled", wrap="word")
            self.log.pack(fill="both", expand=True, padx=16, pady=(0, 16))
            self.bar.start(12)
            self.window.update()
        except Exception:
            pass

    def __call__(self, message: str) -> None:
        self.report(message)

    def report(self, message: str) -> None:
        print(message, flush=True)
        if self.window:
            if message.startswith("$") or message.startswith(("Checking", "Installing", "Downloading", "Setup ", "uv could")):
                self.current_activity = message
            self.label.configure(text=self.current_activity)
            self.log.configure(state="normal")
            self.log.insert("end", message + "\n")
            if int(self.log.index("end-1c").split(".")[0]) > 800:
                self.log.delete("1.0", "101.0")
            self.log.see("end")
            self.log.configure(state="disabled")
            self.pulse(time.monotonic() - self.started)

    def pulse(self, elapsed: float) -> None:
        if self.window:
            minutes, seconds = divmod(int(elapsed), 60)
            self.elapsed.configure(text=f"Elapsed: {minutes}:{seconds:02d} -- working; downloads may pause between updates.")
            self.window.update()

    def close(self) -> None:
        if self.window:
            self.window.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap and launch Character Dialogue Extractor")
    parser.add_argument("--update", action="store_true", help="Upgrade installed Python packages")
    parser.add_argument("--model-dir", type=Path, help="Override the default models/ cache directory")
    parser.add_argument("--no-model-download", action="store_true", help="Skip the initial Whisper model download")
    parser.add_argument("--_in-venv", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if sys.version_info < (3, 11):
        print("Python 3.11 or newer is required.", file=sys.stderr)
        return 1
    python = venv_python()
    if not args._in_venv:
        if not python.exists():
            print("Creating dedicated virtual environment...", flush=True)
            venv.EnvBuilder(with_pip=True).create(PROJECT_ROOT / ".venv")
        command = [str(python), str(Path(__file__).resolve()), "--_in-venv"]
        if args.update:
            command.append("--update")
        if args.model_dir:
            command.extend(["--model-dir", str(args.model_dir)])
        if args.no_model_download:
            command.append("--no-model-download")
        return subprocess.call(command, cwd=PROJECT_ROOT)

    progress = SetupProgress()
    try:
        model_dir = args.model_dir or Path(os.environ.get("CHARACTER_EXTRACTOR_MODEL_DIR", PROJECT_ROOT / "models"))
        os.environ["CHARACTER_EXTRACTOR_MODEL_DIR"] = str(model_dir)
        create_project_directories(model_dir)
        progress.report("Checking hardware...")
        hardware = log_hardware(progress)
        progress.report("Installing or verifying Python packages...")
        install_requirements(python, progress, args.update)
        install_onnx_runtime(python, hardware, progress)
        progress.report("Checking FFmpeg...")
        ensure_ffmpeg(progress)
        verify_gui_launch(python, progress)
        if not args.no_model_download:
            progress.report("Checking AI model cache...")
            from model_manager import ModelManager
            ModelManager(model_dir).ensure_whisper("base", progress)
        progress.report("Setup complete. Launching application...")
    except Exception as exc:
        progress.report(f"Setup failed: {exc}")
        return 1
    finally:
        progress.close()
    return subprocess.call([str(python), str(PROJECT_ROOT / "gui.py")], cwd=PROJECT_ROOT, env=os.environ.copy())


if __name__ == "__main__":
    raise SystemExit(main())
