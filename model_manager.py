"""Resumable model cache management with persistent SHA256 verification."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from bootstrap import PROJECT_ROOT, sha256_file


DEFAULT_MODEL_DIR = Path(os.environ.get("CHARACTER_EXTRACTOR_MODEL_DIR", PROJECT_ROOT / "models"))
MANIFEST_NAME = "model-manifest.json"


class ModelManager:
    """Download once, cache locally, and verify the files before reuse."""

    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = Path(model_dir or DEFAULT_MODEL_DIR)
        self.manifest_path = self.model_dir / MANIFEST_NAME

    def _load_manifest(self) -> dict:
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write_manifest(self, manifest: dict) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.manifest_path)

    def verify(self) -> bool:
        manifest = self._load_manifest()
        return bool(manifest) and all(
            (path := self.model_dir / relative).is_file() and sha256_file(path) == expected
            for relative, expected in manifest.items()
        )

    def record_hashes(self) -> None:
        files = [path for path in self.model_dir.rglob("*") if path.is_file() and path.name != MANIFEST_NAME]
        self._write_manifest({str(path.relative_to(self.model_dir)): sha256_file(path) for path in files})

    def ensure_whisper(self, model_size: str, report: Callable[[str], None]) -> None:
        if self.verify():
            report("AI model cache verified (SHA256)")
            return
        report(f"Downloading/verifying Whisper {model_size} model (resumes supported by Hugging Face cache)")
        result: dict[str, Exception] = {}

        def download() -> None:
            try:
                from faster_whisper import WhisperModel
                # Faster-Whisper/Hugging Face maintains partial downloads and
                # resumes them on the next invocation after an interruption.
                WhisperModel(model_size, device="cpu", compute_type="int8", download_root=str(self.model_dir))
            except Exception as exc:  # Re-raise on the launcher/UI thread.
                result["error"] = exc

        worker = threading.Thread(target=download, daemon=True)
        worker.start()
        started = time.monotonic()
        while worker.is_alive():
            worker.join(timeout=0.15)
            pulse = getattr(report, "pulse", None)
            if pulse:
                pulse(time.monotonic() - started)
        if error := result.get("error"):
            raise error
        self.record_hashes()
        if not self.verify():
            raise RuntimeError("Downloaded model failed SHA256 verification")
        report("AI model download and SHA256 verification complete")
