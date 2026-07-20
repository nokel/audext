"""Setup script for character dialogue extractor."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="character-dialogue-extractor",
    version="1.0.0",
    description="Extract character dialogue from video files using AI",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="GitHub Copilot",
    url="https://github.com/yourusername/character-dialogue-extractor",
    license="MIT",
    python_requires=">=3.11",
    packages=find_packages(),
    install_requires=[
        "faster-whisper>=0.10.0",
        "moviepy>=1.0.3",
        "ffmpeg-python>=0.2.1",
        "librosa>=0.10.0",
        "soundfile>=0.12.1",
        "pyannote.audio>=3.0.0",
        "speechbrain>=1.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "PySide6>=6.6.0",
        "pandas>=2.0.0",
        "tqdm>=4.66.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "gpu": ["torch>=2.0.0"],
        # Select the matching ONNX Runtime package separately: onnxruntime,
        # onnxruntime-gpu, or onnxruntime-rocm. They cannot coexist.
        "onnx": ["optimum>=1.20.0", "transformers>=4.38.0"],
        "face": ["insightface>=0.7.3", "opencv-python>=4.8.0"],
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "mypy>=1.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "character-extractor=main:main",
            "character-extractor-gui=gui:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: End Users/Desktop",
        "Topic :: Multimedia :: Sound/Audio",
        "Topic :: Multimedia :: Video",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
)
