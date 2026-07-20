# A Character Dialogue Extractor to train chatterbox ebook characters

A Python application to extract and isolate dialogue from a specific character in video files. This tool uses AI models for transcription, speaker diarization, voice matching, and audio processing.

## Features

### Core Functionality
- **Audio Extraction**: Extract audio from video files (MP4, MKV, AVI, etc.)
- **Transcription**: High-accuracy speech-to-text using Faster-Whisper
- **Speaker Diarization**: Automatic speaker identification and segmentation using pyannote.audio
- **Voice Matching**: Identify target character using reference audio with SpeechBrain embeddings
- **Subtitle Alignment**: Optional subtitle parsing and time alignment (SRT, ASS formats)
- **Audio Export**: Extract individual MP3/WAV clips for each spoken line
- **Batch Processing**: Create multiple clips with customizable quality and padding

### Output Formats
- **Transcripts**: TXT, JSON, CSV with timestamps and confidence scores
- **Audio Clips**: Individual MP3/WAV files for each dialogue line
- **Combined Audio**: Optional concatenated MP3 with all dialogue
- **Index File**: CSV with metadata (duration, confidence, etc.)

### User Interfaces
- **CLI**: Full-featured command-line interface with comprehensive options
- **GUI**: Desktop application using PySide6 with file browsers and real-time logging

## Requirements

- **Python 3.11+**
- **FFmpeg**: For audio/video processing

### Python Dependencies

See `requirements.txt` for complete list:

- `faster-whisper` - Speech-to-text transcription
- `pyannote.audio` - Speaker diarization
- `speechbrain` - Voice embeddings and speaker verification
- `librosa` - Audio processing
- `soundfile` - Audio I/O
- `ffmpeg-python` - FFmpeg wrapper
- `moviepy` - Video processing
- `PySide6` - GUI framework
- `pandas`, `numpy`, `scipy` - Data processing
- `tqdm` - Progress bars

## Installation

### 1. Clone or download the repository

```bash
git clone <repository-url>
cd character_extractor
```

### 2. Install FFmpeg

**Windows (using Chocolatey)**:
```bash
choco install ffmpeg
```

**Windows (manual)**:
Download from https://ffmpeg.org/download.html and add to PATH

**macOS (using Homebrew)**:
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian)**:
```bash
sudo apt-get install ffmpeg
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Whisper model (optional)

The first run will automatically download the model. Models are cached for future use:

```bash
python -c "from faster_whisper import WhisperModel; WhisperModel('base')"
```

### 5. GPU Setup (Optional)

For optimal performance, setup GPU support:

**NVIDIA CUDA:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
python main.py --video video.mp4 --reference voice.wav --output results/ --device cuda
```

**AMD ROCm (MAX+ Chips):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm5.7
python main.py --video video.mp4 --reference voice.wav --output results/ --device rocm
```

ROCm is used through PyTorch's HIP-compatible `cuda` device interface. This
accelerates diarization and any PyTorch-backed stages. Ensure your installed
Faster-Whisper/CTranslate2 build supports your ROCm environment; if it does
not, use the ONNX path below for transcription.

**ONNX Runtime:**
```bash
# CPU
pip install '.[onnx]' onnxruntime

# AMD ROCm (install this instead of the CPU ONNX Runtime package)
pip install '.[onnx]' onnxruntime-rocm
python main.py --video video.mp4 --reference voice.wav --output results/ \
    --device onnx --onnx-provider rocm
```

`--device onnx` runs Whisper through ONNX Runtime (it does not merely change a
flag on Faster-Whisper). ONNX models are exported/downloaded on first use.
Run `python main.py --device-info` to confirm the provider is present.

See [GPU_SETUP.md](GPU_SETUP.md) for detailed setup instructions.

## Usage

### First-run launcher

Run the application with no manual environment setup:

```bash
python launch.py
```

The launcher checks Python 3.11+, creates `.venv`, installs dependencies,
selects an ONNX backend for detected hardware, installs/checks FFmpeg, and
downloads and SHA256-verifies the default Whisper model before opening the
GUI. Interrupted package and model downloads resume on the next launch.

Use `python launch.py --model-dir C:\models` (or a Linux path) to keep the
model cache outside the project, and `python launch.py --update` to upgrade
packages.

### Command-Line Interface

**Basic usage with reference audio**:

```bash
python main.py \
    --video episode01.mkv \
    --reference character_voice.wav \
    --output results/
```

**With all options**:

```bash
python main.py \
    --video episode01.mkv \
    --reference character_voice.wav \
    --subtitles episode01.srt \
    --output results/ \
    --model-size medium \
    --language en \
    --export-format mp3 \
    --mp3-bitrate 256 \
    --audio-padding 0.5 \
    --device cuda
```

**Using manual speaker ID (if known)**:

```bash
python main.py \
    --video episode01.mkv \
    --speaker speaker_0 \
    --output results/
```

### Command-Line Options

#### Required Arguments
- `--video PATH` - Path to video file (MP4, MKV, AVI, etc.)
- `--output PATH` - Output directory

#### Speaker Identification (choose one)
- `--reference PATH` - Reference audio of target character (30-120 seconds)
- `--speaker ID` - Manual speaker ID (e.g., 'speaker_0')

#### Optional Arguments
- `--subtitles PATH` - Subtitle file (.srt or .ass) for alignment
- `--language CODE` - Language code (e.g., 'en', 'ja'). Auto-detect if not specified
- `--model-size {tiny,base,small,medium,large}` - Whisper model size (default: base)
- `--device {cpu,cuda,rocm,onnx}` - Processing device (default: cpu). See GPU_SETUP.md for setup
- `--compute-type {int8,int16,float16,float32}` - Compute type for Whisper (default: int8)
- `--use-onnx` - Use ONNX Runtime for faster inference
- `--onnx-provider {cpu,cuda,rocm,tensorrt}` - ONNX execution provider (default: cpu)
- `--export-format {mp3,wav}` - Audio format (default: mp3)
- `--mp3-bitrate {128,192,256,320}` - MP3 bitrate in kbps (default: 320)
- `--audio-padding SECONDS` - Padding before/after clips (default: 0.25)
- `--min-duration SECONDS` - Minimum clip duration (default: 0.3)
- `--no-combined-audio` - Don't create combined dialogue file
- `--device-info` - Show available devices and exit
- `--log-level {DEBUG,INFO,WARNING,ERROR}` - Logging level (default: INFO)

### Graphical User Interface

Launch the GUI application:

```bash
python gui.py
```

The GUI provides:
- File browsers for video, subtitles, reference audio, and output directory
- Settings tabs for transcription, audio export, and processing options
- Real-time progress monitoring
- Live log display
- Single-click extraction

## Processing Pipeline

### Step 1: Audio Extraction
- Extracts audio from video using FFmpeg
- Preserves original quality
- Output: WAV file

### Step 2: Transcription
- Transcribes audio using Faster-Whisper
- Generates word-level and segment-level timestamps
- Produces JSON transcript with confidence scores
- Supports language auto-detection

### Step 3: Speaker Diarization
- Identifies speaker boundaries and segments using pyannote.audio
- Automatically detects number of speakers
- Groups speech by speaker
- Output: Speaker ID, start/end times

### Step 4: Speaker Identification
- Extracts voice embeddings from reference audio
- Compares with each diarized speaker
- Calculates confidence scores using cosine similarity
- Identifies best match

### Step 5: Dialogue Extraction
- Merges transcription with diarization
- Extracts only target speaker's dialogue
- Produces timestamped transcript

### Step 6: Results Export
- Exports transcript in multiple formats:
  - **TXT**: Plain text with timestamps
  - **JSON**: Structured data with metadata
  - **CSV**: Spreadsheet-compatible index
- Each entry includes: start time, end time, text, confidence, speaker ID

### Step 7: Audio Clip Creation
- Extracts individual audio clips for each dialogue line
- Customizable padding before/after each line
- Configurable quality (MP3 bitrate or WAV)
- Automatic filename sanitization
- Minimum duration filtering

### Step 8: Concatenation (Optional)
- Combines all clips into single audio file
- Inserts silence between lines
- Preserves original dialogue order

## Output Structure

```
output/
├── extraction.log              # Detailed log file
├── transcription.json          # Raw transcription data
├── dialogue.txt               # Plain text transcript
├── dialogue.json              # Structured transcript
├── dialogue_index.csv         # CSV index with metadata
├── character_dialogue_combined.mp3 # Combined audio (optional)
└── audio/
    ├── line_0001_dialogue_text.mp3
    ├── line_0002_dialogue_text.mp3
    ├── line_0003_dialogue_text.mp3
    └── ...
```

## Configuration

### JSON Configuration File

Save settings to a config file:

```bash
python main.py \
    --video video.mkv \
    --reference audio.wav \
    --output results/ \
    --save-config config.json
```

Load config for future runs:

```bash
python main.py \
    --video video.mkv \
    --reference audio.wav \
    --output results/ \
    --config config.json
```

Example `config.json`:

```json
{
  "audio": {
    "mp3_bitrate": 320,
    "export_format": "mp3",
    "audio_padding": 0.25,
    "min_duration": 0.3
  },
  "transcription": {
    "model_size": "base",
    "language": null,
    "device": "cuda",
    "compute_type": "int8"
  },
  "voice_match": {
    "confidence_threshold": 0.7
  }
}
```

## Performance Tips

### Optimize Speed

1. **Use smaller model for fast processing**:
   ```bash
   --model-size tiny
   ```

2. **Enable GPU acceleration** (if available):
   ```bash
   --device cuda
   ```

3. **Reduce audio quality** (if acceptable):
   ```bash
   --mp3-bitrate 128
   ```

### Optimize Quality

1. **Use larger model for accuracy**:
   ```bash
   --model-size large
   ```

2. **Use float32 compute type**:
   ```bash
   --compute-type float32
   ```

3. **Increase MP3 bitrate**:
   ```bash
   --mp3-bitrate 320
   ```

## Troubleshooting

### FFmpeg not found
**Error**: `FFmpeg not installed`
- Install FFmpeg and ensure it's in your PATH
- Verify: `ffmpeg -version`

### CUDA out of memory
**Error**: `CUDA out of memory`
- Use CPU instead: `--device cpu`
- Use smaller model: `--model-size small`
- Use lower compute type: `--compute-type int8`

### Reference audio too short
**Error**: `Failed to extract segment embedding`
- Provide reference audio at least 30 seconds long
- Use a clear sample with minimal background noise

### Poor speaker identification
**Issue**: Wrong speaker identified
- Provide longer reference audio (1-2 minutes)
- Ensure reference audio is clean and speaker-only
- Check confidence score in output

### Slow processing
**Issue**: Takes too long
- Use smaller model size
- Enable GPU acceleration
- Reduce audio quality settings

## Module Architecture

```
character_extractor/
├── config.py              # Configuration management
├── utils.py              # Utility functions (logging, file handling, etc.)
├── transcriber.py        # Audio extraction & transcription
├── diarization.py        # Speaker diarization
├── voice_match.py        # Voice embedding & speaker identification
├── subtitle_alignment.py # Subtitle parsing & alignment
├── audio_export.py       # Audio clip creation & export
├── extractor.py          # Main integration pipeline
├── main.py               # CLI interface
├── gui.py                # GUI interface
├── __init__.py           # Package initialization
└── requirements.txt      # Python dependencies
```

### Module Descriptions

- **config.py**: Dataclass-based configuration management with JSON serialization
- **utils.py**: Logging setup, file sanitization, timestamp parsing, directory creation
- **transcriber.py**: Faster-Whisper wrapper with word-level timestamps
- **diarization.py**: pyannote.audio wrapper for speaker segmentation
- **voice_match.py**: SpeechBrain embeddings for speaker identification
- **subtitle_alignment.py**: SRT/ASS parsing and alignment with transcription
- **audio_export.py**: FFmpeg-based clip creation and MP3 encoding
- **extractor.py**: Pipeline orchestration and result aggregation
- **main.py**: CLI with argparse
- **gui.py**: PySide6-based desktop application

## Examples

### Example 1: Basic Anime Episode

```bash
python main.py \
    --video episode_01.mkv \
    --reference tanjiro.wav \
    --output results/episode_01/
```

### Example 2: Movie with Subtitles and GPU

```bash
python main.py \
    --video movie.mp4 \
    --reference actor_sample.wav \
    --subtitles movie.srt \
    --output results/movie/ \
    --device cuda \
    --model-size large \
    --export-format mp3 \
    --mp3-bitrate 320
```

### Example 3: High-Quality Archive

```bash
python main.py \
    --video interview.mov \
    --reference speaker.wav \
    --output archive/ \
    --compute-type float32 \
    --mp3-bitrate 320 \
    --audio-padding 0.5
```

## Advanced Features

### Batch Processing Multiple Videos

Create a script to process multiple videos:

```python
from pathlib import Path
from config import ApplicationConfig
from extractor import CharacterDialogueExtractor
from utils import setup_logging

videos = [
    ("episode01.mkv", "episode01_results/"),
    ("episode02.mkv", "episode02_results/"),
    ("episode03.mkv", "episode03_results/"),
]

config = ApplicationConfig()
config.transcription.model_size = "large"
config.transcription.device = "cuda"

extractor = CharacterDialogueExtractor(config)

for video_path, output_dir in videos:
    results = extractor.process_video(
        Path(video_path),
        Path(output_dir),
        reference_audio=Path("character.wav")
    )
    print(f"Processed {video_path}: {results['status']}")
```

### Programmatic API

```python
from pathlib import Path
from extractor import CharacterDialogueExtractor

extractor = CharacterDialogueExtractor()

results = extractor.process_video(
    video_path=Path("video.mp4"),
    output_dir=Path("output/"),
    reference_audio=Path("reference.wav"),
    subtitle_path=Path("subs.srt")
)

print(f"Status: {results['status']}")
print(f"Dialogue lines found: {results['steps']['dialogue_extraction']['dialogue_count']}")
```

## Performance Benchmarks

Approximate processing times on typical hardware:

| Task | CPU (i7) | GPU (RTX 3070) |
|------|----------|----------------|
| Audio extraction | 5s | 5s |
| Transcription (1 hour, base model) | 120s | 20s |
| Diarization (1 hour) | 300s | 60s |
| Voice matching | 10s | 5s |
| Clip creation (100 clips) | 30s | 30s |
| **Total (1 hour video)** | **~8 min** | **~2 min** |

## License

MIT License

# Contributing Guide

Thank you for your interest in contributing to the Character Dialogue Extractor project!

## Development Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd character_extractor
```

### 2. Create a virtual environment

```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install development dependencies

```bash
pip install -r requirements.txt
pip install pytest pytest-cov black isort mypy
```

### 4. Install pre-commit hooks (optional)

```bash
pip install pre-commit
pre-commit install
```

## Code Style

### Type Hints

All functions must have complete type hints:

```python
def process_audio(
    audio_path: Path,
    sample_rate: int = 16000
) -> np.ndarray:
    """Process audio file."""
    ...
```

### Docstrings

Use Google-style docstrings:

```python
def extract_embedding(self, audio_path: Path) -> np.ndarray:
    """
    Extract voice embedding from audio file.
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        Voice embedding as numpy array
        
    Raises:
        RuntimeError: If embedding extraction fails
    """
    ...
```

### Code Formatting

Use Black for formatting:

```bash
black *.py
```

Use isort for import sorting:

```bash
isort *.py
```

### Type Checking

Run mypy to check types:

```bash
mypy *.py --ignore-missing-imports
```

## Testing

### Run tests

```bash
python test_extractor.py
```

### Run tests with coverage

```bash
pytest test_extractor.py --cov=. --cov-report=html
```

### Add new tests

Create tests for new functionality:

```python
class TestNewFeature(unittest.TestCase):
    """Tests for new feature."""
    
    def test_basic_functionality(self):
        """Test basic functionality."""
        # Arrange
        input_data = ...
        
        # Act
        result = function_under_test(input_data)
        
        # Assert
        self.assertEqual(result, expected)
```

## Architecture

### Module Responsibilities

- **config.py**: Configuration classes and defaults
- **utils.py**: Reusable utility functions (no business logic)
- **transcriber.py**: Audio extraction and Whisper integration
- **diarization.py**: Speaker diarization using pyannote
- **voice_match.py**: Voice embedding and speaker identification
- **subtitle_alignment.py**: Subtitle parsing and alignment
- **audio_export.py**: Audio clip creation and export
- **extractor.py**: Pipeline orchestration
- **main.py**: CLI interface
- **gui.py**: PySide6 GUI

### Adding New Features

1. **New audio codec support**:
   - Modify `audio_export.py`
   - Add codec options to `config.py`
   - Update tests in `test_extractor.py`

2. **New diarization model**:
   - Modify `diarization.py`
   - Add model options to `config.py`
   - Test with sample audio

3. **New export format**:
   - Modify `audio_export.py`
   - Update `ResultsExporter` class
   - Add format option to CLI

4. **GUI improvements**:
   - Modify `gui.py`
   - Ensure all new options have CLI equivalents
   - Test with PySide6

## Pull Request Process

1. **Fork and branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make changes**:
   - Follow code style guidelines
   - Add tests for new functionality
   - Update documentation

3. **Format code**:
   ```bash
   black *.py
   isort *.py
   mypy *.py --ignore-missing-imports
   ```

4. **Run tests**:
   ```bash
   python test_extractor.py
   ```

5. **Commit messages**:
   ```
   feat: Add new feature description
   
   - Detail what was added
   - Why it was needed
   - How it works
   ```

6. **Push and create PR**:
   ```bash
   git push origin feature/your-feature-name
   ```

## Reporting Issues

### Bug Report Template

```markdown
**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Run: `...`
2. With input: `...`
3. Expected: `...`
4. Actual: `...`

**Environment**
- OS: [e.g., Windows, macOS, Linux]
- Python version: [e.g., 3.11.0]
- Device: [e.g., CPU, CUDA]
- FFmpeg version: [if relevant]

**Logs**
Include relevant error messages or logs from extraction.log
```

### Feature Request Template

```markdown
**Is your feature request related to a problem?**
Describe the problem.

**Describe the solution you'd like**
How should this feature work?

**Describe alternatives you've considered**
Other possible solutions.

**Additional context**
Any other information.
```

## Performance Optimization

### Profiling

Use cProfile to identify bottlenecks:

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# Your code here

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative').print_stats(10)
```

### Memory Usage

Monitor memory with:

```python
import tracemalloc

tracemalloc.start()
# Your code here
current, peak = tracemalloc.get_traced_memory()
print(f"Current: {current / 10**6:.1f}MB")
print(f"Peak: {peak / 10**6:.1f}MB")
```

## Documentation

### Update README

- Add your feature to Features section
- Update usage examples if applicable
- Add new CLI options to the options table

### Code Comments

Use comments sparingly, only for:
- Complex algorithms
- Non-obvious design decisions
- Business logic explanations

Good:
```python
# Use FFT for faster convolution (O(n log n) vs O(n²))
spectrum = np.fft.fft(signal)
```

Bad:
```python
# Add 1 to counter
counter += 1
```

## Release Process

1. Update version in `__init__.py` and `setup.py`
2. Update CHANGELOG.md
3. Create git tag: `git tag v1.0.0`
4. Push tag: `git push origin v1.0.0`
5. Create GitHub release with notes
6. Build and publish to PyPI:
   ```bash
   python setup.py sdist bdist_wheel
   twine upload dist/*
   ```

## Code Review Checklist

When reviewing PRs, check:

- [ ] Code follows style guidelines (Black, isort)
- [ ] All functions have type hints
- [ ] Docstrings are complete
- [ ] Tests cover new functionality
- [ ] No breaking changes to public API
- [ ] Documentation is updated
- [ ] Performance is acceptable
- [ ] Error handling is appropriate
- [ ] Logging is present but not excessive
- [ ] Dependencies are minimal

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

Feel free to open an issue or discussion if you have questions about contributing.

Thank you for making this project better!


## Support

For issues, questions, or feature requests, please open an issue on GitHub.

## Acknowledgments

- [Faster-Whisper](https://github.com/guillaumekln/faster-whisper) - OpenAI's Whisper model
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) - Speaker diarization
- [SpeechBrain](https://github.com/speechbrain/speechbrain) - Voice embeddings
- [PySide6](https://wiki.qt.io/Qt_for_Python) - GUI framework
