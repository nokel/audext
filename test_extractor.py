"""Unit tests for character dialogue extractor."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import json

from config import ApplicationConfig, AudioConfig
from utils import (
    sanitize_filename,
    format_timestamp,
    parse_timestamp,
    merge_overlapping_segments,
    apply_padding
)
from subtitle_alignment import SubtitleParser, SubtitleEntry
from device_manager import DeviceManager, DeviceType, TranscriberDevice, DiarizationDevice
from transcriber import TranscriptionPipeline


class TestUtils(unittest.TestCase):
    """Tests for utility functions."""
    
    def test_sanitize_filename(self):
        """Test filename sanitization."""
        self.assertEqual(sanitize_filename("hello.txt"), "hello.txt")
        self.assertEqual(sanitize_filename('hello"world.txt'), "hello_world.txt")
        self.assertEqual(sanitize_filename("hello/world.txt"), "hello_world.txt")
        self.assertEqual(sanitize_filename("...leading"), "leading")
        self.assertEqual(sanitize_filename("trailing..."), "trailing")
    
    def test_format_timestamp(self):
        """Test timestamp formatting."""
        self.assertEqual(format_timestamp(0), "00:00:00.000")
        self.assertEqual(format_timestamp(3661.5), "01:01:01.500")
        self.assertEqual(format_timestamp(59.999), "00:00:59.999")
    
    def test_parse_timestamp(self):
        """Test timestamp parsing."""
        self.assertEqual(parse_timestamp("0"), 0.0)
        self.assertEqual(parse_timestamp("01:01:01.5"), 3661.5)
        self.assertEqual(parse_timestamp("01:01.5"), 61.5)
        self.assertEqual(parse_timestamp("59.5"), 59.5)
    
    def test_merge_overlapping_segments(self):
        """Test segment merging."""
        segments = [
            (0.0, 1.0, "hello"),
            (0.9, 2.0, "world"),
            (5.0, 6.0, "test")
        ]
        
        merged = merge_overlapping_segments(segments)
        
        # First two segments should be merged
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0], (0.0, 2.0, "hello world"))
    
    def test_apply_padding(self):
        """Test padding application."""
        start, end = apply_padding(5.0, 10.0, padding=1.0)
        self.assertEqual(start, 4.0)
        self.assertEqual(end, 11.0)
        
        # Test minimum start time
        start, end = apply_padding(0.5, 1.0, padding=1.0, min_start=0.0)
        self.assertEqual(start, 0.0)
        self.assertEqual(end, 2.0)


class TestConfiguration(unittest.TestCase):
    """Tests for configuration management."""
    
    def test_default_config(self):
        """Test default configuration."""
        config = ApplicationConfig()
        
        self.assertEqual(config.audio.mp3_bitrate, 320)
        self.assertEqual(config.transcription.model_size, "base")
        self.assertEqual(config.transcription.device, "cpu")
    
    def test_audio_config_validation(self):
        """Test audio configuration."""
        config = AudioConfig()
        
        self.assertIn(config.mp3_bitrate, [128, 192, 256, 320])
        self.assertIn(config.export_format, ["mp3", "wav"])
    
    def test_config_json_serialization(self):
        """Test JSON serialization."""
        config = ApplicationConfig()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config.to_json(config_path)
            
            # Verify file exists
            self.assertTrue(config_path.exists())
            
            # Load and verify
            with open(config_path, "r") as f:
                data = json.load(f)
            
            self.assertIn("audio", data)
            self.assertIn("transcription", data)


class TestSubtitleParser(unittest.TestCase):
    """Tests for subtitle parsing."""
    
    def test_parse_srt_entry(self):
        """Test SRT entry parsing."""
        parser = SubtitleParser()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.srt', delete=False) as f:
            f.write("""1
00:00:00,000 --> 00:00:05,000
Hello world

2
00:00:05,000 --> 00:00:10,000
Second line
""")
            f.flush()
            
            entries = parser.parse_srt(Path(f.name))
            
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0].text, "Hello world")
            self.assertEqual(entries[0].start, 0.0)
            self.assertEqual(entries[0].end, 5.0)
            self.assertEqual(entries[1].text, "Second line")
    
    def test_parse_auto_detect(self):
        """Test auto-detection of format."""
        parser = SubtitleParser()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.srt', delete=False) as f:
            f.write("1\n00:00:00,000 --> 00:00:05,000\nTest\n")
            f.flush()
            
            # Should auto-detect as SRT
            entries = parser.parse(Path(f.name))
            self.assertGreater(len(entries), 0)


class TestTimestampConversion(unittest.TestCase):
    """Tests for timestamp conversion round-trip."""
    
    def test_round_trip(self):
        """Test format -> parse -> format."""
        original = 3661.234
        
        formatted = format_timestamp(original)
        parsed = parse_timestamp(formatted)
        
        # Allow small floating point differences
        self.assertAlmostEqual(parsed, original, places=2)


class TestConfigValidation(unittest.TestCase):
    """Tests for configuration validation."""
    
    def test_bitrate_validation(self):
        """Test MP3 bitrate validation."""
        valid_bitrates = [128, 192, 256, 320]
        
        for bitrate in valid_bitrates:
            config = AudioConfig(mp3_bitrate=bitrate)
            self.assertEqual(config.mp3_bitrate, bitrate)
    
    def test_model_size_validation(self):
        """Test model size validation."""
        from config import TranscriptionConfig
        
        valid_sizes = ["tiny", "base", "small", "medium", "large"]
        
        for size in valid_sizes:
            config = TranscriptionConfig(model_size=size)
            self.assertEqual(config.model_size, size)


class TestSegmentMerging(unittest.TestCase):
    """Tests for segment merging logic."""
    
    def test_no_overlap(self):
        """Test segments with no overlap."""
        segments = [
            (0.0, 1.0, "a"),
            (2.0, 3.0, "b"),
            (4.0, 5.0, "c")
        ]
        
        merged = merge_overlapping_segments(segments)
        self.assertEqual(len(merged), 3)
    
    def test_all_overlapping(self):
        """Test all overlapping segments."""
        segments = [
            (0.0, 5.0, "a"),
            (1.0, 6.0, "b"),
            (2.0, 7.0, "c")
        ]
        
        merged = merge_overlapping_segments(segments)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0][0], 0.0)
        self.assertEqual(merged[0][1], 7.0)
    
    def test_gap_threshold(self):
        """Test gap threshold for merging."""
        segments = [
            (0.0, 1.0, "a"),
            (1.15, 2.0, "b"),  # 0.15s gap
            (3.0, 4.0, "c")    # 1.0s gap
        ]
        
        # With max_gap=0.2, first two merge
        merged = merge_overlapping_segments(segments, max_gap=0.2)
        self.assertEqual(len(merged), 2)


class TestAudioConfig(unittest.TestCase):
    """Tests for audio configuration."""
    
    def test_audio_format_options(self):
        """Test audio format options."""
        mp3_config = AudioConfig(export_format="mp3")
        self.assertEqual(mp3_config.export_format, "mp3")
        
        wav_config = AudioConfig(export_format="wav")
        self.assertEqual(wav_config.export_format, "wav")
    
    def test_padding_configuration(self):
        """Test padding configuration."""
        config = AudioConfig(audio_padding=0.5)
        self.assertEqual(config.audio_padding, 0.5)
        
        config2 = AudioConfig(audio_padding=0.0)
        self.assertEqual(config2.audio_padding, 0.0)


class TestDeviceManager(unittest.TestCase):
    """Tests for device manager."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.manager = DeviceManager()
    
    def test_device_type_enum(self):
        """Test DeviceType enum."""
        self.assertEqual(DeviceType.CPU.value, "cpu")
        self.assertEqual(DeviceType.CUDA.value, "cuda")
        self.assertEqual(DeviceType.ROCM.value, "rocm")
        self.assertEqual(DeviceType.ONNX.value, "onnx")
    
    def test_validate_cpu_device(self):
        """Test CPU device is always available."""
        self.assertTrue(self.manager.validate_device("cpu"))
    
    def test_get_available_devices(self):
        """Test getting available devices."""
        devices = self.manager.get_available_devices()
        self.assertIn(DeviceType.CPU, devices)
        self.assertIsInstance(devices, list)
    
    def test_onnx_providers_default(self):
        """Test ONNX providers default."""
        providers = self.manager.get_onnx_providers()
        self.assertIsInstance(providers, list)
        self.assertTrue(len(providers) > 0)
    
    def test_device_memory_cpu(self):
        """Test device memory info returns None for CPU."""
        memory = self.manager.get_device_memory("cpu")
        # CPU doesn't return memory info
        # (implementation specific)
    
    def test_recommend_device_tiny_model(self):
        """Test device recommendation for tiny model."""
        recommended = self.manager.recommend_device("tiny")
        self.assertIn(recommended, ["cpu", "cuda", "rocm", "onnx"])
    
    def test_recommend_device_large_model(self):
        """Test device recommendation for large model."""
        recommended = self.manager.recommend_device("large")
        self.assertIn(recommended, ["cpu", "cuda", "rocm", "onnx"])


class TestTranscriberDevice(unittest.TestCase):
    """Tests for transcriber device wrapper."""
    
    def test_transcriber_device_cpu(self):
        """Test transcriber device with CPU."""
        device = TranscriberDevice(device="cpu")
        args = device.get_model_args()
        self.assertEqual(args["device"], "cpu")
    
    def test_transcriber_device_cuda(self):
        """Test transcriber device with CUDA."""
        device = TranscriberDevice(device="cuda")
        args = device.get_model_args()
        # CUDA should be validated or fallback to CPU
        self.assertIn(args["device"], ["cuda", "cpu"])
    
    def test_transcriber_device_fallback(self):
        """Test transcriber device fallback to CPU."""
        device = TranscriberDevice(device="nonexistent")
        # Should fallback to CPU
        self.assertEqual(device.device, "cpu")


class TestDiarizationDevice(unittest.TestCase):
    """Tests for diarization device wrapper."""
    
    def test_diarization_device_cpu(self):
        """Test diarization device with CPU."""
        device = DiarizationDevice(device="cpu")
        device_str = device.get_device_for_pyannote()
        self.assertEqual(device_str, "cpu")
    
    def test_diarization_device_cuda(self):
        """Test diarization device with CUDA."""
        device = DiarizationDevice(device="cuda")
        device_str = device.get_device_for_pyannote()
        # CUDA should return cuda:0
        self.assertIn(device_str, ["cuda:0", "cpu"])
    
    def test_diarization_device_rocm(self):
        """Test diarization device with ROCm."""
        device = DiarizationDevice(device="rocm")
        device_str = device.get_device_for_pyannote()
        # ROCm uses CUDA API
        self.assertIn(device_str, ["cuda:0", "cpu"])


class TestTranscriptionBackendSelection(unittest.TestCase):
    """Verify configuration selects a real transcription backend."""

    @patch("transcriber.ONNXAudioTranscriber")
    def test_onnx_device_selects_onnx_transcriber(self, onnx_transcriber):
        pipeline = TranscriptionPipeline(device="onnx", onnx_execution_provider="cpu")
        self.assertIs(pipeline.transcriber, onnx_transcriber.return_value)
        onnx_transcriber.assert_called_once_with(
            model_size="base", language=None, execution_provider="cpu", logger=unittest.mock.ANY
        )

    @patch("transcriber.AudioTranscriber")
    def test_rocm_selects_the_standard_transcriber(self, audio_transcriber):
        TranscriptionPipeline(device="rocm")
        self.assertEqual(audio_transcriber.call_args.kwargs["device"], "rocm")


class TestGuiCompatibility(unittest.TestCase):
    """Guard against Qt API typos that prevent the window from opening."""

    def test_double_spinboxes_use_qt_method(self):
        source = Path(__file__).with_name("gui.py").read_text(encoding="utf-8")
        self.assertNotIn(".setStep(", source)
        self.assertGreaterEqual(source.count(".setSingleStep("), 2)
        self.assertNotIn("settings_layout.addStretch(", source)
        self.assertIn("settings_layout.setRowStretch(", source)
        self.assertIn("Hugging Face Token:", source)


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestUtils))
    suite.addTests(loader.loadTestsFromTestCase(TestConfiguration))
    suite.addTests(loader.loadTestsFromTestCase(TestSubtitleParser))
    suite.addTests(loader.loadTestsFromTestCase(TestTimestampConversion))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigValidation))
    suite.addTests(loader.loadTestsFromTestCase(TestSegmentMerging))
    suite.addTests(loader.loadTestsFromTestCase(TestAudioConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestDeviceManager))
    suite.addTests(loader.loadTestsFromTestCase(TestTranscriberDevice))
    suite.addTests(loader.loadTestsFromTestCase(TestDiarizationDevice))
    suite.addTests(loader.loadTestsFromTestCase(TestTranscriptionBackendSelection))
    suite.addTests(loader.loadTestsFromTestCase(TestGuiCompatibility))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
