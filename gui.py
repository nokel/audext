"""GUI interface using PySide6."""

import json
import logging
import sys
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QFileDialog,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QProgressBar,
    QTextEdit,
    QGroupBox,
    QGridLayout,
    QTabWidget,
    QMessageBox,
    QDialog,
    QDialogButtonBox,
    QInputDialog,
    QListWidget,
    QListWidgetItem
)
from PySide6.QtCore import Qt, QThread, Signal, QObject, QSettings
from PySide6.QtGui import QFont, QColor

from config import ApplicationConfig
from extractor import CharacterDialogueExtractor
from utils import setup_logging, format_timestamp


class SubtitleSelectionDialog(QDialog):
    """Pick the exact subtitle lines to extract (subtitle-guided mode).

    Shows every parsed subtitle line with a checkbox and a filter box.  An
    empty selection means "no selection": the extractor runs in the normal
    automatic voice-matching mode.
    """

    def __init__(self, subtitles, checked_indices=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Subtitle Lines to Extract")
        self.resize(760, 560)
        self._subtitles = subtitles
        checked = set(checked_indices or [])

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Check the lines you want extracted. If none are checked, the "
            "extractor automatically keeps every line matching the "
            "reference voice."
        ))

        self.filter_input = QLineEdit()
        self.filter_input.setPlaceholderText("Filter lines...")
        self.filter_input.textChanged.connect(self._apply_filter)
        layout.addWidget(self.filter_input)

        self.list_widget = QListWidget()
        for i, sub in enumerate(subtitles):
            item = QListWidgetItem(
                f"[{format_timestamp(sub.start)}] {sub.text}"
            )
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if i in checked
                else Qt.CheckState.Unchecked
            )
            item.setData(Qt.ItemDataRole.UserRole, i)
            self.list_widget.addItem(item)
        layout.addWidget(self.list_widget)

        buttons_row = QHBoxLayout()
        check_visible = QPushButton("Check Visible")
        check_visible.clicked.connect(lambda: self._set_visible(True))
        buttons_row.addWidget(check_visible)
        uncheck_all = QPushButton("Uncheck All")
        uncheck_all.clicked.connect(lambda: self._set_all(False))
        buttons_row.addWidget(uncheck_all)
        buttons_row.addStretch()
        self.count_label = QLabel("")
        buttons_row.addWidget(self.count_label)
        layout.addLayout(buttons_row)

        self.list_widget.itemChanged.connect(lambda _: self._update_count())
        self._update_count()

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _apply_filter(self, text: str):
        needle = text.lower()
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            item.setHidden(bool(needle) and needle not in item.text().lower())

    def _set_visible(self, state: bool):
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            if not item.isHidden():
                item.setCheckState(
                    Qt.CheckState.Checked if state else Qt.CheckState.Unchecked
                )

    def _set_all(self, state: bool):
        for row in range(self.list_widget.count()):
            self.list_widget.item(row).setCheckState(
                Qt.CheckState.Checked if state else Qt.CheckState.Unchecked
            )

    def _update_count(self):
        self.count_label.setText(f"{len(self.selected_indices())} checked")

    def selected_indices(self) -> list[int]:
        return [
            self.list_widget.item(row).data(Qt.ItemDataRole.UserRole)
            for row in range(self.list_widget.count())
            if self.list_widget.item(row).checkState()
            == Qt.CheckState.Checked
        ]


class ExtractionWorker(QObject):
    """Worker thread for extraction process."""

    progress = Signal(str)  # Log message
    status_update = Signal(str)  # Status update
    finished = Signal(dict)  # Results
    cancelled = Signal()  # User cancelled and the pipeline stopped
    error = Signal(str)  # Error message

    def __init__(
        self,
        video_path: Path,
        output_dir: Path,
        reference_audio: Optional[Path],
        subtitle_path: Optional[Path],
        target_speaker: Optional[str],
        config: ApplicationConfig,
        cancel_event: threading.Event,
        selected_subtitle_indices: Optional[list[int]] = None
    ):
        """Initialize worker."""
        super().__init__()
        self.video_path = video_path
        self.output_dir = output_dir
        self.reference_audio = reference_audio
        self.subtitle_path = subtitle_path
        self.target_speaker = target_speaker
        self.config = config
        self.cancel_event = cancel_event
        self.selected_subtitle_indices = selected_subtitle_indices

    def run(self):
        """Run extraction in background thread."""
        logger = None
        handler = None
        try:
            # Setup logging to emit signals
            logger = setup_logging(self.output_dir)

            # Create custom handler to emit signals
            class SignalLogHandler(logging.Handler):
                def __init__(self, parent):
                    super().__init__()
                    self.parent = parent

                def emit(self, record):
                    try:
                        msg = self.format(record)
                        self.parent.progress.emit(msg)
                    except Exception:
                        pass

            handler = SignalLogHandler(self)
            logger.addHandler(handler)

            # Run extraction
            extractor = CharacterDialogueExtractor(self.config, logger)

            results = extractor.process_video(
                video_path=self.video_path,
                output_dir=self.output_dir,
                reference_audio=self.reference_audio,
                subtitle_path=self.subtitle_path,
                target_speaker=self.target_speaker,
                cancel_event=self.cancel_event,
                selected_subtitle_indices=self.selected_subtitle_indices
            )

            if results.get("status") == "complete":
                self.finished.emit(results)
            elif results.get("status") == "cancelled":
                self.cancelled.emit()
            else:
                self.error.emit(results.get("error", "Unknown error"))

        except Exception as e:
            self.error.emit(str(e))
        finally:
            # Detach the signal handler: this worker is deleted after the run,
            # and a logger must never hold a reference to a dead QObject.
            if logger is not None and handler is not None:
                logger.removeHandler(handler)


class CharacterExtractorGUI(QMainWindow):
    """Main GUI window."""
    
    def __init__(self):
        """Initialize GUI."""
        super().__init__()
        self.setWindowTitle("Character Dialogue Extractor")
        self.setGeometry(100, 100, 1200, 800)
        
        self.video_path: Optional[Path] = None
        self.reference_audio_path: Optional[Path] = None
        self.subtitle_path: Optional[Path] = None
        self.output_dir: Optional[Path] = None
        # Indices into the parsed subtitle file; non-empty switches the
        # extractor into subtitle-guided mode (extract exactly these lines).
        self.selected_subtitle_indices: list[int] = []
        
        self.worker_thread: Optional[QThread] = None
        self.worker: Optional[ExtractionWorker] = None
        self.cancel_event: Optional[threading.Event] = None

        # Persisted settings (Windows: stored in the registry under this key).
        self.settings = QSettings("CharacterDialogueExtractor", "CharacterDialogueExtractor")

        self._setup_ui()
        self._connect_signals()
        self._load_settings()
    
    def _setup_ui(self):
        """Setup user interface."""
        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        
        # Main layout
        main_layout = QVBoxLayout(central)
        
        # Tabs for different sections
        tabs = QTabWidget()
        main_layout.addWidget(tabs)
        
        # Tab 1: Input Files
        input_tab = QWidget()
        input_layout = QVBoxLayout(input_tab)
        
        # Video selection
        video_group = QGroupBox("Video File")
        video_layout = QHBoxLayout()
        self.video_input = QLineEdit()
        self.video_input.setReadOnly(True)
        video_layout.addWidget(self.video_input)
        browse_video = QPushButton("Browse...")
        browse_video.clicked.connect(self._browse_video)
        video_layout.addWidget(browse_video)
        video_group.setLayout(video_layout)
        input_layout.addWidget(video_group)
        
        # Subtitles selection
        subtitles_group = QGroupBox("Subtitles (Optional)")
        subtitles_outer = QVBoxLayout()
        subtitles_layout = QHBoxLayout()
        self.subtitles_input = QLineEdit()
        self.subtitles_input.setReadOnly(True)
        subtitles_layout.addWidget(self.subtitles_input)
        browse_subtitles = QPushButton("Browse...")
        browse_subtitles.clicked.connect(self._browse_subtitles)
        subtitles_layout.addWidget(browse_subtitles)
        extract_subtitles = QPushButton("From Video")
        extract_subtitles.setToolTip(
            "Extract a subtitle track embedded in the selected video file"
        )
        extract_subtitles.clicked.connect(self._extract_subtitles_from_video)
        subtitles_layout.addWidget(extract_subtitles)
        subtitles_outer.addLayout(subtitles_layout)

        selection_layout = QHBoxLayout()
        select_lines = QPushButton("Select Lines...")
        select_lines.setToolTip(
            "Pick specific subtitle lines to extract. With a selection, the "
            "extractor pulls exactly those lines (finding them with Whisper) "
            "instead of automatically keeping everything the reference voice "
            "says."
        )
        select_lines.clicked.connect(self._select_subtitle_lines)
        selection_layout.addWidget(select_lines)
        self.subtitle_selection_label = QLabel(
            "No lines selected (automatic voice matching)"
        )
        selection_layout.addWidget(self.subtitle_selection_label)
        selection_layout.addStretch()
        subtitles_outer.addLayout(selection_layout)

        subtitles_group.setLayout(subtitles_outer)
        input_layout.addWidget(subtitles_group)
        
        # Reference audio selection
        reference_group = QGroupBox("Reference Audio (30-120 seconds)")
        reference_layout = QHBoxLayout()
        self.reference_input = QLineEdit()
        self.reference_input.setReadOnly(True)
        reference_layout.addWidget(self.reference_input)
        browse_reference = QPushButton("Browse...")
        browse_reference.clicked.connect(self._browse_reference_audio)
        reference_layout.addWidget(browse_reference)
        reference_group.setLayout(reference_layout)
        input_layout.addWidget(reference_group)
        
        # Output directory selection
        output_group = QGroupBox("Output Directory")
        output_layout = QHBoxLayout()
        self.output_input = QLineEdit()
        self.output_input.setReadOnly(True)
        output_layout.addWidget(self.output_input)
        browse_output = QPushButton("Browse...")
        browse_output.clicked.connect(self._browse_output)
        output_layout.addWidget(browse_output)
        output_group.setLayout(output_layout)
        input_layout.addWidget(output_group)
        
        input_layout.addStretch()
        tabs.addTab(input_tab, "Input Files")
        
        # Tab 2: Settings
        settings_tab = QWidget()
        settings_layout = QGridLayout(settings_tab)
        row = 0
        
        # Transcription options
        settings_layout.addWidget(QLabel("Transcription Options"), row, 0, 1, 2)
        row += 1
        
        settings_layout.addWidget(QLabel("Model Size:"), row, 0)
        self.model_size = QComboBox()
        self.model_size.addItems(["tiny", "base", "small", "medium", "large"])
        self.model_size.setCurrentText("base")
        settings_layout.addWidget(self.model_size, row, 1)
        row += 1
        
        settings_layout.addWidget(QLabel("Language:"), row, 0)
        self.language = QLineEdit()
        self.language.setPlaceholderText("(auto-detect if empty)")
        settings_layout.addWidget(self.language, row, 1)
        row += 1
        
        settings_layout.addWidget(QLabel("Device:"), row, 0)
        self.device = QComboBox()
        self.device.addItems(["auto", "cpu", "cuda", "rocm", "onnx"])
        settings_layout.addWidget(self.device, row, 1)
        row += 1

        settings_layout.addWidget(QLabel("ONNX Provider:"), row, 0)
        self.onnx_provider = QComboBox()
        self.onnx_provider.addItems(["auto", "cuda", "dml", "rocm", "cpu"])
        settings_layout.addWidget(self.onnx_provider, row, 1)
        row += 1

        settings_layout.addWidget(QLabel("Hugging Face Token:"), row, 0)
        self.hf_token = QLineEdit()
        self.hf_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_token.setPlaceholderText("Required by the PyAnnote diarization model")
        settings_layout.addWidget(self.hf_token, row, 1)
        row += 1
        
        # Audio options
        settings_layout.addWidget(QLabel("Audio Export Options"), row, 0, 1, 2)
        row += 1
        
        settings_layout.addWidget(QLabel("Export Format:"), row, 0)
        self.export_format = QComboBox()
        self.export_format.addItems(["mp3", "wav"])
        settings_layout.addWidget(self.export_format, row, 1)
        row += 1
        
        settings_layout.addWidget(QLabel("MP3 Bitrate (kbps):"), row, 0)
        self.mp3_bitrate = QComboBox()
        self.mp3_bitrate.addItems(["128", "192", "256", "320"])
        self.mp3_bitrate.setCurrentText("320")
        settings_layout.addWidget(self.mp3_bitrate, row, 1)
        row += 1
        
        settings_layout.addWidget(QLabel("Audio Padding (seconds):"), row, 0)
        self.audio_padding = QDoubleSpinBox()
        self.audio_padding.setValue(0.25)
        self.audio_padding.setSingleStep(0.05)
        settings_layout.addWidget(self.audio_padding, row, 1)
        row += 1
        
        settings_layout.addWidget(QLabel("Min. Duration (seconds):"), row, 0)
        self.min_duration = QDoubleSpinBox()
        self.min_duration.setValue(0.3)
        self.min_duration.setSingleStep(0.05)
        settings_layout.addWidget(self.min_duration, row, 1)
        row += 1
        
        # Options
        self.create_combined_audio = QCheckBox("Create combined audio file")
        self.create_combined_audio.setChecked(True)
        settings_layout.addWidget(self.create_combined_audio, row, 0, 1, 2)
        row += 1

        self.isolate_vocals = QCheckBox(
            "Isolate vocals before analysis (removes music/effects)"
        )
        self.isolate_vocals.setToolTip(
            "Separates the vocal stem with Hybrid Demucs so background music "
            "cannot pollute voice fingerprinting, transcription, or the "
            "exported clips. Recommended for TV/film audio."
        )
        self.isolate_vocals.setChecked(True)
        settings_layout.addWidget(self.isolate_vocals, row, 0, 1, 2)
        row += 1
        
        # QGridLayout has no addStretch(); reserve the final row as the
        # expandable area so controls remain anchored at the top.
        settings_layout.setRowStretch(row, 1)
        tabs.addTab(settings_tab, "Settings")
        
        # Tab 3: Progress/Log
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # Indeterminate
        self.progress_bar.setVisible(False)
        log_layout.addWidget(QLabel("Progress:"))
        log_layout.addWidget(self.progress_bar)
        
        # Log display
        self.log_display = QTextEdit()
        self.log_display.setReadOnly(True)
        self.log_display.setFont(QFont("Courier", 9))
        log_layout.addWidget(QLabel("Log:"))
        log_layout.addWidget(self.log_display)
        
        tabs.addTab(log_tab, "Progress")
        
        # Bottom control buttons
        button_layout = QHBoxLayout()
        
        self.start_button = QPushButton("Start Extraction")
        self.start_button.clicked.connect(self._start_extraction)
        button_layout.addWidget(self.start_button)
        
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel_extraction)
        self.cancel_button.setEnabled(False)
        button_layout.addWidget(self.cancel_button)
        
        button_layout.addStretch()
        
        self.status_label = QLabel("Ready")
        button_layout.addWidget(self.status_label)
        
        main_layout.addLayout(button_layout)
    
    def _connect_signals(self):
        """Connect signals."""
        pass
    
    def _browse_video(self):
        """Browse for video file."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.mkv *.avi *.mov);;All Files (*)"
        )
        if path:
            self.video_path = Path(path)
            self.video_input.setText(str(self.video_path))
    
    def _browse_reference_audio(self):
        """Browse for reference audio."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reference Audio",
            "",
            "Audio Files (*.wav *.mp3 *.flac);;All Files (*)"
        )
        if path:
            self.reference_audio_path = Path(path)
            self.reference_input.setText(str(self.reference_audio_path))
    
    def _browse_subtitles(self):
        """Browse for subtitle file."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Subtitle File",
            "",
            "Subtitle Files (*.srt *.ass);;All Files (*)"
        )
        if path:
            self._set_subtitle_path(Path(path))

    def _set_subtitle_path(self, path: Optional[Path]):
        """Set the subtitle file and reset any stale line selection."""
        self.subtitle_path = path
        self.subtitles_input.setText(str(path) if path else "")
        self.selected_subtitle_indices = []
        self.subtitle_selection_label.setText(
            "No lines selected (automatic voice matching)"
        )

    def _extract_subtitles_from_video(self):
        """Extract an embedded subtitle track from the selected video."""
        if not self.video_path or not self.video_path.exists():
            QMessageBox.warning(self, "Error", "Please select a video file first")
            return

        from subtitle_alignment import EmbeddedSubtitleExtractor

        extractor = EmbeddedSubtitleExtractor()
        try:
            tracks = extractor.probe(self.video_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Error", f"Could not read subtitle tracks:\n{exc}"
            )
            return

        text_tracks = [t for t in tracks if t.text_based]
        if not text_tracks:
            if tracks:
                QMessageBox.information(
                    self, "No Text Subtitles",
                    "This video only contains image-based subtitle tracks "
                    "(e.g. Blu-ray PGS), which hold no extractable text.\n\n"
                    "Found:\n" + "\n".join(t.describe() for t in tracks)
                )
            else:
                QMessageBox.information(
                    self, "No Subtitles",
                    "This video contains no embedded subtitle tracks."
                )
            return

        if len(text_tracks) == 1:
            track = text_tracks[0]
        else:
            choice, ok = QInputDialog.getItem(
                self, "Select Subtitle Track",
                "The video contains several subtitle tracks:",
                [t.describe() for t in text_tracks],
                0, False
            )
            if not ok:
                return
            track = text_tracks[
                [t.describe() for t in text_tracks].index(choice)
            ]

        target_dir = self.output_dir if self.output_dir else self.video_path.parent
        suffix = track.language or f"track{track.stream_index + 1}"
        out_path = Path(target_dir) / f"{self.video_path.stem}.{suffix}.srt"
        try:
            extractor.extract(self.video_path, track, out_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Error", f"Subtitle extraction failed:\n{exc}"
            )
            return

        self._set_subtitle_path(out_path)
        QMessageBox.information(
            self, "Subtitles Extracted",
            f"Extracted {track.describe()}\nto: {out_path}\n\n"
            "Use \"Select Lines...\" to pick specific lines to extract."
        )

    def _select_subtitle_lines(self):
        """Open the line-selection dialog for subtitle-guided extraction."""
        if not self.subtitle_path or not self.subtitle_path.exists():
            QMessageBox.warning(
                self, "Error",
                "Please choose a subtitle file first (Browse... or From Video)"
            )
            return

        from subtitle_alignment import SubtitleParser

        try:
            subtitles = SubtitleParser().parse(self.subtitle_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Error", f"Could not parse subtitles:\n{exc}"
            )
            return
        if not subtitles:
            QMessageBox.information(
                self, "Empty", "The subtitle file contains no lines."
            )
            return

        dialog = SubtitleSelectionDialog(
            subtitles, self.selected_subtitle_indices, self
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        self.selected_subtitle_indices = dialog.selected_indices()
        if self.selected_subtitle_indices:
            self.subtitle_selection_label.setText(
                f"{len(self.selected_subtitle_indices)} line(s) selected "
                "(subtitle-guided extraction)"
            )
        else:
            self.subtitle_selection_label.setText(
                "No lines selected (automatic voice matching)"
            )
    
    def _browse_output(self):
        """Browse for output directory."""
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            self.output_dir = Path(path)
            self.output_input.setText(str(self.output_dir))
    
    def _start_extraction(self):
        """Start extraction process."""
        # Validate inputs
        if not self.video_path or not self.video_path.exists():
            QMessageBox.warning(self, "Error", "Please select a video file")
            return
        
        if not self.reference_audio_path or not self.reference_audio_path.exists():
            QMessageBox.warning(self, "Error", "Please select a reference audio file")
            return
        
        if not self.output_dir:
            QMessageBox.warning(self, "Error", "Please select an output directory")
            return
        
        # Build configuration
        config = ApplicationConfig()
        config.output_directory = self.output_dir
        config.transcription.model_size = self.model_size.currentText()
        config.transcription.language = self.language.text() or None
        # Resolve whatever the user selected to a combination this machine
        # can actually run (e.g. "rocm" ONNX provider does not exist on
        # Windows -- AMD GPUs use DirectML there).  Every dropdown selection
        # must start an extraction; none may abort it.
        from device_manager import DeviceManager
        device, provider, torch_device = DeviceManager().resolve_backend(
            self.device.currentText(), self.onnx_provider.currentText()
        )
        config.transcription.device = device
        config.transcription.onnx_execution_provider = provider
        config.transcription.use_onnx = device == "onnx"
        config.transcription.torch_device = torch_device
        config.diarization.huggingface_token = self.hf_token.text() or None
        config.audio.export_format = self.export_format.currentText()
        config.audio.mp3_bitrate = int(self.mp3_bitrate.currentText())
        config.audio.audio_padding = self.audio_padding.value()
        config.audio.min_duration = self.min_duration.value()
        config.export.create_combined_audio = self.create_combined_audio.isChecked()
        config.vocal_isolation.enabled = self.isolate_vocals.isChecked()
        
        # Persist the current settings so they survive a restart.
        self._save_settings()

        # Disable controls during extraction
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.status_label.setText("Processing...")
        self.log_display.clear()
        
        # Create and start worker thread
        self.cancel_event = threading.Event()
        self.worker = ExtractionWorker(
            self.video_path,
            self.output_dir,
            self.reference_audio_path,
            self.subtitle_path,
            None,
            config,
            self.cancel_event,
            selected_subtitle_indices=(
                list(self.selected_subtitle_indices)
                if self.selected_subtitle_indices else None
            )
        )

        self.worker_thread = QThread()
        self.worker.moveToThread(self.worker_thread)

        self.worker.progress.connect(self._append_log)
        self.worker.finished.connect(self._extraction_finished)
        self.worker.cancelled.connect(self._extraction_cancelled)
        self.worker.error.connect(self._extraction_error)

        self.worker_thread.started.connect(self.worker.run)
        self.worker_thread.start()

    def _cancel_extraction(self):
        """Request cancellation of the running extraction.

        The pipeline runs a blocking job on the worker thread, so it cannot be
        stopped synchronously here -- joining the thread from this slot would
        freeze the GUI until the whole extraction finished (and Windows would
        flag the window as "Not Responding").  Instead, set the cancel event;
        the pipeline exits at its next checkpoint and the worker emits
        ``cancelled``, which performs the actual teardown.
        """
        if self.worker is None:
            # Nothing is running; just reset the controls.
            self.start_button.setEnabled(True)
            self.cancel_button.setEnabled(False)
            self.progress_bar.setVisible(False)
            self.status_label.setText("Ready")
            return

        if self.cancel_event is not None:
            self.cancel_event.set()
        self.cancel_button.setEnabled(False)
        self.status_label.setText("Cancelling... (finishing current operation)")
        self._append_log("Cancellation requested; stopping at the next checkpoint...")

    def _extraction_cancelled(self):
        """Handle the worker reporting that cancellation completed."""
        self._teardown_worker()
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Cancelled")
        self._append_log("Extraction cancelled.")

    def _teardown_worker(self):
        """Stop the worker thread and release it.

        Only called after the worker's ``run`` has returned (finished,
        cancelled, or error signal) or from ``closeEvent``.  The worker's
        ``run`` slot is connected to ``QThread.started``, so the thread keeps
        an idle event loop running after ``run`` returns.  It must be
        explicitly quit and joined; otherwise the QThread object would be
        garbage-collected while still running on the next extraction, which
        crashes the process with "QThread: Destroyed while thread is still
        running".
        """
        thread = self.worker_thread
        worker = self.worker
        self.worker_thread = None
        self.worker = None
        self.cancel_event = None

        if thread is not None:
            thread.quit()
            thread.wait()
            thread.deleteLater()
        if worker is not None:
            worker.deleteLater()
    
    def _append_log(self, message: str):
        """Append message to log display."""
        self.log_display.append(message)
        # Scroll to bottom
        self.log_display.verticalScrollBar().setValue(
            self.log_display.verticalScrollBar().maximum()
        )
    
    def _extraction_finished(self, results: dict):
        """Handle extraction completion."""
        self._teardown_worker()
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Complete!")
        
        self._append_log("\n" + "=" * 70)
        self._append_log("Extraction completed successfully!")
        self._append_log("=" * 70)
        
        for step, step_results in results.get("steps", {}).items():
            self._append_log(f"\n{step}: {step_results.get('status')}")
            for key, value in step_results.items():
                if key != "status":
                    self._append_log(f"  {key}: {value}")
        
        QMessageBox.information(
            self,
            "Success",
            "Extraction completed successfully!\n\n"
            f"Results saved to: {self.output_dir}"
        )
    
    def _extraction_error(self, error: str):
        """Handle extraction error."""
        self._teardown_worker()
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Error")
        
        self._append_log("\n" + "=" * 70)
        self._append_log(f"Error: {error}")
        self._append_log("=" * 70)
        
        QMessageBox.critical(self, "Error", f"Extraction failed:\n{error}")

    def _load_settings(self):
        """Restore settings and file paths from the previous session."""
        s = self.settings

        # File / directory paths.
        video = s.value("paths/video", "", type=str)
        if video:
            self.video_path = Path(video)
            self.video_input.setText(video)
        reference = s.value("paths/reference", "", type=str)
        if reference:
            self.reference_audio_path = Path(reference)
            self.reference_input.setText(reference)
        subtitles = s.value("paths/subtitles", "", type=str)
        if subtitles:
            self.subtitle_path = Path(subtitles)
            self.subtitles_input.setText(subtitles)
        output = s.value("paths/output", "", type=str)
        if output:
            self.output_dir = Path(output)
            self.output_input.setText(output)

        # Transcription / diarization settings.
        self.model_size.setCurrentText(s.value("model_size", self.model_size.currentText(), type=str))
        self.language.setText(s.value("language", "", type=str))
        self.device.setCurrentText(s.value("device", self.device.currentText(), type=str))
        self.onnx_provider.setCurrentText(s.value("onnx_provider", self.onnx_provider.currentText(), type=str))
        self.hf_token.setText(s.value("hf_token", "", type=str))

        # Audio export settings.
        self.export_format.setCurrentText(s.value("export_format", self.export_format.currentText(), type=str))
        self.mp3_bitrate.setCurrentText(s.value("mp3_bitrate", self.mp3_bitrate.currentText(), type=str))
        self.audio_padding.setValue(s.value("audio_padding", self.audio_padding.value(), type=float))
        self.min_duration.setValue(s.value("min_duration", self.min_duration.value(), type=float))
        self.create_combined_audio.setChecked(s.value("create_combined_audio", True, type=bool))
        self.isolate_vocals.setChecked(s.value("isolate_vocals", True, type=bool))

    def _save_settings(self):
        """Persist all settings and file paths for the next session."""
        s = self.settings

        s.setValue("paths/video", str(self.video_path) if self.video_path else "")
        s.setValue("paths/reference", str(self.reference_audio_path) if self.reference_audio_path else "")
        s.setValue("paths/subtitles", str(self.subtitle_path) if self.subtitle_path else "")
        s.setValue("paths/output", str(self.output_dir) if self.output_dir else "")

        s.setValue("model_size", self.model_size.currentText())
        s.setValue("language", self.language.text())
        s.setValue("device", self.device.currentText())
        s.setValue("onnx_provider", self.onnx_provider.currentText())
        s.setValue("hf_token", self.hf_token.text())

        s.setValue("export_format", self.export_format.currentText())
        s.setValue("mp3_bitrate", self.mp3_bitrate.currentText())
        s.setValue("audio_padding", self.audio_padding.value())
        s.setValue("min_duration", self.min_duration.value())
        s.setValue("create_combined_audio", self.create_combined_audio.isChecked())
        s.setValue("isolate_vocals", self.isolate_vocals.isChecked())

        s.sync()

    def closeEvent(self, event):
        """Save settings and stop any running worker on window close."""
        self._save_settings()

        # A worker may still be deep inside a blocking pipeline call, so an
        # unbounded wait could hang the close forever.  Ask it to cancel, give
        # it a bounded grace period, then terminate as a last resort -- the
        # process is exiting, and an aborted thread must not outlive it
        # ("QThread: Destroyed while thread is still running" crashes).
        if self.cancel_event is not None:
            self.cancel_event.set()
        thread = self.worker_thread
        worker = self.worker
        self.worker_thread = None
        self.worker = None
        self.cancel_event = None
        if thread is not None:
            thread.quit()
            if not thread.wait(5000):
                thread.terminate()
                thread.wait()
            thread.deleteLater()
        if worker is not None:
            worker.deleteLater()

        super().closeEvent(event)


def main():
    """Main entry point for GUI."""
    app = QApplication(sys.argv)
    
    window = CharacterExtractorGUI()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
